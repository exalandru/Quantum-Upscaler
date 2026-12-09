import CryptoKit
import Foundation

/// The result of one preview-region render.
public struct ImagePreviewResult: Equatable, Sendable {
    /// The Final picture (after the last enabled stage).
    public var file: URL
    /// The picture after each enabled stage but the last (`stage-<k>.tif`, k = 1 … n−1); empty for a single stage.
    public var stageFiles: [URL] = []
    /// Every stage's picture in chain order, the Final last (what `ImagePreviewState.ready` carries).
    public var files: [URL] { stageFiles + [file] }
    public var width: Int
    public var height: Int
    public var seconds: Double
    /// The region that was rendered (clamped to ≤ 512×512 and to the picture).
    public var region: ImageRegion
    /// True when an identical preview (same source, region, seed, settings) was already on disk: the engine did not run.
    public var cached: Bool
    /// Hone: the auto values the engine estimated on the whole picture (noise, details, sharpen), one entry per ENABLED stage (nil for the other models).
    public var estimates: [[String: Double]?] = []
}

/// The "Preview region" renderer: a ≤ 512×512 source region through the selected model on a persistent `qu-engine image --serve`, so
/// the weights stay loaded between previews. Same lease rules as the video preview server (`WarmModelHold`): the store lease of the loaded
/// model lives as long as the server does and ends when it stops (`stopForGPU`, idle, died, `releaseWarm` before a model removal).
/// Independent of the queue; the caller (the preview lane) waits while a queue job holds the GPU and wires `QueueController.willUseGPU` to `stopForGPU`.
public final class ImagePreviewRenderer: @unchecked Sendable {
    private let paths: Paths
    public let server: MLXServer
    public let models: ModelSource
    /// The lease of the model the warm server has loaded.
    public let warm = WarmModelHold()

    /// The image server of this app: `qu-engine image --serve`.
    public static func makeServer(paths: Paths) -> MLXServer {
        var c = MLXServer.Config(executable: paths.mlxEngine, logURL: previewsDir(paths).appendingPathComponent("image-server.log"))
        c.arguments = ImageProtocol.serveArguments
        c.dialect = ImageProtocol.serverDialect
        return MLXServer(config: c)
    }
    static func previewsDir(_ paths: Paths) -> URL { paths.previewsDir.appendingPathComponent("image", isDirectory: true) }

    public init(paths: Paths, models: ModelSource, server: MLXServer? = nil) {
        self.paths = paths; self.models = models
        self.server = server ?? Self.makeServer(paths: paths)
        self.server.onStop = { [warm] _ in warm.serverStopped() }
    }

    /// A queue job is about to use the GPU: stop the warm server (its lease is released when it has stopped).
    public func stopForGPU() { server.stop() }

    /// Cooperative cancel of the running preview (between tiles); the model stays loaded.
    public func cancel() { server.cancel() }

    /// Models are about to be removed or replaced: when the warm server holds any of `ids`, stop it and wait until its lease is released.
    public func releaseWarm(ifHolding ids: [String]) async {
        guard warm.holds(anyOf: ids) else { return }
        server.stop()
        await warm.releaseAll()
    }

    /// The request a preview sends: PNG, the clamped region, the job's stages and settings (no queue, no output naming); the stage pictures go to
    /// `keepStages`.
    static func request(settings: ImageJobSettings, source: URL, output: URL, seeds: [UInt64], region: ImageRegion, weights: [ImageEngineRequest.Weights],
                        keepStages: URL) -> ImageEngineRequest {
        ImageEngineRequest.make(settings: settings, input: source, output: output, seeds: seeds, region: region, weights: weights, keepStages: keepStages, format: .png)
    }

    /// Renders `region` of `source`; `onStage(k, n)` is called (any thread) as the engine reaches enabled stage k of n. `seeds` (default: each stage's fixed seed, else a new random one) are part of the cache key.
    public func render(source: URL, settings: ImageJobSettings, region: ImageRegion, seeds: [UInt64]? = nil,
                       onStage: (@Sendable (Int, Int) -> Void)? = nil) async throws -> ImagePreviewResult {
        let probe = try ImageProbe.probe(source)
        let r = region.clampedForPreview(sourceWidth: probe.width, sourceHeight: probe.height)
        let s = settings
        guard !s.enabledStages.isEmpty else { throw StepFailure(message: "Every stage is bypassed") }
        let seeds = seeds ?? s.drawSeeds { UInt64.random(in: 0..<(1 << 31)) }
        let dir = Self.previewsDir(paths)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let hash = Self.cacheKey(source: source, region: r, seeds: seeds, settings: s)
        let out = dir.appendingPathComponent("\(hash).png")
        let stagesDir = dir.appendingPathComponent("\(hash).stages", isDirectory: true)
        let n = s.enabledStages.count
        func stageFile(_ k: Int) -> URL { stagesDir.appendingPathComponent("stage-\(k).tif") }
        let size = ImageStageChain.finalSize(s, width: r.w, height: r.h)
        let estimatesURL = dir.appendingPathComponent("\(hash).estimates.json")
        if FileManager.default.fileExists(atPath: out.path), (1..<max(n, 1)).allSatisfy({ FileManager.default.fileExists(atPath: stageFile($0).path) }) {
            let est = (try? Data(contentsOf: estimatesURL)).flatMap { try? JSONDecoder().decode([[String: Double]?].self, from: $0) } ?? []
            return ImagePreviewResult(file: out, stageFiles: (1..<max(n, 1)).map(stageFile), width: size.width, height: size.height, seconds: 0, region: r, cached: true, estimates: est)
        }

        await models.reload()
        let needs: [ModelNeed]
        do { needs = try s.needs(installed: await models.installed) } catch { throw StepFailure(message: error.localizedDescription) }
        var lease: JobLease?
        do {
            let epoch = warm.epoch
            let held = try await models.acquire(needs)
            lease = held
            let weights = try held.imageWeights(for: s, needs: needs, textPos: paths.textPos)
            let requestURL = dir.appendingPathComponent("\(hash).request.json")
            try? FileManager.default.removeItem(at: stagesDir)
            try JobStore.atomicWrite(Self.request(settings: s, source: source, output: out, seeds: seeds, region: r, weights: weights, keepStages: stagesDir).encoded(), to: requestURL)
            let result = try await server.run(jobJSON: requestURL) { ev in
                if case .imageProgress(let stage, _, _, _) = ev { onStage?(stage, n) }
            }
            // The server now has the LAST stage's weights loaded (one model resident): its lease replaces the previous warm one and lives as long as the server.
            if server.isRunning, let last = needs.last { if await warm.adopt(held, modelIds: last.modelIds, epoch: epoch) { lease = nil } }
            if result.cancelled { throw CancellationError() }
            guard case .imageDone(let done)? = result.done, result.exitCode == 0 else {
                throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError, logTail: "",
                                                                 peakGB: 0, ramGB: MemoryModel.physicalMemoryGB, jetsamEntry: false))
            }
            guard FileManager.default.fileExists(atPath: out.path) else { throw StepFailure(message: "Preview image was not written") }
            let kept = (1..<max(n, 1)).map(stageFile)
            guard kept.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else { throw StepFailure(message: "A stage picture of the preview was not written") }
            try? FileManager.default.removeItem(at: requestURL)
            await lease?.release()
            // Per enabled stage: the engine's `stageEstimates` has one entry per stage.
            let est = done.stageEstimates
            if est.contains(where: { $0 != nil }), let data = try? JSONEncoder().encode(est) { try? JobStore.atomicWrite(data, to: estimatesURL) }
            return ImagePreviewResult(file: out, stageFiles: kept, width: done.width, height: done.height, seconds: done.seconds, region: r, cached: false, estimates: est)
        } catch {
            await lease?.release()
            throw error
        }
    }

    /// Same source (path + mtime), region, seed and settings give the same file.
    static func cacheKey(source: URL, region: ImageRegion, seeds: [UInt64], settings: ImageJobSettings) -> String {
        let mtime = ((try? FileManager.default.attributesOfItem(atPath: source.path))?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys]
        var key = "\(source.standardizedFileURL.path)|\(mtime)|\(region.x),\(region.y),\(region.w),\(region.h)|\(seeds.map(String.init).joined(separator: ","))|"
        key += String(decoding: (try? e.encode(settings)) ?? Data(), as: UTF8.self)
        return SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined().prefix(24).description
    }
}
