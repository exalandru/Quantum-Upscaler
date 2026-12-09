import CryptoKit
import Foundation

/// The result of one preview-region render.
public struct ImagePreviewResult: Equatable, Sendable {
    public var file: URL
    public var width: Int
    public var height: Int
    public var seconds: Double
    /// The region that was rendered (clamped to ≤ 512×512 and to the picture).
    public var region: ImageRegion
    /// True when an identical preview (same source, region, seed, settings) was already on disk: the engine did not run.
    public var cached: Bool
    /// Hone: the auto values the engine estimated on the whole picture (noise, details, sharpen); nil for the other models.
    public var estimates: [String: Double]? = nil
}

/// The "Preview region" renderer: a ≤ 512×512 source region through the selected model on a persistent `qvu-engine image --serve`, so
/// the weights stay loaded between previews. Same lease rules as the video preview server (`WarmModelHold`): the store lease of the loaded
/// model lives as long as the server does and ends when it stops (`stopForGPU`, idle, died, `releaseWarm` before a model removal).
/// Independent of the queue; the caller (the preview lane) waits while a queue job holds the GPU and wires `QueueController.willUseGPU` to `stopForGPU`.
public final class ImagePreviewRenderer: @unchecked Sendable {
    private let paths: Paths
    public let server: MLXServer
    public let models: ModelSource
    /// The lease of the model the warm server has loaded.
    public let warm = WarmModelHold()

    /// The image server of this app: `qvu-engine image --serve`.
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

    /// The request a preview sends: PNG, the clamped region, the job's model and settings (no queue, no output naming).
    static func request(settings: ImageJobSettings, source: URL, output: URL, seed: UInt64, region: ImageRegion, weights: ImageEngineRequest.Weights) -> ImageEngineRequest {
        ImageEngineRequest.make(settings: settings, input: source, output: output, seed: seed, region: region, weights: weights, format: .png)
    }

    /// Renders `region` of `source`. `seed` (default: the settings' seed when fixed, else a new random one) is part of the cache key.
    public func render(source: URL, settings: ImageJobSettings, region: ImageRegion, seed: UInt64? = nil) async throws -> ImagePreviewResult {
        let probe = try ImageProbe.probe(source)
        let r = region.clampedForPreview(sourceWidth: probe.width, sourceHeight: probe.height)
        let s = settings
        let seed = seed ?? (s.seedMode == .fixed ? s.seed : UInt64.random(in: 0..<(1 << 31)))
        let dir = Self.previewsDir(paths)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let hash = Self.cacheKey(source: source, region: r, seed: seed, settings: s)
        let out = dir.appendingPathComponent("\(hash).png")
        let scale = s.validScale
        let estimatesURL = dir.appendingPathComponent("\(hash).estimates.json")
        if FileManager.default.fileExists(atPath: out.path) {
            let est = (try? Data(contentsOf: estimatesURL)).flatMap { try? JSONDecoder().decode([String: Double].self, from: $0) }
            return ImagePreviewResult(file: out, width: r.w * scale, height: r.h * scale, seconds: 0, region: r, cached: true, estimates: est)
        }

        await models.reload()
        let need: ModelNeed
        do { need = try s.need(installed: await models.installed) } catch { throw StepFailure(message: error.localizedDescription) }
        var lease: JobLease?
        do {
            let epoch = warm.epoch
            let held = try await models.acquire([need])
            lease = held
            var precision = SeedPrecision.q8
            if case .seedvr2(_, let p) = need { precision = p }
            let weights = try held.imageWeights(for: s, precision: precision, textPos: paths.textPos)
            let requestURL = dir.appendingPathComponent("\(hash).request.json")
            try JobStore.atomicWrite(Self.request(settings: s, source: source, output: out, seed: seed, region: r, weights: weights).encoded(), to: requestURL)
            let result = try await server.run(jobJSON: requestURL) { _ in }
            // The server now has these weights loaded: its lease replaces the previous warm one and lives as long as the server.
            if server.isRunning { if await warm.adopt(held, modelIds: need.modelIds, epoch: epoch) { lease = nil } }
            if result.cancelled { throw CancellationError() }
            guard case .done(_, let w, let h, let secs, _, let est)? = result.done, result.exitCode == 0 else {
                throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError, logTail: "",
                                                                 peakGB: 0, ramGB: MemoryModel.physicalMemoryGB, jetsamEntry: false))
            }
            guard FileManager.default.fileExists(atPath: out.path) else { throw StepFailure(message: "Preview image was not written") }
            try? FileManager.default.removeItem(at: requestURL)
            await lease?.release()
            if let est, let data = try? JSONEncoder().encode(est) { try? JobStore.atomicWrite(data, to: estimatesURL) }
            return ImagePreviewResult(file: out, width: w, height: h, seconds: secs, region: r, cached: false, estimates: est)
        } catch {
            await lease?.release()
            throw error
        }
    }

    /// Same source (path + mtime), region, seed and settings give the same file.
    static func cacheKey(source: URL, region: ImageRegion, seed: UInt64, settings: ImageJobSettings) -> String {
        let mtime = ((try? FileManager.default.attributesOfItem(atPath: source.path))?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys]
        var key = "\(source.standardizedFileURL.path)|\(mtime)|\(region.x),\(region.y),\(region.w),\(region.h)|\(seed)|"
        key += String(decoding: (try? e.encode(settings)) ?? Data(), as: UTF8.self)
        return SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined().prefix(24).description
    }
}
