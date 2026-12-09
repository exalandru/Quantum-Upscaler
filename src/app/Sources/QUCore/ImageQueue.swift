import Foundation

// The image half of the render queue: adding an image job, naming its output, and running it through `qu-engine image --run`.
// Same queue, same loop, same store as video (QueueController.execute dispatches here for jobs with `image` set).

extension QueueController {
    /// Probe `url`, freeze a seed and the output name, and queue an image job at the end of the queue.
    /// Seed: drawn now for `.auto` (a retry reuses it), the settings' seed for `.fixed`. The scale is clamped to what the model supports.
    @discardableResult
    public func addImage(url: URL, settings: ImageJobSettings, region: ImageRegion? = nil) throws -> Job {
        let probe = try ImageProbe.probe(url)
        var s = settings
        s.scale = s.validScale
        let seed = s.seedMode == .auto ? imageSeedGenerator() : s.seed
        return enqueue(Job(imageSource: url, spec: ImageJobSpec(settings: s, region: region, seed: seed, probe: probe)))
    }

    /// The name resolved from the template when the job is queued: free on disk and among the other queued jobs (`_2`, `_3`, …).
    func frozenImageName(for j: Job, _ spec: ImageJobSpec) -> String {
        let folder = outputFolder(for: j), claimed = claimedPaths(excluding: j.id), fmt = spec.settings.format
        let base = ImageOutputNaming.resolve(template: spec.settings.nameTemplate, settings: spec.settings, source: URL(fileURLWithPath: j.shotPath),
                                             seed: spec.seed, date: Date())
        return OutputNaming.unique(base: base) { b in
            let path = folder.appendingPathComponent(ImageOutputNaming.fileName(base: b, format: fmt)).path
            return claimed.contains(path.lowercased()) || FileManager.default.fileExists(atPath: path)
        }
    }

    /// Runs one image job: models resolved under a store lease, one request file, `qu-engine image --run`, tile progress, cancel by SIGTERM.
    func executeImage(_ id: String) async {
        guard let j0 = job(id), let spec = j0.image else { return }
        cancelRequested = false
        mutate(id) { $0.state = .running; $0.error = nil; $0.failedStep = nil; $0.startedAt = Date(); $0.records = []; $0.outputPath = nil; $0.outputBytes = nil }
        let stepID = ImageJobSpec.stepID
        let dir = store.dir(id)
        var lease: JobLease?
        var outURL: URL?
        do {
            let engine = try StepRouting.engine(paths: paths)
            guard FileManager.default.fileExists(atPath: j0.shotPath) else { throw StepFailure(message: "Source image not found: \(j0.shotPath)") }
            let s = spec.settings
            progress = RunProgress(jobID: id, stepID: stepID, stepNumber: 1, stepCount: 1, kind: nil, phase: "start", done: 0,
                                   total: TileEstimate.count(model: s.model, sourceWidth: spec.region?.w ?? spec.probe.width, sourceHeight: spec.region?.h ?? spec.probe.height,
                                                             scale: s.validScale, tileSize: s.tileSize),
                                   fraction: 0, stepStarted: Date(), waitingForMemory: false)
            await models.reload()
            let need: ModelNeed
            do { need = try s.need(installed: models.installed) } catch { throw StepFailure(message: error.localizedDescription) }
            if need == .hone, !models.installed.honeInstalled { try await installHone(jobID: id, stepID: stepID) }
            let held = try await acquire([need])
            lease = held
            var precision = SeedPrecision.q8
            if case .seedvr2(_, let p) = need { precision = p }
            let weights: ImageEngineRequest.Weights
            do { weights = try held.imageWeights(for: s, precision: precision, textPos: paths.textPos) } catch { throw StepFailure(message: error.localizedDescription) }
            let url = reserveOutput(id)
            outURL = url
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let request = ImageEngineRequest.make(settings: s, input: URL(fileURLWithPath: j0.shotPath), output: url, seed: spec.seed, region: spec.region, weights: weights)
            let requestURL = dir.appendingPathComponent("request.json")
            try JobStore.atomicWrite(request.encoded(), to: requestURL)

            if cancelRequested { throw StepFailure(message: "Cancelled") }
            willUseGPU?()                       // the warm preview server leaves the GPU to this job
            let started = Date()
            peakSeenGB = 0
            let w = EngineProcess()
            runningEngine = w
            defer { runningEngine = nil }
            let result = try await w.run(paths: paths, engine: engine, arguments: ImageProtocol.runArguments(request: requestURL),
                                         logURL: dir.appendingPathComponent("engine.log"), parse: ImageProtocol.parse) { [weak self] ev in
                Task { @MainActor in self?.apply(ev, jobID: id, stepID: stepID, kind: nil) }
            }
            if cancelRequested { throw StepFailure(message: "Cancelled") }
            guard case .done(_, let wpx, let hpx, let secs, let peak, _)? = result.done, result.exitCode == 0 else {
                var jetsam = false
                if result.signal != nil { let pid = result.pid, lookup = jetsamLookup; jetsam = await Task.detached { lookup(pid, started) }.value }
                throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError,
                                                                 logTail: Self.logTail(dir.appendingPathComponent("engine.log")),
                                                                 peakGB: peakSeenGB, ramGB: physicalMemoryGB, jetsamEntry: jetsam))
            }
            // Independent check of the engine's claim: the file is on disk.
            guard FileManager.default.fileExists(atPath: url.path) else { throw StepFailure(message: "The engine reported done but \(url.lastPathComponent) was not written") }
            let rec = StepRecord(stepID: stepID, file: url.path, frames: 1, width: wpx, height: hpx, seconds: secs, peakGB: peak,
                                 seed: s.model.usesSeed ? Int(truncatingIfNeeded: spec.seed) : nil, runtime: Self.imageRuntimeLabel(s, precision: precision))
            let bytes = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? nil
            mutate(id) {
                $0.records = [rec]; $0.outputPath = url.path; $0.outputBytes = bytes
                $0.state = .done; $0.finishedAt = Date()
            }
            if let done = job(id) {
                notifier?.notify(title: "Upscaler: \(done.name) done", body: "\(done.imageTags?.line ?? "") · \(url.lastPathComponent)")
            }
        } catch {
            let cancelled = cancelRequested
            let msg = cancelled ? "Cancelled" : error.localizedDescription
            // The engine removes its own partial file on error; after a SIGTERM it may not have.
            if let u = outURL { try? FileManager.default.removeItem(atPath: u.path + ".part") }
            mutate(id) { $0.state = cancelled ? .cancelled : .failed; $0.error = msg; $0.failedStep = stepID; $0.finishedAt = Date() }
            if !cancelled { notifier?.notify(title: "Upscaler: \(j0.name) failed", body: msg) }
        }
        await lease?.release()
        progress = nil
    }

    /// `SeedVR2 7B sharp q8`, `VOSR 2.0`, … what ran the job (shown as the step's runtime).
    nonisolated static func imageRuntimeLabel(_ s: ImageJobSettings, precision: SeedPrecision) -> String {
        s.model == .seedvr2 ? "SeedVR2 \(s.seedModel.label) \(precision.label)" : s.model.title
    }
}
