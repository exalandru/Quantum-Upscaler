import Foundation

// The image half of the render queue: adding an image job, naming its output, and running it through `qu-engine image --run`.
// Same queue, same loop, same store as video (QueueController.execute dispatches here for jobs with `image` set).

extension QueueController {
    /// Probe `url`, freeze the seeds and the output name, and queue an image job at the end of the queue.
    /// Seeds: one per stage, drawn now for an `.auto` generative stage (a retry reuses them), the stage's seed when `.fixed`. Scales are clamped
    /// to what each model supports.
    @discardableResult
    public func addImage(url: URL, settings: ImageJobSettings, region: ImageRegion? = nil) throws -> Job {
        let probe = try ImageProbe.probe(url)
        var s = settings
        guard !s.stages.isEmpty, s.stages.count <= ImageJobSettings.maxStages else { throw StepFailure(message: "An image job has 1 to \(ImageJobSettings.maxStages) stages") }
        guard !s.enabledStages.isEmpty else { throw StepFailure(message: "Every stage is bypassed") }
        for i in s.stages.indices { s.stages[i].scale = s.stages[i].validScale }
        let seeds = s.drawSeeds(imageSeedGenerator)
        return enqueue(Job(imageSource: url, spec: ImageJobSpec(settings: s, region: region, seeds: seeds, probe: probe)))
    }

    /// The folder a finished job keeps its stage pictures in (`stage-<k>.tif`); it lives inside the job's folder, so removing the job deletes it.
    public func imageStagesDir(_ id: String) -> URL { store.dir(id).appendingPathComponent("stages", isDirectory: true) }

    /// The kept stage pictures of a job that exist, in stage order (index 0 = stage 1).
    public func imageStageFiles(of id: String) -> [URL] {
        guard let spec = job(id)?.image else { return [] }
        let dir = imageStagesDir(id)
        return (1..<max(spec.settings.enabledStages.count, 1)).map { dir.appendingPathComponent("stage-\($0).tif") }
            .prefix { FileManager.default.fileExists(atPath: $0.path) }.map { $0 }
    }

    /// The name resolved from the template when the job is queued: free on disk and among the other queued jobs (`_2`, `_3`, …).
    func frozenImageName(for j: Job, _ spec: ImageJobSpec) -> String {
        let folder = outputFolder(for: j), claimed = claimedPaths(excluding: j.id), fmt = spec.settings.format
        let base = ImageOutputNaming.resolve(template: spec.settings.nameTemplate, settings: spec.settings, source: URL(fileURLWithPath: j.shotPath),
                                             seed: spec.usedSeeds.first ?? 0, date: Date())
        return OutputNaming.unique(base: base) { b in
            let path = folder.appendingPathComponent(ImageOutputNaming.fileName(base: b, format: fmt)).path
            return claimed.contains(path.lowercased()) || FileManager.default.fileExists(atPath: path)
        }
    }

    /// Runs one image job: every enabled stage's models resolved under one store lease, one request file, `qu-engine image --run`, stage and tile
    /// progress, cancel by SIGTERM. The pictures between the stages are kept in `<job dir>/stages` (deleted with the job).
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
            let enabled = s.enabledStages
            guard !enabled.isEmpty else { throw StepFailure(message: "Every stage is bypassed") }
            let w0 = spec.region?.w ?? spec.probe.width, h0 = spec.region?.h ?? spec.probe.height
            imageStageTiles = ImageStageChain.tileCounts(s, width: w0, height: h0)
            progress = RunProgress(jobID: id, stepID: stepID, stepNumber: 1, stepCount: enabled.count, kind: nil, phase: "start", done: 0,
                                   total: imageStageTiles.first ?? 1, fraction: 0, stepStarted: Date(), waitingForMemory: false,
                                   stageTiles: imageStageTiles)
            await models.reload()
            let needs: [ModelNeed]
            do { needs = try s.needs(installed: models.installed) } catch { throw StepFailure(message: error.localizedDescription) }
            if needs.contains(.hone), !models.installed.honeInstalled { try await installHone(jobID: id, stepID: stepID) }
            let held = try await acquire(needs)
            lease = held
            let weights: [ImageEngineRequest.Weights]
            do { weights = try held.imageWeights(for: s, needs: needs, textPos: paths.textPos) } catch { throw StepFailure(message: error.localizedDescription) }
            let url = reserveOutput(id)
            outURL = url
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let stagesDir = imageStagesDir(id)
            try? FileManager.default.removeItem(at: stagesDir)       // a retry starts from clean stage files
            let request = ImageEngineRequest.make(settings: s, input: URL(fileURLWithPath: j0.shotPath), output: url, seeds: spec.seeds, region: spec.region,
                                                  weights: weights, keepStages: stagesDir)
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
            guard case .imageDone(let done)? = result.done, result.exitCode == 0 else {
                var jetsam = false
                if result.signal != nil { let pid = result.pid, lookup = jetsamLookup; jetsam = await Task.detached { lookup(pid, started) }.value }
                throw StepFailure(message: FailureLabel.describe(exitCode: result.exitCode, signal: result.signal, lastError: result.lastError,
                                                                 logTail: Self.logTail(dir.appendingPathComponent("engine.log")),
                                                                 peakGB: peakSeenGB, ramGB: physicalMemoryGB, jetsamEntry: jetsam))
            }
            // Independent check of the engine's claim: the file is on disk.
            guard FileManager.default.fileExists(atPath: url.path) else { throw StepFailure(message: "The engine reported done but \(url.lastPathComponent) was not written") }
            let rec = StepRecord(stepID: stepID, file: url.path, frames: 1, width: done.width, height: done.height, seconds: done.seconds, peakGB: done.peakGB,
                                 seed: spec.usedSeeds.first.map { Int(truncatingIfNeeded: $0) }, runtime: Self.imageRuntimeLabel(s, needs: needs))
            let bytes = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? nil
            mutate(id) {
                $0.records = [rec]; $0.outputPath = url.path; $0.outputBytes = bytes
                $0.state = .done; $0.finishedAt = Date()
            }
            if let done = job(id) {
                notifier?.notify(title: "Upscaler: \(done.name) done", body: "\(done.imageTags?.line ?? "") · \(url.lastPathComponent)")
            }
        } catch {
            if quitRequested { await lease?.release(); progress = nil; return }
            let cancelled = cancelRequested
            let msg = cancelled ? "Cancelled" : error.localizedDescription
            // The engine removes its own partial file on error; after a SIGTERM it may not have.
            if let u = outURL { try? FileManager.default.removeItem(atPath: u.path + ".part") }
            try? FileManager.default.removeItem(at: imageStagesDir(id))
            mutate(id) { $0.state = cancelled ? .cancelled : .failed; $0.error = msg; $0.failedStep = stepID; $0.finishedAt = Date() }
            if !cancelled { notifier?.notify(title: "Upscaler: \(j0.name) failed", body: msg) }
        }
        await lease?.release()
        progress = nil
    }

    /// `VOSR 2.0 → SeedVR2 3B q8`, … what ran the job (shown as the step's runtime).
    nonisolated static func imageRuntimeLabel(_ s: ImageJobSettings, needs: [ModelNeed]) -> String {
        zip(s.enabledStages, needs).map { e, need in
            if case .seedvr2(let m, let p) = need { return "SeedVR2 \(m.label) \(p.label)" }
            return e.stage.model.title
        }.joined(separator: " → ")
    }
}
