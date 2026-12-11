import Foundation
import QUCore

// Headless driver of the real queue (same QueueController the app uses). Used for end-to-end verification:
//   qu-cli run <preset name | key> <input.mov> [--frames N] [--start N] [--precision q8|q6|q4] [--seed N] ...
//   qu-cli preview <preset> <input.mov> --frame N [--runs 2]   (the preview lane with its warm MLX server; prints cold/warm times)
//   qu-cli install <3b|7b|7b_sharp|hone|vosr|drct> [--precision q8|q6]     (download the weights, verify; the install sheet's work)
//   qu-cli models                                                (installed models, the recommended precision for this Mac, folders)
//   qu-cli image models                                          (the image models and their ids: the app's model menu, from ImageCLI)
//   qu-cli image <id from 'qu-cli image models' | preset name> <input image> [--scale N] [--format png|tiff16|jpeg|heic|jp2] [--quality 0.5..1] [--seed N]
//        [--precision q8|q6|q4] [--no-colour-fix] [--tile N] [--out-folder DIR] [--file-name TEMPLATE] [--hone-mode auto|relative|manual] [--noise X] [--details X]
//        [--sharpen X] [--grain X] [--grain-size X] [--recover X] [--save-preset NAME] [--preview X,Y,W,H [--runs N]] [--quit-after SEC]
//                                                                 (one image job through the real queue; --preview renders a region on the warm image server instead)
// Presets: <fast|balanced|detail>@<720|1080|2160|3456|4320> (e.g. fast@1080), a full preset name ("1080p FHD · Balanced"), or hone (= fast@2160)
@MainActor
func runCLI() async -> Int32 {
    var args = Array(CommandLine.arguments.dropFirst())
    if args.first == "install" { return await runInstall(Array(args.dropFirst())) }
    if args.first == "models" { return await runModels() }
    if args.first == "image" { return await runImage(Array(args.dropFirst())) }
    guard args.count >= 3, args[0] == "run" || args[0] == "preview" else {
        print("usage: qu-cli install <3b|7b|7b_sharp|hone|vosr|drct> [--precision q8|q6] | qu-cli models\n       qu-cli run|preview <fast@1080|balanced@2160|detail@2160|detail-stable@2160|hone|preset name> <input> [--frames N] [--start N] [--rec709] [--out-folder DIR] [--hone-scale 1x|2x|4x|WxH] [--out-size last|WxH] [--colour rec709|flat|log] [--precision q8|q6] [--seed N] [--softness X] [--model 3b|7b|7b_sharp] [--seedvr2-output x1..x6] [--batch auto|whole|N] [--stabilise on|off] [--stab-strength 0..1] [--stab-radius 1..6] [--stab-band fine|medium] [--hone-stabilise on|off] [--file-name TEMPLATE] [--frame N --runs N]")
        return 2
    }
    let isPreview = args[0] == "preview"
    args.removeFirst()
    let key = args.removeFirst(), input = args.removeFirst()
    func opt(_ name: String) -> String? { args.firstIndex(of: name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let srcInfo: ShotInfo
    do { srcInfo = try MediaProbe.probe(URL(fileURLWithPath: input)) } catch { print("error: \(error.localizedDescription)"); return 1 }
    let srcSize = Size(srcInfo.width, srcInfo.height)
    let catalog = PresetPlanner.catalog(for: srcSize)
    func entry(_ key: String) -> PresetEntry? {
        let k = key == "hone" ? "fast@2160" : key
        let parts = k.split(separator: "@")
        if parts.count == 2, let tier = PresetTier.allCases.first(where: { $0.token == parts[0].lowercased() }), let n = Int(parts[1]) {
            return catalog.first { $0.tier == tier && ($0.target.shortSide == n || (n == 6144 && $0.target.shortSide == 3456)) }
        }
        return catalog.first { $0.preset.name == key }
    }
    guard let chosenEntry = entry(key) else { print("unknown preset \(key)"); return 2 }
    let preset = chosenEntry.preset
    if let why = chosenEntry.disabledReason { print("note: \(why)") }

    var stagesOverride: Preset? = nil
    if let sc = opt("--hone-scale"), let scale = HoneScale(stored: sc) {
        var p = preset; for i in p.stages.indices where p.stages[i].kind == .hone { p.stages[i].hone.scale = scale }
        stagesOverride = p
    }
    // SeedVR2 overrides (verification runs)
    func edit(_ p: Preset?) -> Preset {
        var p = p ?? preset
        for i in p.stages.indices where p.stages[i].kind == .seedvr2 {
            if let r = opt("--precision").flatMap(SeedPrecision.init(rawValue:)) { p.stages[i].seedvr2.precision = r }
            if let n = opt("--seed").flatMap(Int.init) { p.stages[i].seedvr2.seedAuto = false; p.stages[i].seedvr2.seed = n }
            if let x = opt("--softness").flatMap(Double.init) { p.stages[i].seedvr2.softness = x }
            if let m = opt("--model").flatMap(SeedModel.init(rawValue:)) { p.stages[i].seedvr2.model = m }
            if let o = opt("--seedvr2-output") { p.stages[i].seedvr2.output = Int(o.drop(while: { $0 == "x" })).map { .factor($0) } ?? .x4 }
            if let v = opt("--stabilise") { p.stages[i].seedvr2.stabilise = (v == "on" || v == "1" || v == "true") }
            if let x = opt("--stab-strength").flatMap(Double.init) { p.stages[i].seedvr2.stabiliseStrength = x }
            if let r = opt("--stab-radius").flatMap(Int.init) { p.stages[i].seedvr2.stabiliseRadius = min(6, max(1, r)) }
            if let b = opt("--stab-band").flatMap(StabBand.init(rawValue:)) { p.stages[i].seedvr2.stabiliseBand = b }
            if let b = opt("--batch") { p.stages[i].seedvr2.batch = BatchChoice(spec: b) }
        }
        for i in p.stages.indices where p.stages[i].kind == .hone {
            if let v = opt("--hone-stabilise") { p.stages[i].hone.stabilise = (v == "on" || v == "1" || v == "true") }
        }
        if args.contains("--no-hone") { p.stages.removeAll { $0.kind == .hone } }     // SeedVR2-only run
        return p
    }
    stagesOverride = edit(stagesOverride)
    let q = QueueController()
    q.loadFromDisk()
    if isPreview { return await runPreview(q, preset: stagesOverride!, input: input, frame: Int(opt("--frame") ?? "0") ?? 0, runs: Int(opt("--runs") ?? "2") ?? 2) }
    var out = OutputSettings()
    out.size = .lastStage          // built-in presets end at the exact target size
    if args.contains("--rec709") { out.colour = .rec709 }
    if let c = opt("--colour"), let m = ColourMode(rawValue: c) { out.colour = m }
    if let f = opt("--out-folder") { out.folder = f }
    if let t = opt("--file-name") { out.fileTemplate = t }
    if let sz = opt("--out-size") {
        if sz == "last" { out.size = .lastStage }
        else if case .size(let w, let h)? = HoneScale(stored: sz) { out.size = .custom; out.customWidth = w; out.customHeight = h }
    }
    do {
        let created = try q.addShot(url: URL(fileURLWithPath: input), preset: stagesOverride ?? preset, output: out)
        var job = created
        if let n = opt("--frames").flatMap(Int.init) {
            // A normal (non-preview) job over a frame range: stage files plus the final encode.
            q.setRange(created.id, FrameRange(start: Int(opt("--start") ?? "0") ?? 0, count: n))
            job = q.job(created.id)!
        }
        let runID = job.id
        q.onlyJobIDs = [runID]          // never start the user's other ready jobs found in the jobs folder
        q.start()
        // Poll progress to stdout while the queue runs.
        var last = ""
        while q.running {
            if let p = q.progress {
                let line = "step \(p.stepNumber)/\(p.stepCount) \(p.kind?.rawValue ?? "final") \(p.phase) \(p.done)/\(p.total)"
                if line != last { print(line); fflush(stdout); last = line }
            }
            try? await Task.sleep(nanoseconds: 2_000_000_000)
        }
        let j = q.job(runID)!
        print("state=\(j.state.rawValue) error=\(j.error ?? "-")")
        for r in j.records { print("record \(r.stepID.prefix(8)) frames=\(r.frames) \(r.width)x\(r.height) seconds=\(r.seconds) peak_gb=\(r.peakGB) file=\(r.file)") }
        if let o = j.outputPath { print("output=\(o)") }
        print("job=\(runID)")
        return j.state == .done ? 0 : 1
    } catch {
        print("error: \(error.localizedDescription)")
        return 1
    }
}

/// The preview lane's renderer with its warm MLX server, N times in a row: cold then warm timings.
@MainActor
func runPreview(_ q: QueueController, preset: Preset, input: String, frame: Int, runs: Int) async -> Int32 {
    do {
        let info = try MediaProbe.probe(URL(fileURLWithPath: input))
        var tab = DocTab.fresh(path: input, info: info)
        tab.pipeline = Presets.instantiate(preset)
        var cfg = MLXServer.Config(executable: q.paths.mlxEngine, logURL: q.paths.previewsDir.appendingPathComponent("mlx-server.log"))
        let server = MLXServer(config: cfg)
        let renderer = PreviewRenderer(paths: q.paths, server: server, models: q.models)
        for n in 1...max(1, runs) {
            tab.frame = frame + (n - 1) * 0       // same frame; the seed is Auto, so each run draws new noise
            let t0 = Date()
            let r = try await renderer.render(PreviewRequest(tab: tab, frame: tab.frame))
            print(String(format: "preview %d: wall %.1f s (stages %.1f s) %dx%d server pid %@ starts %d -> %@", n, Date().timeIntervalSince(t0), r.seconds, r.width, r.height,
                         server.processID.map(String.init) ?? "-", server.starts, r.file.path))
            fflush(stdout)
        }
        server.stop()
        return 0
    } catch {
        print("error: \(error.localizedDescription)")
        return 1
    }
}

/// `qu-cli image`: one still-image job through the real queue (same QueueController, store leases and engine as the app), or with `--preview`
/// a region on the warm `image --serve` renderer, N times in a row (cold then warm).
@MainActor
func runImage(_ args: [String]) async -> Int32 {
    func opt(_ name: String, _ a: [String]) -> String? { a.firstIndex(of: name).flatMap { $0 + 1 < a.count ? a[$0 + 1] : nil } }
    // The ids, their help and their settings come from ImageCLI, which is derived from the app's image model menu (ImageModel.menuOrder).
    let usage = "usage: qu-cli image <\(ImageCLI.keyUsage)|preset name> <input image> [--scale N] [--format png|tiff16|jpeg|heic|jp2] [--quality Q] [--seed N] [--precision q8|q6|q4] [--no-colour-fix] [--tile N] [--out-folder DIR] [--file-name TEMPLATE] [--hone-mode auto|relative|manual] [--noise X] [--details X] [--sharpen X] [--grain X] [--grain-size X] [--recover X] [--save-preset NAME] [--preview X,Y,W,H [--runs N]]\n       qu-cli image models        (the image models, their ids, scales)"
    if args.first == "models" || args.first == "list" { print(ImageCLI.listing.joined(separator: "\n")); return 0 }
    guard args.count >= 2 else { print(usage); return 2 }
    let key = args[0], input = URL(fileURLWithPath: args[1]), rest = Array(args.dropFirst(2))
    let q = QueueController()
    q.loadFromDisk()
    var s: ImageJobSettings
    if let model = ImageCLI.settings(for: key, seedModel: opt("--model", rest).flatMap(SeedModel.init(rawValue:))) {
        s = model
    } else {
        guard let p = ImagePresets.all(userDir: q.paths.imagePresetsDir).first(where: { $0.name == key }) else { print("unknown model or preset \(key)\n\(usage)"); return 2 }
        s = p.settings
    }
    if let n = opt("--scale", rest).flatMap(Int.init) {
        guard s.stages[0].model.validScales.contains(n) else { print("\(s.stages[0].model.title) supports scales \(s.stages[0].model.validScales.map(String.init).joined(separator: ", ")), not \(n)"); return 2 }
        s.stages[0].scale = n
    }
    if let f = opt("--format", rest) { guard let fmt = ImageOutputFormat(rawValue: f) else { print("--format is png, tiff16, jpeg, heic or jp2"); return 2 }; s.format = fmt }
    if let v = opt("--quality", rest).flatMap(Double.init) { s.quality = min(1, max(0.5, v)) }
    if let n = opt("--seed", rest).flatMap(UInt64.init) { s.stages[0].seedMode = .fixed; s.stages[0].seed = n }
    if let p = opt("--precision", rest).flatMap(SeedPrecision.init(rawValue:)) { s.stages[0].precision = p }
    if rest.contains("--no-colour-fix") { s.stages[0].colourFix = false }
    if let n = opt("--tile", rest).flatMap(Int.init) { s.stages[0].tileSize = n }
    if let f = opt("--out-folder", rest) { s.folder = .custom(f) }
    if let t = opt("--file-name", rest) { s.nameTemplate = t }
    if let m = opt("--hone-mode", rest).flatMap(HoneMode.init(rawValue:)) { s.stages[0].hone.mode = m }
    if let v = opt("--noise", rest).flatMap(Double.init) { s.stages[0].hone.noise = v }
    if let v = opt("--details", rest).flatMap(Double.init) { s.stages[0].hone.details = v }
    if let v = opt("--sharpen", rest).flatMap(Double.init) { s.stages[0].hone.sharpen = v }
    if let v = opt("--grain", rest).flatMap(Double.init) { s.stages[0].hone.grain = v }
    if let v = opt("--grain-size", rest).flatMap(Double.init) { s.stages[0].hone.grainSize = v }
    if let v = opt("--recover", rest).flatMap(Double.init) { s.stages[0].hone.recover = v }
    if let name = opt("--save-preset", rest) {
        do { try ImagePresets.saveUser(ImagePreset(name: name, settings: s), to: q.paths.imagePresetsDir); print("saved preset \(name) in \(q.paths.imagePresetsDir.path)") }
        catch { print("error: \(error.localizedDescription)"); return 1 }
    }
    guard ImageProbe.isImageFile(input) else { print("\(input.lastPathComponent) is not a still image (png, jpg, tif, heic, jp2, j2k)"); return 2 }
    do {
        let probe = try ImageProbe.probe(input)
        let est = ImageOutputEstimate(sourceWidth: probe.width, sourceHeight: probe.height, scale: s.totalScale, format: s.format, quality: s.quality)
        print("source \(probe.width)x\(probe.height) \(probe.formatName) \(ImageText.colourTag(probe.colourSpaceName)) -> \(est.width)x\(est.height) \(s.format.title) (~\(ImageText.fileSize(est.estimatedBytes)))"
              + (est.isLarge ? String(format: " WARNING: %.0f megapixels", est.megapixels) : ""))
        print("chain \(ImageStageChain.chainText(s))" + (s.enabledStages.count > 1 ? " (\(s.enabledStages.count) stages)" : ""))
        await q.models.start()
        if let box = opt("--preview", rest) {
            let n = box.split(separator: ",").compactMap { Int($0) }
            guard n.count == 4 else { print("--preview takes X,Y,W,H"); return 2 }
            let renderer = ImagePreviewRenderer(paths: q.paths, models: q.models)
            q.willUseGPU = { [renderer] in renderer.stopForGPU() }
            // As in the app: removing a model the warm server holds stops it first, so the store can delete the blobs.
            q.models.models.willRelease = { [renderer] ids in await renderer.releaseWarm(ifHolding: ids) }
            signal(SIGINT, SIG_IGN)
            let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
            sigint.setEventHandler { print("\ncancelling…"); renderer.cancel() }
            sigint.resume()
            defer { sigint.cancel() }
            let seeds = s.drawSeeds { UInt64.random(in: 0..<(1 << 31)) }
            for i in 1...max(1, Int(opt("--runs", rest) ?? "2") ?? 2) {
                let t0 = Date()
                let r = try await renderer.render(source: input, settings: s, region: ImageRegion(x: n[0], y: n[1], w: n[2], h: n[3]), seeds: seeds)
                print(String(format: "preview %d: wall %.1f s (engine %.1f s)%@ %dx%d server pid %@ starts %d -> %@", i, Date().timeIntervalSince(t0), r.seconds,
                             r.cached ? " cached" : "", r.width, r.height, renderer.server.processID.map(String.init) ?? "-", renderer.server.starts, r.file.path))
                fflush(stdout)
            }
            renderer.stopForGPU()
            return 0
        }
        let job = try q.addImage(url: input, settings: s)
        q.onlyJobIDs = [job.id]         // never start the user's other ready jobs found in the jobs folder
        q.start()
        var last = ""
        let started = Date()
        while q.running {
            // Verification hook: after N seconds do what the app's `applicationWillTerminate` does to the queue, then exit at once like the app.
            if let after = opt("--quit-after", rest).flatMap(Double.init), Date().timeIntervalSince(started) >= after {
                print("quit requested"); fflush(stdout)
                q.stopForQuit()
                exit(0)
            }
            if let p = q.progress {
                let line = "image stage \(p.stepNumber)/\(p.stepCount) \(p.phase) tile \(p.done)/\(p.total)"
                if line != last { print(line); fflush(stdout); last = line }
            }
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
        let j = q.job(job.id)!
        print("state=\(j.state.rawValue) error=\(j.error ?? "-")")
        if let t = j.imageTags { print("result \(t.line)") }
        if let o = j.outputPath { print("output=\(o)") }
        print("job=\(j.id)")
        return j.state == .done ? 0 : 1
    } catch {
        print("error: \(error.localizedDescription)")
        return 1
    }
}

/// `qu-cli install`: the same installer as the app's install sheet, progress on stdout.
@MainActor
func runInstall(_ args: [String]) async -> Int32 {
    func opt(_ name: String) -> String? { args.firstIndex(of: name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let q = QueueController()
    let have = await q.models.reload()
    let rec: (SeedModel) -> InstallRecommendation = { InstallRecommendation.evaluate(model: $0, ramGB: MemoryModel.physicalMemoryGB, memory: q.memoryModels, sizes: have) }
    let target: ModelNeed
    switch args.first {
    case "hone": target = .hone
    case "vosr": target = .vosr
    case "drct": target = .drct
    case let m? where SeedModel(rawValue: m) != nil:
        let model = SeedModel(rawValue: m)!
        guard let p = opt("--precision").map({ SeedPrecision(rawValue: $0) }) ?? rec(model).recommended else { print("--precision is q8, q6 or q4"); return 2 }
        target = .seedvr2(model, p)
    default:
        print("usage: qu-cli install <3b|7b|7b_sharp|hone|vosr|drct> [--precision q8|q6]"); return 2
    }
    await q.models.start()
    print("install \(target.title) through the model store at \(q.models.storeRoot.path) (app id \(q.models.models.requirementKey))")
    let started = Date()
    let printer = ProgressPrinter()
    signal(SIGINT, SIG_IGN)
    let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigint.setEventHandler { print("\ncancelling…"); MainActor.assumeIsolated { q.models.models.cancel() } }
    sigint.resume()
    do {
        try await q.models.install(target) { f in printer.show(f) }
        print(String(format: "\ninstalled %@ in %.1f s -> %@", target.title, Date().timeIntervalSince(started), q.models.storeRoot.path))
        return 0
    } catch {
        print("\nerror: \(error.localizedDescription)")
        return 1
    }
}

/// Progress lines of `qu-cli install`: one every 5 %.
final class ProgressPrinter: @unchecked Sendable {     // state behind `lock`
    private let lock = NSLock()
    private var lastPct = -1
    func show(_ fraction: Double) {
        lock.withLock {
            let pct = Int(100 * fraction)
            if pct / 5 != lastPct / 5 || pct == 100 && lastPct != 100 {
                lastPct = pct
                print(String(format: "  %3d %%", pct)); fflush(stdout)
            }
        }
    }
}

/// `qu-cli models`: what is installed, what this Mac should install, where the data lives.
@MainActor
func runModels() async -> Int32 {
    let q = QueueController()
    let m = await q.models.reload()
    print("Upscaler home: \(q.paths.home.path)")
    print("model store: \(q.models.storeRoot.path) (app id \(q.models.models.requirementKey))")
    print("renders:  \(q.outputFolderURL.path) (default output folder)")
    print(String(format: "RAM: %.0f GB", MemoryModel.physicalMemoryGB))
    for model in SeedModel.allCases {
        let r = InstallRecommendation.evaluate(model: model, ramGB: MemoryModel.physicalMemoryGB, memory: q.memoryModels, sizes: m)
        let opts = r.options.map { o in
            String(format: "%@%@ (DiT phase %.1f GB, 480p x2 job %.1f GB, %.2f GB disk)%@", o.precision.label, m.ditInstalled(model, o.precision) ? " [installed]" : "",
                   o.ditPeakGB, o.jobPeakGB, Double(o.diskBytes) / 1e9, o.recommended ? " recommended" : "")
        }.joined(separator: "; ")
        print("SeedVR2 \(model.label): \(opts)")
    }
    print("Hone: \(m.honeInstalled ? "installed" : "not installed (installs with the first Hone step)")")
    print(String(format: "installed models (catalogue sizes): %.2f GB", Double(m.totalBytes) / 1e9))
    return 0
}

let code = await MainActor.run { Task { @MainActor in await runCLI() } }
exit(await code.value)
