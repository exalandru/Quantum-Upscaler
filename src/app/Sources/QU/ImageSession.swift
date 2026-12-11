import SwiftUI
import AppKit
import ImageIO
import QUCore
import QuantumModels

/// What the window is showing: the Video tabs window (v8) or the Image window. Each mode keeps its own files and selection.
enum AppMode: String, CaseIterable { case video = "Video", image = "Image" }

struct OpenImage: Identifiable, Equatable {
    var url: URL
    var probe: ImageProbe
    var id: String { url.standardizedFileURL.path }
    var name: String { url.lastPathComponent }
}

enum ImageZoom: CaseIterable {
    case fit, z100, z200
    var factor: Double? { switch self { case .fit: nil; case .z100: 1; case .z200: 2 } }
    var label: String { switch self { case .fit: "Fit"; case .z100: "100%"; case .z200: "200%" } }
    var percent: Int { switch self { case .fit: 0; case .z100: 100; case .z200: 200 } }
}

/// The state of Image mode: open images and selection, the settings of the sidebar, the viewer and the preview region.
/// Every decision that is not drawing lives here or in `ImageUIRules` (QUCore); the views stay thin.
@MainActor
@Observable
final class ImageSession {
    let queue: QueueController
    let renderer: ImagePreviewRenderer
    let userPresetsDir: URL

    // images
    private(set) var images: [OpenImage] = []
    private(set) var selection = ImageSelection()
    var currentID: String? { selection.current }
    var current: OpenImage? { images.first { $0.id == currentID } }
    var selectedImages: [OpenImage] { images.filter { selection.contains($0.id) } }

    // settings of the sidebar
    var settings = ImageJobSettings(model: .vosr, scale: 4) {
        didSet { if settings != oldValue { normaliseSides(); schedulePreview() } }
    }
    /// Built-in presets first, then the user's (QUCore `ImagePresets`).
    private(set) var presets: [ImagePreset] = []
    var presetName = "Custom"
    /// The model menu that is open: the model button of stage `i`, or `+ Add stage`.
    enum ModelMenuTarget: Hashable { case stage(Int), add }
    var modelMenu: ModelMenuTarget?

    // viewer
    var viewMode: ViewerMode = .split
    var zoom: ImageZoom = .fit { didSet { if zoom != oldValue { schedulePreview() } } }
    var previewRegionOn = true { didSet { if previewRegionOn != oldValue { schedulePreview() } } }
    var sideA: ImageSide = .source
    var sideB: ImageSide = .previewFinal
    var splitFraction = 0.5
    var abShowsB = false
    /// Viewport centre in normalised source coordinates; the navigator drags it and the preview region follows it.
    var viewCenter = CGPoint(x: 0.5, y: 0.5) { didSet { if viewCenter != oldValue { schedulePreview() } } }
    private(set) var previewState: ImagePreviewState = .idle
    /// Hone's auto values per open image (`OpenImage.id`) and stage (index in `settings.stages`), from the last preview render of that image; the
    /// Auto sliders of that stage show them.
    private(set) var honeEstimates: [String: [Int: [String: Double]]] = [:]
    var viewportSize = CGSize(width: 714, height: 574)

    /// Shown in the status bar for a few seconds (unreadable files, preset errors).
    var message: String?

    private var previewTask: Task<Void, Never>?
    /// False in tests and captures that must not start the engine.
    var autoPreview = true

    init(queue: QueueController, renderer: ImagePreviewRenderer) {
        self.queue = queue
        self.renderer = renderer
        self.userPresetsDir = queue.paths.imagePresetsDir
        presets = ImagePresets.all(userDir: userPresetsDir)
    }

    // MARK: open / select

    /// Opens images (⌘O, drop, Finder): unreadable ones are reported, open ones are not added twice. The first new image becomes current.
    @discardableResult
    func open(_ urls: [URL]) -> [OpenImage] {
        var added: [OpenImage] = []
        var bad: [String] = []
        for u in urls {
            if let existing = images.first(where: { $0.url.standardizedFileURL == u.standardizedFileURL }) { if added.isEmpty { select(existing.id) }; continue }
            do { let img = OpenImage(url: u, probe: try ImageProbe.probe(u)); images.append(img); added.append(img) } catch { bad.append(u.lastPathComponent) }
        }
        if let first = added.first { select(first.id) }
        if !bad.isEmpty { flash("Not a readable image: " + bad.joined(separator: ", ")) }
        return added
    }

    func close(_ id: String) {
        images.removeAll { $0.id == id }
        selection.remove(id, fallback: images.first?.id)
        sideA = .source; sideB = .previewFinal
        schedulePreview()
    }

    /// Click = select only; ⌘/Shift-click = toggle in the selection (the clicked one becomes current).
    func select(_ id: String, extend: Bool = false) {
        guard images.contains(where: { $0.id == id }) else { return }
        selection.select(id, extend: extend)
        sideA = .source; sideB = .previewFinal
        viewCenter = CGPoint(x: 0.5, y: 0.5)
        schedulePreview()
    }

    func flash(_ text: String) {
        message = text
        Task { [weak self] in try? await Task.sleep(nanoseconds: 3_000_000_000); if self?.message == text { self?.message = nil } }
    }

    // MARK: settings

    /// Edits stage `i` (the card's controls); the preset menu goes back to "Custom".
    func updateStage(_ i: Int, markCustom: Bool = true, _ body: (inout ImageStageSettings) -> Void) {
        guard settings.stages.indices.contains(i) else { return }
        var s = settings
        body(&s.stages[i])
        settings = s
        if markCustom { presetName = "Custom" }
    }
    func setModel(_ m: ImageModel, at i: Int) {
        updateStage(i) { $0 = ImageUIRules.switching($0, to: m, installed: installed) }
        modelMenu = nil
    }
    func setScale(_ n: Int, at i: Int) { updateStage(i) { $0 = ImageUIRules.setting(scale: n, on: $0) } }
    func newFixedSeed(at i: Int) { updateStage(i, markCustom: false) { $0.seedMode = .fixed; $0.seed = UInt64.random(in: 0..<(1 << 31)) } }

    /// `+ Add stage`: a new stage of `m` at the end (the engine takes at most `ImageJobSettings.maxStages`).
    func addStage(_ m: ImageModel) {
        modelMenu = nil
        guard settings.stages.count < ImageJobSettings.maxStages else { flash("An image job has at most \(ImageJobSettings.maxStages) stages"); return }
        settings.stages.append(.added(m, installed: installed))
        presetName = "Custom"
    }
    /// Remove stage `i` (never the last one: a job has at least one stage).
    func removeStage(at i: Int) {
        guard settings.stages.count > 1, settings.stages.indices.contains(i) else { return }
        settings.stages.remove(at: i)
        presetName = "Custom"
    }
    /// Drag a card by its grip: stage `from` moves to position `to`.
    func moveStage(from: Int, to: Int) {
        guard settings.stages.indices.contains(from), from != to else { return }
        var s = settings
        let m = s.stages.remove(at: from)
        s.stages.insert(m, at: min(max(0, to), s.stages.count))
        settings = s
        presetName = "Custom"
    }

    func apply(_ p: ImagePreset) {
        var s = p.settings
        s.folder = settings.folder; s.nameTemplate = settings.nameTemplate
        settings = s
        presetName = p.name
    }

    func savePreset(named name: String) {
        let n = name.trimmingCharacters(in: .whitespaces)
        guard !n.isEmpty else { return }
        do {
            try ImagePresets.saveUser(ImagePreset(name: n, settings: settings), to: userPresetsDir)
            presets = ImagePresets.all(userDir: userPresetsDir)
            presetName = n
        } catch { flash(error.localizedDescription) }
    }

    /// 'Load these settings' of a queued image job (the sidebar shows them; the seed of an auto job becomes the fixed one).
    func load(job: Job) {
        guard let spec = job.image else { return }
        var s = spec.settings
        for i in s.stages.indices where s.stages[i].seedMode == .auto { s.stages[i].seed = spec.seed(of: i) }
        settings = s
        presetName = "Custom"
    }

    // MARK: facts of the selection

    func estimate(for image: OpenImage) -> ImageOutputEstimate {
        ImageOutputEstimate(sourceWidth: image.probe.width, sourceHeight: image.probe.height, scale: settings.totalScale, format: settings.format, quality: settings.quality)
    }
    var isLargeOutput: Bool { selectedImages.contains { estimate(for: $0).isLarge } }
    var largestEstimate: ImageOutputEstimate? { selectedImages.map { estimate(for: $0) }.max { $0.pixels < $1.pixels } }
    var alphaNote: String? {
        let n = selectedImages.filter { $0.probe.hasAlpha }.count
        guard n > 0 else { return nil }
        return n == 1 ? "Transparency is not kept — the output is flattened over black." : "\(n) images have transparency — the output is flattened over black."
    }
    /// Tiles of the enabled stage at `index` for the current image (nil for a bypassed stage).
    func tileCount(forStage index: Int) -> Int? {
        guard let c = current, let k = settings.enabledStages.firstIndex(where: { $0.index == index }) else { return nil }
        return ImageStageChain.tileCounts(settings, width: c.probe.width, height: c.probe.height)[k]
    }
    /// Sizes per stage card for the current image (source size when none is open).
    func steps() -> [ImageStageChain.Step] {
        ImageStageChain.steps(settings, width: current?.probe.width ?? 0, height: current?.probe.height ?? 0)
    }

    /// Seconds per output megapixel measured on finished single-stage image jobs of this model; nil until one exists.
    func secondsPerMegapixel(_ m: ImageModel) -> Double? {
        let rates = queue.visibleJobs.compactMap { j -> Double? in
            guard j.state == .done, let e = j.image?.settings.enabledStages, e.count == 1, e[0].stage.model == m, let t = j.imageTags, t.width > 0, t.height > 0 else { return nil }
            return t.seconds / (Double(t.width * t.height) / 1e6)
        }
        return rates.isEmpty ? nil : rates.reduce(0, +) / Double(rates.count)
    }
    /// Sum over the enabled stages of rate × output megapixels of that stage; nil while any stage's model has no measured rate.
    func estimatedSeconds(for settings: ImageJobSettings, width: Int, height: Int) -> Double? {
        let st = ImageStageChain.steps(settings, width: width, height: height)
        var total = 0.0
        for e in settings.enabledStages {
            guard let rate = secondsPerMegapixel(e.stage.model) else { return nil }
            total += rate * Double(st[e.index].outWidth * st[e.index].outHeight) / 1e6
        }
        return total
    }
    func estimatedSeconds(for image: OpenImage) -> Double? { estimatedSeconds(for: settings, width: image.probe.width, height: image.probe.height) }

    /// Seconds still to run for the running image job (elapsed-based once it has progressed, else the history estimate).
    func remainingSeconds(of job: Job, progress p: RunProgress?) -> Double? {
        guard let spec = job.image else { return nil }
        if let p, p.fraction > 0.01 { return Date().timeIntervalSince(p.stepStarted) * (1 - p.fraction) / p.fraction }
        return estimatedSeconds(for: spec.settings, width: spec.region?.w ?? spec.probe.width, height: spec.region?.h ?? spec.probe.height)
    }

    // MARK: name template

    /// The resolved name below the template field, and how many more a multi-selection adds.
    var resolvedName: (name: String, more: Int)? {
        let imgs = selectedImages.sorted { ($0.id == currentID ? 0 : 1) < ($1.id == currentID ? 0 : 1) }
        guard let first = imgs.first else { return nil }
        let s = settings
        let dir = ImageOutputNaming.folder(s.folder, source: first.url)
        let queued = Set(queue.visibleJobs.filter { $0.state == .ready || $0.state == .running }.compactMap { j in
            j.image.map { _ in queue.outputFolder(for: j).appendingPathComponent(ImageOutputNaming.fileName(base: j.displayTitle, format: j.image!.settings.format)).standardizedFileURL.path }
        })
        let base = ImageOutputNaming.resolve(template: s.nameTemplate, settings: s, source: first.url,
                                             seed: s.enabledStages.first { $0.stage.model.usesSeed }?.stage.seed ?? 0, date: Date())
        let name = OutputNaming.unique(base: base) { b in
            let p = dir.appendingPathComponent(ImageOutputNaming.fileName(base: b, format: s.format))
            return FileManager.default.fileExists(atPath: p.path) || queued.contains(p.standardizedFileURL.path)
        }
        return (ImageOutputNaming.fileName(base: name, format: s.format), imgs.count - 1)
    }
    var resolvedLine: String? { resolvedName.map { $0.more > 0 ? "\($0.name) + \($0.more) more" : $0.name } }

    // MARK: add to queue

    /// Why Add is disabled (the line above the button); a model that is not installed does NOT disable it.
    var addDisabledReason: String? {
        if current == nil { return "Open an image first" }
        if settings.enabledStages.isEmpty { return "Turn on at least one stage" }
        if case .custom(let p) = settings.folder, p.trimmingCharacters(in: .whitespaces).isEmpty { return "Choose an output folder first" }
        return nil
    }
    var addTitle: String { selection.ids.count > 1 ? "Add \(selection.ids.count) images to render queue" : "Add to render queue" }

    /// One job per selected image with the current settings (the queue freezes seed and output name). Returns the jobs added.
    @discardableResult
    func addToQueue() -> [Job] {
        guard addDisabledReason == nil else { return [] }
        var jobs: [Job] = []
        var failed: [String] = []
        for img in selectedImages {
            do { jobs.append(try queue.addImage(url: img.url, settings: settings)) } catch { failed.append("\(img.name): \(error.localizedDescription)") }
        }
        if !failed.isEmpty { flash(failed.joined(separator: " · ")) }
        return jobs
    }

    // MARK: installed models

    var installed: InstalledModels { queue.models.installed }
    var isCurrentInstalled: Bool { ImageUIRules.isInstalled(settings, installed: installed) }
    /// The yellow message of stage card `i` (nil when its model is installed or the stage is bypassed).
    func notInstalledMessage(forStage i: Int) -> String? {
        guard settings.stages.indices.contains(i), settings.stages[i].enabled else { return nil }
        return ImageUIRules.notInstalledMessage(settings.stages[i], installed: installed)
    }

    // MARK: viewer

    /// The centre the stage really shows in a box of `box` points (`ImageUIRules.clampedCenter` per axis).
    func shownCenter(in box: CGSize) -> CGPoint {
        guard let c = current else { return viewCenter }
        return CGPoint(x: ImageUIRules.clampedCenter(viewCenter.x, sourcePixels: c.probe.width, zoom: zoom.factor, boxPoints: box.width),
                       y: ImageUIRules.clampedCenter(viewCenter.y, sourcePixels: c.probe.height, zoom: zoom.factor, boxPoints: box.height))
    }

    var previewRegion: ImageRegion? {
        guard let c = current else { return nil }
        return ImageUIRules.previewRegion(sourceWidth: c.probe.width, sourceHeight: c.probe.height, centerX: viewCenter.x, centerY: viewCenter.y,
                                          zoom: zoom.factor, viewportWidth: viewportSize.width, viewportHeight: viewportSize.height)
    }

    /// Finished jobs of the current image (their outputs are selectable on A / B).
    var doneJobs: [Job] {
        guard let c = current else { return [] }
        return queue.visibleJobs.filter { $0.image != nil && $0.state == .done && $0.outputPath != nil && URL(fileURLWithPath: $0.shotPath).standardizedFileURL == c.url.standardizedFileURL }
    }

    func jobCount(for image: OpenImage) -> Int {
        queue.visibleJobs.filter { $0.image != nil && $0.state == .done && URL(fileURLWithPath: $0.shotPath).standardizedFileURL == image.url.standardizedFileURL }.count
    }

    /// The A / B menus: Source, the preview region's stages and Final, the finished jobs' stage pictures and Final (QUCore `ImageSides`).
    var sideOptions: [ImageSideOption] {
        let clock = DateFormatter(); clock.dateFormat = "HH:mm"
        let jobs = doneJobs.compactMap { j -> ImageSideJob? in
            guard let spec = j.image else { return nil }
            return ImageSideJob(id: j.id, clock: j.finishedAt.map(clock.string(from:)) ?? "", settings: spec.settings, stageFiles: queue.imageStageFiles(of: j.id),
                                outputName: j.outputPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "")
        }
        return ImageSides.options(settings: settings, jobs: jobs)
    }

    /// A side that no longer exists (a stage was removed or bypassed, a job was removed) falls back to Source / the preview's Final.
    func normaliseSides() {
        let sides = Set(sideOptions.map(\.side))
        if !sides.contains(sideA) { sideA = .source }
        if !sides.contains(sideB) { sideB = .previewFinal }
    }

    /// The file a side shows (nil: nothing rendered yet, the viewer falls back to the source).
    func imageURL(for side: ImageSide) -> URL? {
        guard let c = current else { return nil }
        return ImageSides.url(for: side, source: c.url, preview: previewState) { id in
            guard let j = self.queue.job(id) else { return nil }
            return (j.outputPath.map { URL(fileURLWithPath: $0) }, self.queue.imageStageFiles(of: id))
        }
    }

    /// (Re)renders the preview region after a short pause; every change of image, settings, zoom or viewport centre comes here.
    func schedulePreview() {
        previewTask?.cancel(); previewTask = nil
        guard autoPreview else { return }
        guard previewRegionOn, let c = current, let region = previewRegion, !settings.enabledStages.isEmpty else { previewState = .idle; return }
        guard isCurrentInstalled else { previewState = .notInstalled; return }
        guard !queue.running else { previewState = .paused; return }     // the queue job holds the GPU; the view asks again when it stops
        let n = settings.enabledStages.count
        previewState = .rendering(stage: 1, stages: n)
        let url = c.url, s = settings, imageID = c.id
        previewTask = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 350_000_000) } catch { return }
            guard let self else { return }
            do {
                let r = try await self.renderer.render(source: url, settings: s, region: region, onStage: { k, total in
                    Task { @MainActor [weak self] in
                        guard let self, case .rendering = self.previewState, !Task.isCancelled else { return }
                        self.previewState = .rendering(stage: k, stages: total)
                    }
                })
                if Task.isCancelled { return }
                var est: [Int: [String: Double]] = [:]
                for (k, e) in s.enabledStages.enumerated() where k < r.estimates.count { if let v = r.estimates[k] { est[e.index] = v } }
                if !est.isEmpty { self.honeEstimates[imageID] = est }
                self.previewState = .ready(files: r.files, seconds: r.seconds, region: r.region)
            } catch is CancellationError {
            } catch { if !Task.isCancelled { self.previewState = .failed(error.localizedDescription) } }
        }
    }
}
