import SwiftUI
import AppKit
import ImageIO
import QUCore
import QuantumModels

/// What the window is showing: the Video tabs window (v8) or the Image window (QIU's layout). Each mode keeps its own files and selection.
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

/// What a viewer side shows: the source, the preview-region render, or the output of a finished job of this image.
enum ImageSide: Hashable { case source, preview, job(String) }

enum ImagePreviewState: Equatable {
    case idle
    /// A queue job holds the GPU: the preview waits for it.
    case paused
    case rendering
    /// The rendered region's picture, the seconds it took, and the source region it shows.
    case ready(URL, Double, ImageRegion)
    case failed(String)
    case notInstalled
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
        didSet { if settings != oldValue { schedulePreview() } }
    }
    /// Built-in presets first, then the user's (QUCore `ImagePresets`).
    private(set) var presets: [ImagePreset] = []
    var presetName = "Custom"
    var modelMenuOpen = false
    var advancedOpen = false
    var honeGrainOpen = false

    // viewer
    var viewMode: ViewerMode = .split
    var zoom: ImageZoom = .fit { didSet { if zoom != oldValue { schedulePreview() } } }
    var previewRegionOn = true { didSet { if previewRegionOn != oldValue { schedulePreview() } } }
    var sideA: ImageSide = .source
    var sideB: ImageSide = .preview
    var splitFraction = 0.5
    var abShowsB = false
    /// Viewport centre in normalised source coordinates; the navigator drags it and the preview region follows it.
    var viewCenter = CGPoint(x: 0.5, y: 0.5) { didSet { if viewCenter != oldValue { schedulePreview() } } }
    private(set) var previewState: ImagePreviewState = .idle
    /// Hone's auto values per open image (`OpenImage.id`), from the last preview render of that image; the Auto sliders show them.
    private(set) var honeEstimates: [String: [String: Double]] = [:]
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
        sideA = .source; sideB = .preview
        schedulePreview()
    }

    /// Click = select only; ⌘/Shift-click = toggle in the selection (the clicked one becomes current).
    func select(_ id: String, extend: Bool = false) {
        guard images.contains(where: { $0.id == id }) else { return }
        selection.select(id, extend: extend)
        sideA = .source; sideB = .preview
        viewCenter = CGPoint(x: 0.5, y: 0.5)
        schedulePreview()
    }

    func flash(_ text: String) {
        message = text
        Task { [weak self] in try? await Task.sleep(nanoseconds: 3_000_000_000); if self?.message == text { self?.message = nil } }
    }

    // MARK: settings

    func setModel(_ m: ImageModel) {
        settings = ImageUIRules.switching(settings, to: m)
        modelMenuOpen = false
        presetName = "Custom"
    }
    func setScale(_ n: Int) { guard settings.model.validScales.contains(n) else { return }; settings.scale = n; presetName = "Custom" }
    func newFixedSeed() { settings.seedMode = .fixed; settings.seed = UInt64.random(in: 0..<(1 << 31)) }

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
        if s.seedMode == .auto { s.seed = spec.seed }
        settings = s
        presetName = "Custom"
    }

    // MARK: facts of the selection

    func estimate(for image: OpenImage) -> ImageOutputEstimate {
        ImageOutputEstimate(sourceWidth: image.probe.width, sourceHeight: image.probe.height, scale: settings.scale, format: settings.format, quality: settings.quality)
    }
    var isLargeOutput: Bool { selectedImages.contains { estimate(for: $0).isLarge } }
    var largestEstimate: ImageOutputEstimate? { selectedImages.map { estimate(for: $0) }.max { $0.pixels < $1.pixels } }
    var alphaNote: String? {
        let n = selectedImages.filter { $0.probe.hasAlpha }.count
        guard n > 0 else { return nil }
        return n == 1 ? "Transparency is not kept — the output is flattened over black." : "\(n) images have transparency — the output is flattened over black."
    }
    var tileCount: Int? {
        guard let c = current else { return nil }
        return TileEstimate.count(model: settings.model, sourceWidth: c.probe.width, sourceHeight: c.probe.height, scale: settings.scale, tileSize: settings.tileSize)
    }

    /// Seconds per output megapixel measured on finished image jobs of this model; nil until one exists.
    func secondsPerMegapixel(_ m: ImageModel) -> Double? {
        let rates = queue.visibleJobs.compactMap { j -> Double? in
            guard j.state == .done, j.image?.settings.model == m, let t = j.imageTags, t.width > 0, t.height > 0 else { return nil }
            return t.seconds / (Double(t.width * t.height) / 1e6)
        }
        return rates.isEmpty ? nil : rates.reduce(0, +) / Double(rates.count)
    }
    func estimatedSeconds(for image: OpenImage) -> Double? { secondsPerMegapixel(settings.model).map { $0 * estimate(for: image).megapixels } }

    /// Seconds still to run for the running image job (elapsed-based once it has progressed, else the history estimate).
    func remainingSeconds(of job: Job, progress p: RunProgress?) -> Double? {
        guard let spec = job.image else { return nil }
        if let p, p.fraction > 0.01 { return Date().timeIntervalSince(p.stepStarted) * (1 - p.fraction) / p.fraction }
        guard let rate = secondsPerMegapixel(spec.settings.model) else { return nil }
        let s = spec.settings.validScale
        return rate * Double(spec.probe.width * spec.probe.height * s * s) / 1e6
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
        let base = ImageOutputNaming.resolve(template: s.nameTemplate, settings: s, source: first.url, seed: s.seed, date: Date())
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
    var notInstalledMessage: String? { ImageUIRules.notInstalledMessage(settings, installed: installed) }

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

    var sideOptions: [(side: ImageSide, label: String)] {
        var o: [(ImageSide, String)] = [(.source, "Source"), (.preview, "Preview")]
        for j in doneJobs { if let s = j.image?.settings { o.append((.job(j.id), "Job: \(s.model.menuName) ×\(s.scale) (done)")) } }
        return o
    }

    /// The file a side shows (nil: nothing rendered yet, the viewer falls back to the source).
    func imageURL(for side: ImageSide) -> URL? {
        switch side {
        case .source: return current?.url
        case .preview: if case .ready(let u, _, _) = previewState { return u }; return nil
        case .job(let id): return queue.job(id)?.outputPath.map { URL(fileURLWithPath: $0) }
        }
    }

    /// (Re)renders the preview region after a short pause; every change of image, settings, zoom or viewport centre comes here.
    func schedulePreview() {
        previewTask?.cancel(); previewTask = nil
        guard autoPreview else { return }
        guard previewRegionOn, let c = current, let region = previewRegion else { previewState = .idle; return }
        guard isCurrentInstalled else { previewState = .notInstalled; return }
        guard !queue.running else { previewState = .paused; return }     // the queue job holds the GPU; the view asks again when it stops
        previewState = .rendering
        let url = c.url, s = settings, imageID = c.id
        previewTask = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 350_000_000) } catch { return }
            guard let self else { return }
            do {
                let r = try await self.renderer.render(source: url, settings: s, region: region)
                if let est = r.estimates { self.honeEstimates[imageID] = est }
                if Task.isCancelled { return }
                self.previewState = .ready(r.file, r.seconds, r.region)
            } catch is CancellationError {
            } catch { if !Task.isCancelled { self.previewState = .failed(error.localizedDescription) } }
        }
    }
}

