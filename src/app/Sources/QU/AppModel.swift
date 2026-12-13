import SwiftUI
import AppKit
import AVFoundation
import ImageIO
import UserNotifications
import QUCore
import QuantumModels
import QuantumUpdates

/// Small image cache for tab and job thumbnails (JPEGs of a few tens of KB).
@MainActor
enum ThumbCache {
    private static var cache: [String: NSImage] = [:]
    static func image(_ url: URL?) -> NSImage? {
        guard let url else { return nil }
        if let c = cache[url.path] { return c }
        guard let img = NSImage(contentsOf: url) else { return nil }
        if cache.count > 200 { cache.removeAll() }
        cache[url.path] = img
        return img
    }

    /// A picture decoded with ImageIO at a bounded size (strip thumbnails, the viewer's pictures, the navigator), cached per size.
    static func image(_ url: URL?, maxPixel: Int) -> NSImage? {
        guard let url else { return nil }
        let key = "\(url.path)|\(maxPixel)"
        if let c = cache[key] { return c }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                                    kCGImageSourceThumbnailMaxPixelSize: maxPixel, kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
        else { return nil }
        let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        if cache.count > 200 { cache.removeAll() }
        cache[key] = img
        return img
    }
}

@MainActor
@Observable
final class AppModel: JobNotifier {
    static let shared = AppModel()
    /// The quiet "Update available" item of the status bar (QuantumUpdates: daily, background, silent offline). The switches are in the settings popover.
    let updates = UpdateNotifier.standard(app: .qu)
    let queue: QueueController
    let tabs: TabsModel
    let lane: PreviewLane
    /// Image mode: its open images, settings, viewer state and preview-region renderer.
    let image: ImageSession
    /// The window shows Video (v8) or Image; each mode keeps its own files and selection.
    var mode: AppMode = .video
    let player = PlayerController()
    /// Warm MLX engine of the preview lane; stopped when the queue needs the GPU, after 5 min idle and on quit.
    let mlxServer: MLXServer

    /// The queue card that is highlighted (clicking one also activates the file's tab when it is open).
    var selectedJobID: String?

    // presets
    var userPresets: [Preset] = []

    // status bar
    /// What the store holds for Upscaler (the Models controller's rows, read live).
    var installedModels: InstalledModels { queue.models.installed }
    var modelStatus: [SystemInfo.ModelStatus] { SystemInfo.modelStatus(models: installedModels) }
    var scratchFreeGB = 0.0
    /// One line when saved jobs or tabs were written by a version this one cannot read (nil when none).
    var unreadableNotice: String? { UnreadableSaved.sentence(jobs: queue.unreadableJobIDs.count, tabs: tabs.unreadableCount) }

    // viewer
    var viewerMode: ViewerMode = .split { didSet { if viewerMode != .ab { abShowsB = true } } }
    var trackAID: String? = "source"
    var trackBID: String?
    var split = 0.5
    var zoom: ZoomMode = .fit
    var pan: CGPoint = .zero
    var abShowsB = true
    var frame = 0
    var stageSize: CGSize = CGSize(width: 800, height: 450)
    /// Thumbnails of the bottom strip (aspect-filled, edge to edge); the count follows the strip width.
    var stripThumbs: [CGImage] = []
    private var thumbCache: [String: [CGImage]] = [:]
    private var thumbTask: Task<Void, Never>?
    private var stillCache: [String: CGImage] = [:]
    var isPlaying = false
    var showSettings = false

    // Models sheet (QuantumModels): open or closed; the row a stage or job asked for is `models.focus`
    var showModels = false
    /// The app's Models controller (rows, installs, removal, licences); the queue's model source owns it.
    var models: AppModels { queue.models.models }
    var toast: String?
    private var toastTask: Task<Void, Never>?
    private var shownTabID: UUID?

    /// Built-in presets are sized to the shot; user presets are stored as saved.
    func presets(for source: Size) -> [Preset] { Presets.all(user: userPresets, source: source) }

    init(queue: QueueController? = nil) {
        let queue = queue ?? QueueController()
        self.queue = queue
        let paths = queue.paths
        var cfg = MLXServer.Config(executable: paths.mlxEngine, logURL: paths.previewsDir.appendingPathComponent("mlx-server.log"))
        let server = MLXServer(config: cfg)
        self.mlxServer = server
        // Both warm preview engines (video and image) leave the GPU to a queue job.
        let imageRenderer = ImagePreviewRenderer(paths: paths, models: queue.models)
        queue.willUseGPU = { [server, imageRenderer] in server.stop(); imageRenderer.stopForGPU() }
        self.image = ImageSession(queue: queue, renderer: imageRenderer)
        self.tabs = TabsModel(file: paths.tabsFile, thumbsDir: paths.thumbsDir, probe: { try MediaProbe.probe($0) })
        self.lane = PreviewLane()
        queue.notifier = self
        queue.loadFromDisk()
        queue.ensureCalibrationFile()
        userPresets = Presets.loadUser(from: paths.presetsDir)

        tabs.presets = { [weak self] in self?.userPresets ?? [] }
        tabs.makeThumbnail = { tab, url in try? MediaProbe.thumbnail(of: URL(fileURLWithPath: tab.shotPath), info: tab.info, to: url) }
        tabs.load()
        tabs.onChange = { [weak self] t in MainActor.assumeIsolated { self?.tabChanged(t) } }

        let renderer = PreviewRenderer(paths: paths, server: server, models: queue.models)
        lane.use(renderer)
        // Removing or switching a model in the Models sheet: the warm engine lets go of it first (its lease ends), then GC runs.
        queue.models.models.willRelease = { [renderer, imageRenderer] ids in
            await renderer.releaseWarm(ifHolding: ids)
            await imageRenderer.releaseWarm(ifHolding: ids)
        }
        lane.gpuBusy = { [weak queue] in MainActor.assumeIsolated { queue?.running ?? false } }
        lane.onResult = { [weak self] r in MainActor.assumeIsolated { self?.previewArrived(r) } }

        player.onFrame = { [weak self] f in self?.playerTick(f) }
        refreshStatus()
        refreshCatalogue()
        shownTabID = tabs.activeID
        if let t = tabs.active { frame = t.frame }
        resetTracks()
        syncViewer()
        if let t = tabs.active, t.previewOn { lane.request(tab: t) }
    }

    // MARK: derived
    var tab: DocTab? { tabs.active }

    var tracks: [ViewerTrack] {
        guard let t = tab else { return [] }
        _ = lane.revision
        return TrackBuilder.tracks(for: t, jobs: queue.visibleJobs, preview: lane.results[t.id])
    }
    var trackA: ViewerTrack? { tracks.first { $0.id == trackAID } ?? tracks.first }
    var trackB: ViewerTrack? { tracks.first { $0.id == trackBID } }
    var playerDomain: ClosedRange<Int>? { player.domain }

    var previewState: PreviewState? { tab.map { _ = lane.revision; return lane.state(tab: $0) } }

    /// A preview still as an image (16-bit PNG), cached by path.
    func stillImage(_ url: URL) -> CGImage? {
        if let c = stillCache[url.path] { return c }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        if stillCache.count > 4 { stillCache.removeAll() }
        stillCache[url.path] = img
        return img
    }

    // MARK: lifecycle / status
    func refreshStatus() {
        scratchFreeGB = SystemInfo.freeDiskGB(at: queue.paths.home)
        // The store may have changed under us (the Portal, another app): re-read it.
        Task { [weak self] in await self?.queue.models.reload() }
    }

    /// Launch: opens the store, reads the cached catalogue and installs, then refreshes the catalogue (offline is fine: the
    /// cached catalogue and the installed models keep working).
    func refreshCatalogue() {
        Task { [weak self] in await self?.queue.models.start() }
    }

    nonisolated func notify(title: String, body: String) {
        guard Bundle.main.bundleIdentifier != nil else { return }
        let c = UNMutableNotificationContent(); c.title = title; c.body = body; c.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
    }

    func requestNotificationAuth() {
        guard Bundle.main.bundleIdentifier != nil else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    // MARK: tabs
    /// Open / drop / Finder: videos become tabs in Video, images (also .jp2 / .j2k) go to the strip of Image. The window switches to the
    /// mode of the first file that opened, and a toast says what opened where.
    func openFiles(_ urls: [URL]) {
        let r = FileRouting.route(urls)
        var videos = 0
        for u in r.videos {
            do { _ = try tabs.open(u); videos += 1 } catch { queue.lastMessage = error.localizedDescription }
        }
        let images = image.open(r.images).count
        if let k = r.firstKind, (k == .video ? videos : images) > 0 { mode = k == .video ? .video : .image }
        else if videos > 0 { mode = .video } else if images > 0 { mode = .image }
        if videos + images == 0, !r.ignored.isEmpty { queue.lastMessage = "Not a video or image: " + r.ignored.map(\.lastPathComponent).joined(separator: ", ") }
        if let t = FileRouting.toast(videos: videos, images: images, videoTabs: tabs.tabs.count - videos, imagesOpen: image.images.count - images) { showToast(t) }
    }

    func openPanel() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true; p.canChooseDirectories = false
        p.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie, .image]
        p.prompt = "Open"
        if p.runModal() == .OK { openFiles(p.urls) }
    }

    func closeTab(_ id: UUID? = nil) {
        guard let id = id ?? tabs.activeID else { return }
        lane.cancel(tab: id, forget: true)
        tabs.close(id)
    }

    /// Tab context menu: close the other tabs / those to the right / to the left / all of them.
    func closeTabs(_ scope: TabsModel.CloseScope, relativeTo anchor: UUID) {
        let ids = tabs.tabs(toClose: scope, relativeTo: anchor)
        for id in ids { lane.cancel(tab: id, forget: true) }
        tabs.close(ids, activating: anchor)
    }

    /// Render queue: remove every finished job.
    func clearFinishedJobs() {
        let ids = Set(queue.finishedJobIDs)
        queue.clearFinished()
        if let s = selectedJobID, ids.contains(s) { selectedJobID = nil }
        syncViewer()
    }

    /// The active tab changed or one of its settings did.
    private func tabChanged(_ t: DocTab?) {
        if t?.id != shownTabID {
            // switched tab: park the playhead of the old one, restore the new one's
            if let old = shownTabID, tabs.tab(old) != nil { tabs.update(old, notify: false) { $0.frame = frame } }
            shownTabID = t?.id
            stripThumbs = []
            frame = t?.frame ?? 0
            resetTracks()
            syncViewer()
        }
        if let t, t.id == tabs.activeID, t.previewOn, !isPlaying { lane.request(tab: t) }
    }

    private func resetTracks() {
        trackAID = "source"
        if let t = tab, t.previewOn { trackBID = "preview" }
        else { trackBID = tracks.last(where: { $0.id.hasPrefix("job:") })?.id }
    }

    private func previewArrived(_ r: PreviewResult) {
        if let t = tab, t.id == r.tabID, !r.autoEstimates.isEmpty { tabs.update(t.id, notify: false) { $0.autoEstimates = r.autoEstimates } }
        syncViewer()
    }

    // MARK: settings of the active tab
    func editPipeline(_ body: (inout [Stage]) -> Void) {
        guard let t = tab else { return }
        tabs.update(t.id) { body(&$0.pipeline) }
    }
    func editOutput(_ body: (inout OutputSettings) -> Void) {
        guard let t = tab else { return }
        tabs.update(t.id) { body(&$0.output) }
    }
    func applyPreset(_ p: Preset) {
        guard let t = tab else { return }
        tabs.applyPreset(t.id, p)
    }

    // MARK: models (the Models sheet)

    /// Opens the Models sheet. `focus` names the row a stage or job needs, and why (the sheet's reason banner).
    func openModels(focus: ModelsFocus? = nil) {
        models.focus = focus
        if let focus { models.applyFocus(focus) }
        showModels = true
    }

    func closeModels() { showModels = false }

    /// The sheet for the model an image setting needs ("Install <model>…" on the model card): its row is focused.
    func openModels(forImage s: ImageStageSettings) {
        let ids = s.modelIds
        let row = models.rows.first { r in ids.contains { r.modelIds.contains($0) } }
        openModels(focus: row.map { ModelsFocus(target: $0.id, reason: "Image mode: \(ImageUIRules.installName(s)) is not installed.") })
    }

    /// The sheet for a converted net a video stage needs (`id` is its store model id).
    func openModels(forNet id: String, reason: String) {
        let row = models.rows.first { $0.modelIds.contains(NetCatalogue.spec(id)?.modelId ?? id) }
        openModels(focus: row.map { ModelsFocus(target: $0.id, reason: reason) })
    }

    /// The sheet for a SeedVR2 model from a stage card: the row is focused and the stage's precision selected.
    func openModels(forSeedVR2 model: SeedModel, precision: SeedPrecision?) {
        let rowId = StoreModels.seedvr2(model)
        let name = models.row(rowId)?.title ?? "SeedVR2 \(model.label)"
        let preset = model == .b3 ? "Balanced" : (model == .b7sharp ? "Detail" : nil)
        openModels(focus: ModelsFocus(target: rowId, reason: preset.map { "The \($0) preset uses \(name)." } ?? "This stage uses \(name)."))
        if let precision { models.select(rowId, precision.variant) }
    }

    /// The download in progress, for the status bar (shown while the sheet is closed).
    var activeDownload: (row: ModelRow, progress: DownloadProgress)? {
        for row in models.rows {
            if case .downloading(let p)? = models.activities[row.id] { return (row, p) }
        }
        return nil
    }

    /// Settings: the default folder of finished renders (a job's own folder wins).
    func chooseDefaultOutputFolder() {
        let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = "Choose"
        p.directoryURL = queue.outputFolderURL
        if p.runModal() == .OK, let u = p.url { queue.settings.outputFolder = u.path }
    }

    func chooseOutputFolder() {
        guard tab != nil else { return }
        let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = "Choose"
        if p.runModal() == .OK, let u = p.url { editOutput { $0.folder = u.path } }
    }

    func saveCurrentAsPreset() {
        guard let t = tab else { return }
        let alert = NSAlert()
        alert.messageText = "Save pipeline as preset"
        alert.informativeText = "Stored as a small JSON file in \(queue.paths.presetsDir.path)."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.placeholderString = "Preset name"
        alert.accessoryView = field
        alert.addButton(withTitle: "Save"); alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let name = field.stringValue.trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, !Presets.builtInNames().contains(name) else { return }
        do {
            try Presets.saveUser(Preset(name: name, stages: t.pipeline), to: queue.paths.presetsDir)
            userPresets = Presets.loadUser(from: queue.paths.presetsDir)
            tabs.update(t.id, notify: false) { $0.presetName = name }
        } catch { queue.lastMessage = "Cannot save preset: \(error.localizedDescription)" }
    }

    // MARK: render queue
    /// 'Add to render queue': a frozen copy of the active tab's settings goes to the end of the queue.
    func addToQueue() {
        guard let t = tab else { return }
        _ = queue.enqueue(t.snapshot(), thumbnail: tabs.thumbnailURL(t.id))
        showToast("Added to render queue")
    }

    /// Image mode 'Add to render queue': one job per selected image.
    func addImagesToQueue() {
        let jobs = image.addToQueue()
        if !jobs.isEmpty { showToast(jobs.count > 1 ? "\(jobs.count) jobs added to the render queue" : "Added to render queue") }
    }

    func showToast(_ text: String) {
        toast = text
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 1_400_000_000)
            if !Task.isCancelled { self?.toast = nil }
        }
    }

    /// 'Load these settings into the tab' (also opens the file's tab when it was closed).
    func loadSettings(of job: Job, keepSeed: Bool = false) {
        if job.isImage { selectJob(job); image.load(job: job); return }
        mode = .video
        tabs.loadSettings(of: job, fixedSeeds: keepSeed ? queue.usedSeeds(of: job.id) : [:])
        selectedJobID = job.id
    }

    /// Clicking a card selects it, switches the window to its mode and makes its file current there.
    func selectJob(_ job: Job) {
        selectedJobID = job.id
        if job.isImage {
            mode = .image
            image.open([URL(fileURLWithPath: job.shotPath)])
            return
        }
        mode = .video
        if let t = tabs.tab(forPath: job.shotPath) { tabs.activate(t.id) }
    }

    func removeJob(_ id: String) {
        queue.remove(id)
        if selectedJobID == id { selectedJobID = nil }
        syncViewer()
    }

    // MARK: Preview frame switch
    func setPreview(_ on: Bool) {
        guard let t = tab else { return }
        tabs.update(t.id, notify: false) { $0.previewOn = on; $0.frame = frame }
        if on {
            trackBID = "preview"
            if viewerMode == .ab { abShowsB = true }
            lane.request(tab: tabs.tab(t.id)!)
        } else {
            lane.cancel(tab: t.id)
        }
        syncViewer()
    }

    // MARK: viewer
    func syncViewer() {
        let t = tracks
        if trackAID == nil || !t.contains(where: { $0.id == trackAID }) { trackAID = "source" }
        if trackBID == nil || !t.contains(where: { $0.id == trackBID }) {
            // B keeps pointing at the preview while it is switched on (its still arrives later)
            if let tb = tab, tb.previewOn { trackBID = "preview" }
            else { trackBID = t.last(where: { $0.id != "source" })?.id }
        }
        // Both sides are (re)positioned on the playhead whenever a track changes; the playhead only moves when the common domain excludes it.
        let wanted = frame
        let clamped = ViewerSync.clamp(frame: wanted, to: ViewerSync.domain(a: syncSide(trackA), b: syncSide(trackB)))
        frame = clamped
        player.set(a: trackA, b: trackB, fps: tab?.info.fpsValue ?? 24, frame: clamped)
        if clamped != wanted, let t = tab { player.seek(frame: clamped); tabs.update(t.id, notify: false) { $0.frame = clamped } }
    }

    private func syncSide(_ t: ViewerTrack?) -> ViewerSync.Side? {
        t.map { ViewerSync.Side(url: $0.url.path, startFrame: $0.startFrame, frames: $0.frames, isStill: $0.isStill) }
    }

    func playerTick(_ f: Int) {
        if player.isPlaying { frame = f }
        isPlaying = player.isPlaying
    }

    func scrub(to f: Int) {
        guard let t = tab else { return }
        var v = min(max(f, 0), t.info.frames - 1)
        if let d = player.domain { v = min(max(v, d.lowerBound), d.upperBound) }
        frame = v
        player.pause(); isPlaying = false
        player.seek(frame: frame)
        tabs.update(t.id) { $0.frame = v }       // the preview follows the playhead once it stops (debounced in the lane)
    }

    func togglePlay() {
        if player.isPlaying {
            player.pause(); isPlaying = false
            if let t = tab { tabs.update(t.id) { $0.frame = frame } }
        } else {
            if let d = player.domain, frame >= d.upperBound { frame = d.lowerBound }
            player.play(from: frame); isPlaying = true
        }
    }

    func setZoom(_ z: ZoomMode) { zoom = z; if z == .fit { pan = .zero } }

    /// Layer scale for the current zoom: Fit = 1; 1:1 = one video pixel per device pixel of the larger of A/B.
    func zoomScale(viewSize: CGSize) -> Double {
        guard zoom != .fit else { return 1 }
        let sizes = [trackA?.size, trackB?.size].compactMap { $0 }
        guard let big = sizes.max(by: { $0.w < $1.w }) else { return 1 }
        let vw = viewerMode == .sideBySide ? viewSize.width / 2 : viewSize.width
        let fitted = min(vw / Double(big.w), viewSize.height / Double(big.h)) * Double(big.w)
        let scale = NSScreen.main?.backingScaleFactor ?? 2
        return max(1, (Double(big.w) / fitted) / scale) * zoom.multiplier
    }

    // MARK: processed range (In / Out) of the active tab
    var currentRange: FrameRange? {
        guard let t = tab else { return nil }
        return t.range ?? RangeEdit.full(total: t.info.frames)
    }
    func setRange(_ r: FrameRange?) {
        guard let t = tab else { return }
        tabs.setRange(t.id, r)
    }
    func setIn(_ f: Int) { if let t = tab, let r = currentRange { setRange(RangeEdit.setStart(r, to: f, total: t.info.frames)) } }
    func setOut(_ f: Int) { if let t = tab, let r = currentRange { setRange(RangeEdit.setEnd(r, to: f, total: t.info.frames)) } }

    // MARK: strip thumbnails
    /// Make the strip's thumbnails for this width: count = ceil(width / natural cell width), one distinct frame per cell spread evenly
    /// over the shot, generated at the pixel size they are drawn at, cached per shot / count / height.
    func requestThumbs(width: Double, height: Double) {
        guard let t = tab, width > 20, height > 4 else { return }
        let scale = Double(NSScreen.main?.backingScaleFactor ?? 2)
        let aspect = Double(t.info.width) / Double(max(t.info.height, 1))
        let count = StripPlan.thumbnailCount(width: width, height: height, aspect: aspect)
        let pxH = Int((height * scale).rounded())
        let key = "\(t.shotPath)|\(count)|\(pxH)"
        if let hit = thumbCache[key] { stripThumbs = hit; return }
        thumbTask?.cancel()
        let url = URL(fileURLWithPath: t.shotPath), fps = t.info.fpsValue
        let indices = StripPlan.frameIndices(count: count, frames: t.info.frames)
        thumbTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 150_000_000)      // debounce live resizing
            if Task.isCancelled { return }
            let imgs: [CGImage] = await Task.detached(priority: .userInitiated) {
                let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
                gen.maximumSize = CGSize(width: Double(pxH) * aspect, height: Double(pxH)); gen.appliesPreferredTrackTransform = true
                gen.requestedTimeToleranceBefore = .positiveInfinity; gen.requestedTimeToleranceAfter = .positiveInfinity
                var out: [CGImage] = []
                for f in indices {
                    if Task.isCancelled { return [] }
                    if let cg = try? gen.copyCGImage(at: CMTime(seconds: Double(f) / fps, preferredTimescale: 600), actualTime: nil) { out.append(cg) }
                    else if let last = out.last { out.append(last) }
                }
                return out
            }.value
            guard !Task.isCancelled, imgs.count == count, let self else { return }
            if self.thumbCache.count > 12 { self.thumbCache.removeAll() }
            self.thumbCache[key] = imgs
            if self.tab?.shotPath == t.shotPath { self.stripThumbs = imgs }
        }
    }
}
