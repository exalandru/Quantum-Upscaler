import Foundation

// What the image-mode window decides, as pure functions (M6b): model look and wording, the scales a model offers, the preview region,
// the multi-selection of the image strip, and where an opened / dropped file goes. Moved from QIU's AppModel / AppFormat and adapted to QUCore.

public extension ImageModel {
    /// The order of the model menu (mockup): SeedVR2, VOSR 2.0, Nomos2 DRCT-L, Hone 1.0.
    static let menuOrder: [ImageModel] = [.seedvr2, .vosr, .drct, .hone]

    /// Name in the model button and the menu (`title` is the CLI / file-name family).
    var menuName: String {
        switch self { case .seedvr2: "SeedVR2"; case .vosr: "VOSR 2.0"; case .drct: "Nomos2 DRCT-L"; case .hone: "Hone 1.0" }
    }
    /// Chain token on queue cards: `SVR2×2`, `VOSR×4`, `DRCT×4`, `Hone×4`.
    var shortName: String {
        switch self { case .seedvr2: "SVR2"; case .vosr: "VOSR"; case .drct: "DRCT"; case .hone: "Hone" }
    }
    var subtitle: String {
        switch self {
        case .seedvr2: "Generative — restores detail and texture"
        case .vosr: "Generative — fine structures and text"
        case .drct: "Faithful — invents nothing"
        case .hone: "Fast clean upscale — denoise, sharpen, grain"
        }
    }
    /// Model colours: SeedVR2 `#a78bfa`, VOSR `#d49a8c`, DRCT `#b5a86a`, Hone `#5eb8ff`.
    var colourHex: UInt32 {
        switch self { case .seedvr2: 0xa78bfa; case .vosr: 0xd49a8c; case .drct: 0xb5a86a; case .hone: 0x5eb8ff }
    }
    /// SeedVR2 and VOSR invent detail (the yellow "may alter faces" tag); DRCT and Hone are deterministic.
    var isGenerative: Bool { usesSeed }
}

/// One button of the Scale segmented control: disabled ones are shown dimmed with a tooltip.
public struct ImageScaleOption: Equatable, Sendable {
    public var scale: Int
    public var enabled: Bool
    public var help: String?
}

public enum ImageUIRules {
    /// The Scale buttons of a model: SeedVR2 ×1–×4; VOSR ×1 ×2 ×4; Nomos2 DRCT-L ×2 ×4 with ×1 and ×3 shown disabled (a 4× model: ×2 is a
    /// 4× pass resized down); Hone ×1 ×2 ×4 with ×3 shown disabled.
    public static func scaleOptions(for m: ImageModel) -> [ImageScaleOption] {
        switch m {
        case .seedvr2, .vosr:
            return m.validScales.map { ImageScaleOption(scale: $0, enabled: true, help: nil) }
        case .drct:
            return [1, 2, 3, 4].map { s in
                let ok = m.validScales.contains(s)
                return ImageScaleOption(scale: s, enabled: ok, help: ok ? nil : "4× model: ×2 is a 4× pass resized down; ×1 and ×3 are not offered")
            }
        case .hone:
            return [1, 2, 3, 4].map { s in
                let ok = m.validScales.contains(s)
                return ImageScaleOption(scale: s, enabled: ok, help: ok ? nil : "Hone makes ×1, ×2 and ×4; ×3 is not offered")
            }
        }
    }

    /// The stage after the model button picked `m`: SeedVR2 gets a precision, a scale the model lacks falls back to ×4 (the card's previous
    /// model decided; a stage that was added keeps its own ×1 / ×2 start).
    public static func switching(_ s: ImageStageSettings, to m: ImageModel) -> ImageStageSettings {
        var n = s
        n.model = m
        if m == .seedvr2 { n.precision = n.precision ?? .q8 }
        if !m.validScales.contains(n.scale) { n.scale = 4 }
        return n
    }

    /// `SeedVR2 3B` for the SeedVR2 variant, else the menu name (the Install button and the Models focus).
    public static func installName(_ s: ImageStageSettings) -> String {
        s.model == .seedvr2 ? "SeedVR2 \(s.seedModel.label)" : s.model.menuName
    }

    /// True when the store holds what the stage needs (its card shows the yellow message and the Install button otherwise).
    public static func isInstalled(_ s: ImageStageSettings, installed: InstalledModels) -> Bool {
        guard let need = try? s.need(installed: installed) else { return false }
        return need.isInstalled(in: installed)
    }

    /// True when every enabled stage of the job is installed (the preview and the queue wait for nothing else).
    public static func isInstalled(_ s: ImageJobSettings, installed: InstalledModels) -> Bool {
        s.enabledStages.allSatisfy { isInstalled($0.stage, installed: installed) }
    }

    /// What the stage asks the store for, whether or not it is installed (SeedVR2 at the asked precision, 8-bit by default).
    public static func requestedNeed(_ s: ImageStageSettings) -> ModelNeed {
        switch s.model {
        case .seedvr2: .seedvr2(s.seedModel, s.precision ?? .q8)
        case .vosr: .vosr
        case .drct: .drct
        case .hone: .hone
        }
    }

    /// The yellow message on top of a stage card: `VOSR 2.0 is not installed (3.49 GB from the model store).` nil when installed.
    public static func notInstalledMessage(_ s: ImageStageSettings, installed: InstalledModels) -> String? {
        guard !isInstalled(s, installed: installed) else { return nil }
        let size = installed.bytes(of: requestedNeed(s)).map { String(format: " (%.2f GB from the model store)", Double($0) / 1e9) } ?? ""
        return "\(installName(s)) is not installed\(size)." + (s.model == .hone ? " It also installs by itself the first time a render needs it." : "")
    }

    /// The preview region in source pixels: ≤ 512×512, centred on the viewport centre (`centerX/Y` normalised 0…1), inside the image.
    /// At 100 % / 200 % it also stays inside 80 % of what the stage shows (`zoom` is the factor, nil at Fit).
    public static func previewRegion(sourceWidth: Int, sourceHeight: Int, centerX: Double, centerY: Double, zoom: Double?,
                                     viewportWidth: Double, viewportHeight: Double) -> ImageRegion {
        var maxW = ImageRegion.previewLimit, maxH = ImageRegion.previewLimit
        if let z = zoom {
            maxW = min(maxW, max(32, Int(viewportWidth * 0.8 / z)))
            maxH = min(maxH, max(32, Int(viewportHeight * 0.8 / z)))
        }
        let w = min(maxW, sourceWidth), h = min(maxH, sourceHeight)
        // At 100 / 200 % the region follows the centre the stage really shows (see `clampedCenter`); at Fit the navigator centre as is.
        let centerX = zoom == nil ? centerX : clampedCenter(centerX, sourcePixels: sourceWidth, zoom: zoom, boxPoints: viewportWidth)
        let centerY = zoom == nil ? centerY : clampedCenter(centerY, sourcePixels: sourceHeight, zoom: zoom, boxPoints: viewportHeight)
        let x = max(0, min(sourceWidth - w, Int(centerX * Double(sourceWidth)) - w / 2))
        let y = max(0, min(sourceHeight - h, Int(centerY * Double(sourceHeight)) - h / 2))
        return ImageRegion(x: x, y: y, w: w, h: h)
    }

    /// The view centre actually shown at a zoom factor (normalised source coordinates): on an axis where the zoomed picture is no wider
    /// (taller) than the box it is centred; otherwise the centre is kept far enough from the edges that the box never shows empty space.
    public static func clampedCenter(_ center: Double, sourcePixels: Int, zoom: Double?, boxPoints: Double) -> Double {
        guard let z = zoom else { return 0.5 }
        let disp = Double(sourcePixels) * z
        guard disp > boxPoints, disp > 0 else { return 0.5 }
        let half = boxPoints / 2 / disp
        return min(1 - half, max(half, center))
    }

    /// The ×2 alternative of a large output (the yellow note names its size).
    public static func halfScaleSize(_ e: ImageOutputEstimate, scale: Int) -> (width: Int, height: Int) {
        (e.width / max(scale, 1) * 2, e.height / max(scale, 1) * 2)
    }

    /// `~40 s`, `~1 min`, `~25 min`.
    public static func approx(_ seconds: Double) -> String {
        let s = Int(seconds.rounded())
        return s < 60 ? "~\(max(1, s)) s" : "~\(Int((Double(s) / 60).rounded())) min"
    }
}

/// The open images of the strip: which is current and which are selected. Click = select only; ⌘/Shift-click = toggle (the clicked one
/// becomes current); the selection is never empty while an image is open.
public struct ImageSelection: Equatable, Sendable {
    public private(set) var ids: [String] = []
    public private(set) var current: String?
    public init() {}

    public mutating func select(_ id: String, extend: Bool) {
        if extend {
            if ids.contains(id) { ids.removeAll { $0 == id } } else { ids.append(id) }
            if ids.isEmpty { ids = [id] }
        } else { ids = [id] }
        current = id
    }

    /// An image was closed: the current one falls back to the last selected, else `fallback` (the first open image).
    public mutating func remove(_ id: String, fallback: String?) {
        ids.removeAll { $0 == id }
        if current == id {
            current = ids.last ?? fallback
            if ids.isEmpty, let c = current { ids = [c] }
        }
    }
    public func contains(_ id: String) -> Bool { ids.contains(id) }
}

/// Where an opened or dropped file goes: videos open as tabs in Video, images (also `.jp2` / `.j2k`) in the strip of Image.
public enum FileRouting {
    public enum Kind: Equatable, Sendable { case video, image }
    public static let videoExtensions: Set<String> = ["mov", "mp4", "m4v"]

    public static func kind(of url: URL) -> Kind? {
        if videoExtensions.contains(url.pathExtension.lowercased()) { return .video }
        if ImageProbe.isImageFile(url) { return .image }
        return nil
    }

    public struct Routed: Equatable, Sendable {
        public var videos: [URL] = []
        public var images: [URL] = []
        public var ignored: [URL] = []
        /// The mode the window switches to: that of the first file that can be opened.
        public var firstKind: Kind?
    }

    public static func route(_ urls: [URL]) -> Routed {
        var r = Routed()
        for u in urls {
            switch kind(of: u) {
            case .video?: r.videos.append(u); r.firstKind = r.firstKind ?? .video
            case .image?: r.images.append(u); r.firstKind = r.firstKind ?? .image
            case nil: r.ignored.append(u)
            }
        }
        return r
    }

    /// The toast after an open. Only videos: `2 videos opened in Video — Image keeps its 6 images`; only images: the mirror; both: each
    /// part. `videoTabs` / `imagesOpen` are the totals now open in each mode.
    public static func toast(videos: Int, images: Int, videoTabs: Int = 0, imagesOpen: Int = 0) -> String? {
        func n(_ c: Int, _ w: String) -> String { "\(c) \(w)\(c == 1 ? "" : "s")" }
        switch (videos > 0, images > 0) {
        case (false, false): return nil
        case (true, true): return "\(n(videos, "video")) opened in Video · \(n(images, "image")) opened in Image"
        case (true, false): return "\(n(videos, "video")) opened in Video" + (imagesOpen > 0 ? " — Image keeps its \(n(imagesOpen, "image"))" : "")
        case (false, true): return "\(n(images, "image")) opened in Image" + (videoTabs > 0 ? " — Video keeps its \(n(videoTabs, "tab"))" : "")
        }
    }
}
