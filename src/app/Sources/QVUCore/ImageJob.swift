import Foundation

// Still-image jobs (M6a). Moved from QIU's QIUCore (Jobs, OutputNaming, AppFormat) and adapted to QVUCore: an image job is a `Job` whose
// `image` field is set (so it lives in the same queue, the same job store and the same card list as a video job), not a second type.

/// The image models of the `qvu-engine image` protocol (the `model` field), plus Hone's still-image path.
public enum ImageModel: String, Codable, CaseIterable, Sendable {
    case seedvr2, vosr, drct, hone

    /// Scales the model supports: SeedVR2 ×1–×4, VOSR ×1 ×2 ×4, DRCT ×2 ×4, Hone ×1 ×2 ×4.
    public var validScales: [Int] {
        switch self {
        case .seedvr2: [1, 2, 3, 4]
        case .vosr, .hone: [1, 2, 4]
        case .drct: [2, 4]
        }
    }

    /// Models that take a seed (DRCT and Hone are deterministic).
    public var usesSeed: Bool { self == .seedvr2 || self == .vosr }
    /// Models with a colour-fix pass (SeedVR2 LAB, VOSR wavelet).
    public var hasColourFix: Bool { self == .seedvr2 || self == .vosr }

    /// Name used in the CLI and the `{model}` token family.
    public var title: String {
        switch self {
        case .seedvr2: "SeedVR2"
        case .vosr: "VOSR 2.0"
        case .drct: "DRCT-L (Nomos2)"
        case .hone: "Hone 1.0"
        }
    }
}

public enum ImageSeedMode: String, Codable, Sendable { case auto, fixed }

/// Output formats (the protocol's `format`) and their file extensions.
public enum ImageOutputFormat: String, Codable, CaseIterable, Sendable {
    case png, tiff16, jpeg, heic
    /// JPEG 2000: the engine's format string is `jp2`.
    case jp2

    public var fileExtension: String {
        switch self {
        case .png: "png"
        case .tiff16: "tif"
        case .jpeg: "jpg"
        case .heic: "heic"
        case .jp2: "jp2"
        }
    }
    /// JPEG, HEIC and JPEG 2000 take a quality value.
    public var takesQuality: Bool { self == .jpeg || self == .heic || self == .jp2 }
    public var label: String {
        switch self { case .png: "PNG"; case .tiff16: "TIFF 16"; case .jpeg: "JPEG"; case .heic: "HEIC"; case .jp2: "JP2" }
    }
    /// Tooltip / full name (the Output box has no room for it in the segment).
    public var title: String {
        self == .jp2 ? "JPEG 2000" : label
    }
}

/// Where outputs go: next to the source, or a chosen folder (absolute or `~`-expanded).
public enum ImageOutputFolder: Equatable, Sendable {
    case nextToSource
    case custom(String)
}

extension ImageOutputFolder: Codable {
    public init(from decoder: Decoder) throws {
        let s = try decoder.singleValueContainer().decode(String.self)
        self = s == "nextToSource" ? .nextToSource : .custom(s)
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .nextToSource: try c.encode("nextToSource")
        case .custom(let p): try c.encode(p)
        }
    }
}

/// Everything the Output box and the model card edit. Decoding tolerates missing keys.
public struct ImageJobSettings: Codable, Equatable, Sendable {
    public static let defaultNameTemplate = "{name}_{model}_{scale}"

    public var model: ImageModel
    /// SeedVR2 only: 3b | 7b | 7b_sharp.
    public var seedModel: SeedModel
    /// SeedVR2 only: the precision asked for; nil = whatever is installed (`resolvedPrecision`).
    public var precision: SeedPrecision?
    public var scale: Int
    public var seedMode: ImageSeedMode
    /// The seed `.fixed` uses.
    public var seed: UInt64
    public var colourFix: Bool
    /// 0 = engine default for the model.
    public var tileSize: Int
    public var format: ImageOutputFormat
    /// 0.5…1 (JPEG / HEIC).
    public var quality: Double
    public var nameTemplate: String
    public var folder: ImageOutputFolder
    /// Hone's parameters (the model card of Hone); its `scale` field is not used for images: `scale` above is.
    public var hone: HoneParams

    public init(model: ImageModel, seedModel: SeedModel = .b3, precision: SeedPrecision? = nil, scale: Int = 2, seedMode: ImageSeedMode = .auto,
                seed: UInt64 = 0, colourFix: Bool = true, tileSize: Int = 0, format: ImageOutputFormat = .png, quality: Double = 0.9,
                nameTemplate: String = ImageJobSettings.defaultNameTemplate, folder: ImageOutputFolder = .nextToSource,
                hone: HoneParams = HoneParams(mode: .auto, scale: .x2)) {
        self.model = model; self.seedModel = seedModel; self.precision = precision; self.scale = scale; self.seedMode = seedMode; self.seed = seed
        self.colourFix = colourFix; self.tileSize = tileSize; self.format = format; self.quality = quality
        self.nameTemplate = nameTemplate; self.folder = folder; self.hone = hone
    }

    private enum CodingKeys: String, CodingKey {
        case model, seedModel, precision, scale, seedMode, seed, colourFix, tileSize, format, quality, nameTemplate, folder, hone
    }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = try c.decode(ImageModel.self, forKey: .model)
        seedModel = try c.decodeIfPresent(SeedModel.self, forKey: .seedModel) ?? .b3
        precision = try c.decodeIfPresent(SeedPrecision.self, forKey: .precision)
        scale = try c.decodeIfPresent(Int.self, forKey: .scale) ?? 2
        seedMode = try c.decodeIfPresent(ImageSeedMode.self, forKey: .seedMode) ?? .auto
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
        colourFix = try c.decodeIfPresent(Bool.self, forKey: .colourFix) ?? true
        tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? 0
        format = try c.decodeIfPresent(ImageOutputFormat.self, forKey: .format) ?? .png
        quality = try c.decodeIfPresent(Double.self, forKey: .quality) ?? 0.9
        nameTemplate = try c.decodeIfPresent(String.self, forKey: .nameTemplate) ?? Self.defaultNameTemplate
        folder = try c.decodeIfPresent(ImageOutputFolder.self, forKey: .folder) ?? .nextToSource
        hone = try c.decodeIfPresent(HoneParams.self, forKey: .hone) ?? HoneParams(mode: .auto, scale: .x2)
    }

    /// The store models this job reads (the remove dialog counts queued jobs with these).
    public var modelIds: [String] {
        switch model {
        case .seedvr2: [StoreModels.seedvr2(seedModel)]
        case .vosr: [StoreModels.vosr]
        case .drct: [StoreModels.drct]
        case .hone: [StoreModels.honeGeneral, StoreModels.honeDenoise]
        }
    }

    /// What the store must hold for this job, with the SeedVR2 precision that will run (`installed` decides when the asked one is missing).
    public func need(installed: InstalledModels) throws -> ModelNeed {
        switch model {
        case .seedvr2:
            let eff = try RuntimeSelection.resolve(SeedVR2Params(model: seedModel, precision: precision ?? .q8), models: installed)
            return .seedvr2(seedModel, eff.precision)
        case .vosr: return .vosr
        case .drct: return .drct
        case .hone: return .hone
        }
    }

    /// The scale clamped to what the model supports (the nearest supported one).
    public var validScale: Int {
        let ok = model.validScales
        return ok.contains(scale) ? scale : ok.min { abs($0 - scale) < abs($1 - scale) }!
    }
}

/// A region of the source in SOURCE pixels (the protocol's `region`).
public struct ImageRegion: Codable, Equatable, Sendable {
    public var x: Int, y: Int, w: Int, h: Int
    public init(x: Int, y: Int, w: Int, h: Int) { self.x = x; self.y = y; self.w = w; self.h = h }

    /// The preview region: at most 512×512 source pixels, inside the image (the "Preview region" switch).
    public static let previewLimit = 512
    public func clampedForPreview(sourceWidth: Int, sourceHeight: Int) -> ImageRegion {
        let w = max(1, min(w, Self.previewLimit, sourceWidth)), h = max(1, min(h, Self.previewLimit, sourceHeight))
        return ImageRegion(x: max(0, min(x, sourceWidth - w)), y: max(0, min(y, sourceHeight - h)), w: w, h: h)
    }
}

/// The image half of a `Job`: set on image jobs, absent from video jobs (so every video `job.json` keeps its exact shape).
public struct ImageJobSpec: Codable, Equatable, Sendable {
    public var settings: ImageJobSettings
    public var region: ImageRegion?
    /// The concrete seed of this job: drawn when the job is queued (`.auto`), else the settings' seed. A retry reuses it.
    public var seed: UInt64
    /// Facts of the source image read when the job was queued (size, format, colour profile).
    public var probe: ImageProbe

    public init(settings: ImageJobSettings, region: ImageRegion? = nil, seed: UInt64, probe: ImageProbe) {
        self.settings = settings; self.region = region; self.seed = seed; self.probe = probe
    }
}

/// What a finished image job reports on its card: time, seed, output size (and file size).
public struct ImageResultTags: Equatable, Sendable {
    public var seconds: Double
    public var seed: UInt64?
    public var width: Int
    public var height: Int
    public var bytes: Int64?
    /// `41 s · seed 214035 · 4096×3072 · 12.4 MB`
    public var line: String {
        var parts = [Estimate.format(seconds)]
        if let seed { parts.append("seed \(seed)") }
        parts.append("\(width)×\(height)")
        if let bytes { parts.append(ImageText.fileSize(bytes)) }
        return parts.joined(separator: " · ")
    }
}

public extension Job {
    var isImage: Bool { image != nil }

    /// An image job on `source`: the shot fields describe the picture (one frame), the pipeline is empty.
    init(imageSource source: URL, spec: ImageJobSpec, order: Int = 0) {
        let info = ShotInfo(width: spec.probe.width, height: spec.probe.height, fps: "1/1", frames: 1, duration: 0, codec: spec.probe.formatName)
        self.init(shotPath: source.path, info: info, pipeline: [], order: order)
        self.image = spec
    }

    /// Time, seed, size of a done image job (nil before it has run).
    var imageTags: ImageResultTags? {
        guard let spec = image, let r = record(for: ImageJobSpec.stepID) else { return nil }
        return ImageResultTags(seconds: r.seconds, seed: spec.settings.model.usesSeed ? (r.seed.map { UInt64($0) } ?? spec.seed) : nil,
                               width: r.width, height: r.height, bytes: outputBytes)
    }
}

public extension ImageJobSpec {
    /// The step record id of an image job's single engine step.
    static let stepID = "image"
}

// MARK: - Output naming

/// Output file naming of image jobs. Tokens `{name}` `{model}` `{scale}` `{seed}` `{date}` (QIU's template); the extension follows the
/// format; characters that cannot be in a file name become `_`; a name taken on disk or by another queued job gets `_2`, `_3`
/// (`OutputNaming.unique`, the same collision rule as video). The name is frozen once, when the job is queued.
public enum ImageOutputNaming {
    /// `{model}`: `SeedVR2-3B`, `SeedVR2-7B`, `SeedVR2-7B-sharp`, `VOSR`, `DRCT`, `Hone`.
    public static func modelToken(_ s: ImageJobSettings) -> String {
        switch s.model {
        case .seedvr2:
            switch s.seedModel { case .b3: "SeedVR2-3B"; case .b7: "SeedVR2-7B"; case .b7sharp: "SeedVR2-7B-sharp" }
        case .vosr: "VOSR"
        case .drct: "DRCT"
        case .hone: "Hone"
        }
    }

    /// `{date}`: `yyyy-MM-dd`.
    public static func dateString(_ d: Date) -> String {
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd"; f.locale = Locale(identifier: "en_US_POSIX")
        return f.string(from: d)
    }

    /// The base name (no extension) with every token replaced; an empty result falls back to the source name.
    public static func resolve(template: String, settings: ImageJobSettings, source: URL, seed: UInt64, date: Date) -> String {
        let name = OutputNaming.sanitise(source.deletingPathExtension().lastPathComponent, replacing: "_")
        var s = template.trimmingCharacters(in: .whitespaces)
        if s.isEmpty { s = ImageJobSettings.defaultNameTemplate }
        let map: [(String, String)] = [("{name}", name), ("{model}", modelToken(settings)), ("{scale}", "x\(settings.scale)"),
                                       ("{seed}", String(seed)), ("{date}", dateString(date))]
        for (k, v) in map { s = s.replacingOccurrences(of: k, with: v) }
        s = OutputNaming.sanitise(s, replacing: "_")
        return s.isEmpty ? name : s
    }

    /// The folder a job writes to: next to the source, or the chosen one (`~` expanded; a relative path resolves against the cwd).
    public static func folder(_ f: ImageOutputFolder, source: URL) -> URL {
        switch f {
        case .nextToSource: return source.deletingLastPathComponent()
        case .custom(let p):
            let expanded = (p as NSString).expandingTildeInPath
            if (expanded as NSString).isAbsolutePath { return URL(fileURLWithPath: expanded, isDirectory: true) }
            return URL(fileURLWithPath: (expanded as NSString).standardizingPath, isDirectory: true)
        }
    }

    public static func fileName(base: String, format: ImageOutputFormat) -> String { "\(base).\(format.fileExtension)" }
}

// MARK: - Text

/// Short texts of image jobs and the CLI (tags, sizes).
public enum ImageText {
    /// `~1.1 GB`-style size.
    public static func fileSize(_ bytes: Int64) -> String {
        let gb = Double(bytes) / 1e9
        return gb >= 1 ? String(format: "%.1f GB", gb) : String(format: "%.1f MB", Double(bytes) / 1e6)
    }
    /// `sRGB` for any sRGB profile, else the profile name.
    public static func colourTag(_ name: String) -> String { name.contains("sRGB") ? "sRGB" : name }
}

/// Number of tiles the engine will use (tile.size in output pixels of the model's tile space; DRCT works in ×4 space with default 512 / overlap 64,
/// VOSR and SeedVR2 default 2048 / overlap 128). Seeds the progress total before the engine's `started` event arrives.
public enum TileEstimate {
    public static func count(model: ImageModel, sourceWidth: Int, sourceHeight: Int, scale: Int, tileSize: Int) -> Int {
        guard model != .hone else { return 1 }
        let overlap = model == .drct ? 64 : 128
        let size = tileSize > overlap ? tileSize : (model == .drct ? 512 : 2048)
        let f = model == .drct ? 4 : scale
        func axis(_ n: Int) -> Int {
            let out = n * f
            return out <= size ? 1 : Int((Double(out - overlap) / Double(size - overlap)).rounded(.up))
        }
        return axis(sourceWidth) * axis(sourceHeight)
    }
}

/// Rough output size and file size before rendering (planning numbers: bytes per output pixel PNG 2.0, TIFF 16-bit 6.0, JPEG 0.35 at q 0.9, HEIC 0.2, JPEG 2000 0.5).
public struct ImageOutputEstimate: Equatable, Sendable {
    public static let largeMegapixels = 100.0
    public var width: Int, height: Int
    public var format: ImageOutputFormat
    public var quality: Double

    public init(sourceWidth: Int, sourceHeight: Int, scale: Int, format: ImageOutputFormat, quality: Double = 0.9) {
        width = sourceWidth * scale; height = sourceHeight * scale; self.format = format; self.quality = quality
    }
    public var pixels: Double { Double(width) * Double(height) }
    public var megapixels: Double { pixels / 1_000_000 }
    public var bytesPerPixel: Double {
        switch format {
        case .png: 2.0
        case .tiff16: 6.0
        case .jpeg: 0.35 * (quality / 0.9)
        case .heic: 0.2 * (quality / 0.9)
        case .jp2: 0.5 * (quality / 0.9)
        }
    }
    public var estimatedBytes: Int64 { Int64(pixels * bytesPerPixel) }
    /// Output above 100 MP: the sidebar (and the CLI) warns.
    public var isLarge: Bool { megapixels > Self.largeMegapixels }
}
