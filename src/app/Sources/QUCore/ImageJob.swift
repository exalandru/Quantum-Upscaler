import Foundation
import QuantumModels

// Still-image jobs (M6a). Image job model, output naming and format helpers, adapted to QUCore: an image job is a `Job` whose
// `image` field is set (so it lives in the same queue, the same job store and the same card list as a video job), not a second type.

/// The image models of the `qu-engine image` protocol (the `model` field, see `wireModel`), plus Hone's still-image path and the converted
/// upscalers the model menu groups as Photo / Anime / Anime · community. Raw values are what saved jobs store: the first four never change.
public enum ImageModel: String, Codable, CaseIterable, Sendable {
    case seedvr2, vosr, drct, hone
    case dat, hat, swinir, x4plus
    case cugan, animeVideo, hfa2k, anime6b, community

    /// The menu sections (Add stage and a stage's model button).
    public enum Group: String, CaseIterable, Sendable {
        case generative = "Generative", photo = "Photo", anime = "Anime", community = "Anime · community", finishing = "Finishing"
    }
    public var group: Group {
        switch self {
        case .seedvr2, .vosr: .generative
        case .drct, .dat, .hat, .swinir, .x4plus: .photo
        case .cugan, .animeVideo, .hfa2k, .anime6b: .anime
        case .community: .community
        case .hone: .finishing
        }
    }
    public var isAnime: Bool { group == .anime || group == .community }

    /// The `model` field of the protocol: the converted anime nets all run as `anime`, DAT / HAT / SwinIR as `photo`.
    public var wireModel: String {
        switch self {
        case .seedvr2, .vosr, .drct, .hone: rawValue
        case .dat, .hat, .swinir: "photo"
        case .x4plus, .cugan, .animeVideo, .hfa2k, .anime6b, .community: "anime"
        }
    }

    /// Scales the model offers: SeedVR2 ×1–×4, VOSR ×1 ×2 ×4, DRCT ×2 ×4, Hone ×1 ×2 ×4, Real-CUGAN ×2 ×3 ×4, the other converted nets ×2 ×4.
    public var validScales: [Int] {
        switch self {
        case .seedvr2: [1, 2, 3, 4]
        case .vosr, .hone: [1, 2, 4]
        case .cugan: [2, 3, 4]
        case .drct, .dat, .hat, .swinir, .x4plus, .animeVideo, .hfa2k, .anime6b, .community: [2, 4]
        }
    }

    /// Models that take a seed (everything but SeedVR2 and VOSR is deterministic).
    public var usesSeed: Bool { self == .seedvr2 || self == .vosr }
    /// Models with a colour-fix pass (SeedVR2 LAB, VOSR wavelet).
    public var hasColourFix: Bool { self == .seedvr2 || self == .vosr }

    /// Name used in the CLI and the `{model}` token family.
    public var title: String {
        switch self {
        case .seedvr2: "SeedVR2"
        case .vosr: "VOSR 2.0"
        case .drct: "DRCT-L"
        case .hone: "Hone 1.0"
        case .dat: "DAT-2"
        case .hat: "HAT-L"
        case .swinir: "SwinIR-L"
        case .x4plus: "Real-ESRGAN x4plus"
        case .cugan: "Real-CUGAN"
        case .animeVideo: "Anime Video v3"
        case .hfa2k: "HFA2k"
        case .anime6b: "Real-ESRGAN anime 6B"
        case .community: "Community anime"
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

/// One stage of an image chain: a model with its own variant, scale, seed, colour fix, tile size, Hone parameters, Mix and bypass switch.
/// Decoding tolerates missing keys (Mix 1, enabled), so the flat single-model shape of earlier jobs and presets reads as ONE stage.
public struct ImageStageSettings: Codable, Equatable, Sendable {
    public var model: ImageModel
    /// SeedVR2 only: 3b | 7b | 7b_sharp.
    public var seedModel: SeedModel
    /// SeedVR2 only: the precision asked for; nil = whatever is installed.
    public var precision: SeedPrecision?
    public var scale: Int
    public var seedMode: ImageSeedMode
    /// The seed `.fixed` uses.
    public var seed: UInt64
    public var colourFix: Bool
    /// 0 = engine default for the model.
    public var tileSize: Int
    /// Hone's parameters (the Hone card); its `scale` field is not used for images: `scale` above is.
    public var hone: HoneParams
    /// 0…1: how much of this stage over the previous stage's output (stages 2+; 1 = this stage only).
    public var mix: Double
    /// False = bypassed: the stage is skipped and the next one reads the previous output.
    public var enabled: Bool
    /// DRCT-L only. A saved stage without the key is Nomos2 (what DRCT meant before the choice existed).
    public var drctWeights: DRCTWeights
    /// Hone only: the super-resolution network. Absent in a saved stage = compact (the video network, what Hone always used).
    public var honeNet: HoneNet
    /// Real-CUGAN only.
    public var cuganDenoise: CuganDenoise
    /// HFA2k only.
    public var hfa2k: HFA2kWeights
    /// The Community anime card only.
    public var community: CommunityModel

    public init(model: ImageModel, seedModel: SeedModel = .b3, precision: SeedPrecision? = nil, scale: Int = 2, seedMode: ImageSeedMode = .auto,
                seed: UInt64 = 0, colourFix: Bool = true, tileSize: Int = 0, hone: HoneParams = HoneParams(mode: .auto, scale: .x2),
                mix: Double = 1, enabled: Bool = true, drctWeights: DRCTWeights = .nomos2, honeNet: HoneNet = .compact,
                cuganDenoise: CuganDenoise = .conservative, hfa2k: HFA2kWeights = .full, community: CommunityModel = .animeJaNaiCompact) {
        self.model = model; self.seedModel = seedModel; self.precision = precision; self.scale = scale; self.seedMode = seedMode; self.seed = seed
        self.colourFix = colourFix; self.tileSize = tileSize; self.hone = hone; self.mix = mix; self.enabled = enabled
        self.drctWeights = drctWeights; self.honeNet = honeNet; self.cuganDenoise = cuganDenoise; self.hfa2k = hfa2k; self.community = community
    }

    private enum CodingKeys: String, CodingKey {
        case model, seedModel, precision, scale, seedMode, seed, colourFix, tileSize, hone, mix, enabled
        case drctWeights, honeNet, cuganDenoise, hfa2k, community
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
        hone = try c.decodeIfPresent(HoneParams.self, forKey: .hone) ?? HoneParams(mode: .auto, scale: .x2)
        mix = min(1, max(0, try c.decodeIfPresent(Double.self, forKey: .mix) ?? 1))
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        drctWeights = try c.decodeIfPresent(DRCTWeights.self, forKey: .drctWeights) ?? .nomos2
        honeNet = try c.decodeIfPresent(HoneNet.self, forKey: .honeNet) ?? .compact
        cuganDenoise = try c.decodeIfPresent(CuganDenoise.self, forKey: .cuganDenoise) ?? .conservative
        hfa2k = try c.decodeIfPresent(HFA2kWeights.self, forKey: .hfa2k) ?? .full
        community = try c.decodeIfPresent(CommunityModel.self, forKey: .community) ?? .animeJaNaiCompact
    }

    /// The keys of a stage saved before the choices existed stay exactly the same: a choice is written only for the model it belongs to, and
    /// DRCT / Hone write theirs only when it is not the old meaning (Nomos2 / compact).
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(model, forKey: .model); try c.encode(seedModel, forKey: .seedModel); try c.encodeIfPresent(precision, forKey: .precision)
        try c.encode(scale, forKey: .scale); try c.encode(seedMode, forKey: .seedMode); try c.encode(seed, forKey: .seed)
        try c.encode(colourFix, forKey: .colourFix); try c.encode(tileSize, forKey: .tileSize); try c.encode(hone, forKey: .hone)
        try c.encode(mix, forKey: .mix); try c.encode(enabled, forKey: .enabled)
        switch model {
        case .drct: if drctWeights != .nomos2 { try c.encode(drctWeights, forKey: .drctWeights) }
        case .hone: if honeNet != .compact { try c.encode(honeNet, forKey: .honeNet) }
        case .cugan: try c.encode(cuganDenoise, forKey: .cuganDenoise)
        case .hfa2k: try c.encode(hfa2k, forKey: .hfa2k)
        case .community: try c.encode(community, forKey: .community)
        default: break
        }
    }

    /// A stage added with `+ Add stage`: ×1 (models without ×1 start at ×2), SeedVR2 at 8-bit; DRCT-L on RealWebPhoto and Hone on Fine when
    /// the store holds them, else on the weights that run today (Nomos2 / compact). `installed` is what the store holds.
    public static func added(_ m: ImageModel, installed: InstalledModels = InstalledModels()) -> ImageStageSettings {
        var s = ImageStageSettings(model: m, precision: m == .seedvr2 ? .q8 : nil, scale: m.validScales.contains(1) ? 1 : 2)
        let fineThere = installed.installed.contains(ModelKey(NetCatalogue.spec(DRCTWeights.realWebPhotoID)?.modelId ?? DRCTWeights.realWebPhotoID, .native))
        switch m {
        case .drct:
            let nomosThere = installed.installed.contains(ModelKey(StoreModels.drct, .native))
            s.drctWeights = fineThere || !nomosThere ? .realWebPhoto : .nomos2
        case .hone: s.honeNet = fineThere ? .fine : .compact
        default: break
        }
        return s
    }

    /// The scale clamped to what the model supports (the nearest supported one).
    public var validScale: Int {
        let ok = model.validScales
        return ok.contains(scale) ? scale : ok.min { abs($0 - scale) < abs($1 - scale) }!
    }

    /// The converted net this stage runs (its store model id), nil for the models that are not one file of `NetCatalogue`: SeedVR2, VOSR, Hone
    /// on its compact pair, DRCT-L on Nomos2.
    public var netID: String? {
        switch model {
        case .cugan: CuganDenoise.netID(scale: validScale, denoise: cuganDenoise.clamped(forScale: validScale))
        case .animeVideo: "realesr-animevideov3"
        case .hfa2k: hfa2k.netID
        case .anime6b: "realesrgan-x4plus-anime-6b"
        case .x4plus: "realesrgan-x4plus"
        case .community: community.netID
        case .dat: "dat2-realwebphoto-v4"
        case .hat: "hat-l-nomos8k-otf"
        case .swinir: "swinir-l-real-gan-x4"
        case .drct: drctWeights == .realWebPhoto ? DRCTWeights.realWebPhotoID : nil
        case .hone: honeNet == .fine ? DRCTWeights.realWebPhotoID : nil
        case .seedvr2, .vosr: nil
        }
    }

    /// What the store must hold for this stage, at the SeedVR2 precision asked for (installed or not).
    public var requestedNeed: ModelNeed {
        if let id = netID { return .net(id) }
        switch model {
        case .seedvr2: return .seedvr2(seedModel, precision ?? .q8)
        case .vosr: return .vosr
        case .drct: return .drct
        case .hone: return honeNet == .clean ? .drct : .hone
        default: return .net(netID ?? "")
        }
    }

    /// The store models this stage reads (the remove dialog counts queued jobs with these).
    public var modelIds: [String] {
        if case .seedvr2 = requestedNeed { return [StoreModels.seedvr2(seedModel)] }
        return requestedNeed.modelIds
    }

    /// What the store must hold for this stage, with the SeedVR2 precision that will run (`installed` decides when the asked one is missing).
    public func need(installed: InstalledModels) throws -> ModelNeed {
        guard model == .seedvr2 else { return requestedNeed }
        let eff = try RuntimeSelection.resolve(SeedVR2Params(model: seedModel, precision: precision ?? .q8), models: installed)
        return .seedvr2(seedModel, eff.precision)
    }
}

/// Everything the stage cards and the Output box edit: 1…`maxStages` stages (`stages`) and the output fields they share.
/// A persisted job or preset of today's flat single-model shape (no `stages` key) decodes as ONE stage.
public struct ImageJobSettings: Codable, Equatable, Sendable {
    public static let defaultNameTemplate = "{name}_{model}_{scale}"
    /// The engine's limit (`bad_request` above it).
    public static let maxStages = 4

    public var stages: [ImageStageSettings]
    public var format: ImageOutputFormat
    /// 0.5…1 (JPEG / HEIC).
    public var quality: Double
    public var nameTemplate: String
    public var folder: ImageOutputFolder

    public init(stages: [ImageStageSettings], format: ImageOutputFormat = .png, quality: Double = 0.9,
                nameTemplate: String = ImageJobSettings.defaultNameTemplate, folder: ImageOutputFolder = .nextToSource) {
        self.stages = stages; self.format = format; self.quality = quality; self.nameTemplate = nameTemplate; self.folder = folder
    }

    /// One stage of `model` (the CLI's single-model commands and the single-model presets).
    public init(model: ImageModel, seedModel: SeedModel = .b3, precision: SeedPrecision? = nil, scale: Int = 2, seedMode: ImageSeedMode = .auto,
                seed: UInt64 = 0, colourFix: Bool = true, tileSize: Int = 0, format: ImageOutputFormat = .png, quality: Double = 0.9,
                nameTemplate: String = ImageJobSettings.defaultNameTemplate, folder: ImageOutputFolder = .nextToSource,
                hone: HoneParams = HoneParams(mode: .auto, scale: .x2)) {
        self.init(stages: [ImageStageSettings(model: model, seedModel: seedModel, precision: precision, scale: scale, seedMode: seedMode, seed: seed,
                                              colourFix: colourFix, tileSize: tileSize, hone: hone)],
                  format: format, quality: quality, nameTemplate: nameTemplate, folder: folder)
    }

    private enum CodingKeys: String, CodingKey { case stages, format, quality, nameTemplate, folder }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let list = try c.decodeIfPresent([ImageStageSettings].self, forKey: .stages), !list.isEmpty { stages = list }
        else { stages = [try ImageStageSettings(from: decoder)] }      // the flat shape: the model keys sit next to the output keys
        format = try c.decodeIfPresent(ImageOutputFormat.self, forKey: .format) ?? .png
        quality = try c.decodeIfPresent(Double.self, forKey: .quality) ?? 0.9
        nameTemplate = try c.decodeIfPresent(String.self, forKey: .nameTemplate) ?? Self.defaultNameTemplate
        folder = try c.decodeIfPresent(ImageOutputFolder.self, forKey: .folder) ?? .nextToSource
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(stages, forKey: .stages); try c.encode(format, forKey: .format); try c.encode(quality, forKey: .quality)
        try c.encode(nameTemplate, forKey: .nameTemplate); try c.encode(folder, forKey: .folder)
    }

    /// Stage `index`, nil when there is none (a card that is being removed is still drawn once with its old index).
    public func stage(at index: Int) -> ImageStageSettings? { stages.indices.contains(index) ? stages[index] : nil }

    /// The stages that run (bypassed ones are skipped), in order, with their index in `stages`.
    public var enabledStages: [(index: Int, stage: ImageStageSettings)] {
        stages.enumerated().filter { $0.element.enabled }.map { (index: $0.offset, stage: $0.element) }
    }

    /// Product of the enabled stages' scales (×1 with none).
    public var totalScale: Int { enabledStages.reduce(1) { $0 * $1.stage.validScale } }

    /// The store models the enabled stages read, without repeats (the remove dialog counts queued jobs with these).
    public var modelIds: [String] {
        var seen = Set<String>()
        return enabledStages.flatMap(\.stage.modelIds).filter { seen.insert($0).inserted }
    }

    /// What the store must hold for each enabled stage (same order), with the SeedVR2 precision that will run.
    public func needs(installed: InstalledModels) throws -> [ModelNeed] { try enabledStages.map { try $0.stage.need(installed: installed) } }

    /// One seed per stage (index-aligned with `stages`): drawn from `generator` for an `.auto` generative stage, the stage's own seed when fixed.
    public func drawSeeds(_ generator: () -> UInt64) -> [UInt64] {
        stages.map { $0.seedMode == .auto ? ($0.model.usesSeed ? generator() : 0) : $0.seed }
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
    /// The concrete seeds of this job, one per stage (index-aligned with `settings.stages`): drawn when the job is queued (`.auto`), else the
    /// stage's seed. A retry reuses them.
    public var seeds: [UInt64]
    /// Facts of the source image read when the job was queued (size, format, colour profile).
    public var probe: ImageProbe

    public init(settings: ImageJobSettings, region: ImageRegion? = nil, seeds: [UInt64], probe: ImageProbe) {
        self.settings = settings; self.region = region; self.seeds = seeds; self.probe = probe
    }

    private enum CodingKeys: String, CodingKey { case settings, region, seeds, seed, probe }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        settings = try c.decode(ImageJobSettings.self, forKey: .settings)
        region = try c.decodeIfPresent(ImageRegion.self, forKey: .region)
        probe = try c.decode(ImageProbe.self, forKey: .probe)
        let legacy = try c.decodeIfPresent(UInt64.self, forKey: .seed)       // jobs of the single-model shape stored one seed
        var list = try c.decodeIfPresent([UInt64].self, forKey: .seeds) ?? legacy.map { [$0] } ?? []
        while list.count < settings.stages.count { list.append(settings.stages[list.count].seed) }
        seeds = list
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(settings, forKey: .settings); try c.encodeIfPresent(region, forKey: .region)
        try c.encode(seeds, forKey: .seeds); try c.encode(probe, forKey: .probe)
    }

    /// The seed of stage `index`.
    public func seed(of index: Int) -> UInt64 { index < seeds.count ? seeds[index] : settings.stages[index].seed }

    /// The seeds of the generative enabled stages, in stage order (what the done card shows).
    public var usedSeeds: [UInt64] { settings.enabledStages.filter { $0.stage.model.usesSeed }.map { seed(of: $0.index) } }

    /// The same job with fresh seeds for the `.auto` stages (a duplicate); fixed stages keep theirs.
    public func redrawingAutoSeeds(_ generator: () -> UInt64) -> ImageJobSpec {
        var n = self
        for (i, st) in settings.stages.enumerated() where st.seedMode == .auto && st.model.usesSeed { n.seeds[i] = generator() }
        return n
    }
}

/// What a finished image job reports on its card: time, seed, output size (and file size).
public struct ImageResultTags: Equatable, Sendable {
    public var seconds: Double
    /// The seeds of the generative stages (none for DRCT / Hone only).
    public var seeds: [UInt64]
    public var width: Int
    public var height: Int
    public var bytes: Int64?
    /// `41 s · seed 214035 · 4096×3072 · 12.4 MB` (`seeds 1, 2` with two generative stages)
    public var line: String {
        var parts = [Estimate.format(seconds)]
        if !seeds.isEmpty { parts.append((seeds.count == 1 ? "seed " : "seeds ") + seeds.map(String.init).joined(separator: ", ")) }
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
        return ImageResultTags(seconds: r.seconds, seeds: spec.usedSeeds,
                               width: r.width, height: r.height, bytes: outputBytes)
    }
}

public extension ImageJobSpec {
    /// The step record id of an image job's single engine step.
    static let stepID = "image"
}

// MARK: - Output naming

/// Output file naming of image jobs. Tokens `{name}` `{model}` `{scale}` `{seed}` `{date}` (the default template); the extension follows the
/// format; characters that cannot be in a file name become `_`; a name taken on disk or by another queued job gets `_2`, `_3`
/// (`OutputNaming.unique`, the same collision rule as video). The name is frozen once, when the job is queued.
public enum ImageOutputNaming {
    /// `{model}`: the enabled stages' short names joined by `+` (`VOSR+SVR2`, `DRCT`); `Image` when every stage is bypassed.
    public static func modelToken(_ s: ImageJobSettings) -> String {
        let names = s.enabledStages.map { $0.stage.model.shortName }
        return names.isEmpty ? "Image" : names.joined(separator: "+")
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
        let map: [(String, String)] = [("{name}", name), ("{model}", modelToken(settings)), ("{scale}", "x\(settings.totalScale)"),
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
        // Hone counts its 320 px source tiles (ImageStageChain); the converted nets tile as their reference code does (anime: 320 / 192 px cores,
        // Real-CUGAN ~288 px; photo: per family). The engine's `started` event carries the exact count; before it, a source-grid estimate.
        switch model {
        case .hone: return 1
        case .animeVideo, .hfa2k, .community, .x4plus, .anime6b, .cugan, .dat, .hat, .swinir:
            let core: Int
            switch model {
            case .cugan: core = 288
            case .animeVideo, .hfa2k, .community: core = 320
            case .dat, .hat, .swinir: core = 128
            default: core = 192
            }
            func axis(_ n: Int) -> Int { max(1, Int((Double(n) / Double(core)).rounded(.up))) }
            return axis(sourceWidth) * axis(sourceHeight)
        case .seedvr2, .vosr, .drct:
            break
        }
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
