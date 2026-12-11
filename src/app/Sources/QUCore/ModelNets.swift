import Foundation

// The converted upscaler networks the engine runs from one weights file each (anime and photo families, DRCT-L RealWebPhoto): which store
// model each one is, what the engine is told about it, and the choices a stage card offers (Real-CUGAN denoise, HFA2k weights, the community
// model, DRCT weights, Hone's network). A catalogue id per model is ONE entry of `NetCatalogue.all`: when a model is published under another
// id, only that entry changes. Weights are fp16 `model/model.safetensors` (MODEL-FORMAT.md).

public enum NetLicence: Equatable, Sendable {
    case permissive(String)
    case nonCommercial(String)
    public var name: String { switch self { case .permissive(let n), .nonCommercial(let n): n } }
    public var isNonCommercial: Bool { if case .nonCommercial = self { true } else { false } }
}

/// Which engine model runs a net and with which family.
public enum NetRoute: Equatable, Sendable {
    /// `model: "anime"`, `anime.family` = `compact` | `rrdb` | `cugan`.
    case anime(family: String)
    /// `model: "photo"`, `photo.family` = `dat` | `hat` | `swinir`.
    case photo(family: String)
    /// `model: "drct"` with a DRCT-L checkpoint (also Hone's `net: "drct"`).
    case drct
}

public struct NetSpec: Equatable, Sendable, Identifiable {
    /// The net's own key (one per checkpoint file): what stages and `ModelNeed.net` name.
    public let id: String
    /// The catalogue model that holds the checkpoint (one id per repo, several files for Real-CUGAN, HFA2k, AnimeJaNai).
    public let modelId: String
    /// The file inside the installed model (its logical path, `model/<file>`).
    public let path: String
    public let title: String
    public let route: NetRoute
    /// The checkpoint's own scale (the engine checks the loaded weights against it).
    public let netScale: Int
    public let licence: NetLicence
    /// Fast enough for a frame sequence: the video Anime section offers it.
    public let video: Bool

    init(_ id: String, model: String, file: String = "model.safetensors", _ title: String, _ route: NetRoute, scale: Int, _ licence: NetLicence, video: Bool) {
        self.id = id; self.modelId = model; self.path = "model/" + file; self.title = title; self.route = route; self.netScale = scale
        self.licence = licence; self.video = video
    }
}

public enum NetCatalogue {
    static let bsd = NetLicence.permissive("BSD-3-Clause"), mit = NetLicence.permissive("MIT"), ccby = NetLicence.permissive("CC-BY-4.0")
    static let apache = NetLicence.permissive("Apache-2.0")
    static let ncsa = NetLicence.nonCommercial("CC-BY-NC-SA-4.0"), nc = NetLicence.nonCommercial("CC-BY-NC-4.0")

    /// Every converted net the app knows. The catalogue ids and file names are those of the published repos (catalogue sequence 24).
    public static let all: [NetSpec] = [
        NetSpec("realesr-animevideov3", model: "realesr-animevideov3", "Real-ESRGAN Anime Video v3", .anime(family: "compact"), scale: 4, bsd, video: true),
        NetSpec("2xhfa2kcompact", model: "hfa2k", file: "2xHFA2kCompact.safetensors", "2xHFA2kCompact", .anime(family: "compact"), scale: 2, ccby, video: true),
        NetSpec("4xhfa2k", model: "hfa2k", file: "4xHFA2k.safetensors", "4xHFA2k", .anime(family: "rrdb"), scale: 4, ccby, video: false),
        NetSpec("realesrgan-x4plus-anime-6b", model: "realesrgan-x4plus-anime-6b", "Real-ESRGAN x4plus anime 6B", .anime(family: "rrdb"), scale: 4, bsd, video: false),
        NetSpec("realesrgan-x4plus", model: "realesrgan-x4plus", "Real-ESRGAN x4plus", .anime(family: "rrdb"), scale: 4, bsd, video: false),
        NetSpec("2x-animejanai-hd-v3-compact", model: "animejanai-hd-v3", file: "2x-AnimeJaNai-HD-V3-Compact.safetensors", "AnimeJaNai HD V3 Compact", .anime(family: "compact"), scale: 2, ncsa, video: true),
        NetSpec("2x-animejanai-hd-v3-ultracompact", model: "animejanai-hd-v3", file: "2x-AnimeJaNai-HD-V3-UltraCompact.safetensors", "AnimeJaNai HD V3 UltraCompact", .anime(family: "compact"), scale: 2, ncsa, video: true),
        NetSpec("4x-animesharp", model: "animesharp-4x", "4x-AnimeSharp", .anime(family: "rrdb"), scale: 4, ncsa, video: false),
        NetSpec("4x-illustrationjanai-v1-esrgan", model: "illustrationjanai-v1-4x", "4x-IllustrationJaNai", .anime(family: "rrdb"), scale: 4, ncsa, video: false),
        NetSpec("2x-aniscale-2-compact", model: "aniscale-2-compact", "AniScale 2 Compact", .anime(family: "compact"), scale: 2, nc, video: true),
        NetSpec("2x-ani4kv2-compact", model: "ani4kv2-compact", "Ani4K v2 Compact", .anime(family: "compact"), scale: 2, nc, video: true),
        // Photo (published 2026-12-11, catalogue sequence 24, release 1; repos DRCT-L-RealWebPhoto-v4-MLX, DAT-2-RealWebPhoto-v4-MLX, HAT-L-Nomos8k-otf-MLX, SwinIR-L-real-GAN-x4-MLX).
        NetSpec("drct-l-realwebphoto-v4", model: "drct-l-realwebphoto-v4", "DRCT-L RealWebPhoto v4", .drct, scale: 4, ccby, video: false),
        NetSpec("dat2-realwebphoto-v4", model: "dat2-realwebphoto-v4", "DAT-2 RealWebPhoto v4", .photo(family: "dat"), scale: 4, ccby, video: false),
        NetSpec("hat-l-nomos8k-otf", model: "hat-l-nomos8k-otf", "HAT-L Nomos8k otf", .photo(family: "hat"), scale: 4, ccby, video: false),
        NetSpec("swinir-l-real-gan-x4", model: "swinir-l-real-gan-x4", "SwinIR-L real-world GAN", .photo(family: "swinir"), scale: 4, apache, video: false),
    ] + CuganDenoise.allCases.flatMap { d in
        [2, 3, 4].compactMap { s -> NetSpec? in
            guard CuganDenoise.available(forScale: s).contains(d) else { return nil }
            return NetSpec(CuganDenoise.netID(scale: s, denoise: d), model: "real-cugan", file: "up\(s)x-\(d.fileSuffix).safetensors",
                           "Real-CUGAN ×\(s) \(d.titleSuffix)", .anime(family: "cugan"), scale: s, mit, video: true)
        }
    }

    public static func spec(_ id: String) -> NetSpec? { all.first { $0.id == id } }

    /// The catalogue model ids, in order, without repeats (one Models row each).
    public static var modelIds: [String] {
        var seen = Set<String>()
        return all.map(\.modelId).filter { seen.insert($0).inserted }
    }
    /// Every checkpoint of one catalogue model.
    public static func specs(inModel id: String) -> [NetSpec] { all.filter { $0.modelId == id } }

    static let cuganIDs: [String] = all.filter { $0.modelId == "real-cugan" }.map(\.id)
}

// MARK: - Choices

/// Real-CUGAN denoise levels. ×2 has all five checkpoints; ×3 and ×4 have Conservative, None and 3.
public enum CuganDenoise: String, Codable, CaseIterable, Sendable {
    case conservative, off, level1, level2, level3
    public var label: String {
        switch self { case .conservative: "Conservative"; case .off: "None"; case .level1: "1"; case .level2: "2"; case .level3: "3" }
    }
    /// `conservative`, `no denoise`, `denoise 1` (the store title of a checkpoint).
    var titleSuffix: String {
        switch self { case .conservative: "conservative"; case .off: "no denoise"; case .level1: "denoise 1"; case .level2: "denoise 2"; case .level3: "denoise 3" }
    }
    var fileSuffix: String {
        switch self { case .conservative: "conservative"; case .off: "no-denoise"; case .level1: "denoise1x"; case .level2: "denoise2x"; case .level3: "denoise3x" }
    }
    public static func netID(scale: Int, denoise: CuganDenoise) -> String { "realcugan-up\(scale)x-\(denoise.fileSuffix)" }
    public static func available(forScale s: Int) -> [CuganDenoise] { s == 2 ? allCases : [.conservative, .off, .level3] }
    /// The level to use after the scale changed: the same one, else the nearest one the new scale has (1 and 2 become 3).
    public func clamped(forScale s: Int) -> CuganDenoise {
        let ok = Self.available(forScale: s)
        if ok.contains(self) { return self }
        return ok.last!
    }
}

/// HFA2k: Full (4xHFA2k, stills) or Compact (2xHFA2kCompact, video and stills).
public enum HFA2kWeights: String, Codable, CaseIterable, Sendable {
    case full, compact
    public var netID: String { self == .full ? "4xhfa2k" : "2xhfa2kcompact" }
    public var label: String { self == .full ? "4xHFA2k" : "2xHFA2kCompact" }
    public var hint: String { self == .full ? "Full — stills" : "Compact — video and stills" }
}

/// The one "Community anime" card's models (all with non-commercial licences).
public enum CommunityModel: String, Codable, CaseIterable, Sendable {
    case animeJaNaiCompact, animeJaNaiUltraCompact, animeSharp, illustrationJaNai, aniScale2, ani4Kv2
    public var netID: String {
        switch self {
        case .animeJaNaiCompact: "2x-animejanai-hd-v3-compact"
        case .animeJaNaiUltraCompact: "2x-animejanai-hd-v3-ultracompact"
        case .animeSharp: "4x-animesharp"
        case .illustrationJaNai: "4x-illustrationjanai-v1-esrgan"
        case .aniScale2: "2x-aniscale-2-compact"
        case .ani4Kv2: "2x-ani4kv2-compact"
        }
    }
    public var label: String {
        switch self {
        case .animeJaNaiCompact: "AnimeJaNai HD V3 Compact"
        case .animeJaNaiUltraCompact: "AnimeJaNai HD V3 UltraCompact"
        case .animeSharp: "4x-AnimeSharp"
        case .illustrationJaNai: "4x-IllustrationJaNai"
        case .aniScale2: "AniScale 2 Compact"
        case .ani4Kv2: "Ani4K v2 Compact"
        }
    }
    public var hint: String {
        switch self {
        case .animeJaNaiCompact: "x2 · HD anime, video"
        case .animeJaNaiUltraCompact: "x2 · fastest"
        case .animeSharp: "x4 · sharp lines"
        case .illustrationJaNai: "x4 · illustrations"
        case .aniScale2: "x2"
        case .ani4Kv2: "x2 · 4K anime"
        }
    }
    /// Compact (video-suitable) ones only.
    public var video: Bool { NetCatalogue.spec(netID)?.video ?? false }
}

/// DRCT-L weights: RealWebPhoto (real-world photos, the default of a new stage) or Nomos2 (clean sources; what saved jobs always used).
public enum DRCTWeights: String, Codable, CaseIterable, Sendable {
    case realWebPhoto, nomos2
    public var label: String { self == .realWebPhoto ? "RealWebPhoto" : "Nomos2" }
    public var hint: String { self == .realWebPhoto ? "Real-world photos — cleans JPEG and noise" : "Clean sources only — amplifies JPEG blocks" }
    public static let realWebPhotoID = "drct-l-realwebphoto-v4"
}

/// The network of Hone Image's super-resolution step.
public enum HoneNet: String, Codable, CaseIterable, Sendable {
    /// Real-ESRGAN general x4v3 + its denoise twin: the video network, and what every saved Hone job used.
    case compact
    /// DRCT-L RealWebPhoto (`hone.net` "drct").
    case fine
    /// DRCT-L Nomos2 (`hone.net` "drct").
    case clean
    public var label: String { switch self { case .compact: "Compact"; case .fine: "Fine"; case .clean: "Clean source" } }
    public var hint: String {
        switch self {
        case .compact: "Real-ESRGAN general — fast, the video network"
        case .fine: "DRCT-L RealWebPhoto — real-world photos, JPEG and noise"
        case .clean: "DRCT-L Nomos2 — clean, uncompressed sources only"
        }
    }
    /// The wire value of `hone.net`: absent for the compact net (the request stays byte-identical to the one before the field existed).
    public var wire: String? { self == .compact ? nil : "drct" }
    /// Noise blends the two Compact networks; the DRCT ones clean noise themselves.
    public var usesNoise: Bool { self == .compact }
}

// MARK: - Video

public extension CommunityModel {
    /// The community models the video Anime section offers: the compact ones (the ESRGAN-sized ones are for stills).
    static var videoModels: [CommunityModel] { allCases.filter(\.video) }
}

/// The anime stage of a video job (engine stage kind `anime`): one converted net, run on every frame, then Hone's resize to the target size.
/// Hone Video stays what it is; there is no stabiliser here (the engine stage has none).
public struct AnimeVideoParams: Codable, Equatable, Sendable {
    /// The models the video Add-stage menu offers: those with a net fast enough for a frame sequence.
    public static let models: [ImageModel] = [.cugan, .animeVideo, .hfa2k, .community]

    public var model: ImageModel = .cugan
    public var cuganDenoise: CuganDenoise = .conservative
    public var community: CommunityModel = .animeJaNaiCompact
    /// Target size like Hone's (a factor, a standard size or a custom box).
    public var scale: HoneScale = .uhd

    public init(model: ImageModel = .cugan, cuganDenoise: CuganDenoise = .conservative, community: CommunityModel = .animeJaNaiCompact, scale: HoneScale = .uhd) {
        self.model = model; self.cuganDenoise = cuganDenoise; self.community = community; self.scale = scale
    }
    enum CodingKeys: String, CodingKey { case model, cuganDenoise, community, scale }
    public init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        model = try c.decodeIfPresent(ImageModel.self, forKey: .model) ?? .cugan
        cuganDenoise = try c.decodeIfPresent(CuganDenoise.self, forKey: .cuganDenoise) ?? .conservative
        community = try c.decodeIfPresent(CommunityModel.self, forKey: .community) ?? .animeJaNaiCompact
        scale = try c.decodeIfPresent(HoneScale.self, forKey: .scale) ?? .uhd
    }

    /// The Real-CUGAN checkpoint scale for a stage input: the smallest of ×2 ×3 ×4 that reaches the target (the engine resizes the rest).
    /// Without an input size the factor of the scale setting (×4 → 4, anything else 2).
    public func cuganScale(input: Size?) -> Int {
        guard let input, input.w > 0, input.h > 0 else { return scale == .x4 ? 4 : 2 }
        let t = Resolution.honeTarget(input: input, scale: scale)
        let f = max(Double(t.w) / Double(input.w), Double(t.h) / Double(input.h))
        return min(4, max(2, Int((f - 0.001).rounded(.up))))
    }

    /// The store model this stage runs for a stage input of `input` size.
    public func netID(input: Size?) -> String {
        switch model {
        case .cugan: return CuganDenoise.netID(scale: cuganScale(input: input), denoise: cuganDenoise.clamped(forScale: cuganScale(input: input)))
        case .hfa2k: return HFA2kWeights.compact.netID
        case .community: return (community.video ? community : .animeJaNaiCompact).netID
        default: return "realesr-animevideov3"
        }
    }
    public func spec(input: Size?) -> NetSpec? { NetCatalogue.spec(netID(input: input)) }

    /// Chain text and file-name token: `CUGAN`, `AVv3`, `HFA2k`, `Comm`.
    public var short: String {
        switch model { case .cugan: "CUGAN"; case .animeVideo: "AVv3"; case .hfa2k: "HFA2k"; default: "Comm" }
    }
    public var title: String {
        model == .community ? "Community anime · \(community.label)" : model.title + (model == .hfa2k ? " Compact" : "")
    }
    public var isNonCommercial: Bool { spec(input: nil)?.licence.isNonCommercial ?? false }

    /// The engine job params (`family`, `scale` as target WxH); the caller adds `weights`.
    func engineParams(input: Size?) -> [String: Any] {
        let t = input.map { Resolution.honeTarget(input: $0, scale: scale) } ?? Resolution.uhd
        var family = "compact"
        if case .anime(let f)? = spec(input: input)?.route { family = f }
        return ["family": family, "scale": "\(t.w)x\(t.h)"]
    }
}
