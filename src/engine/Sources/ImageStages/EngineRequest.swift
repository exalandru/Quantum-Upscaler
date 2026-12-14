import Foundation
import Imaging
import QUStages
import SeedVR2MLX

/// ONE stage's flat request: the shared fields (`input`, `output`, `format`, `quality`, `region`) plus the stage's own model fields.
/// The runners take this shape; `EngineRequest.modelRequest(forStage:)` builds it from a chain request. Not a wire format.
///
/// Defaults when a field is absent: `variant` "3b" (seedvr2 only), `format` "png",
/// `quality` 0.92, `colourFix` true, `region` nil, `tile` {"size": 0}.
/// `weights` holds absolute file paths only (see `Weights`); the engine never guesses.
public struct ModelRequest: Codable, Sendable, Equatable {
    /// The weight FILES of the model, one field per logical path of its published layout (QuantumStore blob URLs, which have
    /// no extension; the engine never opens a folder or a sibling manifest). All absolute paths.
    ///  - seedvr2: `dit`, `vae`, `textPos` + the DiT quantisation `bits` (4 | 6 | 8) and `groupSize` (from the job, as for video)
    ///  - drct:    `model`                                           (`model/model.safetensors`)
    ///  - vosr:    `dit`, `ditArgs`, `vae`, `vaeConfig`, `dino`      (`dit/dit.safetensors`, `dit/args.json`, `vae/vae.safetensors`,
    ///                                                                 `vae/vae-config.json`, `dino/dino.safetensors`)
    ///  - hone:    `model` (realesr-general-x4v3, `model/model.safetensors`) and `wdn` (realesr-general-wdn-x4v3, same logical path);
    ///             with `hone.net` "drct" only `model` (a DRCT-L file, as for drct)
    ///  - anime:   `model` (the checkpoint converted by tools/anime_convert.py, `model/model.safetensors`)
    ///  - photo:   `model` (the checkpoint converted by tools/photo_convert.py, `model/model.safetensors`)
    public struct Weights: Codable, Sendable, Equatable {
        public var dit: String?
        public var vae: String?
        public var textPos: String?
        public var model: String?
        public var ditArgs: String?
        public var vaeConfig: String?
        public var dino: String?
        public var bits: Int?
        public var groupSize: Int?
        public var wdn: String?
        public init(dit: String? = nil, vae: String? = nil, textPos: String? = nil, model: String? = nil,
                    ditArgs: String? = nil, vaeConfig: String? = nil, dino: String? = nil,
                    bits: Int? = nil, groupSize: Int? = nil, wdn: String? = nil) {
            self.dit = dit; self.vae = vae; self.textPos = textPos; self.model = model
            self.ditArgs = ditArgs; self.vaeConfig = vaeConfig; self.dino = dino
            self.bits = bits; self.groupSize = groupSize; self.wdn = wdn
        }

        /// The (field name, path) pairs a model needs, in a fixed order; nil path = field absent from the request.
        public func required(for model: String, honeNet: String? = nil) -> [(name: String, path: String?)] {
            switch model {
            case "seedvr2": return [("dit", dit), ("vae", vae), ("textPos", textPos)]
            case "drct": return [("model", self.model)]
            case "hone": return honeNet == "drct" ? [("model", self.model)] : [("model", self.model), ("wdn", wdn)]
            case "anime", "photo": return [("model", self.model)]
            default: return [("dit", dit), ("ditArgs", ditArgs), ("vae", vae), ("vaeConfig", vaeConfig), ("dino", dino)]
            }
        }
    }

    /// The Hone parameters of a `hone` request: the video Hone stage's job params under camelCase names. Absent object = mode
    /// "auto"; absent numbers take the video Hone stage's defaults (recover 0.2, grainSize 1, others 0). Ranges (validated): noise, details, sharpen in -1...1; grain, grainSize >= 0;
    /// recover in 0...1. `mode` "auto" takes the estimates of the picture, "relative" adds the numbers to them, "manual" uses them.
    /// `net` selects the network of Hone's super-resolution step: "compact" (default, absent = compact: the realesr-general x4v3 pair,
    /// `weights.model` + `weights.wdn`, byte-identical to Hone before the field existed) or "drct" (a DRCT-L checkpoint in `weights.model`,
    /// `weights.wdn` not used: DRCT-L RealWebPhoto v4 is Hone's "Fine", DRCT-L Nomos2 its "Clean source"). The DNI weight that `noise`
    /// drives exists only for the compact pair: with `net` "drct" the noise value is ignored and `done.estimates` carries `noiseIgnored: 1`.
    public struct Hone: Codable, Sendable, Equatable {
        public static let nets = ["compact", "drct"]
        public var net: String?
        public var mode: String?
        public var noise: Double?
        public var details: Double?
        public var sharpen: Double?
        public var grain: Double?
        public var grainSize: Double?
        public var recover: Double?
        public init(mode: String? = nil, noise: Double? = nil, details: Double? = nil, sharpen: Double? = nil,
                    grain: Double? = nil, grainSize: Double? = nil, recover: Double? = nil, net: String? = nil) {
            self.net = net; self.mode = mode; self.noise = noise; self.details = details; self.sharpen = sharpen
            self.grain = grain; self.grainSize = grainSize; self.recover = recover
        }
    }
    /// The `anime` object of an `anime` request (the dedicated anime / illustration upscalers, `AnimeModel`): `family` (compact | rrdb |
    /// cugan) and `netScale` (the checkpoint's own scale, 2, 3 or 4; the loaded weights are checked against it) are required; `act` names the
    /// activation of a compact net whose weights carry no PReLU slopes (relu | leakyrelu); `tileMode` is Real-CUGAN's official tile_mode
    /// (0 = whole picture; absent = automatic). The request's `scale` (1, 2, 3 or 4) is the OUTPUT factor: the net's passes, then a resize.
    public struct Anime: Codable, Sendable, Equatable {
        public var family: String
        public var netScale: Int
        public var act: String?
        public var tileMode: Int?
        public init(family: String, netScale: Int, act: String? = nil, tileMode: Int? = nil) {
            self.family = family; self.netScale = netScale; self.act = act; self.tileMode = tileMode
        }
    }
    /// The `photo` object of a `photo` request (the photo transformer upscalers, `PhotoImageRunner`): `family` (dat | hat | swinir) and
    /// `netScale` (the checkpoint's own scale, 4 for every family; the weights are checked against the family) are required. The request's
    /// `scale` (2 or 4) is the OUTPUT factor: x4 is the network's result as is, x2 its exact 2 x 2 area average. Each family tiles as its
    /// reference implementation does (dat: `use_chop`; hat: `tile_process`; swinir: its overlapping tiles), so `tile.size` is not used.
    public struct Photo: Codable, Sendable, Equatable {
        public var family: String
        public var netScale: Int
        public init(family: String, netScale: Int) { self.family = family; self.netScale = netScale }
    }
    public struct Region: Codable, Sendable, Equatable {
        public var x: Int, y: Int, w: Int, h: Int
        public init(x: Int, y: Int, w: Int, h: Int) { self.x = x; self.y = y; self.w = w; self.h = h }
    }
    public struct TileSpec: Codable, Sendable, Equatable {
        public var size: Int
        public init(size: Int) { self.size = size }
    }

    public var model: String
    public var variant: String?
    public var input: String
    public var output: String
    public var format: String
    public var quality: Double?
    public var scale: Int
    /// Required for seedvr2/vosr; drct ignores it.
    public var seed: UInt64?
    public var colourFix: Bool?
    public var region: Region?
    public var tile: TileSpec?
    public var weights: Weights
    /// Hone parameters (`hone` requests only; absent = auto mode, zeros).
    public var hone: Hone?
    /// Anime parameters (`anime` requests only; required there).
    public var anime: Anime?
    /// Photo parameters (`photo` requests only; required there).
    public var photo: Photo?

    public init(model: String, variant: String?, input: String, output: String, format: String,
                quality: Double?, scale: Int, seed: UInt64?, colourFix: Bool?,
                region: Region?, tile: TileSpec?, weights: Weights, hone: Hone? = nil, anime: Anime? = nil, photo: Photo? = nil) {
        self.anime = anime; self.photo = photo
        self.model = model; self.variant = variant; self.input = input; self.output = output
        self.format = format; self.quality = quality; self.scale = scale; self.seed = seed
        self.colourFix = colourFix; self.region = region; self.tile = tile; self.weights = weights; self.hone = hone
    }

    // MARK: - Resolution of optional fields (validation guarantees these are legal)

    public var resolvedVariant: String { variant ?? "3b" }
    public var resolvedQuality: Double { quality ?? 0.92 }
    public var resolvedColourFix: Bool { colourFix ?? true }
    public var tileSize: Int { tile?.size ?? 0 }

    /// The `ImageFormat` the protocol `format` string maps to (validated first).
    public var imageFormat: ImageFormat {
        switch format {
        case "png": return .png
        case "tiff16": return .tiff16
        case "jpeg": return .jpeg(quality: resolvedQuality)
        case "jp2": return .jpeg2000(quality: resolvedQuality)
        default: return .heic(quality: resolvedQuality)   // "heic", validated
        }
    }

    /// Source-region tile in SOURCE pixels (nil -> whole image), or nil when the request has none.
    public var regionTile: Tile? {
        region.map { Tile(x: $0.x, y: $0.y, w: $0.w, h: $0.h) }
    }
}

/// A validation failure carrying the protocol `code` (`bad_request` | `missing_weights`).
public struct EngineRequestError: Error, CustomStringConvertible, Equatable {
    public let code: String
    public let message: String
    public init(code: String, message: String) { self.code = code; self.message = message }
    public var description: String { "[\(code)] \(message)" }
}

public extension ModelRequest {
    /// Hone parameter ranges (see `EngineRequest.Hone`); a `bad_request` names the field.
    func validateHone(_ h: Hone) throws {
        func bad(_ m: String) -> EngineRequestError { EngineRequestError(code: "bad_request", message: m) }
        if let net = h.net, !Hone.nets.contains(net) { throw bad("hone.net '\(net)' is not \(Hone.nets.joined(separator: " or "))") }
        let mode = h.mode ?? "auto"
        guard ["auto", "relative", "manual"].contains(mode) else {
            throw bad("hone.mode '\(mode)' is not auto, relative or manual")
        }
        for (name, v) in [("noise", h.noise), ("details", h.details), ("sharpen", h.sharpen)] {
            if let v, !(v.isFinite && (-1...1).contains(v)) { throw bad("hone.\(name) must be within -1...1 (got \(v))") }
        }
        if let g = h.grain, !(g.isFinite && g >= 0) { throw bad("hone.grain must be >= 0 (got \(g))") }
        if let g = h.grainSize, !(g.isFinite && g >= 0) { throw bad("hone.grainSize must be >= 0 (got \(g))") }
        if let r = h.recover, !(r.isFinite && (0...1).contains(r)) { throw bad("hone.recover must be within 0...1 (got \(r))") }
    }

    /// Output-pixel tile overlap of the model (DRCT 64 and VOSR 128 output px; SeedVR2 128).
    var tileOverlap: Int { model == "drct" ? DRCTImageRunner.tileOverlap : VOSRImageRunner.tileOverlap }

    /// Per-stage validation (called by `EngineRequest.validate` for every stage, before any weight loading).
    func validate() throws {
        func bad(_ m: String) -> EngineRequestError { EngineRequestError(code: "bad_request", message: m) }
        var scaleSet: [Int]
        switch model {
        case "seedvr2":
            guard ["3b", "7b", "7b_sharp"].contains(resolvedVariant) else {
                throw bad("variant '\(resolvedVariant)' is not 3b, 7b or 7b_sharp")
            }
            scaleSet = [1, 2, 3, 4]
        case "drct": scaleSet = [2, 4]
        case "vosr": scaleSet = [1, 2, 4]
        case "hone": scaleSet = [1, 2, 4]
        case "anime": scaleSet = [1, 2, 3, 4]
        case "photo": scaleSet = [2, 4]
        default:
            throw bad("unknown model '\(model)' (seedvr2, drct, vosr, hone, anime, photo)")
        }
        guard scaleSet.contains(scale) else {
            throw bad("scale \(scale) is not supported by \(model) (\(scaleSet.map(String.init).joined(separator: ", ")))")
        }
        if model != "drct" && model != "hone" && model != "anime" && model != "photo" && seed == nil { throw bad("seed is required for \(model)") }
        if hone != nil && model != "hone" { throw bad("the hone object is only for model hone (got \(model))") }
        if anime != nil && model != "anime" { throw bad("the anime object is only for model anime (got \(model))") }
        if photo != nil && model != "photo" { throw bad("the photo object is only for model photo (got \(model))") }
        if model == "photo" {
            guard let p = photo else { throw bad("the photo object (family, netScale) is required for model photo") }
            guard PhotoImageRunner.families.contains(p.family) else { throw bad("photo.family '\(p.family)' is not \(PhotoImageRunner.families.joined(separator: ", "))") }
            guard p.netScale == 4 else { throw bad("photo.netScale must be 4 (got \(p.netScale))") }
            guard tileSize == 0 else { throw bad("tile.size is not used by photo (each family tiles as its reference does); send 0 or omit it") }
        }
        if model == "anime" {
            guard let a = anime else { throw bad("the anime object (family, netScale) is required for model anime") }
            guard AnimeModel.families.contains(a.family) else { throw bad("anime.family '\(a.family)' is not \(AnimeModel.families.joined(separator: ", "))") }
            guard [2, 3, 4].contains(a.netScale) else { throw bad("anime.netScale must be 2, 3 or 4 (got \(a.netScale))") }
            if a.family == "rrdb" && a.netScale != 4 { throw bad("anime.netScale must be 4 for family rrdb (got \(a.netScale))") }
            if a.family == "compact" && a.netScale == 3 { throw bad("anime.netScale 3 exists only for family cugan") }
            if let act = a.act, !["relu", "leakyrelu"].contains(act) { throw bad("anime.act must be relu or leakyrelu (got \(act))") }
            if let m = a.tileMode, !(0...32).contains(m) || a.family != "cugan" { throw bad("anime.tileMode is for family cugan and within 0...32 (got \(m))") }
            guard tileSize == 0 else { throw bad("tile.size is not used by anime (each family tiles its network itself); send 0 or omit it") }
        }
        if model == "hone" {
            if let h = hone { try validateHone(h) }
            guard tileSize == 0 else { throw bad("tile.size is not used by hone (hone tiles its network itself: 320 px for the compact net, the DRCT tile plan for drct); send 0 or omit it") }
        }
        guard ["png", "tiff16", "jpeg", "heic", "jp2"].contains(format) else {
            throw bad("format '\(format)' is not png, tiff16, jpeg, heic or jp2")
        }
        if let q = quality, !(0...1).contains(q) {
            throw bad("quality must be within 0...1 (got \(q))")
        }
        if let reg = region, reg.w <= 0 || reg.h <= 0 {
            throw bad("region w/h must be > 0 (got \(reg.w)x\(reg.h))")
        }
        if model == "drct" || model == "vosr", tileSize != 0, tileSize <= tileOverlap {
            throw bad("tile.size must be 0 or greater than the tile overlap (\(tileOverlap)); got \(tileSize)")
        }
        var paths: [(String, String)] = [("input", input), ("output", output)]
        for (n, v) in weights.required(for: model, honeNet: hone?.net) {
            guard let v else { throw bad("weights.\(n) is required for \(model)") }
            paths.append(("weights.\(n)", v))
        }
        if model == "seedvr2" {
            guard let b = weights.bits, [4, 6, 8].contains(b) else { throw bad("weights.bits (4, 6 or 8) is required for seedvr2") }
            guard let g = weights.groupSize, g > 0 else { throw bad("weights.groupSize is required for seedvr2") }
            _ = (b, g)
        }
        for (name, p) in paths {
            guard (p as NSString).isAbsolutePath else {
                throw bad("\(name) must be an absolute path (got '\(p)')")
            }
        }
        guard FileManager.default.fileExists(atPath: input) else {
            throw bad("input file not found: \(input)")
        }
        // The store verified every blob's SHA-256 at install; the engine only checks that the files exist.
        for (name, p) in paths.dropFirst(2) {
            guard FileManager.default.fileExists(atPath: p) else {
                throw EngineRequestError(code: "missing_weights", message: "\(name) not found: \(p)")
            }
        }
    }

    /// Output size in pixels: source size x scale, exactly; region output = region size x scale.
    /// Mirrors `SeedVR2ImageRunner` (region clamped to the source, then scaled).
    func outputSize(sourceWidth: Int, sourceHeight: Int) throws -> (width: Int, height: Int) {
        let rect = try SeedVR2ImageRunner.clampedRegionRect(width: sourceWidth, height: sourceHeight,
                                                            region: regionTile)
        return (rect.w * scale, rect.h * scale)
    }

    /// Tile plan for this request, in the model's tile space: SeedVR2/VOSR output pixels, DRCT the
    /// x4 network output (a x2 request is box-downscaled after the x4 tiles are blended).
    func tilePlan(sourceWidth: Int, sourceHeight: Int) throws -> [Tile] {
        let rect = try SeedVR2ImageRunner.clampedRegionRect(width: sourceWidth, height: sourceHeight,
                                                            region: regionTile)
        switch model {
        case "drct":
            return try DRCTImageRunner.tilePlan(outW: rect.w * 4, outH: rect.h * 4, tileSize: tileSize)
        case "hone":
            return try HoneImageRunner.tilePlan(srcW: rect.w, srcH: rect.h, net: hone?.net)
        case "anime":
            return AnimeImageRunner.tilePlan(request: self, srcW: rect.w, srcH: rect.h)
        case "photo":
            return PhotoImageRunner.tilePlan(request: self, srcW: rect.w, srcH: rect.h)
        case "vosr":
            return try VOSRImageRunner.tilePlan(outW: rect.w * scale, outH: rect.h * scale, tileSize: tileSize)
        default:
            return try SeedVR2ImageRunner.tilePlan(outW: rect.w * scale, outH: rect.h * scale, tileSize: tileSize)
        }
    }
}

/// Bridge from a validated `ModelRequest` to the image runner request. Weight URLs come from the
/// request only (the engine never guesses paths).
public extension ModelRequest {
    func seedVR2Request(inputURL: URL, outputURL: URL) -> SeedVR2ImageRequest {
        SeedVR2ImageRequest(model: resolvedVariant,
                            input: inputURL, output: outputURL,
                            format: imageFormat,
                            scale: scale, seed: seed ?? 0,
                            colourFix: resolvedColourFix,
                            region: regionTile, tileSize: tileSize,
                            dit: URL(fileURLWithPath: weights.dit ?? ""),
                            vae: URL(fileURLWithPath: weights.vae ?? ""),
                            textPos: URL(fileURLWithPath: weights.textPos ?? ""),
                            bits: weights.bits ?? 0, groupSize: weights.groupSize ?? 0)
    }
}
// MARK: - The chain request

/// The PROTOCOL `request` object (`src/engine/IMAGE-PROTOCOL.md`): one source picture through a chain of 1 ... 4 stages.
/// Defaults when a field is absent: `format` "png", `quality` 0.92, per stage as `ModelRequest` (`variant` "3b", `colourFix` true,
/// `tile` {"size": 0}) and `mix` 1.
public struct EngineRequest: Codable, Sendable, Equatable {
    public typealias Weights = ModelRequest.Weights
    public typealias Hone = ModelRequest.Hone
    public typealias Anime = ModelRequest.Anime
    public typealias Photo = ModelRequest.Photo
    public typealias Region = ModelRequest.Region
    public typealias TileSpec = ModelRequest.TileSpec

    /// One stage: today's per-model fields plus `mix`.
    public struct Stage: Codable, Sendable, Equatable {
        public var model: String
        public var variant: String?
        public var scale: Int
        public var seed: UInt64?
        public var colourFix: Bool?
        public var tile: TileSpec?
        public var hone: Hone?
        public var anime: Anime?
        public var photo: Photo?
        public var weights: Weights
        /// 0...1, default 1 (the stage's output only). Absent or 1 on stage 1.
        public var mix: Double?

        public init(model: String, variant: String? = nil, scale: Int, seed: UInt64? = nil, colourFix: Bool? = nil,
                    tile: TileSpec? = nil, hone: Hone? = nil, anime: Anime? = nil, photo: Photo? = nil, weights: Weights, mix: Double? = nil) {
            self.model = model; self.variant = variant; self.scale = scale; self.seed = seed; self.colourFix = colourFix
            self.tile = tile; self.hone = hone; self.anime = anime; self.photo = photo; self.weights = weights; self.mix = mix
        }
        public var resolvedMix: Double { mix ?? 1 }
        /// The seed `done.seeds` reports: only seedvr2 and vosr use one.
        public var reportedSeed: UInt64? { model == "seedvr2" || model == "vosr" ? seed : nil }
    }

    public static let maxStages = 4

    public var input: String
    public var output: String
    public var format: String
    public var quality: Double?
    /// Source pixels; applies to stage 1 only.
    public var region: Region?
    /// Directory for `stage-<k>.tif` (16-bit TIFF, k = 1 ... n-1).
    public var keepStages: String?
    public var stages: [Stage]

    public init(input: String, output: String, format: String, quality: Double? = nil, region: Region? = nil,
                keepStages: String? = nil, stages: [Stage]) {
        self.input = input; self.output = output; self.format = format; self.quality = quality
        self.region = region; self.keepStages = keepStages; self.stages = stages
    }

    /// The output file's format (validated first).
    public var imageFormat: ImageFormat { flatRequest(for: stages[0]).imageFormat }

    private func flatRequest(for s: Stage, region: Region? = nil) -> ModelRequest {
        ModelRequest(model: s.model, variant: s.variant, input: input, output: output, format: format, quality: quality,
                     scale: s.scale, seed: s.seed, colourFix: s.colourFix, region: region, tile: s.tile,
                     weights: s.weights, hone: s.hone, anime: s.anime, photo: s.photo)
    }

    /// The flat request the runner of stage `index` (0-based) takes. Only stage 1 carries the region.
    public func modelRequest(forStage index: Int) -> ModelRequest {
        flatRequest(for: stages[index], region: index == 0 ? region : nil)
    }

    /// Geometry of one stage: the size it reads, the size it writes and its tile count (in the model's tile space).
    public struct StagePlan: Sendable, Equatable {
        public var inputWidth: Int, inputHeight: Int
        public var width: Int, height: Int
        public var tiles: Int
    }

    /// The whole chain's geometry: `width`/`height` = the FINAL size (source or region x product of the scales).
    public struct ChainPlan: Sendable, Equatable {
        public var stages: [StagePlan]
        public var width: Int { stages.last?.width ?? 0 }
        public var height: Int { stages.last?.height ?? 0 }
        public var totalTiles: Int { stages.reduce(0) { $0 + $1.tiles } }
    }

    /// Plan from the source picture's size (no weights touched). Throws for a region that is empty after clamping.
    public func plan(sourceWidth: Int, sourceHeight: Int) throws -> ChainPlan {
        var out: [StagePlan] = []
        var w = sourceWidth, h = sourceHeight
        for k in stages.indices {
            let m = modelRequest(forStage: k)
            let (ow, oh) = try m.outputSize(sourceWidth: w, sourceHeight: h)
            let tiles = try m.tilePlan(sourceWidth: w, sourceHeight: h).count
            let rect = try SeedVR2ImageRunner.clampedRegionRect(width: w, height: h, region: m.regionTile)
            out.append(StagePlan(inputWidth: rect.w, inputHeight: rect.h, width: ow, height: oh, tiles: tiles))
            w = ow; h = oh
        }
        return ChainPlan(stages: out)
    }
}

public extension EngineRequest {
    /// Parse + validate one PROTOCOL request object. Validation happens BEFORE any weight loading.
    ///
    /// `bad_request`: bad JSON/shape, 0 or more than 4 stages, `mix` outside 0...1 or on stage 1, a non-absolute `keepStages`, every
    /// per-stage rule of `ModelRequest.validate` (named `stages[k]: ...`), format, quality, region, missing input file, non-absolute paths.
    /// `missing_weights`: any weight path of any stage does not exist on disk.
    static func parse(_ json: Data) throws -> EngineRequest {
        let r: EngineRequest
        do {
            r = try JSONDecoder().decode(EngineRequest.self, from: json)
        } catch {
            throw EngineRequestError(code: "bad_request", message: "invalid request JSON: \(error)")
        }
        try r.validate()
        return r
    }

    func validate() throws {
        func bad(_ m: String) -> EngineRequestError { EngineRequestError(code: "bad_request", message: m) }
        guard (1...Self.maxStages).contains(stages.count) else {
            throw bad("stages must hold 1 to \(Self.maxStages) entries (got \(stages.count))")
        }
        for (k, s) in stages.enumerated() {
            let m = s.resolvedMix
            guard m.isFinite, (0...1).contains(m) else { throw bad("stages[\(k + 1)]: mix must be within 0...1 (got \(m))") }
            if k == 0, m != 1 { throw bad("stages[1]: mix must be absent or 1 on the first stage (got \(m))") }
        }
        if let dir = keepStages, !(dir as NSString).isAbsolutePath { throw bad("keepStages must be an absolute path (got '\(dir)')") }
        // global fields first (as the single-model request did), then every stage with its own rules
        for k in stages.indices {
            do {
                try modelRequest(forStage: k).validate()
            } catch let e as EngineRequestError {
                throw EngineRequestError(code: e.code, message: "stages[\(k + 1)]: \(e.message)")
            }
        }
    }
}
