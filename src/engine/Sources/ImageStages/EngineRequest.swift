import Foundation
import Imaging
import SeedVR2MLX

/// The PROTOCOL `request` object (`src/engine/PROTOCOL.md`), all fields, Codable.
///
/// Defaults when a field is absent: `variant` "3b" (seedvr2 only), `format` "png",
/// `quality` 0.92, `colourFix` true, `region` nil, `tile` {"size": 0}.
/// `weights` holds absolute file paths only (see `Weights`); the engine never guesses.
public struct EngineRequest: Codable, Sendable, Equatable {
    /// The weight FILES of the model, one field per logical path of its published layout (QuantumStore blob URLs, which have
    /// no extension; the engine never opens a folder or a sibling manifest). All absolute paths.
    ///  - seedvr2: `dit`, `vae`, `textPos` + the DiT quantisation `bits` (4 | 6 | 8) and `groupSize` (from the job, as for video)
    ///  - drct:    `model`                                           (`model/model.safetensors`)
    ///  - vosr:    `dit`, `ditArgs`, `vae`, `vaeConfig`, `dino`      (`dit/dit.safetensors`, `dit/args.json`, `vae/vae.safetensors`,
    ///                                                                 `vae/vae-config.json`, `dino/dino.safetensors`)
    ///  - hone:    `model` (realesr-general-x4v3, `model/model.safetensors`) and `wdn` (realesr-general-wdn-x4v3, same logical path)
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
        public func required(for model: String) -> [(name: String, path: String?)] {
            switch model {
            case "seedvr2": return [("dit", dit), ("vae", vae), ("textPos", textPos)]
            case "drct": return [("model", self.model)]
            case "hone": return [("model", self.model), ("wdn", wdn)]
            default: return [("dit", dit), ("ditArgs", ditArgs), ("vae", vae), ("vaeConfig", vaeConfig), ("dino", dino)]
            }
        }
    }

    /// The Hone parameters of a `hone` request: the video Hone stage's job params under camelCase names. Absent object = mode
    /// "auto"; absent numbers take the video Hone stage's defaults (recover 0.2, grainSize 1, others 0). Ranges (validated): noise, details, sharpen in -1...1; grain, grainSize >= 0;
    /// recover in 0...1. `mode` "auto" takes the estimates of the picture, "relative" adds the numbers to them, "manual" uses them.
    public struct Hone: Codable, Sendable, Equatable {
        public var mode: String?
        public var noise: Double?
        public var details: Double?
        public var sharpen: Double?
        public var grain: Double?
        public var grainSize: Double?
        public var recover: Double?
        public init(mode: String? = nil, noise: Double? = nil, details: Double? = nil, sharpen: Double? = nil,
                    grain: Double? = nil, grainSize: Double? = nil, recover: Double? = nil) {
            self.mode = mode; self.noise = noise; self.details = details; self.sharpen = sharpen
            self.grain = grain; self.grainSize = grainSize; self.recover = recover
        }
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

    public init(model: String, variant: String?, input: String, output: String, format: String,
                quality: Double?, scale: Int, seed: UInt64?, colourFix: Bool?,
                region: Region?, tile: TileSpec?, weights: Weights, hone: Hone? = nil) {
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

public extension EngineRequest {
    /// Parse + validate one PROTOCOL request object. Validation happens BEFORE any weight loading.
    ///
    /// `bad_request`: bad JSON/shape, unknown model, `drct`/`vosr` ("model not available in this
    /// build"), missing input file, scale not in 1...4, variant not in 3b/7b/7b_sharp, format not
    /// in png/tiff16/jpeg/heic/jp2, quality outside 0...1, region w or h <= 0, non-absolute paths.
    /// `missing_weights`: any weight path does not exist on disk.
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

    /// Hone parameter ranges (see `EngineRequest.Hone`); a `bad_request` names the field.
    func validateHone(_ h: Hone) throws {
        func bad(_ m: String) -> EngineRequestError { EngineRequestError(code: "bad_request", message: m) }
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
        default:
            throw bad("unknown model '\(model)' (seedvr2, drct, vosr, hone)")
        }
        guard scaleSet.contains(scale) else {
            throw bad("scale \(scale) is not supported by \(model) (\(scaleSet.map(String.init).joined(separator: ", ")))")
        }
        if model != "drct" && model != "hone" && seed == nil { throw bad("seed is required for \(model)") }
        if hone != nil && model != "hone" { throw bad("the hone object is only for model hone (got \(model))") }
        if model == "hone" {
            if let h = hone { try validateHone(h) }
            guard tileSize == 0 else { throw bad("tile.size is not used by hone (hone tiles its network at a fixed 320 px); send 0 or omit it") }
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
        for (n, v) in weights.required(for: model) {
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
            return HoneImageRunner.tilePlan(srcW: rect.w, srcH: rect.h)
        case "vosr":
            return try VOSRImageRunner.tilePlan(outW: rect.w * scale, outH: rect.h * scale, tileSize: tileSize)
        default:
            return try SeedVR2ImageRunner.tilePlan(outW: rect.w * scale, outH: rect.h * scale, tileSize: tileSize)
        }
    }
}

/// Bridge from a validated `EngineRequest` to the B1c runner request. Weight URLs come from the
/// request only (the engine never guesses paths).
public extension EngineRequest {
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