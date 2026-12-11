import Foundation

// The still-image protocol of `qu-engine image` (src/engine/IMAGE-PROTOCOL.md): the request the queue writes for
// `image --run <request.json>` and the preview renderer sends over `image --serve`, and the event lines it answers with.

/// The protocol's `request` object. Field names exactly as on the wire (camelCase); nil optionals are omitted.
public struct ImageEngineRequest: Codable, Equatable, Sendable {
    /// Absolute weight FILE paths chosen by the app (store blobs); the engine never guesses.
    public struct Weights: Codable, Equatable, Sendable {
        public var dit: String?, vae: String?, textPos: String?, model: String?, wdn: String?
        public var ditArgs: String?, vaeConfig: String?, dino: String?
        public var bits: Int?, groupSize: Int?
        public init(dit: String? = nil, vae: String? = nil, textPos: String? = nil, model: String? = nil, wdn: String? = nil,
                    ditArgs: String? = nil, vaeConfig: String? = nil, dino: String? = nil, bits: Int? = nil, groupSize: Int? = nil) {
            self.dit = dit; self.vae = vae; self.textPos = textPos; self.model = model; self.wdn = wdn
            self.ditArgs = ditArgs; self.vaeConfig = vaeConfig; self.dino = dino; self.bits = bits; self.groupSize = groupSize
        }
    }
    public struct Tile: Codable, Equatable, Sendable {
        public var size: Int
        public init(size: Int) { self.size = size }
    }
    /// Hone's parameters (`hone` object of a Hone stage).
    public struct Hone: Codable, Equatable, Sendable {
        /// `"drct"` for the Fine and Clean source networks; absent for compact (the request is then the one before the field existed).
        public var net: String?
        public var mode: String
        public var noise: Double, details: Double, sharpen: Double, grain: Double, grainSize: Double, recover: Double
        public init(_ p: HoneParams, net: HoneNet = .compact) {
            self.net = net.wire
            mode = p.mode.rawValue; noise = p.noise; details = p.details; sharpen = p.sharpen
            grain = p.grain; grainSize = p.grainSize; recover = p.recover
        }
    }

    /// The converted anime nets: `family` compact | rrdb | cugan and the checkpoint's own scale (`anime` object of an `anime` stage).
    public struct Anime: Codable, Equatable, Sendable {
        public var family: String
        public var netScale: Int
    }
    /// DAT / HAT / SwinIR: `family` dat | hat | swinir, `netScale` 4 (`photo` object of a `photo` stage).
    public struct Photo: Codable, Equatable, Sendable {
        public var family: String
        public var netScale: Int
    }

    /// One stage of the chain (`stages[k]`).
    public struct Stage: Codable, Equatable, Sendable {
        public var model: String
        /// SeedVR2 only: 3b | 7b | 7b_sharp.
        public var variant: String?
        public var scale: Int
        /// Concrete, for SeedVR2 and VOSR.
        public var seed: UInt64?
        public var colourFix: Bool?
        public var tile: Tile?
        public var weights: Weights
        public var hone: Hone?
        public var anime: Anime?
        public var photo: Photo?
        /// Omitted for the first stage and at 1.
        public var mix: Double?
    }

    public var input: String
    public var output: String
    public var format: String
    public var quality: Double?
    public var region: ImageRegion?
    /// Directory the engine writes `stage-<k>.tif` (k = 1 … n−1) to; omitted for a single stage.
    public var keepStages: String?
    public var stages: [Stage]

    /// The request of one image job: the ENABLED stages (bypassed ones are left out). `seeds` are index-aligned with `settings.stages`,
    /// `weights` with the enabled stages (`JobLease.imageWeights(for:needs:textPos:)`). The first enabled stage never carries a Mix.
    public static func make(settings s: ImageJobSettings, input: URL, output: URL, seeds: [UInt64], region: ImageRegion?, weights: [Weights],
                            keepStages: URL? = nil, format: ImageOutputFormat? = nil) -> ImageEngineRequest {
        let fmt = format ?? s.format
        let enabled = s.enabledStages
        precondition(weights.count == enabled.count, "one weights object per enabled stage")
        let stages: [Stage] = enabled.enumerated().map { k, e in
            let st = e.stage
            let spec = st.netID.flatMap { NetCatalogue.spec($0) }
            var anime: Anime?, photo: Photo?
            if st.model.wireModel == "anime", let sp = spec, case .anime(let f) = sp.route { anime = Anime(family: f, netScale: sp.netScale) }
            if st.model.wireModel == "photo", let sp = spec, case .photo(let f) = sp.route { photo = Photo(family: f, netScale: sp.netScale) }
            return Stage(model: st.model.wireModel,
                         variant: st.model == .seedvr2 ? st.seedModel.rawValue : nil,
                         scale: st.validScale,
                         seed: st.model.usesSeed ? (e.index < seeds.count ? seeds[e.index] : st.seed) : nil,
                         colourFix: st.model.hasColourFix ? st.colourFix : nil,
                         tile: st.model == .hone ? nil : Tile(size: st.tileSize),
                         weights: weights[k],
                         hone: st.model == .hone ? Hone(st.hone, net: st.honeNet) : nil,
                         anime: anime, photo: photo,
                         mix: k > 0 && st.mix < 1 ? st.mix : nil)
        }
        return ImageEngineRequest(input: input.path, output: output.path, format: fmt.rawValue, quality: fmt.takesQuality ? s.quality : nil,
                                  region: region, keepStages: enabled.count > 1 ? keepStages?.path : nil, stages: stages)
    }

    public func encoded() throws -> Data {
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try e.encode(self)
    }
}

extension JobLease {
    /// The `weights` object of a stage, from the files under this lease. `precision` is the SeedVR2 precision that was leased.
    func imageWeights(for stage: ImageStageSettings, precision: SeedPrecision, textPos: URL) throws -> ImageEngineRequest.Weights {
        switch stage.model {
        case .seedvr2:
            let f = try seedvr2(stage.seedModel, precision)
            return .init(dit: f.dit.path, vae: f.vae.path, textPos: textPos.path, bits: f.bits, groupSize: f.groupSize)
        case .vosr:
            let f = try vosr()
            return .init(dit: f.dit.path, vae: f.vae.path, ditArgs: f.ditArgs.path, vaeConfig: f.vaeConfig.path, dino: f.dino.path)
        case .hone where stage.honeNet == .compact:
            let f = try hone()
            return .init(model: f.weights.path, wdn: f.wdn.path)
        case .hone, .drct:
            // DRCT-L: RealWebPhoto is a converted net, Nomos2 is the original published model. Hone's drct net reads the same files, `model` only.
            let realWeb = stage.model == .drct ? stage.drctWeights == .realWebPhoto : stage.honeNet == .fine
            return .init(model: try (realWeb ? net(DRCTWeights.realWebPhotoID) : drct()).path)
        default:
            guard let id = stage.netID else { throw ModelSourceError.notInstalled(stage.model.title) }
            return .init(model: try net(id).path)
        }
    }

    /// The weights of every enabled stage (same order); `needs` come from `ImageJobSettings.needs(installed:)` and carry the SeedVR2 precision.
    func imageWeights(for settings: ImageJobSettings, needs: [ModelNeed], textPos: URL) throws -> [ImageEngineRequest.Weights] {
        try zip(settings.enabledStages, needs).map { e, need in
            var precision = SeedPrecision.q8
            if case .seedvr2(_, let p) = need { precision = p }
            return try imageWeights(for: e.stage, precision: precision, textPos: textPos)
        }
    }
}

/// The image engine's event lines, mapped onto `EngineEvent` so `EngineProcess` and `MLXServer` carry them unchanged:
/// `started` → `imageStarted`, `loading` / `progress` → `imageProgress` (stage k, tile t of n; loading is tile 0 with phase `load-<what>`), `done` → `imageDone`.
public enum ImageProtocol {
    public static func parse(_ line: String) -> EngineEvent? {
        guard line.hasPrefix("{"), let data = line.data(using: .utf8),
              let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let kind = o["event"] as? String else { return nil }
        func int(_ k: String) -> Int? { (o[k] as? NSNumber)?.intValue }
        func dbl(_ k: String) -> Double? { (o[k] as? NSNumber)?.doubleValue }
        switch kind {
        case "started":
            let tiles = (o["stageTiles"] as? [NSNumber])?.map(\.intValue) ?? [max(1, int("tiles") ?? 1)]
            return .imageStarted(stages: int("stages") ?? tiles.count, stageTiles: tiles, width: int("width") ?? 0, height: int("height") ?? 0)
        case "loading":
            return .imageProgress(stage: int("stage") ?? 1, tile: 0, tiles: 1, phase: "load-\(o["what"] as? String ?? "model")")
        case "progress":
            guard let t = int("tile"), let n = int("tiles") else { return nil }
            return .imageProgress(stage: int("stage") ?? 1, tile: t, tiles: max(1, n), phase: o["phase"] as? String ?? "tile")
        case "done":
            guard let w = int("width"), let h = int("height") else { return nil }
            func estimates(_ v: Any?) -> [String: Double]? { (v as? [String: Any])?.compactMapValues { ($0 as? NSNumber)?.doubleValue } }
            return .imageDone(ImageDone(
                width: w, height: h, seconds: dbl("seconds") ?? 0, peakGB: dbl("peakGB") ?? 0,
                seeds: (o["seeds"] as? [Any])?.map { ($0 as? NSNumber)?.uint64Value } ?? [],
                stageOutputs: o["stageOutputs"] as? [String] ?? [],
                stageEstimates: (o["stageEstimates"] as? [Any])?.map { estimates($0) } ?? (estimates(o["estimates"]).map { [$0] } ?? [])))
        case "error":
            return .error(message: o["message"] as? String ?? "unknown error")
        default:
            return nil
        }
    }

    /// `image --serve`: the request object travels inline (read from the request file), cancel names the request id.
    public static let serverDialect = MLXServer.Dialect(
        runCommand: { id, file in
            let obj = (try? Data(contentsOf: file)).flatMap { try? JSONSerialization.jsonObject(with: $0) } ?? [String: Any]()
            return ["cmd": "run", "id": id, "request": obj]
        },
        cancelCommand: { id in ["cmd": "cancel", "id": id ?? ""] },
        parse: ImageProtocol.parse)

    /// Arguments after the engine executable: one request file (`--run`) or the persistent server (`--serve`).
    public static func runArguments(request: URL) -> [String] { ["image", "--run", request.path] }
    public static let serveArguments = ["image", "--serve"]
}
