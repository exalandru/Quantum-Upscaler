import Foundation

// The still-image protocol of `qvu-engine image` (src/engine/IMAGE-PROTOCOL.md): the request the queue writes for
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
    /// Hone's parameters (`hone` object of a Hone request).
    public struct Hone: Codable, Equatable, Sendable {
        public var mode: String
        public var noise: Double, details: Double, sharpen: Double, grain: Double, grainSize: Double, recover: Double
        public init(_ p: HoneParams) {
            mode = p.mode.rawValue; noise = p.noise; details = p.details; sharpen = p.sharpen
            grain = p.grain; grainSize = p.grainSize; recover = p.recover
        }
    }

    public var model: String
    /// SeedVR2 only: 3b | 7b | 7b_sharp.
    public var variant: String?
    public var input: String
    public var output: String
    public var format: String
    public var quality: Double?
    public var scale: Int
    /// Concrete, for SeedVR2 and VOSR.
    public var seed: UInt64?
    public var colourFix: Bool?
    public var region: ImageRegion?
    public var tile: Tile?
    public var weights: Weights
    public var hone: Hone?

    /// The request of one image job. `precision` is the SeedVR2 precision that runs; `weights` come from the job's lease (`JobLease.imageWeights`).
    public static func make(settings s: ImageJobSettings, input: URL, output: URL, seed: UInt64, region: ImageRegion?, weights: Weights,
                            format: ImageOutputFormat? = nil) -> ImageEngineRequest {
        let fmt = format ?? s.format
        return ImageEngineRequest(
            model: s.model.rawValue,
            variant: s.model == .seedvr2 ? s.seedModel.rawValue : nil,
            input: input.path, output: output.path, format: fmt.rawValue,
            quality: fmt.takesQuality ? s.quality : nil,
            scale: s.validScale,
            seed: s.model.usesSeed ? seed : nil,
            colourFix: s.model.hasColourFix ? s.colourFix : nil,
            region: region,
            tile: s.model == .hone ? nil : Tile(size: s.tileSize),
            weights: weights,
            hone: s.model == .hone ? Hone(s.hone) : nil)
    }

    public func encoded() throws -> Data {
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try e.encode(self)
    }
}

extension JobLease {
    /// The `weights` object of a request for `settings`, from the files under this lease. `precision` is the SeedVR2 precision that was leased.
    func imageWeights(for settings: ImageJobSettings, precision: SeedPrecision, textPos: URL) throws -> ImageEngineRequest.Weights {
        switch settings.model {
        case .seedvr2:
            let f = try seedvr2(settings.seedModel, precision)
            return .init(dit: f.dit.path, vae: f.vae.path, textPos: textPos.path, bits: f.bits, groupSize: f.groupSize)
        case .vosr:
            let f = try vosr()
            return .init(dit: f.dit.path, vae: f.vae.path, ditArgs: f.ditArgs.path, vaeConfig: f.vaeConfig.path, dino: f.dino.path)
        case .drct:
            return .init(model: try drct().path)
        case .hone:
            let f = try hone()
            return .init(model: f.weights.path, wdn: f.wdn.path)
        }
    }
}

/// The image engine's event lines, mapped onto `EngineEvent` so `EngineProcess` and `MLXServer` carry them unchanged:
/// `started` (tile count) and `loading` become `progress` events of phase `start` / `load-<what>`; `progress` keeps tile k of n as done/total.
public enum ImageProtocol {
    public static func parse(_ line: String) -> EngineEvent? {
        guard line.hasPrefix("{"), let data = line.data(using: .utf8),
              let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let kind = o["event"] as? String else { return nil }
        func int(_ k: String) -> Int? { (o[k] as? NSNumber)?.intValue }
        func dbl(_ k: String) -> Double? { (o[k] as? NSNumber)?.doubleValue }
        switch kind {
        case "started":
            return .progress(phase: "start", done: 0, total: max(1, int("tiles") ?? 1), file: nil)
        case "loading":
            return .progress(phase: "load-\(o["what"] as? String ?? "model")", done: 0, total: 1, file: nil)
        case "progress":
            guard let t = int("tile"), let n = int("tiles") else { return nil }
            return .progress(phase: o["phase"] as? String ?? "tile", done: t, total: max(1, n), file: nil)
        case "done":
            guard let w = int("width"), let h = int("height") else { return nil }
            return .done(frames: 1, width: w, height: h, seconds: dbl("seconds") ?? 0, peakGB: dbl("peakGB") ?? 0,
                         estimates: (o["estimates"] as? [String: Any])?.compactMapValues { ($0 as? NSNumber)?.doubleValue })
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
