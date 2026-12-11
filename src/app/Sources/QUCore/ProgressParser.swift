import Foundation

/// One line of the engine's stdout JSON protocol.
public enum EngineEvent: Equatable, Sendable {
    case progress(phase: String, done: Int, total: Int, file: String?)
    case estimates(values: [String: Double])
    case done(frames: Int, width: Int, height: Int, seconds: Double, peakGB: Double, estimates: [String: Double]?)
    case error(message: String)
    /// Peak memory the engine has seen so far (GB).
    case memory(peakGB: Double)
    /// Image engine: the chain is planned (`started`): stage count, tiles per stage, final size.
    case imageStarted(stages: Int, stageTiles: [Int], width: Int, height: Int)
    /// Image engine: tile `tile` of `tiles` of stage `stage` (1-based). `phase` is `encode|dit|decode|model|dino`, or `load-<what>` while the
    /// stage's weights load (tile 0).
    case imageProgress(stage: Int, tile: Int, tiles: Int, phase: String)
    case imageDone(ImageDone)
}

/// The image engine's `done` event.
public struct ImageDone: Equatable, Sendable {
    public var width: Int, height: Int
    public var seconds: Double, peakGB: Double
    /// One entry per stage: the seed of a seedvr2 / vosr stage, nil for drct / hone.
    public var seeds: [UInt64?]
    /// The `stage-<k>.tif` files written (only with `keepStages`).
    public var stageOutputs: [String]
    /// One entry per stage: Hone's auto values, nil for the other models.
    public var stageEstimates: [[String: Double]?]
    public init(width: Int, height: Int, seconds: Double, peakGB: Double, seeds: [UInt64?] = [], stageOutputs: [String] = [], stageEstimates: [[String: Double]?] = []) {
        self.width = width; self.height = height; self.seconds = seconds; self.peakGB = peakGB
        self.seeds = seeds; self.stageOutputs = stageOutputs; self.stageEstimates = stageEstimates
    }
}

public enum ProgressParser {
    /// Parses one stdout line; returns nil for anything that is not a protocol event (library noise, blank lines).
    public static func parse(_ line: String) -> EngineEvent? {
        guard line.hasPrefix("{"), let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let kind = obj["event"] as? String else { return nil }
        func int(_ k: String) -> Int? { (obj[k] as? NSNumber)?.intValue }
        func dbl(_ k: String) -> Double? { (obj[k] as? NSNumber)?.doubleValue }
        func dict(_ v: Any?) -> [String: Double]? {
            guard let d = v as? [String: Any] else { return nil }
            return d.compactMapValues { ($0 as? NSNumber)?.doubleValue }
        }
        switch kind {
        case "progress":
            guard let phase = obj["phase"] as? String, let d = int("done"), let t = int("total") else { return nil }
            return .progress(phase: phase, done: d, total: t, file: obj["file"] as? String)
        case "estimates":
            return .estimates(values: dict(obj["auto"]) ?? [:])
        case "done":
            guard let f = int("frames"), let w = int("width"), let h = int("height") else { return nil }
            return .done(frames: f, width: w, height: h, seconds: dbl("seconds") ?? 0, peakGB: dbl("peak_gb") ?? 0, estimates: dict(obj["estimates"]))
        case "memory":
            guard let g = dbl("peak_gb") else { return nil }
            return .memory(peakGB: g)
        case "error":
            return .error(message: obj["message"] as? String ?? "unknown error")
        default:
            return nil
        }
    }

    /// Weighted share of the stage a phase occupies, from measured SeedVR2 timings (encode 22 %, DiT 23 %, decode 54 %).
    static let seedWeights: [(String, Double)] = [("download", 0), ("decode", 0.01), ("vae_encode", 0.21), ("dit", 0.22), ("vae_decode", 0.46), ("encode", 0.02), ("stabilise", 0.08), ("stab_encode", 0)]
    static let animeWeights: [(String, Double)] = [("download", 0), ("enhance", 0.97), ("encode", 0.03)]
    static let honeWeights: [(String, Double)] = [("download", 0), ("analyze", 0.03), ("enhance", 0.95), ("encode", 0.02)]

    /// Fraction 0..1 of a whole stage given the current phase progress.
    public static func stageFraction(kind: StageKind, phase: String, done: Int, total: Int) -> Double {
        let weights = kind == .seedvr2 ? seedWeights : kind == .anime ? animeWeights : honeWeights
        var acc = 0.0
        for (name, w) in weights {
            if name == phase { return min(1, acc + w * (total > 0 ? Double(done) / Double(total) : 0)) }
            acc += w
        }
        return acc
    }
}
