import Foundation

/// `stage_job.json` as written by the app (the stage job contract shared by every stage):
/// `{"stage":"seedvr2","input":path,"output":path,"params":{...},"range":{"start":n,"count":n}}`.
/// Weights in `params`: `precision` ("q8" | "q6" | "q4"), `bits` (4 | 6 | 8) and `group_size` (the DiT's quantisation, from the model's
/// manifest), `dit`, `vae`, `text_pos` (file paths).
public struct StageJob: Equatable, Sendable {
    public var stage: String
    public var input: String
    public var output: String
    public var model: String
    public var outputSpec: String
    public var softness: Double
    public var colour: String
    public var seed: Int
    public var batch: String
    public var precision: String
    /// DiT quantisation: bits per weight and affine group size (both from the job; the engine reads no manifest).
    public var bits: Int?
    public var groupSize: Int?
    public var ditPath: String?
    public var vaePath: String?
    public var textPosPath: String?
    public var rangeStart: Int
    public var rangeCount: Int

    public static func parse(_ data: Data) throws -> StageJob {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw EngineError("stage job is not a JSON object") }
        guard let stage = obj["stage"] as? String else { throw EngineError("stage job: missing \"stage\"") }
        guard let input = obj["input"] as? String, let output = obj["output"] as? String else { throw EngineError("stage job: missing \"input\"/\"output\"") }
        let p = (obj["params"] as? [String: Any]) ?? [:]
        func num(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }
        let range = (obj["range"] as? [String: Any]) ?? [:]
        // "batch" is "auto" | "whole" | "<n>" (a number is accepted too)
        let batch: String
        if let s = p["batch"] as? String { batch = s } else if let n = p["batch"] as? NSNumber { batch = n.stringValue } else { batch = "auto" }
        let spec: String
        if let s = p["output"] as? String { spec = s } else if let n = p["output"] as? NSNumber { spec = n.stringValue } else { spec = "x4" }
        return StageJob(stage: stage, input: input, output: output, model: (p["model"] as? String) ?? "7b_sharp", outputSpec: spec,
                        softness: num(p["softness"]) ?? 0, colour: (p["color"] as? String) ?? "lab", seed: Int(num(p["seed"]) ?? 42),
                        batch: batch, precision: (p["precision"] as? String) ?? "q8", bits: num(p["bits"]).map { Int($0) },
                        groupSize: num(p["group_size"]).map { Int($0) },
                        ditPath: p["dit"] as? String, vaePath: p["vae"] as? String, textPosPath: p["text_pos"] as? String,
                        rangeStart: Int(num(range["start"]) ?? 0), rangeCount: Int(num(range["count"]) ?? 0))
    }

    public static func load(_ path: String) throws -> StageJob {
        guard let d = FileManager.default.contents(atPath: path) else { throw EngineError("cannot read \(path)") }
        return try parse(d)
    }
}

/// The weight files of a SeedVR2 run, named explicitly by the app in the job's params (`dit`, `vae`, `text_pos`):
/// the quantised DiT, the VAE and the positive text embedding (bundled with the app). DiT and VAE are plain safetensors files whose
/// location the engine does not interpret (the app resolves them through the model store).
public struct SeedWeights: Sendable, Equatable {
    public let dit: URL
    public let vae: URL
    public let textPos: URL

    public init(dit: URL, vae: URL, textPos: URL) { self.dit = dit; self.vae = vae; self.textPos = textPos }

    public static func resolve(job: StageJob) throws -> SeedWeights {
        guard let d = job.ditPath, let v = job.vaePath, let t = job.textPosPath else {
            throw EngineError("seedvr2 job: params \"dit\", \"vae\" and \"text_pos\" (weight file paths) are required")
        }
        return SeedWeights(dit: URL(fileURLWithPath: d), vae: URL(fileURLWithPath: v), textPos: URL(fileURLWithPath: t))
    }

    /// The DiT quantisation the job names: bits in {4, 6, 8} and a positive group size.
    public static func quantisation(job: StageJob) throws -> (bits: Int, groupSize: Int) {
        guard let bits = job.bits, [4, 6, 8].contains(bits) else { throw EngineError("seedvr2 job: params \"bits\" (4, 6 or 8) is required") }
        guard let gs = job.groupSize, gs > 0 else { throw EngineError("seedvr2 job: params \"group_size\" is required") }
        return (bits, gs)
    }

    /// The weight files must exist. Their content is the app's concern: the store verified every blob's SHA-256 at install.
    public func checkExist() throws {
        for f in [dit, vae, textPos] {
            guard FileManager.default.fileExists(atPath: f.path) else { throw EngineError("SeedVR2 weights missing: \(f.path)") }
        }
    }
}
