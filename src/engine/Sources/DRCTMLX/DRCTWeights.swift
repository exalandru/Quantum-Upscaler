import Foundation
import MLX
import func SeedVR2MLX.loadSafetensors

public enum DRCTWeightError: Error, CustomStringConvertible {
    case missing(String)
    case unused([String])
    case shape(key: String, expected: [Int], got: [Int])
    case inconsistent(String)

    public var description: String {
        switch self {
        case .missing(let k): return "weight key missing in checkpoint: \(k)"
        case .unused(let ks): return "\(ks.count) checkpoint keys not consumed by the model, first: \(ks.prefix(5))"
        case .shape(let k, let e, let g): return "shape mismatch for \(k): expected \(e), got \(g)"
        case .inconsistent(let m): return "checkpoint inconsistent with the reference: \(m)"
        }
    }
}

/// Checkpoint as name -> array; every consumer `take`s its keys exactly once, `finish()` fails on leftovers.
public final class DRCTWeights {
    public let tensors: [String: MLXArray]
    private var used = Set<String>()

    public init(tensors: [String: MLXArray]) { self.tensors = tensors }
    public convenience init(safetensors url: URL) throws { try self.init(tensors: loadSafetensors(url)) }

    public var keys: [String] { tensors.keys.sorted() }
    public private(set) var consumed: [String] = []

    func take(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
        guard let a = tensors[key] else { throw DRCTWeightError.missing(key) }
        if used.contains(key) { throw DRCTWeightError.inconsistent("key consumed twice: \(key)") }
        if let s = shape, a.shape != s { throw DRCTWeightError.shape(key: key, expected: s, got: a.shape) }
        used.insert(key)
        consumed.append(key)
        return a
    }

    func finish() throws {
        let left = tensors.keys.filter { !used.contains($0) }.sorted()
        if !left.isEmpty { throw DRCTWeightError.unused(left) }
    }
}
