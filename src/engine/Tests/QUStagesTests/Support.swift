import Foundation
import MLXTestSupport
import XCTest
import MLX
@testable import QUStages

enum Goldens {
    static let root = ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens"

    static func url(_ folder: String, _ file: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(root)/\(folder)/\(file)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "golden missing: \(u.path) (the goldens are frozen and cannot be regenerated: restore $QUANTUM_DEV_DATA/QU/goldens)")
        return u
    }

    static func npy(_ folder: String, _ file: String) throws -> NPYArray { try NPYArray.load(try url(folder, file)) }

    /// The reference's recorded stream summary of a golden case: the case's one dictionary with a `streams` array (found structurally,
    /// because the golden's key still carries the name of the retired tool the goldens were captured with).
    static func streamSummary(_ caseEntry: [String: Any]) -> [String: Any]? {
        caseEntry.values.compactMap { $0 as? [String: Any] }.first { $0["streams"] is [[String: Any]] }
    }

    static func meta(_ folder: String) throws -> [String: Any] {
        let d = try Data(contentsOf: try url(folder, "meta.json"))
        return try JSONSerialization.jsonObject(with: d) as! [String: Any]
    }
}

/// Hone weights for the tests: the two files the store publishes (`realesr-general-x4v3` and `realesr-general-wdn-x4v3`, variant
/// native, logical path `model/model.safetensors`), named by `$QU_HONE_WEIGHTS` and `$QU_HONE_WEIGHTS_WDN` when set; otherwise
/// resolved from the dev store (`DevStore`: `$QP_STORE_ROOT`, else ~/Library/Application Support/com.exalandru.common). Skips when neither has them.
enum HoneWeights {
    /// sha256 of the published blobs (catalogue release 2).
    static let pinned = ["general": "d1ce1d2f490d4c37c061a06336e47cfd487696618a5420506e45f1daa9f0198d",
                         "wdn": "9d5d7051dd021e050a927b343c0cd670d4b056a6588e129f3bc347516079b746"]
    static func installed() throws -> (general: URL, wdn: URL) {
        let env = ProcessInfo.processInfo.environment
        func named(_ key: String, _ modelId: String) -> URL? {
            if let p = env[key], FileManager.default.fileExists(atPath: p) { return URL(fileURLWithPath: p) }
            return DevStore.file(modelId: modelId, variant: "native", logicalPath: "model/model.safetensors")
        }
        guard let g = named("QU_HONE_WEIGHTS", "realesr-general-x4v3"),
              let w = named("QU_HONE_WEIGHTS_WDN", "realesr-general-wdn-x4v3") else {
            throw XCTSkip("Hone weights not installed in the dev store \(DevStore.root.path): install realesr-general-x4v3 and realesr-general-wdn-x4v3 (variant native), or name the two files with QU_HONE_WEIGHTS / QU_HONE_WEIGHTS_WDN")
        }
        return (g, w)
    }
}

/// PSNR (peak 1.0) and max abs error between two equally sized arrays of 0..1 values (uint16 is divided by 65535).
struct Metric: CustomStringConvertible {
    let psnr: Double, maxAbs: Double
    var description: String { String(format: "PSNR %.2f dB, max abs %.3g", psnr, maxAbs) }

    static func of(_ a: [Double], _ b: [Double]) -> Metric {
        precondition(a.count == b.count, "size mismatch \(a.count) vs \(b.count)")
        var se = 0.0, mx = 0.0
        for i in 0 ..< a.count { let d = a[i] - b[i]; se += d * d; mx = max(mx, abs(d)) }
        let mse = se / Double(max(a.count, 1))
        return Metric(psnr: mse == 0 ? .infinity : 10 * log10(1 / mse), maxAbs: mx)
    }

    /// On the GPU (float32 differences, mean of squares accumulated by MLX): for the large image goldens.
    static func of(_ a: MLXArray, _ b: MLXArray) -> Metric {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let d = a.asType(.float32) - b.asType(.float32)
        let mse = (d * d).mean(), mx = abs(d).max()
        eval(mse, mx)
        let m = Double(mse.item(Float.self))
        return Metric(psnr: m == 0 ? .infinity : 10 * log10(1 / m), maxAbs: Double(mx.item(Float.self)))
    }
}

extension NPYArray {
    /// 0..1 float32 MLX array (uint16 divided by 65535).
    var unit: MLXArray { kind == .u16 ? mlx().asType(.float32) / Float(65535) : mlx().asType(.float32) }
}

/// rgb48le frames -> 0..1 float32 [T, H, W, 3].
func unitFrames(_ frames: [Data], height: Int, width: Int) -> MLXArray {
    var all = Data()
    for f in frames { all.append(f) }
    let u: MLXArray = all.withUnsafeBytes { MLXArray($0.bindMemory(to: UInt16.self), [frames.count, height, width, 3]) }
    return u.asType(.float32) / Float(65535)
}

extension Metric {
}

/// Parity table lines (grep "[parity]" in the test log for the report).
func report(_ name: String, _ m: Metric, _ threshold: String) {
    print("[parity] \(name): \(m) (threshold \(threshold))")
}
