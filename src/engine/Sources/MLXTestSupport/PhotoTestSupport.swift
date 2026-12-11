import Foundation
import MLX
import XCTest

/// Weights and goldens of the photo upscalers (DRCT-L RealWebPhoto, DAT-2, HAT-L, SwinIR-L).
/// Weights: `$QU_WEIGHTS/photo/<model>/model.safetensors` (default $QUANTUM_DEV_DATA/QU/weights), written by tools/photo_convert.py.
/// Goldens: `$QU_GOLDENS/photo/<model>/<case>.safetensors` (default $QUANTUM_DEV_DATA/QU/goldens), written by tools/goldens/photo_capture.py
/// from the official reference code in fp32 on CPU; tensors are NHWC float32.
public enum PhotoFiles {
    public static var weightsRoot: String { ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QU/weights" }
    public static var goldensRoot: String { ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens" }

    public static func weights(_ model: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(weightsRoot)/photo/\(model)/model.safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path),
                          "photo weights missing: \(u.path) (set QU_WEIGHTS; make them with tools/photo_convert.py \(model))")
        return u
    }

    public static func golden(_ model: String, _ caseName: String) throws -> [String: MLXArray] {
        let u = URL(fileURLWithPath: "\(goldensRoot)/photo/\(model)/\(caseName).safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path),
                          "photo golden missing: \(u.path) (set QU_GOLDENS; make it with tools/goldens/photo_capture.py \(model))")
        return try loadArrays(url: u)
    }

    public static func meta(_ model: String) throws -> [String: Any] {
        let u = URL(fileURLWithPath: "\(goldensRoot)/photo/\(model)/meta.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "photo golden missing: \(u.path) (set QU_GOLDENS)")
        return try JSONSerialization.jsonObject(with: Data(contentsOf: u)) as! [String: Any]
    }
}

/// max |a - b| relative to max |b| (the reference's own scale), and the absolute maximum.
public struct PhotoError: CustomStringConvertible {
    public let rel: Double, maxAbs: Double
    public var description: String { String(format: "rel %.3g (abs %.3g)", rel, maxAbs) }

    public static func of(_ a: MLXArray, _ b: MLXArray) -> PhotoError {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let d = abs(a.asType(.float32) - b.asType(.float32)).max()
        let scale = abs(b.asType(.float32)).max()
        eval(d, scale)
        let dv = Double(d.item(Float.self)), sv = Double(scale.item(Float.self))
        return PhotoError(rel: dv / max(sv, 1e-30), maxAbs: dv)
    }
}

/// The fp32 acceptance rule of the photo parity tests (the rule of the anime lot, `AnimeParity.verdict`).
/// A tensor passes at max |port - official| / max |official| <= 1e-5. A tensor above that (deep activations of a long network, where the
/// summation order of two fp32 implementations moves results) passes only by one of two measured criteria, applied the same way to every net:
///  (1) float64 sensitivity: the OFFICIAL network was also run in float64; the port passes if its distance to the exact value is
///      <= max(1e-5, 1.25 x the official fp32 run's own distance to the exact value);
///  (2) a measured noise floor of the tensor: the port's weights are nudged by +-`opNoise` relative (a nudge of the size MLX's own fp32
///      convolutions show against float64, 4e-7 ... 1e-6, see `ConvolutionNoiseTests`) and the tensor must be within 2 x the change this causes.
/// No other tolerance exists.
public enum PhotoParity {
    public static let bound = 1e-5
    public static let opNoise: Float = 1e-6

    public static func verdict(port: MLXArray, official: MLXArray, exact: MLXArray?, noiseFloor: Double? = nil) -> (rel: Double, ok: Bool, note: String) {
        let e = PhotoError.of(port, official)
        if e.rel <= bound { return (e.rel, true, "") }
        var note = ""
        if let exact {
            let portToExact = PhotoError.of(port, exact).rel, officialToExact = PhotoError.of(official, exact).rel
            note = String(format: "fp64 sensitivity: port %.3g, official fp32 %.3g", portToExact, officialToExact)
            if portToExact <= max(bound, 1.25 * officialToExact) { return (e.rel, true, note) }
        }
        if let floor = noiseFloor, e.rel <= 2 * floor {
            return (e.rel, true, note + String(format: "; within 2 x the weight-nudge noise floor %.3g of this tensor", floor))
        }
        return (e.rel, false, note.isEmpty ? "above \(bound) and no float64 run for this tensor" : note)
    }

    /// The checkpoint with every floating tensor not named by `skip` multiplied by (1 +- opNoise) (as float32), the sign a fixed pseudo-random function
    /// of the element index (deterministic). `skip` names buffers (masks, index tables) that are not weights.
    public static func perturbed(_ tensors: [String: MLXArray], skip: (String) -> Bool) -> [String: MLXArray] {
        var out = tensors
        for (n, (k, a)) in tensors.sorted(by: { $0.key < $1.key }).enumerated() where !skip(k) && (a.dtype == .float32 || a.dtype == .float16) {
            let idx = MLXArray(0 ..< a.size).asType(.float32) + Float(n) * 7919
            let sign = which(sin(idx * 12.9898) .> 0, MLXArray(Float(1)), MLXArray(Float(-1)))
            out[k] = a.asType(.float32) * (1 + opNoise * sign.reshaped(a.shape))
        }
        return out
    }

    /// Floors (relative change of each tap under the nudge) of two traces.
    public static func floors(_ base: [String: MLXArray], _ nudged: [String: MLXArray]) -> [String: Double] {
        var f: [String: Double] = [:]
        for (k, a) in base { if let b = nudged[k], a.shape == b.shape { f[k] = PhotoError.of(b, a).rel } }
        return f
    }
}
