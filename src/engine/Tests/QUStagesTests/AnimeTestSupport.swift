import Foundation
import MLX
import MLXTestSupport
import SeedVR2MLX
import XCTest

/// Weights and goldens of the dedicated anime upscalers.
/// Weights: `$QU_WEIGHTS/anime/<model>/model.safetensors` (default `$QUANTUM_DEV_DATA/QU/weights`), written by tools/anime_convert.py.
/// Goldens: `$QU_GOLDENS/anime/<model>/<case>.safetensors` (default `$QUANTUM_DEV_DATA/QU/goldens`), written by tools/goldens/anime_capture.py
/// from the official reference code in fp32 on CPU; tensors are NHWC float32.
enum AnimeFiles {
    static var weightsRoot: String { ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? DevData.path("QU/weights") }

    static func weights(_ model: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(weightsRoot)/anime/\(model)/model.safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path),
                          "anime weights missing: \(u.path) (set QU_WEIGHTS; make them with tools/anime_convert.py \(model))")
        return u
    }

    static func golden(_ model: String, _ caseName: String) throws -> [String: MLXArray] {
        let u = URL(fileURLWithPath: "\(Goldens.root)/anime/\(model)/\(caseName).safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path),
                          "anime golden missing: \(u.path) (set QU_GOLDENS; make it with tools/goldens/anime_capture.py \(model))")
        return try loadSafetensors(u)
    }

    static func meta(_ model: String) throws -> [String: Any] {
        let u = URL(fileURLWithPath: "\(Goldens.root)/anime/\(model)/meta.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "anime golden missing: \(u.path) (set QU_GOLDENS)")
        return try JSONSerialization.jsonObject(with: Data(contentsOf: u)) as! [String: Any]
    }
}

/// max |a - b| relative to max |b| (the reference's own scale), and the absolute maximum.
struct RelError: CustomStringConvertible {
    let rel: Double, maxAbs: Double
    var description: String { String(format: "rel %.3g (abs %.3g)", rel, maxAbs) }

    static func of(_ a: MLXArray, _ b: MLXArray) -> RelError {
        precondition(a.shape == b.shape, "shape \(a.shape) vs \(b.shape)")
        let d = abs(a.asType(.float32) - b.asType(.float32)).max()
        let scale = abs(b.asType(.float32)).max()
        eval(d, scale)
        let dv = Double(d.item(Float.self)), sv = Double(scale.item(Float.self))
        return RelError(rel: dv / max(sv, 1e-30), maxAbs: dv)
    }
}

/// The fp32 acceptance rule shared by the anime parity tests.
enum AnimeParity {
    /// A tensor passes at max |port - official| / max |official| <= 1e-5. A tensor above that (deep activations of a long network,
    /// where the summation order of two fp32 implementations moves results, and the official fp32 run is itself that far from the
    /// exact value) passes only if the float64 run of the official network says the PORT is no less accurate than the official fp32
    /// run: port-to-exact <= max(1e-5, 1.25 x official-to-exact). A test may also pass a measured `noiseFloor` of the tensor (its change
    /// under a one-ulp relative perturbation of the input, see `RealCUGANParityTests`): a tensor within 2 x that floor differs from the
    /// official run by less than fp32 rounding noise can move it. No other tolerance exists.
    static let bound = 1e-5
    /// The relative error of one MLX fp32 convolution against float64 (max over the output / max |output|), measured by
    /// `ConvolutionNoiseTests` at 4e-7 ... 1e-6: the size of the perturbation that stands for "fp32 rounding noise in every layer".
    static let opNoise = 1e-6

    static func verdict(port: MLXArray, official: MLXArray, exact: MLXArray?, noiseFloor: Double? = nil) -> (rel: Double, ok: Bool, note: String) {
        let e = RelError.of(port, official)
        if e.rel <= bound { return (e.rel, true, "") }
        if let floor = noiseFloor, e.rel <= 2 * floor { return (e.rel, true, String(format: "within 2 x the fp32 noise floor %.3g of this tensor", floor)) }
        guard let exact else { return (e.rel, false, "above \(bound) and no float64 run for this case") }
        let portToExact = RelError.of(port, exact).rel, officialToExact = RelError.of(official, exact).rel
        let ok = portToExact <= max(bound, 1.25 * officialToExact)
        return (e.rel, ok, String(format: "fp64 sensitivity: port %.3g, official fp32 %.3g", portToExact, officialToExact))
    }
}
