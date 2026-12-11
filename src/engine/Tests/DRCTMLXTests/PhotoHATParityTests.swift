import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import DRCTMLX

/// HAT-L 4xNomos8kHAT-L otf (CC-BY-4.0; HAT architecture Apache-2.0) against goldens captured from the official XPixelGroup/HAT code
/// (fp32, CPU; tools/goldens/photo_capture.py): stage tensors of three whole-picture fixtures (53 x 37 takes the official reflect padding to a
/// multiple of 16), the official `tile_process` on a 150 x 120 picture (tile 64, pad 32), and the float64 sensitivity runs. fp16 is the
/// production path.
final class HATParityTests: MLXTestCase {
    static let model = "hat-l-nomos8k-otf"
    static let fixtures = ["fix1_lynx", "fix2_jpeg", "fix3_night"]
    static let stages = ["padded_input", "conv_first", "patch_embed"] + (0 ..< 12).map { String(format: "rhag%02d", $0) }
        + (0 ..< 6).flatMap { ["rhag00_b\($0)", "rhag00_b\($0)_cab"] } + ["rhag00_oca", "rhag00_conv", "norm", "after_body", "before_upsample", "upsample"]

    /// fp16 production path against the fp32 port, max abs on the clamped 0...1 output (measured worst 0.004993 on fix3_night; the bound is 1.25 x that).
    static let fp16Bound: Double = 1.25 * 0.004994

    func net(_ dtype: DType) throws -> HAT { try HAT(safetensors: try PhotoFiles.weights(Self.model), dtype: dtype) }

    func testKeyTableIsConsumedExactly() throws {
        let file = try PhotoFiles.weights(Self.model)
        let store = try DRCTWeights(safetensors: file)
        _ = try HAT(weights: store, dtype: .float16)           // throws on a missing / unused / mis-shaped key or a buffer that differs from the reference construction
        XCTAssertEqual(store.consumed.count, 1710)
        XCTAssertEqual(Set(store.consumed).count, 1710, "a key was consumed twice")
        XCTAssertEqual(store.consumed.sorted(), try DRCTPaths.headerKeys(file))
    }

    func testUnusedAndMissingKeysFail() throws {
        var t = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t["layers.0.bogus"] = MLXArray(0)
        XCTAssertThrowsError(try HAT(weights: DRCTWeights(tensors: t)))
        var t2 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t2["norm.bias"] = nil
        XCTAssertThrowsError(try HAT(weights: DRCTWeights(tensors: t2)))
        var t3 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t3["relative_position_index_OCA"] = t3["relative_position_index_OCA"]! + 1
        XCTAssertThrowsError(try HAT(weights: DRCTWeights(tensors: t3)), "an index that differs from the reference construction must be refused")
    }

    /// Buffers are not weights: the weight nudge of the noise-floor criterion leaves them alone.
    static func isBuffer(_ k: String) -> Bool { k.contains("relative_position_index") }

    func testFP32PerStageAndOutput() throws {
        let port = try net(.float32)
        let nudged = try HAT(weights: DRCTWeights(tensors: PhotoParity.perturbed(try loadArrays(url: try PhotoFiles.weights(Self.model)), skip: Self.isBuffer)))
        for name in Self.fixtures {
            let g = try PhotoFiles.golden(Self.model, name)
            let exact = try PhotoFiles.golden(Self.model, "f64_\(name)")
            var base: [String: MLXArray] = [:], moved: [String: MLXArray] = [:]
            _ = nudged.upscale4x(g["in"]!) { key, a in moved[key] = a }
            var worst = 0.0, seen = Set<String>()
            var failures: [String] = [], notes: [String] = []
            let out = port.upscale4x(g["in"]!) { key, a in
                guard let ref = g[key] else { return }
                seen.insert(key); base[key] = a
                let v = PhotoParity.verdict(port: a, official: ref, exact: exact[key], noiseFloor: moved[key].map { PhotoError.of($0, a).rel })
                worst = max(worst, v.rel)
                if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
            }
            XCTAssertEqual(seen, Set(Self.stages), "\(name): traced stages")
            XCTAssertEqual(out.shape, g["out"]!.shape)
            let e = PhotoError.of(out, g["out"]!)
            let ov = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
            print("[parity] \(Self.model) \(name): fp32 \(seen.count) taps worst rel \(worst), output \(e)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
            if !ov.note.isEmpty { print("[parity] \(name) output: \(ov.note)") }
            XCTAssertTrue(failures.isEmpty, "\(name): \(failures.prefix(6))")
            XCTAssertTrue(ov.ok, "\(name) output rel \(ov.rel) \(ov.note)")
        }
    }

    /// The reference's `tile_process` (HATModel; tile 64, pad 32 on a 150 x 120 picture), composed by `OfficialTiling.tileProcess` over the port.
    func testOfficialTileProcessComposition() throws {
        let port = try net(.float32)
        let g = try PhotoFiles.golden(Self.model, "tiled")
        let exact = try PhotoFiles.golden(Self.model, "f64_tiled")
        let cases = try PhotoFiles.meta(Self.model)["cases"] as! [[String: Any]]
        let t = cases.first { ($0["case"] as? String) == "tiled" }!
        let count = TileCount()
        let out = try OfficialTiling.tileProcess(g["in"]!, window: 16, size: t["tile_size"] as! Int, pad: t["tile_pad"] as! Int, net: { port.upscale4x($0) }) { done, total in
            count.done = done; count.total = total
        }
        XCTAssertEqual(count.total, OfficialTiling.tileProcessCount(height: 120, width: 150, window: 16, size: 64))
        let v = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
        print("[parity] \(Self.model) tile_process: output \(PhotoError.of(out, g["out"]!)) \(v.note)")
        XCTAssertTrue(v.ok, "tiled rel \(v.rel) \(v.note)")
        print("[parity] tile_process vs whole picture, golden: \(PhotoError.of(g["out"]!, g["out_whole"]!))")
    }

    func testFP16AgainstFP32() throws {
        let p32 = try net(.float32), p16 = try net(.float16)
        var worst = 0.0
        for name in Self.fixtures {
            let g = try PhotoFiles.golden(Self.model, name)
            let a = clip(p16.upscale4x(g["in"]!), min: 0, max: 1), b = clip(p32.upscale4x(g["in"]!), min: 0, max: 1)
            let e = PhotoError.of(a, b)
            print("[parity] \(Self.model) \(name): fp16 vs fp32 port \(e)")
            worst = max(worst, e.maxAbs)
        }
        print("[parity] \(Self.model): fp16 worst max abs \(worst); pinned bound \(Self.fp16Bound)")
        XCTAssertLessThanOrEqual(worst, Self.fp16Bound)
    }
}
