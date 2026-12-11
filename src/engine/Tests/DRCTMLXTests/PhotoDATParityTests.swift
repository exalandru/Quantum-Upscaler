import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import DRCTMLX

/// DAT-2 4xRealWebPhoto v4 (CC-BY-4.0; DAT architecture Apache-2.0) against goldens captured from the official zhengchen1999/DAT code
/// (fp32, CPU; tools/goldens/photo_capture.py): stage tensors of three whole-picture fixtures (64 x 48 and 53 x 37 both take the
/// reference's zero padding of q / k / v to a multiple of 32 inside the spatial attention), the official `use_chop` partitions on a picture
/// larger than 200 px, and the float64 sensitivity runs. fp16 is the production path.
final class TileCount: @unchecked Sendable { var done = 0, total = 0 }

final class DATParityTests: MLXTestCase {
    static let model = "dat2-realwebphoto-v4"
    static let fixtures = ["fix1_lynx", "fix2_jpeg", "fix3_night"]
    static let stages = ["conv_first", "before_rg"] + (0 ..< 6).map { String(format: "rg%02d", $0) }
        + (0 ..< 6).flatMap { ["rg00_b\($0)", "rg00_b\($0)_attn", "rg00_b\($0)_ffn"] } + ["norm", "after_body", "before_upsample", "upsample"]

    /// fp16 production path against the fp32 port, max abs on the clamped 0...1 output (measured worst 0.020478 on fix1_lynx; the bound is 1.25 x that).
    static let fp16Bound: Double = 1.25 * 0.02048

    func net(_ dtype: DType) throws -> DAT { try DAT(safetensors: try PhotoFiles.weights(Self.model), dtype: dtype) }

    func testKeyTableIsConsumedExactly() throws {
        let file = try PhotoFiles.weights(Self.model)
        let store = try DRCTWeights(safetensors: file)
        _ = try DAT(weights: store, dtype: .float16)           // throws on a missing / unused / mis-shaped key or a buffer that differs from the reference construction
        XCTAssertEqual(store.consumed.count, 2008)
        XCTAssertEqual(Set(store.consumed).count, 2008, "a key was consumed twice")
        XCTAssertEqual(store.consumed.sorted(), try DRCTPaths.headerKeys(file))
    }

    func testUnusedAndMissingKeysFail() throws {
        var t = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t["layers.0.bogus"] = MLXArray(0)
        XCTAssertThrowsError(try DAT(weights: DRCTWeights(tensors: t)))
        var t2 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t2["norm.bias"] = nil
        XCTAssertThrowsError(try DAT(weights: DRCTWeights(tensors: t2)))
        var t3 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t3["layers.0.blocks.2.attn.attn_mask_0"] = t3["layers.0.blocks.2.attn.attn_mask_0"]! * 0.5
        XCTAssertThrowsError(try DAT(weights: DRCTWeights(tensors: t3)), "a mask that differs from the reference construction must be refused")
    }

    /// Buffers are not weights: the weight nudge of the noise-floor criterion leaves them alone.
    static func isBuffer(_ k: String) -> Bool { k.contains("attn_mask") || k.contains("relative_position_index") || k.contains("rpe_biases") }

    func testFP32PerStageAndOutput() throws {
        let port = try net(.float32)
        let nudged = try DAT(weights: DRCTWeights(tensors: PhotoParity.perturbed(try loadArrays(url: try PhotoFiles.weights(Self.model)), skip: Self.isBuffer)))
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

    /// The reference's `use_chop` on a 250 x 222 picture (2 x 2 partitions with a 16 px shave), composed by `OfficialTiling.chop` over the
    /// port, against the official output; and the chop output against the whole-picture run (their difference is the reference's own).
    func testOfficialChopComposition() throws {
        let port = try net(.float32)
        let g = try PhotoFiles.golden(Self.model, "tiled")
        let exact = try PhotoFiles.golden(Self.model, "f64_tiled")
        let count = TileCount()
        let out = try OfficialTiling.chop(g["in"]!, net: { port.upscale4x($0) }) { done, total in count.done = done; count.total = total }
        XCTAssertEqual(count.total, OfficialTiling.chopCount(height: 222, width: 250))
        XCTAssertEqual(count.total, 4)
        XCTAssertEqual(out.shape, g["out"]!.shape)
        let v = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
        print("[parity] \(Self.model) use_chop: output \(PhotoError.of(out, g["out"]!)) \(v.note)")
        XCTAssertTrue(v.ok, "chop rel \(v.rel) \(v.note)")
        let whole = port.upscale4x(g["in"]!)
        XCTAssertTrue(PhotoParity.verdict(port: whole, official: g["out_whole"]!, exact: nil, noiseFloor: nil).rel < 1e-4)
        print("[parity] use_chop vs whole picture, golden: \(PhotoError.of(g["out"]!, g["out_whole"]!)); port: \(PhotoError.of(out, whole))")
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
