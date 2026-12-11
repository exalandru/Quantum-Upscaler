import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import DRCTMLX

/// SwinIR-L real-world GAN (Apache-2.0) against goldens captured from the official JingyunLiang/SwinIR code (fp32, CPU;
/// tools/goldens/photo_capture.py): the inference block of `main_test_swinir.py` (mirrored padding by a whole window, then `test()`) on
/// three whole-picture fixtures, the file's own `--tile 64 --tile_overlap 32` run on a 150 x 120 picture, and the float64 sensitivity
/// runs. fp16 is the production path. The window attention is the `SwinBlock` of the DRCT port (shared with HAT).
final class SwinIRParityTests: MLXTestCase {
    static let model = "swinir-l-real-gan-x4"
    static let fixtures = ["fix1_lynx", "fix2_jpeg", "fix3_night"]
    static let stages = ["padded_input", "conv_first", "patch_embed"] + (0 ..< 9).map { String(format: "rstb%02d", $0) }
        + (0 ..< 6).map { "rstb00_b\($0)" } + ["rstb00_conv", "norm", "conv_after_body", "before_upsample", "conv_up1", "conv_up2", "conv_hr", "conv_last"]

    /// fp16 production path against the fp32 port, max abs on the clamped 0...1 output (measured worst 0.009651 on fix1_lynx; the bound is 1.25 x that).
    static let fp16Bound: Double = 1.25 * 0.009651

    func net(_ dtype: DType) throws -> SwinIR { try SwinIR(safetensors: try PhotoFiles.weights(Self.model), dtype: dtype) }

    /// Buffers are not weights: the weight nudge of the noise-floor criterion leaves them alone.
    static func isBuffer(_ k: String) -> Bool { k.contains("attn_mask") || k.contains("relative_position_index") }

    func testKeyTableIsConsumedExactly() throws {
        let file = try PhotoFiles.weights(Self.model)
        let store = try DRCTWeights(safetensors: file)
        _ = try SwinIR(weights: store, dtype: .float16)       // throws on a missing / unused / mis-shaped key or a buffer that differs from the reference construction
        XCTAssertEqual(store.consumed.count, 859)
        XCTAssertEqual(Set(store.consumed).count, 859, "a key was consumed twice")
        XCTAssertEqual(store.consumed.sorted(), try DRCTPaths.headerKeys(file))
    }

    func testUnusedAndMissingKeysFail() throws {
        var t = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t["layers.0.bogus"] = MLXArray(0)
        XCTAssertThrowsError(try SwinIR(weights: DRCTWeights(tensors: t)))
        var t2 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t2["norm.bias"] = nil
        XCTAssertThrowsError(try SwinIR(weights: DRCTWeights(tensors: t2)))
        var t3 = try loadArrays(url: try PhotoFiles.weights(Self.model))
        t3["layers.0.residual_group.blocks.1.attn_mask"] = t3["layers.0.residual_group.blocks.1.attn_mask"]! * 0.5
        XCTAssertThrowsError(try SwinIR(weights: DRCTWeights(tensors: t3)), "a mask that differs from the reference construction must be refused")
    }

    func testFP32PerStageAndOutput() throws {
        let port = try net(.float32)
        let nudged = try SwinIR(weights: DRCTWeights(tensors: PhotoParity.perturbed(try loadArrays(url: try PhotoFiles.weights(Self.model)), skip: Self.isBuffer)))
        for name in Self.fixtures {
            let g = try PhotoFiles.golden(Self.model, name)
            let exact = try PhotoFiles.golden(Self.model, "f64_\(name)")
            var moved: [String: MLXArray] = [:]
            _ = nudged.upscale4x(try! DRCTGeometryProbe.mirrored(g["in"]!, window: 8)) { key, a in moved[key] = a }
            var worst = 0.0, seen = Set<String>()
            var failures: [String] = [], notes: [String] = []
            let tap: (String, MLXArray) -> Void = { key, a in
                guard let ref = g[key] else { return }
                seen.insert(key)
                if key == "padded_input" {
                    XCTAssertEqual(PhotoError.of(a, ref).maxAbs, 0, "\(name) padded input differs from the official mirrored padding")
                    return
                }
                let v = PhotoParity.verdict(port: a, official: ref, exact: exact[key], noiseFloor: moved[key].map { PhotoError.of($0, a).rel })
                worst = max(worst, v.rel)
                if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
            }
            // the official inference block: mirrored padding, the network on the whole padded picture, the crop
            let out = try OfficialTiling.swinIR(g["in"]!, window: 8, tile: nil, net: { port.upscale4x($0, trace: tap) })
            XCTAssertEqual(seen, Set(Self.stages), "\(name): traced stages")
            XCTAssertEqual(out.shape, g["out"]!.shape)
            let e = PhotoError.of(out, g["out"]!)
            let ov = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
            print("[parity] \(Self.model) \(name): fp32 \(seen.count - 1) taps worst rel \(worst), output \(e)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
            if !ov.note.isEmpty { print("[parity] \(name) output: \(ov.note)") }
            XCTAssertTrue(failures.isEmpty, "\(name): \(failures.prefix(6))")
            XCTAssertTrue(ov.ok, "\(name) output rel \(ov.rel) \(ov.note)")
        }
    }

    /// `main_test_swinir.py --tile 64 --tile_overlap 32` on the 150 x 120 picture, composed by `OfficialTiling.swinIR` over the port.
    func testOfficialOverlapTiles() throws {
        let port = try net(.float32)
        let g = try PhotoFiles.golden(Self.model, "tiled")
        let exact = try PhotoFiles.golden(Self.model, "f64_tiled")
        let cases = try PhotoFiles.meta(Self.model)["cases"] as! [[String: Any]]
        let t = cases.first { ($0["case"] as? String) == "tiled" }!
        let tile = t["tile_size"] as! Int, overlap = t["tile_overlap"] as! Int
        let count = TileCount()
        let out = try OfficialTiling.swinIR(g["in"]!, window: 8, tile: tile, overlap: overlap, net: { port.upscale4x($0) }) { done, total in
            count.done = done; count.total = total
        }
        let padded = OfficialTiling.swinIRPaddedSize(height: 120, width: 150, window: 8)
        XCTAssertEqual(count.total, OfficialTiling.swinIRTileCount(paddedHeight: padded.height, paddedWidth: padded.width, tile: tile, overlap: overlap))
        XCTAssertEqual(count.total, 12)
        let v = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
        print("[parity] \(Self.model) tile \(tile) overlap \(overlap) (\(count.total) tiles): output \(PhotoError.of(out, g["out"]!)) \(v.note)")
        XCTAssertTrue(v.ok, "tiled rel \(v.rel) \(v.note)")
        print("[parity] official tiles vs whole picture, golden: \(PhotoError.of(g["out"]!, g["out_whole"]!))")
    }

    func testTilingDecisions() {
        // the reference's tile origins and padding rules
        XCTAssertEqual(OfficialTiling.swinIROrigins(128, tile: 64, overlap: 32), [0, 32, 64])
        XCTAssertEqual(OfficialTiling.swinIROrigins(64, tile: 64, overlap: 32), [0])
        XCTAssertEqual(OfficialTiling.swinIRPaddedSize(height: 48, width: 64, window: 8).height, 56, "a multiple of the window gets one window more")
        XCTAssertEqual(OfficialTiling.swinIRPaddedSize(height: 37, width: 53, window: 8).width, 56)
        // the engine tiles a picture only when it is large and no side degenerates
        XCTAssertNil(OfficialTiling.swinIRTile(paddedHeight: 200, paddedWidth: 256, limit: 256, overlap: 32, window: 8))
        XCTAssertEqual(OfficialTiling.swinIRTile(paddedHeight: 600, paddedWidth: 800, limit: 256, overlap: 32, window: 8), 256)
        XCTAssertEqual(OfficialTiling.swinIRTile(paddedHeight: 100, paddedWidth: 800, limit: 256, overlap: 32, window: 8), 100)
        XCTAssertNil(OfficialTiling.swinIRTile(paddedHeight: 24, paddedWidth: 4000, limit: 256, overlap: 32, window: 8))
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

/// The mirrored padding of `main_test_swinir.py` as the tests need it for the nudged run (the production function pads inside `swinIR`).
enum DRCTGeometryProbe {
    static func mirrored(_ x: MLXArray, window: Int) throws -> MLXArray {
        var captured: MLXArray?
        _ = try OfficialTiling.swinIR(x, window: window, tile: nil, net: { captured = $0; return MLXArray.zeros([1, $0.dim(1) * 4, $0.dim(2) * 4, 3]) })
        return captured!
    }
}
