import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import DRCTMLX

/// DRCT-L 4xRealWebPhoto v4 (CC-BY-4.0; the same 1000 tensors and shapes as the Nomos2 checkpoint, so `DRCT` runs it as it is) against
/// goldens captured from the official ming053l/DRCT code (fp32, CPU; tools/goldens/photo_capture.py): the stage tensors of three
/// whole-picture fixtures (one odd-sized, which takes the official reflect padding), the official tile_process on a picture larger than
/// one tile, and the float64 sensitivity runs. fp16 is the production path.
final class DRCTRealWebPhotoParityTests: MLXTestCase {
    static let model = "drct-l-realwebphoto-v4"
    static let fixtures = ["fix1_lynx", "fix2_jpeg", "fix3_night"]
    static let stages = ["conv_first"] + (0 ..< 12).map { String(format: "rdg%02d", $0) } + (1 ... 5).map { "rdg00_swin\($0)" }
        + ["norm_unembed", "after_body", "before_upsample", "upsample"]

    /// fp16 production path against the fp32 port, max abs on the clamped 0...1 output (measured worst 0.017679 on fix1_lynx; the bound is 1.25 x that).
    static let fp16Bound: Double = 1.25 * 0.017679

    func net(_ dtype: DType) throws -> DRCT { try DRCT(safetensors: try PhotoFiles.weights(Self.model), dtype: dtype) }

    func testKeyTableIsTheNomos2Layout() throws {
        let file = try PhotoFiles.weights(Self.model)
        let store = try DRCTWeights(safetensors: file)
        _ = try DRCT(weights: store, dtype: .float16)            // throws on any missing / unused / mis-shaped key or buffer
        XCTAssertEqual(store.consumed.count, 1000)
        XCTAssertEqual(Set(store.consumed).count, 1000, "a key was consumed twice")
        XCTAssertEqual(store.consumed.sorted(), try DRCTPaths.headerKeys(file))
    }

    func testFP32PerStageAndOutput() throws {
        let port = try net(.float32)
        for name in Self.fixtures {
            let g = try PhotoFiles.golden(Self.model, name)
            let exact = try PhotoFiles.golden(Self.model, "f64_\(name)")
            var worst = 0.0, seen = Set<String>()
            var failures: [String] = [], notes: [String] = []
            let out = port.upscale4x(g["in"]!) { key, a in
                guard let ref = g[key] else { return }
                seen.insert(key)
                if key == "padded_input" {
                    XCTAssertEqual(PhotoError.of(a, ref).maxAbs, 0, "\(name) padded input differs from the official reflect padding")
                    return
                }
                let v = PhotoParity.verdict(port: a, official: ref, exact: exact[key])
                worst = max(worst, v.rel)
                if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
            }
            XCTAssertEqual(seen, Set(Self.stages + ["padded_input"]), "\(name): traced stages")
            XCTAssertEqual(out.shape, g["out"]!.shape)
            let e = PhotoError.of(out, g["out"]!)
            let ov = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
            print("[parity] \(Self.model) \(name): fp32 \(seen.count - 1) taps worst rel \(worst), output \(e)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
            if !ov.note.isEmpty { print("[parity] \(name) output: \(ov.note)") }
            XCTAssertTrue(failures.isEmpty, "\(name): \(failures.prefix(4))")
            XCTAssertTrue(ov.ok, "\(name) output rel \(ov.rel) \(ov.note)")
        }
    }

    func testOfficialTileProcessComposition() throws {
        let port = try net(.float32)
        let g = try PhotoFiles.golden(Self.model, "tiled")
        let exact = try PhotoFiles.golden(Self.model, "f64_tiled")
        let meta = try PhotoFiles.meta(Self.model)
        let cases = meta["cases"] as! [[String: Any]]
        let t = cases.first { ($0["case"] as? String) == "tiled" }!
        // `OfficialTiling.tileProcess` is the reference's tile_process (DRCT / HAT) the HAT runner calls; here it runs the DRCT port's tiles
        let out = try OfficialTiling.tileProcess(g["in"]!, window: 16, size: t["tile_size"] as! Int, pad: t["tile_pad"] as! Int) { port.upscale4x($0) }
        let v = PhotoParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
        print("[parity] \(Self.model) tiled (tile_process \(t["tile_size"]!)/\(t["tile_pad"]!)): output \(PhotoError.of(out, g["out"]!)) \(v.note)")
        XCTAssertTrue(v.ok, "tiled rel \(v.rel) \(v.note)")
        // the official tiled output differs from the whole-picture run by halo effects; the port reproduces both
        let whole = port.upscale4x(g["in"]!)
        XCTAssertTrue(PhotoParity.verdict(port: whole, official: g["out_whole"]!, exact: nil).ok)
        print("[parity] tile_process vs whole picture, golden: \(PhotoError.of(g["out"]!, g["out_whole"]!)); port: \(PhotoError.of(out, whole))")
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
