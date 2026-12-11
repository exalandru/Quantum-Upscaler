import MLXTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QUStages

/// Real-CUGAN (UpCunet2x / 3x / 4x, all 11 checkpoints of updated_weights.zip: conservative, no-denoise, denoise1x-3x) against goldens
/// captured from the official upcunet_v3.py (fp32, CPU, tools/goldens/anime_capture.py): whole-picture (tile_mode 0) fixtures per
/// stage and at the output, and one picture in the official tiled mode (tile_mode 2, cache_mode 0), whose SE means are the means of
/// the per-tile means. The golden's float output is what the official code rounds to uint8 (`out_u8`).
final class RealCUGANParityTests: MLXTestCase {
    static let models = ["up2x-conservative", "up2x-no-denoise", "up2x-denoise1x", "up2x-denoise2x", "up2x-denoise3x",
                         "up3x-conservative", "up3x-no-denoise", "up3x-denoise3x",
                         "up4x-conservative", "up4x-no-denoise", "up4x-denoise3x"].map { "realcugan-\($0)" }
    static let fixtures = ["fix1_flat", "fix2_texture", "fix3_faces"]
    static let tileMode = 2

    func net(_ model: String, _ dtype: DType) throws -> RealCUGANNet { try RealCUGANNet(file: try AnimeFiles.weights(model), dtype: dtype) }

    /// The official uint8 rounding of a float picture equals the golden's, except where the value sits within 1e-3 + 2 x the tensor's noise floor (x 255) of a rounding boundary.
    func checkUInt8(_ out: MLXArray, _ golden: MLXArray, _ label: String, floorAbs: Double) {
        let scaled = out * 255
        let mine = clip(round(scaled), min: 0, max: 255)
        let differ = mine .!= golden
        let frac = abs(scaled - floor(scaled) - 0.5)
        let bad = (differ .&& (frac .> Float(1e-3 + 2 * floorAbs * 255))).sum()
        let flips = differ.sum()
        eval(bad, flips)
        XCTAssertEqual(bad.item(Int.self), 0, "\(label): uint8 values differing away from a rounding boundary")
        print("[parity] \(label): uint8 flips at a rounding boundary \(flips.item(Int.self))")
    }

    /// The net with every weight times (1 + k opNoise), k in -1 ... 1 from a fixed integer sequence: each layer now carries a rounding-sized
    /// change, which is how fp32 rounding noise enters a deep net. What it does to a tensor (against the unchanged net) is the tensor's
    /// "noise floor": the amount two fp32 implementations of the same net are allowed to differ by (see `AnimeParity.verdict`).
    func nudgedNet(_ model: String) throws -> RealCUGANNet {
        var s: UInt32 = 99
        var tensors = try loadSafetensors(try AnimeFiles.weights(model))
        for key in tensors.keys.sorted() {
            let w = tensors[key]!.asType(.float32)
            let k = (0 ..< w.size).map { _ -> Float in s = s &* 1664525 &+ 1013904223; return Float(Int(s >> 24) - 128) / 128 }
            tensors[key] = w * (1 + MLXArray(k, w.shape) * Float(AnimeParity.opNoise))
        }
        return try RealCUGANNet(tensors: tensors, dtype: .float32)
    }

    func testScaleIsReadFromTheWeights() throws {
        for m in Self.models {
            XCTAssertEqual(try net(m, .float16).scale, Int(String(m.dropFirst("realcugan-up".count).prefix(1)))!, m)
        }
    }

    /// The tile geometry the golden recorded (crop size of the official tiled run) is what `plan` computes.
    func testTilePlanMatchesTheOfficialRun() throws {
        for m in Self.models {
            let meta = try AnimeFiles.meta(m)
            let c = (meta["cases"] as! [[String: Any]]).first { $0["case"] as? String == "tiled" }!
            let crop = c["crop"] as! [Int], recorded = c["crop_size"] as! [Int]
            let p = try net(m, .float16).plan(height: crop[3], width: crop[2], tileMode: Self.tileMode)
            XCTAssertEqual([p.cropH, p.cropW], recorded, m)
            XCTAssertEqual((p.padH / p.cropH) * (p.padW / p.cropW), c["tiles"] as? Int, m)
        }
    }

    func testFP32WholePictureStagesAndOutput() throws {
        for m in Self.models {
            let n = try net(m, .float32), nudged = try nudgedNet(m)
            for name in Self.fixtures {
                let g = try AnimeFiles.golden(m, name), exact = try AnimeFiles.golden(m, "f64_\(name)")
                let rgb = g["in"]![0]
                var clean: [String: MLXArray] = [:], perturbed: [String: MLXArray] = [:]
                let outClean = n.run(rgb, tileMode: 0, dtype: .float32, tap: { clean[$0] = $1 })
                let outNudged = nudged.run(rgb, tileMode: 0, dtype: .float32, tap: { perturbed[$0] = $1 })
                var worst = 0.0, seen = 0
                var failures: [String] = [], notes: [String] = []
                let out = n.run(rgb, tileMode: 0, dtype: .float32, tap: { key, a in
                    let v = AnimeParity.verdict(port: a, official: g[key]!, exact: exact[key], noiseFloor: RelError.of(perturbed[key]!, clean[key]!).rel)
                    worst = max(worst, v.rel); seen += 1
                    if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                    if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
                })
                let ov = AnimeParity.verdict(port: out, official: g["out"]![0], exact: exact["out"]![0], noiseFloor: RelError.of(outNudged, outClean).rel)
                print("[parity] \(m) \(name): fp32 \(seen) taps worst rel \(worst), output rel \(ov.rel)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
                XCTAssertEqual(seen, n.scale == 4 ? 10 : 9, m)
                XCTAssertTrue(failures.isEmpty, "\(m) \(name): \(failures.prefix(4))")
                XCTAssertTrue(ov.ok, "\(m) \(name) output rel \(ov.rel) \(ov.note)")
                checkUInt8(out, g["out_u8"]![0], "\(m) \(name)", floorAbs: RelError.of(outNudged, outClean).maxAbs)
            }
        }
    }

    /// 317 x 283 source pixels in 4 tiles (official tile_mode 2): the SE means are the mean of the per-tile means.
    func testFP32TiledAgainstOfficialTileMode() throws {
        for m in Self.models {
            let n = try net(m, .float32)
            let g = try AnimeFiles.golden(m, "tiled")
            let rgb = g["in"]![0]
            var calls = 0
            let out = n.run(rgb, tileMode: Self.tileMode, dtype: .float32, onTiles: { calls = $0 })
            XCTAssertEqual(calls, 4)
            let e = RelError.of(out, g["out"]![0])
            let floor = RelError.of(try nudgedNet(m).run(rgb, tileMode: Self.tileMode, dtype: .float32), out)
            print("[parity] \(m) tiled \(rgb.dim(1))x\(rgb.dim(0)) -> \(out.dim(1))x\(out.dim(0)): fp32 \(e), noise floor \(floor)")
            XCTAssertTrue(e.rel <= AnimeParity.bound || e.rel <= 2 * floor.rel, "\(m) tiled \(e) floor \(floor)")
            checkUInt8(out, g["out_u8"]![0], "\(m) tiled", floorAbs: floor.maxAbs)
        }
    }

    /// The tiled result with per-tile SE means differs from the whole-picture result (the means differ): the tiled mode is not a
    /// whole-picture run in disguise.
    func testTiledModeUsesTheMeanOfTileMeans() throws {
        let m = Self.models[0]
        let n = try net(m, .float32)
        let rgb = try AnimeFiles.golden(m, "tiled")["in"]![0]
        let whole = n.run(rgb, tileMode: 0, dtype: .float32)
        let tiled = n.run(rgb, tileMode: Self.tileMode, dtype: .float32)
        let e = RelError.of(tiled, whole)
        print("[parity] \(m) tiled vs whole-picture SE means: \(e)")
        XCTAssertGreaterThan(e.rel, 1e-4)
    }

    /// Production fp16 against the fp32 port, max abs error on the 0...1 pictures; bound = 1.25 x the measured maximum over the 11 checkpoints (up2x 0.004357, up3x 0.008139, up4x 0.007194).
    static let fp16Bound: [Int: Double] = [2: 0.00545, 3: 0.01018, 4: 0.00900]

    func testFP16AgainstFP32Port() throws {
        var worstByScale: [Int: Double] = [:]
        for m in Self.models {
            let n32 = try net(m, .float32), n16 = try net(m, .float16)
            var worst = 0.0
            for name in Self.fixtures + ["tiled"] {
                let rgb = try AnimeFiles.golden(m, name)["in"]![0]
                let mode = name == "tiled" ? Self.tileMode : 0
                worst = max(worst, RelError.of(n16.run(rgb, tileMode: mode, dtype: .float16), n32.run(rgb, tileMode: mode, dtype: .float32)).maxAbs)
            }
            print("[parity] \(m) fp16 vs fp32 port: max abs \(worst)")
            worstByScale[n32.scale] = max(worstByScale[n32.scale] ?? 0, worst)
        }
        for (s, w) in worstByScale.sorted(by: { $0.key < $1.key }) {
            guard let bound = Self.fp16Bound[s] else { XCTFail("no pinned fp16 bound for up\(s)x (measured \(w))"); continue }
            XCTAssertLessThanOrEqual(w, bound, "up\(s)x")
        }
    }
}
