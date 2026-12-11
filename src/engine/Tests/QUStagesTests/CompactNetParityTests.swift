import MLXTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QUStages

/// realesr-animevideov3 (x4, 16 body convs, BSD-3-Clause) and 2xHFA2kCompact (x2, CC-BY-4.0) through the generalised `CompactNet`,
/// against goldens captured from the official SRVGGNetCompact (fp32, CPU; tools/goldens/anime_capture.py). The port in fp32 is
/// compared per layer and at the output; the fp16 production path against the fp32 port.
final class CompactNetParityTests: MLXTestCase {
    /// Part C of the lot: the Real-ESRGAN / Phhofm models; part D: community models (CC-BY-NC(-SA)), same net, own goldens.
    static let models = ["realesr-animevideov3", "2xHFA2kCompact", "2x-AnimeJaNai-HD-V3-Compact", "2x-AnimeJaNai-HD-V3-UltraCompact",
                         "2x-AniScale-2-Compact", "2x-Ani4Kv2-Compact"]
    static let fixtures = ["fix1_flat", "fix2_texture", "fix3_faces"]

    func load(_ model: String, dtype: DType) throws -> CompactNet {
        try CompactNet(file: try AnimeFiles.weights(model), dtype: dtype)
    }

    /// The architecture constants come from the tensors, not from constants.
    func testConfigIsReadFromTheWeights() throws {
        let animevideo = try load("realesr-animevideov3", dtype: .float32).config
        XCTAssertEqual(animevideo, CompactNet.Config(numFeat: 64, numConv: 16, scale: 4, act: .prelu))
        let hfa = try load("2xHFA2kCompact", dtype: .float32).config
        XCTAssertEqual(hfa, CompactNet.Config(numFeat: 64, numConv: 16, scale: 2, act: .prelu))
        for (m, convs) in [("2x-AnimeJaNai-HD-V3-Compact", 16), ("2x-AnimeJaNai-HD-V3-UltraCompact", 8), ("2x-AniScale-2-Compact", 16), ("2x-Ani4Kv2-Compact", 16)] {
            XCTAssertEqual(try load(m, dtype: .float32).config, CompactNet.Config(numFeat: 64, numConv: convs, scale: 2, act: .prelu), m)
        }
    }

    func testActivationRules() throws {
        let t: [String: MLXArray] = ["body.0.weight": MLXArray.zeros([8, 3, 3, 3]), "body.0.bias": MLXArray.zeros([8]),
                                      "body.2.weight": MLXArray.zeros([8, 3, 3, 8]), "body.2.bias": MLXArray.zeros([8]),
                                      "body.4.weight": MLXArray.zeros([12, 3, 3, 8]), "body.4.bias": MLXArray.zeros([12])]
        XCTAssertEqual(try CompactNet.Config.infer(from: t).act, .relu)
        XCTAssertEqual(try CompactNet.Config.infer(from: t, act: "leakyrelu").act, .leakyRelu(slope: 0.1))
        XCTAssertThrowsError(try CompactNet.Config.infer(from: t, act: "prelu"))
        XCTAssertEqual(try CompactNet.Config.infer(from: t).scale, 2)
        XCTAssertEqual(try CompactNet.Config.infer(from: t).numConv, 1)
    }

    func testFP32PerLayerAndOutput() throws {
        for model in Self.models {
            let net = try load(model, dtype: .float32)
            for name in Self.fixtures {
                let g = try AnimeFiles.golden(model, name)
                let exact = try AnimeFiles.golden(model, "f64_\(name)")
                var worst = 0.0, seen = 0
                var failures: [String] = [], notes: [String] = []
                let out = net.forward(g["in"]!, tap: { key, a in
                    let v = AnimeParity.verdict(port: a, official: g[key]!, exact: exact[key])
                    worst = max(worst, v.rel); seen += 1
                    if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                    if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
                })
                let e = RelError.of(out, g["out"]!)
            let outVerdict = AnimeParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
                print("[parity] \(model) \(name): fp32 \(seen) taps worst rel \(worst), output \(e)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
                XCTAssertEqual(seen, net.config.numConv + 2 + 2)
                XCTAssertTrue(failures.isEmpty, "\(model) \(name): \(failures.prefix(4))")
                XCTAssertTrue(outVerdict.ok, "\(model) \(name) output \(e) \(outVerdict.note)")
            }
        }
    }

    /// A picture of 2 x 2 tiles through the engine's tiling (clipped windows, 320 px cores, 32 px halo) against the official
    /// RealESRGANer.tile_process output (each tile clamped to 0...1 by the port, so the golden is clamped too).
    func testFP32TiledAgainstOfficialTileProcess() throws {
        for model in Self.models {
            let net = try load(model, dtype: .float32)
            let g = try AnimeFiles.golden(model, "tiled")
            let rgb = g["in"]![0]
            XCTAssertGreaterThan(max(rgb.dim(0), rgb.dim(1)), 320)
            let out = net.srTiled(rgb, core: 320, pad: 32, edge: .clip, dtype: .float32)
            let e = RelError.of(out, clip(g["out"]![0], min: 0, max: 1))
            print("[parity] \(model) tiled \(rgb.dim(1))x\(rgb.dim(0)) -> \(out.dim(1))x\(out.dim(0)): fp32 \(e)")
            XCTAssertLessThanOrEqual(e.rel, AnimeParity.bound, model)
        }
    }

    /// The production path (fp16 weights and activations) against the fp32 port; bound = 1.25 x the measured maximum abs error (0.00310 and 0.00304 on 0...1 pictures; community nets 0.00112, 0.00094, 0.00140, 0.00222).
    static let fp16Bound: [String: Double] = ["realesr-animevideov3": 0.00388, "2xHFA2kCompact": 0.0038,
        "2x-AnimeJaNai-HD-V3-Compact": 0.00141, "2x-AnimeJaNai-HD-V3-UltraCompact": 0.00119, "2x-AniScale-2-Compact": 0.00176, "2x-Ani4Kv2-Compact": 0.00278]

    func testFP16AgainstFP32Port() throws {
        for model in Self.models {
            let net32 = try load(model, dtype: .float32), net16 = try load(model, dtype: .float16)
            var worst = 0.0
            for name in Self.fixtures {
                let x = try AnimeFiles.golden(model, name)["in"]!
                let a = net16.forward(x.asType(.float16)).asType(.float32), b = net32.forward(x)
                worst = max(worst, RelError.of(a, b).maxAbs)
            }
            let g = try AnimeFiles.golden(model, "tiled")["in"]![0]
            let tiled16 = net16.srTiled(g, core: 320, pad: 32, edge: .clip, dtype: .float16)
            let tiled32 = net32.srTiled(g, core: 320, pad: 32, edge: .clip, dtype: .float32)
            let t = RelError.of(tiled16, tiled32).maxAbs
            print("[parity] \(model) fp16 vs fp32 port: whole-image max abs \(worst), tiled (clamped) max abs \(t)")
            guard let bound = Self.fp16Bound[model] else { XCTFail("no pinned fp16 bound for \(model)"); continue }
            XCTAssertLessThanOrEqual(max(worst, t), bound, model)
        }
    }
}
