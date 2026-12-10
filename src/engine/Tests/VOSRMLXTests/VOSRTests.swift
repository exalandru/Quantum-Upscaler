import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import VOSRMLX

enum VOSRPaths {
    static var goldens: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens")
            .appendingPathComponent("vosr")
    }
    static var weights: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QU/weights")
            .appendingPathComponent("vosr")
    }
    static var vaeSafetensors: URL { weights.appendingPathComponent("Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors") }
    static var vaeConfig: URL { weights.appendingPathComponent("Qwen-Image-vae-2d/config.json") }
    static var dinoSafetensors: URL { weights.appendingPathComponent("dinov2_vitl14_pretrain.safetensors") }
    static var argsJSON: URL { weights.appendingPathComponent("VOSR2/args.json") }

    static func require(_ urls: URL...) throws {
        for u in urls {
            try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "VOSR input absent: \(u.path) (upstream weights: set QU_WEIGHTS; goldens: QU_GOLDENS)")
        }
    }
    static func golden(_ name: String) throws -> [String: MLXArray] {
        let u = goldens.appendingPathComponent("vosr_\(name).safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "VOSR golden absent: \(u.path) (goldens are frozen; no generator script is kept)")
        return try loadArrays(url: u)
    }
    static func args() throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: argsJSON)) as! [String: Any]
    }
    /// Safetensors header keys read straight from the file (independent of MLX's loader).
    static func headerKeys(_ url: URL) throws -> [String] {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        let n = try h.read(upToCount: 8)!.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let json = try JSONSerialization.jsonObject(with: try h.read(upToCount: Int(n))!) as! [String: Any]
        return json.keys.filter { $0 != "__metadata__" }.sorted()
    }
}

func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
    let a = a.asType(.float32), b = b.asType(.float32)
    let num = sqrt(((a - b) * (a - b)).sum()).item(Float.self)
    let den = sqrt((b * b).sum()).item(Float.self)
    return num / max(den, 1e-30)
}
func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) }
/// Golden NCHW -> channels-last; token tensors `[B,N,C]` are left alone.
func nhwc(_ g: MLXArray) -> MLXArray { g.ndim == 4 ? g.transposed(0, 2, 3, 1) : g }

final class VOSRKeyTests: MLXTestCase {
    func testVAEKeyTableEqualsCheckpoint() throws {
        try VOSRPaths.require(VOSRPaths.vaeSafetensors, VOSRPaths.vaeConfig)
        let cfg = try QwenVAE2DConfig(configURL: VOSRPaths.vaeConfig)
        let store = try VOSRWeights(safetensors: VOSRPaths.vaeSafetensors)
        _ = try QwenVAE2D(weights: store, config: cfg)
        let header = try VOSRPaths.headerKeys(VOSRPaths.vaeSafetensors)
        XCTAssertEqual(store.consumed.sorted(), header)
        XCTAssertEqual(Set(store.consumed).count, store.consumed.count, "a key was consumed twice")
        print("VAE key table: \(store.consumed.count) keys consumed once each == checkpoint header keys")
    }

    func testDINOv2KeyTableEqualsCheckpoint() throws {
        try VOSRPaths.require(VOSRPaths.dinoSafetensors)
        let store = try VOSRWeights(safetensors: VOSRPaths.dinoSafetensors)
        _ = try DINOv2(weights: store)
        let header = try VOSRPaths.headerKeys(VOSRPaths.dinoSafetensors)
        XCTAssertEqual(store.consumed.sorted(), header)
        XCTAssertEqual(Set(store.consumed).count, store.consumed.count)
        XCTAssertEqual(header.count, 343)
        print("DINOv2 key table: \(store.consumed.count) keys consumed once each == checkpoint header keys")
    }

    func testUnusedAndMissingKeysFail() throws {
        try VOSRPaths.require(VOSRPaths.vaeSafetensors, VOSRPaths.vaeConfig)
        let cfg = try QwenVAE2DConfig(configURL: VOSRPaths.vaeConfig)
        var t = try loadArrays(url: VOSRPaths.vaeSafetensors)
        t["decoder.bogus"] = MLXArray(0)
        XCTAssertThrowsError(try QwenVAE2D(weights: VOSRWeights(tensors: t), config: cfg))
        var t2 = try loadArrays(url: VOSRPaths.vaeSafetensors)
        t2["quant_conv.bias"] = nil
        XCTAssertThrowsError(try QwenVAE2D(weights: VOSRWeights(tensors: t2), config: cfg))
    }
}

final class VOSRVAEParityTests: MLXTestCase {
    static let encStages: [String] = ["vae_enc_conv_in"] + (0..<11).map { "vae_enc_down\($0)" }
        + ["vae_enc_mid", "vae_enc_normout_silu_convout", "vae_enc_moments", "lq_latent_raw"]
    static let decStages: [String] = ["vae_dec_post_quant", "vae_dec_conv_in", "vae_dec_mid"]
        + (0..<4).map { "vae_dec_up\($0)" } + ["vae_dec_raw"]

    func loadVAE(_ dt: VOSRComputeDType = .float32) throws -> QwenVAE2D {
        try VOSRPaths.require(VOSRPaths.vaeSafetensors, VOSRPaths.vaeConfig)
        return try QwenVAE2D(safetensors: VOSRPaths.vaeSafetensors,
                             config: QwenVAE2DConfig(configURL: VOSRPaths.vaeConfig), dtype: dt)
    }

    func runEncode(_ name: String) throws {
        let vae = try loadVAE()
        let g = try VOSRPaths.golden(name)
        var got: [String: MLXArray] = [:]
        let z = vae.encode(nhwc(g["lq"]!), trace: { got[$0] = $1 })
        eval(z)
        var worst: (String, Float) = ("", 0)
        for s in Self.encStages {
            guard let ref = g[s], let out = got[s] else { XCTFail("[\(name)] stage \(s) missing"); continue }
            XCTAssertEqual(out.shape, nhwc(ref).shape, "[\(name)] \(s) shape")
            let e = relL2(out, nhwc(ref))
            print("[vae-enc \(name)] \(s) relL2 \(e) maxAbs \(maxAbs(out, nhwc(ref)))")
            XCTAssertLessThanOrEqual(e, 1e-4, "[\(name)] \(s)")
            if e > worst.1 { worst = (s, e) }
        }
        let e = relL2(z, nhwc(g["lq_latent"]!))
        print("[vae-enc \(name)] lq_latent(normalised) relL2 \(e) maxAbs \(maxAbs(z, nhwc(g["lq_latent"]!))); worst stage \(worst)")
        XCTAssertLessThanOrEqual(e, 1e-4)
    }

    func runDecode(_ name: String) throws {
        let vae = try loadVAE()
        let g = try VOSRPaths.golden(name)
        var got: [String: MLXArray] = [:]
        let y = vae.decode(nhwc(g["decode_input"]!), trace: { got[$0] = $1 })
        eval(y)
        var worst: (String, Float) = ("", 0)
        for s in Self.decStages {
            guard let ref = g[s], let out = got[s] else { XCTFail("[\(name)] stage \(s) missing"); continue }
            XCTAssertEqual(out.shape, nhwc(ref).shape, "[\(name)] \(s) shape")
            let e = relL2(out, nhwc(ref))
            print("[vae-dec \(name)] \(s) relL2 \(e) maxAbs \(maxAbs(out, nhwc(ref)))")
            XCTAssertLessThanOrEqual(e, 1e-4, "[\(name)] \(s)")
            if e > worst.1 { worst = (s, e) }
        }
        let ref = nhwc(g["sr_tensor"]!)
        let e = relL2(y, ref), m = maxAbs(y, ref)
        print("[vae-dec \(name)] sr_tensor(clamped) relL2 \(e) maxAbs \(m); worst stage \(worst)")
        XCTAssertLessThanOrEqual(e, 1e-4)
        XCTAssertLessThanOrEqual(m, 1e-3)
    }

    func testEncode64x48x2() throws { try runEncode("64x48_x2") }
    func testEncode64x48x4() throws { try runEncode("64x48_x4") }
    func testEncode48x48x2() throws { try runEncode("48x48_x2") }
    func testEncode48x48x4() throws { try runEncode("48x48_x4") }
    func testEncodeTiledCaseFullImage() throws { try runEncode("tiled_192x160_x2") }
    func testDecode64x48x2() throws { try runDecode("64x48_x2") }
    func testDecode64x48x4() throws { try runDecode("64x48_x4") }
    func testDecode48x48x2() throws { try runDecode("48x48_x2") }
    func testDecode48x48x4() throws { try runDecode("48x48_x4") }

    func testFP16Decode() throws {
        let vae16 = try loadVAE(.float16)
        for name in ["48x48_x4", "64x48_x2"] {
            let g = try VOSRPaths.golden(name)
            let y = vae16.decode(nhwc(g["decode_input"]!))
            let ref = nhwc(g["sr_tensor"]!)
            let z = vae16.encode(nhwc(g["lq"]!))
            print("[fp16 vae \(name)] decode relL2 \(relL2(y, ref)) maxAbs \(maxAbs(y, ref)); encode relL2 \(relL2(z, nhwc(g["lq_latent"]!)))")
            XCTAssertLessThanOrEqual(relL2(y, ref), 5e-3)
        }
    }
}

final class VOSRDINOv2ParityTests: MLXTestCase {
    func dinoSize() throws -> (Int, [Int]) {
        let a = try VOSRPaths.args()
        return (a["dinov2_size"] as! Int, (a["layer_dinov2b_list"] as! [NSNumber]).map { $0.intValue })
    }

    func runParity(_ name: String) throws {
        try VOSRPaths.require(VOSRPaths.dinoSafetensors, VOSRPaths.argsJSON)
        let (size, layers) = try dinoSize()
        let dino = try DINOv2(safetensors: VOSRPaths.dinoSafetensors)
        let g = try VOSRPaths.golden(name)
        var got: [String: MLXArray] = [:]
        let feats = dino.vencFeatures(nhwc(g["lq"]!), size: size, layerList: layers, trace: { got[$0] = $1 })
        eval(feats)
        let pre = relL2(got["dino_input"]!, nhwc(g["dino_input"]!))
        print("[dino \(name)] preprocess dino_input relL2 \(pre) maxAbs \(maxAbs(got["dino_input"]!, nhwc(g["dino_input"]!)))")
        XCTAssertLessThanOrEqual(pre, 1e-4)
        var worst: (String, Float) = ("", 0)
        for i in 0 ..< 24 {
            let s = String(format: "dino_block%02d", i)
            let e = relL2(got[s]!, g[s]!)
            print("[dino \(name)] \(s) relL2 \(e) maxAbs \(maxAbs(got[s]!, g[s]!))")
            XCTAssertLessThanOrEqual(e, 1e-4, "[\(name)] \(s)")
            if e > worst.1 { worst = (s, e) }
        }
        let en = relL2(got["dino_x_norm"]!, g["dino_x_norm"]!)
        print("[dino \(name)] dino_x_norm relL2 \(en)")
        XCTAssertLessThanOrEqual(en, 1e-4)
        XCTAssertEqual(feats.count, layers.count)
        for (j, f) in feats.enumerated() {
            let ref = g["dino_fea\(j)"]!
            XCTAssertEqual(f.shape, ref.shape)
            let e = relL2(f, ref)
            print("[dino \(name)] fused feature \(j) (layer \(layers[j])) shape \(f.shape) relL2 \(e) maxAbs \(maxAbs(f, ref)); worst block \(worst)")
            XCTAssertLessThanOrEqual(e, 1e-4)
        }
    }

    func testParity64x48x2() throws { try runParity("64x48_x2") }
    func testParity48x48x4() throws { try runParity("48x48_x4") }
    func testParity64x48x4() throws { try runParity("64x48_x4") }

    /// Non-square pixel input with a non-448 resolution exercising `interpolate_pos_encoding` is covered by the
    /// 448 case (37 -> 32); this checks the exact-518 path (no interpolation) is shape-consistent.
    func testNoInterpolationAt518Shape() throws {
        try VOSRPaths.require(VOSRPaths.dinoSafetensors)
        let dino = try DINOv2(safetensors: VOSRPaths.dinoSafetensors)
        let pe = dino.positionEmbedding(gridH: 37, gridW: 37)
        XCTAssertEqual(pe.shape, [1, 1370, 1024])
    }

    func testFP16Features() throws {
        try VOSRPaths.require(VOSRPaths.dinoSafetensors, VOSRPaths.argsJSON)
        let (size, layers) = try dinoSize()
        let dino = try DINOv2(safetensors: VOSRPaths.dinoSafetensors, dtype: .float16)
        for name in ["48x48_x4", "64x48_x2"] {
            let g = try VOSRPaths.golden(name)
            let feats = dino.vencFeatures(nhwc(g["lq"]!), size: size, layerList: layers)
            for (j, f) in feats.enumerated() {
                let e = relL2(f, g["dino_fea\(j)"]!)
                print("[fp16 dino \(name)] fused feature \(j) relL2 \(e)")
                XCTAssertLessThanOrEqual(e, 5e-3)
            }
        }
    }
}
