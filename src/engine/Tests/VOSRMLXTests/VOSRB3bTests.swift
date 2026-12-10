import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import VOSRMLX

enum B3bPaths {
    static var ditSafetensors: URL { VOSRPaths.weights.appendingPathComponent("VOSR2/checkpoints/ema_model.safetensors") }
    /// The installed `vosr-2.0` (native) files of the dev store by logical path (empty when not installed).
    static var stored: [String: URL] { DevStore.files(modelId: "vosr-2.0", variant: "native") }
    static func storedFile(_ logical: String) throws -> URL {
        try XCTUnwrap(stored[logical], "vosr-2.0 (native) not installed in the dev store \(DevStore.root.path): \(logical)")
    }
}

/// fp32 stack built from the official files (parity tests); released between test classes (RAM ceiling 12 GB).
enum FP32Stack {
    nonisolated(unsafe) static var cached: VOSRPipeline?
    static func get() throws -> VOSRPipeline {
        if let c = cached { return c }
        try VOSRPaths.require(B3bPaths.ditSafetensors, VOSRPaths.argsJSON, VOSRPaths.vaeSafetensors, VOSRPaths.vaeConfig, VOSRPaths.dinoSafetensors)
        let cfg = try LightningDiTConfig(argsURL: VOSRPaths.argsJSON)
        let dit = try LightningDiT(safetensors: B3bPaths.ditSafetensors, config: cfg)
        let vae = try QwenVAE2D(safetensors: VOSRPaths.vaeSafetensors, config: QwenVAE2DConfig(configURL: VOSRPaths.vaeConfig))
        let dino = try DINOv2(safetensors: VOSRPaths.dinoSafetensors)
        let p = VOSRPipeline(dit: dit, vae: vae, dino: dino)
        cached = p
        return p
    }
    static func release() { cached = nil; Memory.clearCache() }
}

func rawLQ(_ g: [String: MLXArray]) -> MLXArray { (g["raw_input_u8"]!.asType(.float32) / 255).expandedDimensions(axis: 0) }
func levelMismatch(_ a: MLXArray, _ b: MLXArray) -> (count: Int, maxLevel: Int) {
    let d = abs(a.asType(.int32) - b.asType(.int32))
    return (Int((d .> 0).sum().item(Int32.self)), Int(d.max().item(Int32.self)))
}

/// No-model checks: key generators, PIL resize, colour fix, tile helpers, converter.
final class VOSRB3bBasicTests: MLXTestCase {
    func testKeyGeneratorsMatchCheckpointHeaders() throws {
        try VOSRPaths.require(B3bPaths.ditSafetensors, VOSRPaths.argsJSON, VOSRPaths.vaeSafetensors, VOSRPaths.vaeConfig, VOSRPaths.dinoSafetensors)
        let cfg = try LightningDiTConfig(argsURL: VOSRPaths.argsJSON)
        XCTAssertEqual(Set(try VOSRPaths.headerKeys(B3bPaths.ditSafetensors)), VOSRKeys.dit(cfg))
        XCTAssertEqual(VOSRKeys.dit(cfg).count, 849)
        XCTAssertEqual(Set(try VOSRPaths.headerKeys(VOSRPaths.vaeSafetensors)), VOSRKeys.vae(try QwenVAE2DConfig(configURL: VOSRPaths.vaeConfig)))
        XCTAssertEqual(Set(try VOSRPaths.headerKeys(VOSRPaths.dinoSafetensors)), VOSRKeys.dino())
        print("[keys] dit 849 / vae / dino 343 generator == checkpoint header")
    }

    func testConfigValues() throws {
        try VOSRPaths.require(VOSRPaths.argsJSON)
        let c = try LightningDiTConfig(argsURL: VOSRPaths.argsJSON)
        XCTAssertEqual([c.resolution, c.patchSize, c.dim, c.depth, c.numHeads, c.dinov2Size, c.trainGrid], [512, 2, 1536, 36, 24, 448, 32])
        XCTAssertEqual(c.layerList, [17]); XCTAssertEqual(c.tStart, 0); XCTAssertEqual(c.tEnd, 1)
        XCTAssertEqual(c.swigluHidden, 4096)
    }

    func testPILBicubicBitExact() throws {
        for (name, h, w, s) in [("48x48_x2", 48, 48, 2), ("48x48_x4", 48, 48, 4), ("64x48_x2", 48, 64, 2), ("64x48_x4", 48, 64, 4),
                                ("tiled_192x160_x2", 160, 192, 2)] {
            let g = try VOSRPaths.golden(name)
            let raw = g["raw_input_u8"]!.reshaped(-1).asArray(UInt8.self)
            let out = PILBicubic.resize(raw, height: h, width: w, toHeight: h * s, toWidth: w * s)
            let ref = g["lq_u8"]!.reshaped(-1).asArray(UInt8.self)
            XCTAssertEqual(out.count, ref.count)
            let bad = zip(out, ref).filter { $0 != $1 }.count
            print("[pil \(name)] mismatching bytes \(bad) / \(ref.count)")
            XCTAssertEqual(bad, 0, name)
        }
    }

    /// wavelet_color_fix on the golden SR image + LQ image == golden final_u8.
    func testWaveletColourFix() throws {
        for name in ["48x48_x2", "48x48_x4", "tiled_192x160_x2"] {
            let g = try VOSRPaths.golden(name)
            let out = VOSRColorFix.wavelet(target: g["sr_u8"]!, source: g["lq_u8"]!)
            let ref = g["final_u8"]!
            let (n, m) = levelMismatch(out, ref)
            print("[wavelet \(name)] pixels (values) differing: \(n) / \(ref.size), max level diff \(m)")
            XCTAssertLessThanOrEqual(m, 1, name)
            XCTAssertLessThanOrEqual(Double(n) / Double(ref.size), 1e-3, name)
        }
    }

    func testTileHelpers() throws {
        XCTAssertEqual(VOSRPipeline.makeTileGrid(length: 40, tile: 32, overlap: 4), [0, 8])
        XCTAssertEqual(VOSRPipeline.makeTileGrid(length: 48, tile: 32, overlap: 4), [0, 16])
        XCTAssertEqual(VOSRPipeline.makeTileGrid(length: 24, tile: 24, overlap: 8), [0])
        XCTAssertEqual(VOSRPipeline.makeTileGrid(length: 100, tile: 64, overlap: 8), [0, 36])
        XCTAssertEqual(VOSRPipeline.makeTileGrid(length: 200, tile: 64, overlap: 8), [0, 56, 112, 136])
        // production defaults (ltDefault 64): latent 12x16 -> tile 12 (patch multiple), overlap max(4, 8) capped to 11
        var p = try VOSRPipeline.tileParams(tiling: VOSRTiling(latentTile: 64), latentH: 12, latentW: 16, patch: 2)
        XCTAssertEqual(p.tile, 12); XCTAssertEqual(p.overlap, 8)
        p = try VOSRPipeline.tileParams(tiling: VOSRTiling(latentTile: 64), latentH: 13, latentW: 13, patch: 2)
        XCTAssertEqual(p.tile, 12)                                     // rounded down to a multiple of the patch size
        p = try VOSRPipeline.tileParams(tiling: VOSRTiling(latentTile: 32), latentH: 40, latentW: 48, patch: 2)
        XCTAssertEqual(p.tile, 32); XCTAssertEqual(p.overlap, 4)       // the golden's tile parameters
        XCTAssertThrowsError(try VOSRPipeline.tileParams(tiling: VOSRTiling(latentTile: 64), latentH: 1, latentW: 9, patch: 2))
        // Gaussian weights: symmetric, peak at the centre, formula of _gaussian_weights
        let g = VOSRPipeline.gaussianWeights(tile: 32).reshaped(32, 32)
        let ref = exp(-pow((Float(0) - 15.5) / 32, 2) / 0.02)
        XCTAssertEqual(g[0, 0].item(Float.self), ref * ref, accuracy: 1e-7)
        XCTAssertEqual(maxAbs(g, g.T), 0)
    }

    // MARK: converter

    func tmpDir() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("vosr-conv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    func testConverterRoundTripSynthetic() throws {
        let d = try tmpDir()
        defer { try? FileManager.default.removeItem(at: d) }
        let a = MLXArray((0 ..< 24).map { Float($0) * 0.37 - 4.1 }, [2, 3, 4])
        let b = MLXArray([Float(1e-8), 70000, -3.3333333], [3])      // 70000 overflows fp16 -> inf is the honest cast
        let c = MLXArray((0 ..< 6).map { Float($0) + 0.1234567 }, [6])
        try save(arrays: ["dit.a": a, "dit.b": b], url: d.appendingPathComponent("dit.safetensors"))
        try save(arrays: ["vae.c": c], url: d.appendingPathComponent("vae.safetensors"))
        try save(arrays: ["dino.a": a, "dino.c": c], url: d.appendingPathComponent("dino.safetensors"))
        try Data("{\"x\":1}".utf8).write(to: d.appendingPathComponent("args.json"))
        try Data("{\"y\":2}".utf8).write(to: d.appendingPathComponent("config.json"))
        let input = VOSRConverter.Input(
            dit: d.appendingPathComponent("dit.safetensors"), vae: d.appendingPathComponent("vae.safetensors"),
            dino: d.appendingPathComponent("dino.safetensors"), args: d.appendingPathComponent("args.json"),
            vaeConfig: d.appendingPathComponent("config.json"),
            sourceFiles: [("VOSR2/args.json", d.appendingPathComponent("args.json"))], repo: "CSWRY/VOSR", revision: "abc")
        let expected = VOSRConverter.Expected(dit: ["dit.a", "dit.b"], vae: ["vae.c"], dino: ["dino.a", "dino.c"])
        let out = d.appendingPathComponent("models/vosr-2.0")
        try FileManager.default.createDirectory(at: out.deletingLastPathComponent(), withIntermediateDirectories: true)

        // a wrong key set is refused, nothing is left behind
        let wrong = VOSRConverter.Expected(dit: ["dit.a", "dit.zzz"], vae: ["vae.c"], dino: ["dino.a", "dino.c"])
        XCTAssertThrowsError(try VOSRConverter.convert(input, expected: wrong, to: out)) { e in
            guard case VOSRConverterError.wrongKeys = e else { return XCTFail("\(e)") }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".part"))

        let m = try VOSRConverter.convert(input, expected: expected, to: out)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".part"))
        let names = try FileManager.default.contentsOfDirectory(atPath: out.path).sorted()
        XCTAssertEqual(names, ["args.json", "dino.safetensors", "dit.safetensors", "qiu-model.json", "vae-config.json", "vae.safetensors"])
        let dit = try loadArrays(url: out.appendingPathComponent("dit.safetensors"))
        XCTAssertEqual(Set(dit.keys), ["dit.a", "dit.b"])
        XCTAssertEqual(dit["dit.a"]!.dtype, .float16)
        XCTAssertEqual(maxAbs(dit["dit.a"]!, a.asType(.float16)), 0)
        XCTAssertEqual(dit["dit.b"]![1].item(Float.self), .infinity)
        XCTAssertEqual(try loadArrays(url: out.appendingPathComponent("vae.safetensors"))["vae.c"]!.dtype, .float16)
        // manifest on disk == returned, hashes verify
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("qiu-model.json"))) as! [String: Any]
        XCTAssertEqual(j["model"] as? String, "vosr-2.0"); XCTAssertEqual(j["dtype"] as? String, "float16")
        XCTAssertEqual((j["source"] as! [String: Any])["repo"] as? String, "CSWRY/VOSR")
        XCTAssertEqual((j["source"] as! [String: Any])["revision"] as? String, "abc")
        XCTAssertEqual(((j["source"] as! [String: Any])["files"] as! [[String: Any]]).count, 1)
        let files = j["files"] as! [[String: Any]]
        XCTAssertEqual(files.count, 5)
        for f in files {
            let (s, n) = try VOSRConverter.sha256(of: out.appendingPathComponent(f["path"] as! String))
            XCTAssertEqual(f["sha256"] as? String, s); XCTAssertEqual(f["bytes"] as? Int, n)
        }
        XCTAssertEqual((m["files"] as! [[String: Any]]).count, 5)
        // refuses to overwrite
        XCTAssertThrowsError(try VOSRConverter.convert(input, expected: expected, to: out))
        // a tensor of an unsupported dtype is refused
        try save(arrays: ["dit.a": a.asType(.int32), "dit.b": b], url: d.appendingPathComponent("dit.safetensors"))
        XCTAssertThrowsError(try VOSRConverter.convert(input, expected: expected, to: d.appendingPathComponent("models/other")))
        XCTAssertFalse(FileManager.default.fileExists(atPath: d.appendingPathComponent("models/other.part").path))
    }
}

/// fp32 parity of the DiT and of the whole pipeline against the goldens (one model load, released in `tearDown`).
final class VOSRB3bPipelineParityTests: MLXTestCase {
    override class func tearDown() { FP32Stack.release(); super.tearDown() }

    func testDiTKeyTableEqualsCheckpoint() throws {
        let p = try FP32Stack.get()
        let header = try VOSRPaths.headerKeys(B3bPaths.ditSafetensors)
        XCTAssertEqual(p.dit.consumedKeys.sorted(), header)
        XCTAssertEqual(Set(p.dit.consumedKeys).count, p.dit.consumedKeys.count, "a key was consumed twice")
        XCTAssertEqual(header.count, 849)
        print("DiT key table: \(p.dit.consumedKeys.count) keys consumed once each == checkpoint header keys")
    }

    func testRopeBufferEqualsFormula() throws {
        let p = try FP32Stack.get()
        let (c, s) = p.dit.computedTrainRope()
        let rc = relL2(c, p.dit.rope(grid: 32).cos), rs = relL2(s, p.dit.rope(grid: 32).sin)
        print("[rope] formula vs checkpoint buffer: cos relL2 \(rc) maxAbs \(maxAbs(c, p.dit.rope(grid: 32).cos)), sin relL2 \(rs) maxAbs \(maxAbs(s, p.dit.rope(grid: 32).sin))")
        XCTAssertLessThanOrEqual(rc, 1e-6); XCTAssertLessThanOrEqual(rs, 1e-6)
    }

    func runDiT(_ g: [String: MLXArray], inp: String, u: String, t: String, fea: String, label: String) throws {
        let p = try FP32Stack.get()
        var blocks: [String: MLXArray] = [:]
        let out = p.dit(nhwc(g[inp]!), t: g[t]![0].item(Float.self), fea: g[fea]!, trace: { blocks[$0] = $1 })
        eval(out)
        let ref = nhwc(g[u]!)
        XCTAssertEqual(out.shape, ref.shape)
        let e = relL2(out, ref)
        var worst = ("", Float(0))
        for i in 0 ..< 36 { let n = "dit_block\(i)"; if let b = blocks[n] { let v = b.abs().max().item(Float.self); if v > worst.1 { worst = (n, v) } } }
        print("[dit \(label)] u relL2 \(e) maxAbs \(maxAbs(out, ref)) (ref max \(ref.abs().max().item(Float.self))); largest activation \(worst)")
        XCTAssertLessThanOrEqual(e, 1e-4, label)
    }

    func testDiTParity48x48x2() throws { try runDiT(try VOSRPaths.golden("48x48_x2"), inp: "dit_inp", u: "dit_u", t: "dit_t", fea: "dino_fea0", label: "48x48_x2") }
    func testDiTParity48x48x4() throws { try runDiT(try VOSRPaths.golden("48x48_x4"), inp: "dit_inp", u: "dit_u", t: "dit_t", fea: "dino_fea0", label: "48x48_x4") }
    func testDiTParityTile0Tile3() throws {
        let g = try VOSRPaths.golden("tiled_192x160_x2")
        for k in [0, 3] { try runDiT(g, inp: "tile\(k)_inp", u: "tile\(k)_u", t: "tile\(k)_t", fea: "tile\(k)_fea0", label: "tiled tile\(k)") }
    }

    func runPipeline(_ name: String, scale: Int, tiling: VOSRTiling? = nil, expectTiles: Int) throws {
        let p = try FP32Stack.get()
        let g = try VOSRPaths.golden(name)
        var tr: [String: MLXArray] = [:]
        var events: [String] = []
        let out = try p.upscale(lq: rawLQ(g), scale: scale, seed: 0, noise: nhwc(g["noise_z"]!), colourFix: true, tiling: tiling,
                                trace: { tr[$0] = $1 }, onProgress: { k, n, ph in events.append("\(ph)\(k)/\(n)") })
        let ref = g["final_f32"]!.expandedDimensions(axis: 0)
        XCTAssertEqual(out.shape, ref.shape)
        let e = relL2(out, ref), m = maxAbs(out, ref)
        print("[pipeline \(name)] stages: lq maxAbs \(maxAbs(tr["lq"]!, nhwc(g["lq"]!))), lq_latent relL2 \(relL2(tr["lq_latent"]!, nhwc(g["lq_latent"]!))),",
              "sr_tensor relL2 \(relL2(tr["sr_tensor"]!, nhwc(g["sr_tensor"]!))) maxAbs \(maxAbs(tr["sr_tensor"]!, nhwc(g["sr_tensor"]!)))")
        if let sl = g["sr_latent"] { print("[pipeline \(name)] sr_latent relL2 \(relL2(tr["sr_latent"]!, nhwc(sl)))") }
        let (n8, m8) = levelMismatch(tr["sr_u8"]!, g["sr_u8"]!)
        print("[pipeline \(name)] sr_u8 values differing \(n8)/\(g["sr_u8"]!.size) (max level diff \(m8)); FINAL relL2 \(e) maxAbs \(m) tiles \(expectTiles)")
        print("[pipeline \(name)] progress: \(events.joined(separator: " "))")
        XCTAssertEqual(events.count, expectTiles + 2)
        XCTAssertEqual(events.first, "encode0/\(expectTiles)"); XCTAssertEqual(events.last, "decode\(expectTiles)/\(expectTiles)")
        XCTAssertLessThanOrEqual(e, 1e-3, name)
        XCTAssertLessThanOrEqual(m, 1e-2, name)
    }

    func testPipelineParity48x48x2() throws { try runPipeline("48x48_x2", scale: 2, expectTiles: 1) }
    func testPipelineParity48x48x4() throws { try runPipeline("48x48_x4", scale: 4, expectTiles: 1) }
    func testTiledPipelineParity192x160x2() throws {
        try runPipeline("tiled_192x160_x2", scale: 2, tiling: VOSRTiling(latentTile: 32, overlapPx: 32), expectTiles: 4)
    }

    /// 64x48 (W x H) x2 -> square latent tiles of side 12 over a 12x16 latent (2 tiles); runs, finite, [0,1].
    func testNonSquareRuns() throws {
        let p = try FP32Stack.get()
        let g = try VOSRPaths.golden("64x48_x2")
        let lq = rawLQ(g)
        XCTAssertEqual(lq.shape, [1, 48, 64, 3])
        XCTAssertEqual(try p.tileCount(height: 96, width: 128), 2)
        let out = try p.upscale(lq: lq, scale: 2, seed: 7, colourFix: true)
        XCTAssertEqual(out.shape, [1, 96, 128, 3])
        XCTAssertTrue(all(isFinite(out)).item(Bool.self))
        XCTAssertGreaterThanOrEqual(out.min().item(Float.self), 0); XCTAssertLessThanOrEqual(out.max().item(Float.self), 1)
        // MLX RNG noise: deterministic for a seed, different for another seed
        let again = try p.upscale(lq: lq, scale: 2, seed: 7, colourFix: true)
        XCTAssertEqual(maxAbs(out, again), 0)
        let other = try p.upscale(lq: lq, scale: 2, seed: 8, colourFix: true)
        XCTAssertGreaterThan(maxAbs(out, other), 0)
        // golden-vs-own sanity: output close (not identical) to the plain bicubic LQ (colour-fixed SR keeps low frequencies)
        let lqRef = g["lq_u8"]!.asType(.float32) / 255
        print("[nonsquare 64x48_x2] out \(out.shape) finite; relL2 vs bicubic LQ \(relL2(out[0], lqRef)); seed7 vs seed8 maxAbs \(maxAbs(out, other))")
    }

    /// Odd sizes: 37x29 x2 (not a multiple of 8) -> padded internally, cropped back.
    func testNonMultipleOf8() throws {
        let p = try FP32Stack.get()
        let g = try VOSRPaths.golden("48x48_x2")
        let lq = rawLQ(g)[0..., 0 ..< 37, 0 ..< 29, 0...]
        let out = try p.upscale(lq: lq, scale: 2, seed: 1, colourFix: true)
        XCTAssertEqual(out.shape, [1, 74, 58, 3])
        XCTAssertTrue(all(isFinite(out)).item(Bool.self))
    }

    func testCancellationAndNofix() throws {
        let p = try FP32Stack.get()
        let g = try VOSRPaths.golden("tiled_192x160_x2")
        struct Cancel: Error {}
        var seen: [String] = []
        XCTAssertThrowsError(try p.upscale(lq: rawLQ(g), scale: 2, seed: 0, noise: nhwc(g["noise_z"]!), colourFix: true,
                                           tiling: VOSRTiling(latentTile: 32), onProgress: { k, n, ph in
            seen.append("\(ph)\(k)/\(n)")
            if ph == .denoise && k == 1 { throw Cancel() }
        })) { XCTAssertTrue($0 is Cancel) }
        XCTAssertEqual(seen, ["encode0/4", "denoise0/4", "denoise1/4"])
        // nofix == sr_u8 / 255
        let g2 = try VOSRPaths.golden("48x48_x2")
        let nf = try p.upscale(lq: rawLQ(g2), scale: 2, seed: 0, noise: nhwc(g2["noise_z"]!), colourFix: false)
        let (n, m) = levelMismatch((nf[0] * 255).round(), g2["sr_u8"]!)
        print("[nofix 48x48_x2] sr_u8 values differing \(n) max level \(m)")
        XCTAssertLessThanOrEqual(m, 1)
    }
}

/// Production path: the converted fp16 folder, fp16 compute, golden noise.
final class VOSRB3bZFP16ProductionTests: MLXTestCase {
    func testConvertedFolderLoadsAndRuns() throws {
        try XCTSkipUnless(B3bPaths.stored["meta/qiu-model.json"] != nil,
                          "vosr-2.0 (native) not installed in the dev store \(DevStore.root.path)")
        let p = try VOSRPipeline(dit: B3bPaths.storedFile("dit/dit.safetensors"),
                                ditArgs: B3bPaths.storedFile("dit/args.json"),
                                vae: B3bPaths.storedFile("vae/vae.safetensors"),
                                vaeConfig: B3bPaths.storedFile("vae/vae-config.json"),
                                dino: B3bPaths.storedFile("dino/dino.safetensors"), dtype: .float16)
        XCTAssertEqual(p.dit.consumedKeys.count, 849)
        let g = try VOSRPaths.golden("48x48_x4")
        let out = try p.upscale(lq: rawLQ(g), scale: 4, seed: 0, noise: nhwc(g["noise_z"]!), colourFix: true)
        let ref = g["final_f32"]!.expandedDimensions(axis: 0)
        let e = relL2(out, ref), m = maxAbs(out, ref)
        print("[fp16 pipeline 48x48_x4] FINAL relL2 \(e) maxAbs \(m)")
        XCTAssertLessThanOrEqual(e, 1e-2)
        // tiled fp16 as well
        let gt = try VOSRPaths.golden("tiled_192x160_x2")
        let ot = try p.upscale(lq: rawLQ(gt), scale: 2, seed: 0, noise: nhwc(gt["noise_z"]!), colourFix: true, tiling: VOSRTiling(latentTile: 32))
        let et = relL2(ot, gt["final_f32"]!.expandedDimensions(axis: 0))
        print("[fp16 pipeline tiled_192x160_x2] FINAL relL2 \(et) maxAbs \(maxAbs(ot, gt["final_f32"]!.expandedDimensions(axis: 0)))")
        // the converted manifest hashes verify (its file names are the last components of the store's logical paths)
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: B3bPaths.storedFile("meta/qiu-model.json"))) as! [String: Any]
        for f in j["files"] as! [[String: Any]] {
            let name = f["path"] as! String
            let logical = try XCTUnwrap(B3bPaths.stored.keys.first { ($0 as NSString).lastPathComponent == name }, name)
            let (s, n) = try VOSRConverter.sha256(of: B3bPaths.storedFile(logical))
            XCTAssertEqual(f["sha256"] as? String, s); XCTAssertEqual(f["bytes"] as? Int, n)
        }
    }
}
