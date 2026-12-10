import MLXTestSupport
import XCTest
import MLX
@testable import SeedVR2MLX

/// SeedVR2 3B (numz `configs_3b`): the quantised key table of the store-installed q8 checkpoint, and parity
/// against numz bf16 goldens (`dit_small_3b`: same 21-frame clip crop as `dit_small`). Skips when the model
/// is not installed in the dev store.
final class DiT3BKeyTests: MLXTestCase {
    func testKeyTableMatchesNumzModelDefinition() throws {
        // Fixtures/keys/3b.txt is derived from numz's model definition; the Swift table (loader and converter) must equal it
        let table = try Paths.keyTable("3b")
        let ours = ditExpectedKeys(.b3)
        XCTAssertEqual(ours.count, 635); XCTAssertEqual(Set(ours), table)
        XCTAssertEqual(ditExpectedKeys(.b7).count, 1128)
    }
    func testConfig() {
        let c = DiTConfig.b3
        XCTAssertEqual(c.dim, 2560); XCTAssertEqual(c.heads, 20); XCTAssertEqual(c.headDim, 128); XCTAssertEqual(c.layers, 32)
        XCTAssertEqual(c.mmLayers, 10); XCTAssertEqual(c.mlpHidden, 6912); XCTAssertEqual(c.embDim, 15360)
        XCTAssertFalse(c.isShared(layer: 9)); XCTAssertTrue(c.isShared(layer: 10))
        XCTAssertEqual(DiTConfig.forModel("3b").dim, 2560); XCTAssertEqual(DiTConfig.forModel("7b_sharp").dim, 3072)
        XCTAssertEqual(DiTConfig.b7.mlpHidden, 12288)
    }
    func testKeysEqualCheckpoint() throws {
        guard let url = Paths.installedDiT(modelId: "seedvr2-3b", variant: "q8") else {
            throw XCTSkip("seedvr2-3b q8 not installed in the dev store \(DevStore.root.path)")
        }
        let ws = try WeightStore(safetensors: url)
        XCTAssertEqual(Set(ws.keys), ditQuantisedKeyTable(.b3))
        XCTAssertEqual(ws.keys.count, 1055)   // 635 keys + 210 quantised weights x (scales + biases)
    }
}

/// Noise-level guard: the q8 + bf16 port against the official bf16 run (numz 4490bd1, MPS) of the same checkpoint (ByteDance
/// SeedVR2-3B revision 37255ff, golden `dit_small_3b`). Correctness is carried by `DiT3BExactAgainstQ8TwinTests`; the bounds are
/// 1.25 x the values measured on this golden.
final class DiT3BParityTests: MLXTestCase {
    func loadSmall() throws -> (SeedVR2DiT, [String: MLXArray], [String: MLXArray]) {
        guard let url = Paths.installedDiT(modelId: "seedvr2-3b", variant: "q8") else {
            throw XCTSkip("seedvr2-3b q8 not installed in the dev store \(DevStore.root.path)")
        }
        let call = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_call1.safetensors"))
        let blk = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_blocks1.safetensors"))
        let dit = try SeedVR2DiT.load(from: url, config: .b3, dtype: .bfloat16, ropeAngleDType: .bfloat16)
        try dit.checkQuantisation(bits: 8, groupSize: 64)
        return (dit, call, blk)
    }

    func testEmbedAndBlocks() throws {
        let (dit, call, blk) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let (vid, txt, emb) = dit.embed(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let pv = parity(vid, blk["vid_in.0"]!), pt = parity(txt, blk["txt_in.0"]!), pe = parity(emb, blk["emb_in.0"]!)
        print("[parity 3B] embed vid \(pv.relL2) txt \(pt.relL2) emb \(pe.relL2)")
        XCTAssertLessThan(pv.relL2, 4.03e-3)   // measured 3.22e-3
        XCTAssertLessThan(pt.relL2, 3.36e-3)   // measured 2.69e-3
        XCTAssertLessThan(pe.relL2, 3.77e-3)   // measured 3.01e-3
        var gv = blk["vid_in.0"]!, gt = blk["txt_in.0"]!
        var worst: Float = 0, worstTxt: Float = 0
        var rows: [String] = []
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: emb, shape: shape)
            gv = blk["block\(i).0"]!; gt = blk["block\(i).1"]!
            let pvb = parity(r.vid, gv), ptb = parity(r.txt, gt)
            worst = max(worst, pvb.relL2); worstTxt = max(worstTxt, ptb.relL2)
            rows.append("block \(i): vid \(pvb.relL2) txt \(ptb.relL2)")
            XCTAssertLessThan(pvb.relL2, 1.43e-2, "block \(i) vid")   // worst measured 1.14e-2 (block 30)
            XCTAssertLessThan(ptb.relL2, 1.04e-2, "block \(i) txt")   // worst measured 8.3e-3 (block 9)
        }
        print("[parity 3B] per-block (golden input) worst vid relL2 = \(worst), worst txt = \(worstTxt)\n" + rows.joined(separator: "\n"))
    }

    func testFullForwardAndOneStep() throws {
        let (dit, call, _) = try loadSmall()
        let sh = call["vid_shape"]!.asArray(Int.self)
        let shape = (t: sh[0], h: sh[1], w: sh[2])
        let out = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let p = parity(out, call["out"]!)
        print("[parity 3B] full forward (32 blocks, output norm) vs numz bf16: \(p)")
        XCTAssertLessThan(p.relL2, 6.65e-2)   // measured 5.31e-2
        let vae = try loadArrays(url: try Paths.golden("dit_small_3b", "vae_decode_1.safetensors"))
        let noise = call["vid"]![0..., 0 ..< 16]
        let x0 = try dit.denoiseOneStep(noise: noise, condition: call["vid"]![0..., 16...], shape: shape, txt: call["txt"]!)
        let ref = ncthwToNthwc(vae["z"]!).reshaped(-1, 16).asType(.float32) * 0.9152
        let px = parity(x0, ref)
        print("[parity 3B] one-step latent vs numz decode input: \(px)")
        XCTAssertLessThan(px.relL2, 9.3e-2)   // measured 7.43e-2
    }
}

/// Exact comparison of the port with an fp32 CPU run of the official PyTorch DiT holding the dequantised q8 weights of the
/// store file (`tools/goldens/seedvr2_dit_exact.py`, written to `dit_small_3b/exact/q8_twin.safetensors`): same bytes, same
/// inputs (`dit_call1`), float32 on both sides, so the only difference left is float32 rounding.
final class DiT3BExactAgainstQ8TwinTests: MLXTestCase {
    func load() throws -> (SeedVR2DiT, [String: MLXArray], [String: MLXArray], (t: Int, h: Int, w: Int)) {
        guard let url = Paths.installedDiT(modelId: "seedvr2-3b", variant: "q8") else {
            throw XCTSkip("seedvr2-3b q8 not installed in the dev store \(DevStore.root.path)")
        }
        let call = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_call1.safetensors"))
        let twin = try loadArrays(url: try Paths.golden("dit_small_3b", "exact/q8_twin.safetensors"))
        let dit = try SeedVR2DiT.load(from: url, config: .b3, dtype: .float32, ropeAngleDType: .float32)
        try dit.checkQuantisation(bits: 8, groupSize: 64)
        let sh = call["vid_shape"]!.asArray(Int.self)
        return (dit, call, twin, (t: sh[0], h: sh[1], w: sh[2]))
    }

    func testEmbeddingMatchesTwin() throws {
        let (dit, call, twin, shape) = try load()
        let (vid, txt, emb) = dit.embed(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let pv = parity(vid, twin["embed.vid"]!), pt = parity(txt, twin["embed.txt"]!), pe = parity(emb, twin["embed.emb"]!)
        print("[exact 3B] embed vid \(pv.relL2) txt \(pt.relL2) emb \(pe.relL2)")
        XCTAssertLessThan(pv.relL2, 1e-5); XCTAssertLessThan(pt.relL2, 1e-5); XCTAssertLessThan(pe.relL2, 1e-5)
    }

    func testEveryBlockFedTwinInputMatchesTwin() throws {
        let (dit, _, twin, shape) = try load()
        var gv = twin["embed.vid"]!, gt = twin["embed.txt"]!
        let emb = twin["embed.emb"]!
        var rows: [String] = []
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: emb, shape: shape)
            gv = twin["block\(i).vid"]!; gt = twin["block\(i).txt"]!
            let pv = parity(r.vid, gv), pt = parity(r.txt, gt)
            rows.append("block \(i): vid \(pv.relL2) txt \(pt.relL2)")
            XCTAssertLessThan(pv.relL2, 1e-5, "block \(i) vid")
            XCTAssertLessThan(pt.relL2, 1e-5, "block \(i) txt")
        }
        print("[exact 3B]\n" + rows.joined(separator: "\n"))
    }

    func testFullForwardMatchesTwin() throws {
        let (dit, call, twin, shape) = try load()
        let out = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let p = parity(out, twin["out"]!)
        print("[exact 3B] full forward vs twin: \(p)")
        // Chained 32 blocks amplify float32 rounding: the twin run with every weight perturbed by 6e-8 relative (half a float32 ulp,
        // `seedvr2_dit_exact.py --perturb 6e-8`) moves the output by 1.0e-5; the port differs from the twin by 1.5e-5 (measured).
        // 3e-5 is twice the port's measured gap and three times the rounding-scale sensitivity, and is 1e4 below the golden noise.
        XCTAssertLessThan(p.relL2, 3e-5)
    }
}

/// The production configuration (bf16 compute, bf16 RoPE angles) of the 3B q8 file against the exact fp32 twin: the noise
/// the bf16 path adds on the very same weights and inputs. Guards the bf16 path (dtype handling, rounding points) at noise level.
final class DiT3BBf16AgainstQ8TwinTests: MLXTestCase {
    func load() throws -> (SeedVR2DiT, [String: MLXArray], [String: MLXArray], (t: Int, h: Int, w: Int)) {
        guard let url = Paths.installedDiT(modelId: "seedvr2-3b", variant: "q8") else {
            throw XCTSkip("seedvr2-3b q8 not installed in the dev store \(DevStore.root.path)")
        }
        let call = try loadArrays(url: try Paths.golden("dit_small_3b", "dit_call1.safetensors"))
        let twin = try loadArrays(url: try Paths.golden("dit_small_3b", "exact/q8_twin.safetensors"))
        let dit = try SeedVR2DiT.load(from: url, config: .b3, dtype: .bfloat16, ropeAngleDType: .bfloat16)
        let sh = call["vid_shape"]!.asArray(Int.self)
        return (dit, call, twin, (t: sh[0], h: sh[1], w: sh[2]))
    }

    func testEmbeddingBlocksAndForwardAreAtBf16Noise() throws {
        let (dit, call, twin, shape) = try load()
        let (vid, txt, emb) = dit.embed(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let pv = parity(vid, twin["embed.vid"]!), pt = parity(txt, twin["embed.txt"]!), pe = parity(emb, twin["embed.emb"]!)
        print("[bf16 vs twin 3B] embed vid \(pv.relL2) txt \(pt.relL2) emb \(pe.relL2)")
        var gv = twin["embed.vid"]!, gt = twin["embed.txt"]!
        var worstVid: Float = 0, worstTxt: Float = 0
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: twin["embed.emb"]!, shape: shape)
            gv = twin["block\(i).vid"]!; gt = twin["block\(i).txt"]!
            worstVid = max(worstVid, parity(r.vid, gv).relL2); worstTxt = max(worstTxt, parity(r.txt, gt).relL2)
        }
        // the chained run (each block fed the previous block's own output): the curve of the accumulated bf16 noise
        var cv = vid, ct = txt
        var chain: [String] = []
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: cv, txt: ct, emb: emb, shape: shape)
            cv = r.vid; ct = r.txt
            chain.append("chained block \(i): vid \(parity(cv, twin["block\(i).vid"]!).relL2) txt \(parity(ct, twin["block\(i).txt"]!).relL2)")
        }
        print("[bf16 vs twin 3B]\n" + chain.joined(separator: "\n"))
        let out = try dit.forward(vid: call["vid"]!, shape: shape, txt: call["txt"]!, timestep: 1000)
        let po = parity(out, twin["out"]!)
        print("[bf16 vs twin 3B] per-block worst vid \(worstVid) txt \(worstTxt); full forward \(po.relL2)")
        // Bounds are 1.25 x the values measured against the fp32 twin: embed 2.35e-3 / 2.08e-3 / 2.42e-3, per block (fed the twin's
        // input) worst 6.5e-3 (vid) / 1.9e-3 (txt), full forward 8.6e-2.
        XCTAssertLessThan(pv.relL2, 2.95e-3); XCTAssertLessThan(pt.relL2, 2.6e-3); XCTAssertLessThan(pe.relL2, 3.05e-3)
        XCTAssertLessThan(worstVid, 8.2e-3); XCTAssertLessThan(worstTxt, 2.4e-3)
        XCTAssertLessThan(po.relL2, 1.08e-1)
    }
}
