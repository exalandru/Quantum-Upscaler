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
        XCTAssertLessThan(pv.relL2, 6e-3)   // TOLERANCE: to be measured on q8 at the first GPU run
        XCTAssertLessThan(pt.relL2, 6e-3)   // TOLERANCE: to be measured on q8 at the first GPU run
        XCTAssertLessThan(pe.relL2, 6e-3)   // TOLERANCE: to be measured on q8 at the first GPU run
        var gv = blk["vid_in.0"]!, gt = blk["txt_in.0"]!
        var worst: Float = 0, worstTxt: Float = 0
        var rows: [String] = []
        for i in 0 ..< dit.cfg.layers {
            let r = dit.runBlock(i, vid: gv, txt: gt, emb: emb, shape: shape)
            gv = blk["block\(i).0"]!; gt = blk["block\(i).1"]!
            let pvb = parity(r.vid, gv), ptb = parity(r.txt, gt)
            worst = max(worst, pvb.relL2); worstTxt = max(worstTxt, ptb.relL2)
            rows.append("block \(i): vid \(pvb.relL2) txt \(ptb.relL2)")
            XCTAssertLessThan(pvb.relL2, 2e-2, "block \(i) vid")   // TOLERANCE: to be measured on q8 at the first GPU run
            XCTAssertLessThan(ptb.relL2, 2e-2, "block \(i) txt")   // TOLERANCE: to be measured on q8 at the first GPU run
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
        XCTAssertLessThan(p.relL2, 6e-2)   // TOLERANCE: to be measured on q8 at the first GPU run
        let vae = try loadArrays(url: try Paths.golden("dit_small_3b", "vae_decode_1.safetensors"))
        let noise = call["vid"]![0..., 0 ..< 16]
        let x0 = try dit.denoiseOneStep(noise: noise, condition: call["vid"]![0..., 16...], shape: shape, txt: call["txt"]!)
        let ref = ncthwToNthwc(vae["z"]!).reshaped(-1, 16).asType(.float32) * 0.9152
        let px = parity(x0, ref)
        print("[parity 3B] one-step latent vs numz decode input: \(px)")
        XCTAssertLessThan(px.relL2, 8e-2)   // TOLERANCE: to be measured on q8 at the first GPU run
    }
}