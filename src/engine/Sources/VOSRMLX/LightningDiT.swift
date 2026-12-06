import Foundation
import MLX
import MLXFast
import MLXNN

/// `VOSR2/args.json` -> the LightningDiT hyper-parameters (+ the pipeline values the DiT needs).
/// Only the configuration the shipped checkpoint uses is supported; anything else throws instead of silently differing.
public struct LightningDiTConfig: Sendable {
    public var resolution = 512
    public var patchSize = 2
    public var dim = 1536
    public var depth = 36
    public var numHeads = 24
    public var mlpRatio = 4
    public var encDim = 1024
    public var encdimRatio = 3
    public var inChannels = 32
    public var outChannels = 16
    public var dinov2Size = 448
    public var layerList = [17]
    public var tStart: Float = 0
    public var tEnd: Float = 1
    public var eps: Float = 1e-6

    public init() {}

    public init(argsURL: URL) throws {
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: argsURL)) as! [String: Any]
        func int(_ k: String) throws -> Int {
            guard let v = (j[k] as? NSNumber)?.intValue else { throw VOSRWeightError.inconsistent("args.json: missing \(k)") }
            return v
        }
        func flag(_ k: String) -> Bool { (j[k] as? NSNumber)?.boolValue ?? false }
        resolution = try int("resolution"); patchSize = try int("patch_size"); dim = try int("dim")
        depth = try int("depth"); numHeads = try int("num_heads"); mlpRatio = try int("mlp_ratio")
        encDim = try int("enc_dim"); encdimRatio = try int("encdim_ratio"); dinov2Size = try int("dinov2_size")
        layerList = (j["layer_dinov2b_list"] as? [NSNumber])?.map { $0.intValue } ?? []
        tStart = (j["t_start"] as? NSNumber)?.floatValue ?? 0
        tEnd = (j["t_end"] as? NSNumber)?.floatValue ?? 1
        guard flag("use_qknorm"), flag("use_swiglu"), flag("use_rope"), flag("use_rmsnorm"), !flag("wo_shift") else {
            throw VOSRWeightError.inconsistent("args.json: only qknorm+swiglu+rope+rmsnorm, wo_shift=false is ported")
        }
        guard (j["ae_type"] as? String) == "qwen", (j["enc_type"] as? String) == "dinov2l" else {
            throw VOSRWeightError.inconsistent("args.json: only ae_type=qwen / enc_type=dinov2l is ported")
        }
        // The reference defaults a missing key to True; the shipped one-step model has an explicit false.
        guard let aux = j["auxiliary_time_cond"] as? NSNumber, !aux.boolValue else {
            throw VOSRWeightError.inconsistent("args.json: auxiliary_time_cond must be false (no r_embedder)")
        }
        guard layerList.count == 1 else { throw VOSRWeightError.inconsistent("args.json: num_fused_layers must be 1") }
        guard dim % numHeads == 0, (dim / numHeads) % 4 == 0 else { throw VOSRWeightError.inconsistent("bad head dim") }
    }

    public var headDim: Int { dim / numHeads }
    /// SwiGLUFFN(hidden, int(2/3 * mlp_hidden)).
    public var swigluHidden: Int { Int(2.0 / 3.0 * Double(dim * mlpRatio)) }
    /// Patch grid side the checkpoint's `feat_rope` buffer was built for (`input_size // patch_size`).
    public var trainGrid: Int { resolution / 8 / patchSize }
}

private final class DLinear {
    let w: MLXArray, b: MLXArray
    init(_ ws: VOSRWeights, _ p: String, inF: Int, outF: Int, dt: DType) throws {
        w = try ws.take("\(p).weight", shape: [outF, inF]).asType(dt)
        b = try ws.take("\(p).bias", shape: [outF]).asType(dt)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { addMM(b, x, w.T) }
}

/// RMSNorm of `models/rmsnorm.py` (eps 1e-6, fp32 normalisation, then `* weight`).
private final class DRMSNorm {
    let w: MLXArray, eps: Float
    init(_ ws: VOSRWeights, _ key: String, dim: Int, eps: Float, dt: DType) throws {
        w = try ws.take(key, shape: [dim]).asType(dt)
        self.eps = eps
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: w, eps: eps) }
}

/// cos/sin tables `[N, headDim]` of `_get_dynamic_rope` for a `g x g` patch grid (fp32).
private func ropeTables(grid g: Int, headDim: Int, trainGrid: Int) -> (cos: MLXArray, sin: MLXArray) {
    let half = headDim / 2                                   // reference `dim=half_head_dim`
    let ar = MLXArray(Array(stride(from: 0, to: half, by: 2)).map { Float($0) })   // arange(0,half,2)[: half//2]
    let freqs = 1.0 / pow(MLXArray(Float(10000)), ar / Float(half))                // [half/2]
    let t = MLXArray((0 ..< g).map { Float($0) }) / Float(g) * Float(trainGrid)
    var f = t.expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)     // [g, half/2]
    f = repeated(f, count: 2, axis: 1)                                              // '... n -> ... (n r)'
    let fh = broadcast(f.expandedDimensions(axis: 1), to: [g, g, half])
    let fw = broadcast(f.expandedDimensions(axis: 0), to: [g, g, half])
    let all = concatenated([fh, fw], axis: -1).reshaped(g * g, headDim)
    return (cos(all), sin(all))
}

private func rotateHalf(_ x: MLXArray) -> MLXArray {
    let s = x.shape
    let xr = x.reshaped(Array(s.dropLast()) + [s.last! / 2, 2])
    let x1 = xr[.ellipsis, 0], x2 = xr[.ellipsis, 1]
    return stacked([-x2, x1], axis: -1).reshaped(s)
}

private final class DiTBlock {
    let norm1: DRMSNorm, norm2: DRMSNorm
    let qkv: DLinear, proj: DLinear, qNorm: DRMSNorm, kNorm: DRMSNorm
    let cq: DLinear, ck: DLinear, cv: DLinear, cproj: DLinear, cqNorm: DRMSNorm, ckNorm: DRMSNorm
    let w12: DLinear, w3: DLinear
    let table: MLXArray                 // [6, dim]
    let heads: Int, hd: Int, dim: Int

    init(_ w: VOSRWeights, _ p: String, cfg: LightningDiTConfig, dt: DType) throws {
        dim = cfg.dim; heads = cfg.numHeads; hd = cfg.headDim
        let d = cfg.dim, e = cfg.eps
        norm1 = try DRMSNorm(w, "\(p).norm1.weight", dim: d, eps: e, dt: dt)
        norm2 = try DRMSNorm(w, "\(p).norm2.weight", dim: d, eps: e, dt: dt)
        qkv = try DLinear(w, "\(p).attn.qkv", inF: d, outF: 3 * d, dt: dt)
        proj = try DLinear(w, "\(p).attn.proj", inF: d, outF: d, dt: dt)
        qNorm = try DRMSNorm(w, "\(p).attn.q_norm.weight", dim: hd, eps: e, dt: dt)
        kNorm = try DRMSNorm(w, "\(p).attn.k_norm.weight", dim: hd, eps: e, dt: dt)
        cq = try DLinear(w, "\(p).cross_attn.q_linear", inF: d, outF: d, dt: dt)
        ck = try DLinear(w, "\(p).cross_attn.k_linear", inF: d, outF: d, dt: dt)
        cv = try DLinear(w, "\(p).cross_attn.v_linear", inF: d, outF: d, dt: dt)
        cproj = try DLinear(w, "\(p).cross_attn.proj", inF: d, outF: d, dt: dt)
        cqNorm = try DRMSNorm(w, "\(p).cross_attn.q_norm.weight", dim: hd, eps: e, dt: dt)
        ckNorm = try DRMSNorm(w, "\(p).cross_attn.k_norm.weight", dim: hd, eps: e, dt: dt)
        w12 = try DLinear(w, "\(p).mlp.w12", inF: d, outF: 2 * cfg.swigluHidden, dt: dt)
        w3 = try DLinear(w, "\(p).mlp.w3", inF: cfg.swigluHidden, outF: d, dt: dt)
        table = try w.take("\(p).scale_shift_table", shape: [6, d]).asType(dt)
    }

    /// x `[B,N,D]`, c0 `[B,6D]`, z `[B,Nz,D]` (already `mlp_ca(layer_norm(fea))`), rope tables `[N,hd]`.
    func callAsFunction(_ x: MLXArray, c0: MLXArray, z: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1)
        let m = table.expandedDimensions(axis: 0) + c0.reshaped(b, 6, dim)       // [B,6,D]
        let shiftMsa = m[0..., 0 ..< 1, 0...], scaleMsa = m[0..., 1 ..< 2, 0...], gateMsa = m[0..., 2 ..< 3, 0...]
        let shiftMlp = m[0..., 3 ..< 4, 0...], scaleMlp = m[0..., 4 ..< 5, 0...], gateMlp = m[0..., 5 ..< 6, 0...]

        // self attention with qk-norm + rope
        let h1 = norm1(x) * (1 + scaleMsa) + shiftMsa
        let t = qkv(h1).reshaped(b, n, 3, heads, hd)
        var q = qNorm(t[0..., 0..., 0, 0..., 0...])                               // [B,N,H,hd]
        var k = kNorm(t[0..., 0..., 1, 0..., 0...])
        let v = t[0..., 0..., 2, 0..., 0...].transposed(0, 2, 1, 3)
        q = q.transposed(0, 2, 1, 3); k = k.transposed(0, 2, 1, 3)
        let cs = cos.asType(q.dtype), sn = sin.asType(q.dtype)
        q = q * cs + rotateHalf(q) * sn
        k = k * cs + rotateHalf(k) * sn
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(hd).squareRoot(), mask: .none)
        var y = x + gateMsa * proj(o.transposed(0, 2, 1, 3).reshaped(b, n, dim))

        // cross attention on the DINOv2 features (no norm, no gate)
        let nz = z.dim(1)
        let cqh = cqNorm(cq(y).reshaped(b, n, heads, hd)).transposed(0, 2, 1, 3)
        let ckh = ckNorm(ck(z).reshaped(b, nz, heads, hd)).transposed(0, 2, 1, 3)
        let cvh = cv(z).reshaped(b, nz, heads, hd).transposed(0, 2, 1, 3)
        let co = MLXFast.scaledDotProductAttention(queries: cqh, keys: ckh, values: cvh, scale: 1 / Float(hd).squareRoot(), mask: .none)
        y = y + cproj(co.transposed(0, 2, 1, 3).reshaped(b, n, dim))

        // SwiGLU
        let h2 = norm2(y) * (1 + scaleMlp) + shiftMlp
        let x12 = w12(h2)
        let half = x12.dim(-1) / 2
        let hidden = silu(x12[0..., 0..., 0 ..< half]) * x12[0..., 0..., half...]
        return y + gateMlp * w3(hidden)
    }
}

/// VOSR 2.0 LightningDiT (`models/lightningdit.py`, `forward_flexible`), channels-last.
/// Input `[B,h,w,32]` (= concat(lq_latent, z), `h == w`, multiple of `patchSize`), output `[B,h,w,16]`.
/// Every one of the checkpoint's 849 tensors is consumed exactly once (`feat_rope.*` included: they are the rope
/// tables for the training grid and are used verbatim when the grid matches, shape-checked against the formula).
public final class LightningDiT {
    public let config: LightningDiTConfig
    public let dtype: VOSRComputeDType
    private let patchW: MLXArray, patchB: MLXArray
    private let tEmb0: DLinear, tEmb2: DLinear
    private let tBlock: DLinear
    private let lnW: MLXArray, lnB: MLXArray
    private let mlpCa1: DLinear, mlpCa2: DLinear
    private let blocks: [DiTBlock]
    private let finalNorm: DRMSNorm
    private let finalMod: DLinear, finalLinear: DLinear
    private let trainCos: MLXArray, trainSin: MLXArray
    private var ropeCache: [Int: (MLXArray, MLXArray)] = [:]
    public private(set) var consumedKeys: [String] = []

    public convenience init(safetensors url: URL, config: LightningDiTConfig, dtype: VOSRComputeDType = .float32) throws {
        try self.init(weights: VOSRWeights(safetensors: url), config: config, dtype: dtype)
    }

    public init(weights w: VOSRWeights, config: LightningDiTConfig, dtype: VOSRComputeDType = .float32) throws {
        self.config = config
        self.dtype = dtype
        let dt = dtype.mlx, d = config.dim, ps = config.patchSize
        patchW = contiguous(try w.take("x_embedder.proj.weight", shape: [d, config.inChannels, ps, ps]).transposed(0, 2, 3, 1)).asType(dt)
        patchB = try w.take("x_embedder.proj.bias", shape: [d]).asType(dt)
        tEmb0 = try DLinear(w, "t_embedder.mlp.0", inF: 256, outF: d, dt: dt)
        tEmb2 = try DLinear(w, "t_embedder.mlp.2", inF: d, outF: d, dt: dt)
        tBlock = try DLinear(w, "t_block.1", inF: d, outF: 6 * d, dt: dt)
        lnW = try w.take("layer_norm.weight", shape: [config.encDim]).asType(dt)
        lnB = try w.take("layer_norm.bias", shape: [config.encDim]).asType(dt)
        mlpCa1 = try DLinear(w, "mlp_ca.fc1", inF: config.encDim, outF: d * config.encdimRatio, dt: dt)
        mlpCa2 = try DLinear(w, "mlp_ca.fc2", inF: d * config.encdimRatio, outF: d, dt: dt)
        var bs: [DiTBlock] = []
        for i in 0 ..< config.depth { bs.append(try DiTBlock(w, "blocks.\(i)", cfg: config, dt: dt)) }
        blocks = bs
        finalNorm = try DRMSNorm(w, "final_layer.norm_final.weight", dim: d, eps: config.eps, dt: dt)
        finalMod = try DLinear(w, "final_layer.adaLN_modulation.1", inF: d, outF: 2 * d, dt: dt)
        finalLinear = try DLinear(w, "final_layer.linear", inF: d, outF: ps * ps * config.outChannels, dt: dt)
        let g = config.trainGrid
        trainCos = try w.take("feat_rope.freqs_cos", shape: [g * g, config.headDim]).asType(.float32)
        trainSin = try w.take("feat_rope.freqs_sin", shape: [g * g, config.headDim]).asType(.float32)
        try w.finish()
        consumedKeys = w.consumed
    }

    /// Rope tables for a `g x g` patch grid: the checkpoint buffers for the training grid, else `_get_dynamic_rope`.
    func rope(grid g: Int) -> (cos: MLXArray, sin: MLXArray) {
        if g == config.trainGrid { return (trainCos, trainSin) }
        if let c = ropeCache[g] { return c }
        let r = ropeTables(grid: g, headDim: config.headDim, trainGrid: config.trainGrid)
        ropeCache[g] = r
        return r
    }

    /// Dynamic-rope tables for the training grid, for tests (compare against the checkpoint buffers).
    func computedTrainRope() -> (cos: MLXArray, sin: MLXArray) {
        ropeTables(grid: config.trainGrid, headDim: config.headDim, trainGrid: config.trainGrid)
    }

    /// `TimestepEmbedder.timestep_embedding` (cos, sin; dim 256) + MLP.
    func timeEmbedding(_ t: Float, batch: Int) -> MLXArray {
        let half = 128
        let freqs = exp(-Float(log(10000.0)) * MLXArray((0 ..< half).map { Float($0) }) / Float(half))
        let a = MLXArray(t) * freqs
        let e = concatenated([cos(a), sin(a)], axis: -1).expandedDimensions(axis: 0)
        let emb = broadcast(e, to: [batch, 256]).asType(dtype.mlx)
        return tEmb2(silu(tEmb0(emb)))
    }

    /// `x` NHWC `[B,h,w,32]`, `t` the (single) time value, `fea` the DINOv2 feature `[B,Nz,enc_dim]`.
    public func callAsFunction(_ x: MLXArray, t: Float, fea: MLXArray, trace: VOSRTrace? = nil) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), ps = config.patchSize, d = config.dim
        precondition(h == w, "forward_flexible only supports square inputs")
        precondition(h % ps == 0, "latent side must be a multiple of the patch size")
        let g = h / ps
        var tok = conv2d(x.asType(dtype.mlx), patchW, stride: IntOrPair(ps), padding: IntOrPair(0)) + patchB
        tok = tok.reshaped(b, g * g, d)
        trace?("dit_x_embed", tok)

        let c = timeEmbedding(t, batch: b)                                  // [B,D]
        let c0 = tBlock(silu(c))                                            // [B,6D]
        var z = MLXFast.layerNorm(fea.asType(dtype.mlx), weight: lnW, bias: lnB, eps: 1e-5)   // nn.LayerNorm default eps
        z = mlpCa2(geluApproximate(mlpCa1(z)))
        let (cs, sn) = rope(grid: g)

        for (i, blk) in blocks.enumerated() {
            tok = blk(tok, c0: c0, z: z, cos: cs, sin: sn)
            if trace != nil { trace?("dit_block\(i)", tok) }
        }

        let ms = finalMod(silu(c))
        let shift = ms[0..., 0 ..< d].expandedDimensions(axis: 1), scale = ms[0..., d...].expandedDimensions(axis: 1)
        let y = finalLinear(finalNorm(tok) * (1 + scale) + shift)           // [B,N,ps*ps*C]
        trace?("dit_final", y)
        // unpatchify: reshape(B,h,w,p,p,C) -> 'nhwpqc->nchpwq' (channels last: [B,h,p,w,q,C])
        let co = config.outChannels
        return y.reshaped(b, g, g, ps, ps, co).transposed(0, 1, 3, 2, 4, 5).reshaped(b, g * ps, g * ps, co)
    }
}
