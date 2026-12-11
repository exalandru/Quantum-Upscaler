// HAT-L (Hybrid Attention Transformer) port: official XPixelGroup/HAT hat_arch.py, channels-last [1,H,W,C].
// Residual hybrid attention groups: shifted-window self-attention (shared with DRCT / SwinIR: `SwinWindowAttention`) in parallel with a
// channel-attention conv block, then an overlapping cross-attention block (OCAB: queries from the 16 x 16 windows, keys and values from
// 24 x 24 windows around them, zero padded at the picture border as `nn.Unfold` does).
import Foundation
import MLX
import MLXFast
import MLXNN

public struct HATConfig: Sendable, Equatable {
    public var inChans = 3
    public var embedDim = 180
    public var depths = [Int](repeating: 6, count: 12)
    public var numHeads = [Int](repeating: 6, count: 12)
    public var windowSize = 16
    public var compressRatio = 3
    public var squeezeFactor = 30
    public var convScale: Float = 0.01
    public var overlapRatio = 0.5
    public var mlpRatio = 2.0
    public var upscale = 4
    public var numFeat = 64
    public var imgRange: Float = 1.0
    public var rgbMean: [Float] = [0.4488, 0.4371, 0.4040]
    public var upLrelu: Float = 0.01
    public var lnEps: Float = 1e-5

    public init() {}
    /// HAT-L (4xNomos8kHAT-L_otf): the hyper-parameters of HAT-L_SRx4 in the pinned HAT commit's options; the loader checks every shape.
    public static let hatL = HATConfig()

    var overlapWindow: Int { windowSize + Int(overlapRatio * Double(windowSize)) }
}

enum HATGeometry {
    /// HAT `calculate_rpi_oca`: index of every (query token in the window, key token in the overlapping window) pair into the bias table. The
    /// reference's offset (`ws - wse + 1`) leaves some entries negative; torch indexing wraps them, and so does the port (`wrapped`).
    static func ocaIndex(window ws: Int, overlap wse: Int) -> [Int32] {
        var out = [Int32](repeating: 0, count: ws * ws * wse * wse)
        for q in 0 ..< ws * ws {
            for k in 0 ..< wse * wse {
                let dy = k / wse - q / ws + ws - wse + 1, dx = k % wse - q % ws + ws - wse + 1
                out[q * wse * wse + k] = Int32(dy * (ws + wse - 1) + dx)
            }
        }
        return out
    }

    static func wrapped(_ index: MLXArray, rows: Int) -> MLXArray {
        let i = index.asType(.int32)
        return which(i .< 0, i + Int32(rows), i)
    }
}

/// Channel-attention conv block of a HAT block: conv3x3 (C -> C/3), GELU, conv3x3 (C/3 -> C), squeeze-excitation (pool, 1x1, ReLU, 1x1, sigmoid).
struct CAB {
    let c1: Conv3, c2: Conv3, s1: Linear, s2: Linear
    init(prefix p: String, dim: Int, cfg: HATConfig, ws store: DRCTWeights, dtype: DType) throws {
        let mid = dim / cfg.compressRatio, sq = dim / cfg.squeezeFactor
        c1 = Conv3(w: try store.take("\(p).cab.0.weight", shape: [mid, dim, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).cab.0.bias", shape: [mid]).asType(dtype))
        c2 = Conv3(w: try store.take("\(p).cab.2.weight", shape: [dim, mid, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).cab.2.bias", shape: [dim]).asType(dtype))
        s1 = try pointwise(store, "\(p).cab.3.attention.1", out: sq, inp: dim, dtype: dtype)
        s2 = try pointwise(store, "\(p).cab.3.attention.3", out: dim, inp: sq, dtype: dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = c2(gelu(c1(x)))
        // the pooling sum runs in float32 (a float16 sum over a large map exceeds 65504)
        let pooled = y.asType(.float32).mean(axes: [1, 2], keepDims: true).asType(y.dtype)
        return y * sigmoid(s2(maximum(s1(pooled), 0)))
    }
}

/// Hybrid attention block: window attention and the CAB branch (scaled by `conv_scale`) both read the normalised input.
///
/// The residual stream runs in float32 whatever the compute dtype (as in `DATBlock`): HAT-L's last group ends in a convolution whose output
/// reaches about 2.3e6 (measured on the official network, three pictures) before the final LayerNorm, and the stream before it about 1.5e4,
/// where float16 has a spacing of 8. The LayerNorms and that convolution are float32; the branches compute in `dtype`.
final class HAB {
    let norm1: LayerNormW, norm2: LayerNormW
    let attn: SwinWindowAttention, cab: CAB, fc1: Linear, fc2: Linear
    let shift: Int, convScale: Float, dtype: DType

    init(prefix p: String, dim: Int, heads: Int, shift: Int, cfg: HATConfig, saIndex: MLXArray, ws store: DRCTWeights, dtype: DType) throws {
        self.shift = shift; convScale = cfg.convScale; self.dtype = dtype
        let hidden = Int(Double(dim) * cfg.mlpRatio), win = cfg.windowSize
        func cast(_ a: MLXArray) -> MLXArray { a.asType(dtype) }
        func f32(_ a: MLXArray) -> MLXArray { a.asType(.float32) }
        norm1 = LayerNormW(w: f32(try store.take("\(p).norm1.weight", shape: [dim])), b: f32(try store.take("\(p).norm1.bias", shape: [dim])), eps: cfg.lnEps)
        norm2 = LayerNormW(w: f32(try store.take("\(p).norm2.weight", shape: [dim])), b: f32(try store.take("\(p).norm2.bias", shape: [dim])), eps: cfg.lnEps)
        let qkv = Linear(wT: cast(try store.take("\(p).attn.qkv.weight", shape: [3 * dim, dim])).T, b: cast(try store.take("\(p).attn.qkv.bias", shape: [3 * dim])))
        let proj = Linear(wT: cast(try store.take("\(p).attn.proj.weight", shape: [dim, dim])).T, b: cast(try store.take("\(p).attn.proj.bias", shape: [dim])))
        let table = try store.take("\(p).attn.relative_position_bias_table", shape: [(2 * win - 1) * (2 * win - 1), heads])
        attn = SwinWindowAttention(qkv: qkv, proj: proj, table: table, index: saIndex, heads: heads, ws: win, dim: dim, dtype: dtype)
        cab = try CAB(prefix: "\(p).conv_block", dim: dim, cfg: cfg, ws: store, dtype: dtype)
        fc1 = Linear(wT: cast(try store.take("\(p).mlp.fc1.weight", shape: [hidden, dim])).T, b: cast(try store.take("\(p).mlp.fc1.bias", shape: [hidden])))
        fc2 = Linear(wT: cast(try store.take("\(p).mlp.fc2.weight", shape: [dim, hidden])).T, b: cast(try store.take("\(p).mlp.fc2.bias", shape: [dim])))
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        let n = norm1(x).asType(dtype)
        let convX = cab(n).asType(.float32)
        trace?("\(name)_cab", convX)
        let attnX = attn(n, shift: shift, mask: shift > 0 ? mask : nil).asType(.float32)
        let r = x + attnX + convX * convScale
        return r + fc2(gelu(fc1(norm2(r).asType(dtype)))).asType(.float32)
    }
}

/// Overlapping cross-attention block.
final class OCAB {
    let norm1: LayerNormW, norm2: LayerNormW
    let qkv: Linear, proj: Linear, fc1: Linear, fc2: Linear
    let relBias: MLXArray      // [1, heads, ws*ws, wse*wse]
    let heads: Int, ws: Int, wse: Int, scale: Float, dtype: DType

    init(prefix p: String, dim: Int, heads: Int, cfg: HATConfig, ocaIndex: MLXArray, ws store: DRCTWeights, dtype: DType) throws {
        self.heads = heads; ws = cfg.windowSize; wse = cfg.overlapWindow; self.dtype = dtype
        let hidden = Int(Double(dim) * cfg.mlpRatio)
        func cast(_ a: MLXArray) -> MLXArray { a.asType(dtype) }
        func f32(_ a: MLXArray) -> MLXArray { a.asType(.float32) }
        norm1 = LayerNormW(w: f32(try store.take("\(p).norm1.weight", shape: [dim])), b: f32(try store.take("\(p).norm1.bias", shape: [dim])), eps: cfg.lnEps)
        norm2 = LayerNormW(w: f32(try store.take("\(p).norm2.weight", shape: [dim])), b: f32(try store.take("\(p).norm2.bias", shape: [dim])), eps: cfg.lnEps)
        qkv = Linear(wT: cast(try store.take("\(p).qkv.weight", shape: [3 * dim, dim])).T, b: cast(try store.take("\(p).qkv.bias", shape: [3 * dim])))
        proj = Linear(wT: cast(try store.take("\(p).proj.weight", shape: [dim, dim])).T, b: cast(try store.take("\(p).proj.bias", shape: [dim])))
        fc1 = Linear(wT: cast(try store.take("\(p).mlp.fc1.weight", shape: [hidden, dim])).T, b: cast(try store.take("\(p).mlp.fc1.bias", shape: [hidden])))
        fc2 = Linear(wT: cast(try store.take("\(p).mlp.fc2.weight", shape: [dim, hidden])).T, b: cast(try store.take("\(p).mlp.fc2.bias", shape: [dim])))
        let rows = (ws + wse - 1) * (ws + wse - 1)
        let table = try store.take("\(p).relative_position_bias_table", shape: [rows, heads])
        let idx = HATGeometry.wrapped(ocaIndex, rows: rows).reshaped(-1)
        relBias = cast(table[idx].reshaped(ws * ws, wse * wse, heads).transposed(2, 0, 1)).expandedDimensions(axis: 0)
        scale = Float(pow(Double(dim / heads), -0.5))
    }

    /// kv: [1,H,W,2C] -> [nW, wse*wse, 2C]: the wse x wse windows of stride ws, zero padded by (wse - ws) / 2 at the borders (`nn.Unfold`).
    static func overlapWindows(_ kv: MLXArray, ws: Int, wse: Int) -> MLXArray {
        let (h, w, c) = (kv.dim(1), kv.dim(2), kv.dim(3))
        let pad = (wse - ws) / 2
        let padded = MLX.padded(kv, widths: [0, [pad, pad], [pad, pad], 0])
        let nh = h / ws, nw = w / ws
        func idx(_ n: Int) -> MLXArray { MLXArray((0 ..< n).flatMap { i in (0 ..< wse).map { Int32(i * ws + $0) } }) }
        let g = padded.take(idx(nh), axis: 1).take(idx(nw), axis: 2)               // [1, nh*wse, nw*wse, C]
        return g.reshaped(nh, wse, nw, wse, c).transposed(0, 2, 1, 3, 4).reshaped(nh * nw, wse * wse, c)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3))
        let t = qkv(norm1(x).asType(dtype))
        let q = WindowOps.partition(t[0..., 0..., 0..., 0 ..< c], ws, ws)                      // [nW, ws*ws, C]
        let kvw = Self.overlapWindows(t[0..., 0..., 0..., c...], ws: ws, wse: wse)               // [nW, wse*wse, 2C]
        let nW = q.dim(0), hd = c / heads
        func split(_ a: MLXArray, _ n: Int) -> MLXArray { a.reshaped(nW, n, heads, hd).transposed(0, 2, 1, 3) }
        let o = MLXFast.scaledDotProductAttention(queries: split(q, ws * ws), keys: split(kvw[0..., 0..., 0 ..< c], wse * wse),
                                                  values: split(kvw[0..., 0..., c...], wse * wse), scale: scale, mask: .array(relBias))
        let y = WindowOps.reverse(o.transposed(0, 2, 1, 3).reshaped(nW, ws * ws, c), ws, ws, h, w)
        let r = proj(y).asType(.float32) + x
        return r + fc2(gelu(fc1(norm2(r).asType(dtype)))).asType(.float32)
    }
}

final class RHAG {
    let blocks: [HAB], oca: OCAB, conv: Conv3
    init(group g: Int, cfg: HATConfig, saIndex: MLXArray, ocaIndex: MLXArray, ws store: DRCTWeights, dtype: DType) throws {
        let d = cfg.embedDim, p = "layers.\(g)"
        var bl = [HAB]()
        for i in 0 ..< cfg.depths[g] {
            bl.append(try HAB(prefix: "\(p).residual_group.blocks.\(i)", dim: d, heads: cfg.numHeads[g], shift: i % 2 == 0 ? 0 : cfg.windowSize / 2,
                              cfg: cfg, saIndex: saIndex, ws: store, dtype: dtype))
        }
        blocks = bl
        oca = try OCAB(prefix: "\(p).residual_group.overlap_attn", dim: d, heads: cfg.numHeads[g], cfg: cfg, ocaIndex: ocaIndex, ws: store, dtype: dtype)
        conv = Conv3(w: try store.take("\(p).conv.weight", shape: [d, d, 3, 3]).transposed(0, 2, 3, 1).asType(.float32),
                     b: try store.take("\(p).conv.bias", shape: [d]).asType(.float32))     // float32: its output reaches 2e6 in the last group
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        var y = x
        for (j, b) in blocks.enumerated() {
            y = b(y, mask: mask, trace: trace, name: "\(name)_b\(j)")
            trace?("\(name)_b\(j)", y)
        }
        y = oca(y)
        trace?("\(name)_oca", y)
        let c = conv(y)
        trace?("\(name)_conv", c)
        return c + x
    }
}

public final class HAT {
    public let config: HATConfig
    public let dtype: DType
    let convFirst: Conv3, convAfter: Conv3, convBefore: Conv3, convLast: Conv3
    let up: [Conv3]
    let patchNorm: LayerNormW, finalNorm: LayerNormW
    let groups: [RHAG]
    let mean: MLXArray

    public init(weights store: DRCTWeights, config cfg: HATConfig = .hatL, dtype: DType = .float32) throws {
        config = cfg; self.dtype = dtype
        let d = cfg.embedDim, win = cfg.windowSize, wse = cfg.overlapWindow
        func conv(_ p: String, o: Int, i: Int) throws -> Conv3 {
            Conv3(w: try store.take("\(p).weight", shape: [o, i, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).bias", shape: [o]).asType(dtype))
        }
        func ln(_ p: String) throws -> LayerNormW {   // float32: they act on the float32 residual stream
            LayerNormW(w: try store.take("\(p).weight", shape: [d]).asType(.float32), b: try store.take("\(p).bias", shape: [d]).asType(.float32), eps: cfg.lnEps)
        }
        // the two global index buffers must equal the reference construction (checked, then used)
        let sa = try store.take("relative_position_index_SA", shape: [win * win, win * win])
        let oca = try store.take("relative_position_index_OCA", shape: [win * win, wse * wse])
        guard sa.asType(.int32).asArray(Int32.self) == DRCTGeometry.relativePositionIndex(window: win) else {
            throw DRCTWeightError.inconsistent("relative_position_index_SA differs from the reference construction")
        }
        guard oca.asType(.int32).asArray(Int32.self) == HATGeometry.ocaIndex(window: win, overlap: wse) else {
            throw DRCTWeightError.inconsistent("relative_position_index_OCA differs from the reference construction")
        }
        convFirst = try conv("conv_first", o: d, i: cfg.inChans)
        patchNorm = try ln("patch_embed.norm")
        var gs = [RHAG]()
        for g in 0 ..< cfg.depths.count { gs.append(try RHAG(group: g, cfg: cfg, saIndex: sa, ocaIndex: oca, ws: store, dtype: dtype)) }
        groups = gs
        finalNorm = try ln("norm")
        convAfter = try conv("conv_after_body", o: d, i: d)
        convBefore = try conv("conv_before_upsample.0", o: cfg.numFeat, i: d)
        up = [try conv("upsample.0", o: 4 * cfg.numFeat, i: cfg.numFeat), try conv("upsample.2", o: 4 * cfg.numFeat, i: cfg.numFeat)]
        convLast = try conv("conv_last", o: cfg.inChans, i: cfg.numFeat)
        mean = MLXArray(cfg.rgbMean).reshaped(1, 1, 1, 3).asType(dtype)
        try store.finish()
    }

    public convenience init(safetensors url: URL, config: HATConfig = .hatL, dtype: DType = .float32) throws {
        try self.init(weights: try DRCTWeights(safetensors: url), config: config, dtype: dtype)
    }

    /// Input [1,H,W,3] float32 in [0,1] -> [1,4H,4W,3] float32, not clamped. Any H, W >= 1 (bottom / right padded to the window as the
    /// reference model does before the network).
    public func upscale4x(_ x: MLXArray) -> MLXArray { upscale4x(x, trace: nil) }

    /// Same, reporting stage tensors through `trace`: padded_input, conv_first, patch_embed, rhagNN (+ rhag00_bN, rhag00_bN_cab,
    /// rhag00_oca, rhag00_conv), norm, after_body, before_upsample, upsample.
    public func upscale4x(_ x: MLXArray, trace: ((String, MLXArray) -> Void)?) -> MLXArray {
        precondition(x.ndim == 4 && x.dim(0) == 1 && x.dim(3) == config.inChans, "expected [1,H,W,3]")
        let (h, w) = (x.dim(1), x.dim(2))
        let win = config.windowSize
        let padded = DRCTGeometry.padBottomRight(x, multiple: win).asType(dtype)
        trace?("padded_input", padded)
        let (hp, wp) = (padded.dim(1), padded.dim(2))
        let n = win * win
        let m = DRCTGeometry.shiftMask(h: hp, w: wp, window: win, shift: win / 2)
        let mask = MLXArray(m, [(hp / win) * (wp / win), 1, n, n]).asType(dtype)
        var y = (padded - mean) * config.imgRange
        let first = convFirst(y).asType(.float32)
        trace?("conv_first", first)
        y = patchNorm(first)
        trace?("patch_embed", y)
        var cur = y
        for (i, g) in groups.enumerated() {
            let name = String(format: "rhag%02d", i)
            cur = g(cur, mask: mask, trace: i == 0 ? trace : nil, name: name)
            if trace != nil { trace?(name, cur) } else if i % 4 == 3 { eval(cur) }
        }
        let feat = finalNorm(cur)
        trace?("norm", feat)
        y = convAfter(feat.asType(dtype)).asType(.float32) + first
        trace?("after_body", y)
        y = leakyRelu(convBefore(y.asType(dtype)), negativeSlope: config.upLrelu)
        trace?("before_upsample", y)
        for u in up { y = DRCTGeometry.pixelShuffle2(u(y)) }
        trace?("upsample", y)
        y = convLast(y)
        y = y / config.imgRange + mean
        return y[0..., 0 ..< (4 * h), 0 ..< (4 * w), 0...].asType(.float32)
    }
}

extension HAT: @unchecked Sendable {}
