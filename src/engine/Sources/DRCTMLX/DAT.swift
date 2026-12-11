// DAT-2 (Dual Aggregation Transformer) port: official zhengchen1999/DAT dat_arch.py, channels-last [1,H,W,C].
// Rectangle-window spatial attention with a dynamic relative position bias, channel-wise attention, the adaptive interaction module and
// the spatial-gate FFN. Built on the shared helpers of DRCT.swift / DRCTGeometry.swift / WindowOps.swift.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct DATConfig: Sendable, Equatable {
    public var inChans = 3
    public var embedDim = 180
    public var depths = [Int](repeating: 6, count: 6)     // blocks per residual group
    public var numHeads = [Int](repeating: 6, count: 6)
    public var splitSize = (8, 32)                        // spatial window (H, W) of branch 0; branch 1 uses (W, H)
    public var expansion: Double = 2
    public var upscale = 4
    public var numFeat = 64
    public var imgSize = 64                               // resolution the stored attn_mask buffers were built for
    public var imgRange: Float = 1.0
    public var rgbMean: [Float] = [0.4488, 0.4371, 0.4040]
    public var upLrelu: Float = 0.01
    public var lnEps: Float = 1e-5
    public var bnEps: Float = 1e-5

    public init() {}
    /// 4xRealWebPhoto_v4_dat2: the "DAT-2" configuration (spandrel 0.4.2 detection from the checkpoint; the loader checks every shape).
    public static let dat2 = DATConfig()

    public static func == (a: DATConfig, b: DATConfig) -> Bool {
        a.embedDim == b.embedDim && a.depths == b.depths && a.numHeads == b.numHeads && a.splitSize == b.splitSize
            && a.expansion == b.expansion && a.upscale == b.upscale && a.imgSize == b.imgSize
    }

    /// Whether block `b` of group `g` attends in shifted windows (the reference's rule; only spatial blocks, i.e. even `b`, can shift).
    static func shifted(group g: Int, block b: Int) -> Bool {
        (g % 2 == 0 && b > 0 && (b - 2) % 4 == 0) || (g % 2 != 0 && b % 4 == 0)
    }
}

/// BatchNorm2d in inference mode as a per-channel affine (running statistics folded into scale and shift in fp32).
struct BatchNormAffine {
    let scale: MLXArray, shift: MLXArray
    init(prefix p: String, dim: Int, eps: Float, ws store: DRCTWeights, dtype: DType) throws {
        let w = try store.take("\(p).weight", shape: [dim]).asType(.float32), b = try store.take("\(p).bias", shape: [dim]).asType(.float32)
        let mean = try store.take("\(p).running_mean", shape: [dim]).asType(.float32)
        let v = try store.take("\(p).running_var", shape: [dim]).asType(.float32)
        let s = w / sqrt(v + eps)
        scale = s.asType(dtype)
        shift = (b - mean * s).asType(dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { x * scale + shift }
}

/// Depthwise 3x3 convolution, padding 1.
struct DepthwiseConv3 {
    let w: MLXArray, b: MLXArray   // [C,3,3,1], [C]
    let groups: Int
    init(prefix p: String, dim: Int, ws store: DRCTWeights, dtype: DType) throws {
        w = try store.take("\(p).weight", shape: [dim, 1, 3, 3]).transposed(0, 2, 3, 1).asType(dtype)
        b = try store.take("\(p).bias", shape: [dim]).asType(dtype)
        groups = dim
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv2d(x, w, stride: 1, padding: 1, groups: groups) + b }
}

/// 1x1 convolution as a matmul on channels-last maps.
func pointwise(_ store: DRCTWeights, _ p: String, out: Int, inp: Int, dtype: DType) throws -> Linear {
    Linear(wT: try store.take("\(p).weight", shape: [out, inp, 1, 1]).reshaped(out, inp).asType(dtype).T,
           b: try store.take("\(p).bias", shape: [out]).asType(dtype))
}

/// `dwconv`: depthwise 3x3, BatchNorm, GELU.
struct DWConvBlock {
    let conv: DepthwiseConv3, bn: BatchNormAffine
    init(prefix p: String, dim: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        conv = try DepthwiseConv3(prefix: "\(p).0", dim: dim, ws: store, dtype: dtype)
        bn = try BatchNormAffine(prefix: "\(p).1", dim: dim, eps: cfg.bnEps, ws: store, dtype: dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { gelu(bn(conv(x))) }
}

/// The two interaction branches shared by both attention blocks: `channel_interaction` (pool, 1x1, BN, GELU, 1x1) and
/// `spatial_interaction` (1x1, BN, GELU, 1x1 to one channel).
struct InteractionMaps {
    let c1: Linear, bnC: BatchNormAffine, c2: Linear
    let s1: Linear, bnS: BatchNormAffine, s2: Linear
    init(prefix p: String, dim: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        c1 = try pointwise(store, "\(p).channel_interaction.1", out: dim / 8, inp: dim, dtype: dtype)
        bnC = try BatchNormAffine(prefix: "\(p).channel_interaction.2", dim: dim / 8, eps: cfg.bnEps, ws: store, dtype: dtype)
        c2 = try pointwise(store, "\(p).channel_interaction.4", out: dim, inp: dim / 8, dtype: dtype)
        s1 = try pointwise(store, "\(p).spatial_interaction.0", out: dim / 16, inp: dim, dtype: dtype)
        bnS = try BatchNormAffine(prefix: "\(p).spatial_interaction.1", dim: dim / 16, eps: cfg.bnEps, ws: store, dtype: dtype)
        s2 = try pointwise(store, "\(p).spatial_interaction.3", out: 1, inp: dim / 16, dtype: dtype)
    }
    /// [1,H,W,C] -> [1,1,1,C] (before the sigmoid). The pooling sum runs in float32: a float16 sum over a 140 x 127 map exceeds 65504.
    func channelMap(_ x: MLXArray) -> MLXArray {
        c2(gelu(bnC(c1(x.asType(.float32).mean(axes: [1, 2], keepDims: true).asType(x.dtype)))))
    }
    /// [1,H,W,C] -> [1,H,W,1] (before the sigmoid)
    func spatialMap(_ x: MLXArray) -> MLXArray { s2(gelu(bnS(s1(x)))) }
}

/// One branch of the spatial window attention: its window shape, the dynamic position bias (evaluated once at load) and its masks.
final class SpatialBranch {
    let hs: Int, wsz: Int, heads: Int, scale: Float
    let relBias: MLXArray          // [1, heads, N, N]
    init(prefix p: String, dim: Int, heads: Int, window: (Int, Int), ws store: DRCTWeights, dtype: DType) throws {
        (hs, wsz) = window; self.heads = heads
        let n = hs * wsz, posDim = dim / 4 / 4        // DynamicPosBias(dim // 4, ...) with pos_dim = dim // 4 // 4 (dim = channels of the branch)
        let nBias = (2 * hs - 1) * (2 * wsz - 1)
        let biases = try store.take("\(p).rpe_biases", shape: [nBias, 2]).asType(.float32)
        let index = try store.take("\(p).relative_position_index", shape: [n, n])
        guard biases.asArray(Float.self) == WindowOps.rpeBiases(h: hs, w: wsz) else {
            throw DRCTWeightError.inconsistent("\(p).rpe_biases differs from the reference construction")
        }
        guard index.asType(.int32).asArray(Int32.self) == WindowOps.rectRelativeIndex(h: hs, w: wsz) else {
            throw DRCTWeightError.inconsistent("\(p).relative_position_index differs from the reference construction")
        }
        func f32(_ k: String, _ s: [Int]) throws -> MLXArray { try store.take("\(p).pos.\(k)", shape: s).asType(.float32) }
        func ln(_ x: MLXArray, _ k: String) throws -> MLXArray {
            MLXFast.layerNorm(x, weight: try f32("\(k).0.weight", [posDim]), bias: try f32("\(k).0.bias", [posDim]), eps: 1e-5)
        }
        func lin(_ x: MLXArray, _ k: String, out: Int) throws -> MLXArray {
            matmul(x, try f32("\(k).weight", [out, posDim]).T) + (try f32("\(k).bias", [out]))
        }
        var pos = matmul(biases, try f32("pos_proj.weight", [posDim, 2]).T) + (try f32("pos_proj.bias", [posDim]))
        pos = try lin(maximum(try ln(pos, "pos1"), 0), "pos1.2", out: posDim)
        pos = try lin(maximum(try ln(pos, "pos2"), 0), "pos2.2", out: posDim)
        pos = try lin(maximum(try ln(pos, "pos3"), 0), "pos3.2", out: heads)
        let bias = pos[index.asType(.int32).reshaped(-1)].reshaped(n, n, heads).transposed(2, 0, 1)
        relBias = bias.asType(dtype).expandedDimensions(axis: 0)
        scale = Float(pow(Double(dim / heads), -0.5))
    }

    /// q, k, v: [1,H,W,C/2] (H, W multiples of the window), `shift` rolls them as the reference does; mask [nW,1,N,N] for shifted blocks.
    func callAsFunction(q: MLXArray, k: MLXArray, v: MLXArray, shift: (Int, Int)?, mask: MLXArray?) -> MLXArray {
        let (h, w, c) = (q.dim(1), q.dim(2), q.dim(3))
        func part(_ t: MLXArray) -> MLXArray {
            var t = t
            if let s = shift { t = roll(roll(t, shift: -s.0, axis: 1), shift: -s.1, axis: 2) }
            return WindowOps.partition(t, hs, wsz).reshaped(-1, hs * wsz, heads, c / heads).transposed(0, 2, 1, 3)   // [nW,heads,N,hd]
        }
        var bias = relBias
        if let m = mask { bias = relBias + m }
        let o = MLXFast.scaledDotProductAttention(queries: part(q), keys: part(k), values: part(v), scale: scale, mask: .array(bias))
        var y = WindowOps.reverse(o.transposed(0, 2, 1, 3).reshaped(-1, hs * wsz, c), hs, wsz, h, w)
        if let s = shift { y = roll(roll(y, shift: s.0, axis: 1), shift: s.1, axis: 2) }
        return y
    }
}

/// Adaptive spatial attention (even blocks): two window branches on the two channel halves, a depthwise-conv branch, the adaptive
/// interaction, then the output projection.
final class AdaptiveSpatialAttention {
    let dim: Int, shifted: Bool, split: (Int, Int), shiftSize: (Int, Int)
    let qkv: Linear, proj: Linear
    let branches: [SpatialBranch]
    let dwconv: DWConvBlock, maps: InteractionMaps
    let maskImg: Int

    init(prefix p: String, group g: Int, block b: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        dim = cfg.embedDim; split = cfg.splitSize; shiftSize = (split.0 / 2, split.1 / 2); maskImg = cfg.imgSize
        shifted = DATConfig.shifted(group: g, block: b)
        qkv = Linear(wT: try store.take("\(p).qkv.weight", shape: [3 * dim, dim]).asType(dtype).T, b: try store.take("\(p).qkv.bias", shape: [3 * dim]).asType(dtype))
        proj = Linear(wT: try store.take("\(p).proj.weight", shape: [dim, dim]).asType(dtype).T, b: try store.take("\(p).proj.bias", shape: [dim]).asType(dtype))
        let heads = cfg.numHeads[g] / 2
        branches = [try SpatialBranch(prefix: "\(p).attns.0", dim: dim / 2, heads: heads, window: split, ws: store, dtype: dtype),
                    try SpatialBranch(prefix: "\(p).attns.1", dim: dim / 2, heads: heads, window: (split.1, split.0), ws: store, dtype: dtype)]
        dwconv = try DWConvBlock(prefix: "\(p).dwconv", dim: dim, cfg: cfg, ws: store, dtype: dtype)
        maps = try InteractionMaps(prefix: p, dim: dim, cfg: cfg, ws: store, dtype: dtype)
        if shifted {   // the stored masks belong to imgSize x imgSize: they must equal the reference construction
            let m0 = try store.take("\(p).attn_mask_0", shape: [(cfg.imgSize / split.0) * (cfg.imgSize / split.1), split.0 * split.1, split.0 * split.1])
            let m1 = try store.take("\(p).attn_mask_1", shape: [(cfg.imgSize / split.1) * (cfg.imgSize / split.0), split.0 * split.1, split.0 * split.1])
            let ours = Self.masks(h: cfg.imgSize, w: cfg.imgSize, split: split, shift: shiftSize)
            guard m0.asArray(Float.self) == ours.0, m1.asArray(Float.self) == ours.1 else {
                throw DRCTWeightError.inconsistent("\(p).attn_mask_0/1 differ from the reference construction")
            }
        }
    }

    static func masks(h: Int, w: Int, split: (Int, Int), shift: (Int, Int)) -> ([Float], [Float]) {
        (WindowOps.shiftMask(h: h, w: w, windowH: split.0, windowW: split.1, shiftH: shift.0, shiftW: shift.1),
         WindowOps.shiftMask(h: h, w: w, windowH: split.1, windowW: split.0, shiftH: shift.1, shiftW: shift.0))
    }

    /// x: [1,H,W,C]. `masks` (shifted blocks): the two [nW,1,N,N] masks of the padded size.
    func callAsFunction(_ x: MLXArray, masks: (MLXArray, MLXArray)?) -> MLXArray {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3))
        let t = qkv(x)
        let q = t[0..., 0..., 0..., 0 ..< c], k = t[0..., 0..., 0..., c ..< (2 * c)], v = t[0..., 0..., 0..., (2 * c)...]
        // image padding of the reference: zeros (q, k and v alike, after the linear layer) to a multiple of the larger split size
        let m = max(split.0, split.1)
        let pr = (m - w % m) % m, pb = (m - h % m) % m
        func pad(_ a: MLXArray) -> MLXArray { (pr == 0 && pb == 0) ? a : padded(a, widths: [0, [0, pb], [0, pr], 0]) }
        let (qp, kp, vp) = (pad(q), pad(k), pad(v))
        let half = c / 2
        func halfOf(_ a: MLXArray, _ i: Int) -> MLXArray { a[0..., 0..., 0..., (i * half) ..< ((i + 1) * half)] }
        var outs: [MLXArray] = []
        for i in 0 ..< 2 {
            let shift: (Int, Int)? = shifted ? (i == 0 ? shiftSize : (shiftSize.1, shiftSize.0)) : nil
            let mask = shifted ? (i == 0 ? masks!.0 : masks!.1) : nil
            let y = branches[i](q: halfOf(qp, i), k: halfOf(kp, i), v: halfOf(vp, i), shift: shift, mask: mask)
            outs.append(y[0..., 0 ..< h, 0 ..< w, 0...])
        }
        let attended = concatenated(outs, axis: -1)
        let convX = dwconv(v)
        let channelMap = maps.channelMap(convX)       // [1,1,1,C]
        let spatialMap = maps.spatialMap(attended)    // [1,H,W,1]
        let y = attended * sigmoid(channelMap) + sigmoid(spatialMap) * convX
        return proj(y)
    }
}

/// Adaptive channel attention (odd blocks): attention over channels (cosine similarity, learnable temperature), a depthwise-conv branch and
/// the adaptive interaction.
final class AdaptiveChannelAttention {
    let dim: Int, heads: Int
    let qkv: Linear, proj: Linear
    let temperature: MLXArray   // [heads,1,1]
    let dwconv: DWConvBlock, maps: InteractionMaps

    init(prefix p: String, group g: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        dim = cfg.embedDim; heads = cfg.numHeads[g]
        qkv = Linear(wT: try store.take("\(p).qkv.weight", shape: [3 * dim, dim]).asType(dtype).T, b: try store.take("\(p).qkv.bias", shape: [3 * dim]).asType(dtype))
        proj = Linear(wT: try store.take("\(p).proj.weight", shape: [dim, dim]).asType(dtype).T, b: try store.take("\(p).proj.bias", shape: [dim]).asType(dtype))
        temperature = try store.take("\(p).temperature", shape: [heads, 1, 1]).asType(dtype)
        dwconv = try DWConvBlock(prefix: "\(p).dwconv", dim: dim, cfg: cfg, ws: store, dtype: dtype)
        maps = try InteractionMaps(prefix: p, dim: dim, cfg: cfg, ws: store, dtype: dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3))
        let n = h * w, hd = c / heads
        let t = qkv(x).reshaped(1, n, 3, heads, hd)                       // [1,N,3,heads,hd]
        func chan(_ i: Int) -> MLXArray { t[0..., 0..., i].transposed(0, 2, 3, 1) }   // [1,heads,hd,N]
        // F.normalize(dim=-1, eps=1e-12); the sums of squares run in float32 (fp16 would overflow on long token rows)
        func l2(_ a: MLXArray) -> MLXArray {
            let f = a.asType(.float32)
            return (f / maximum(sqrt((f * f).sum(axis: -1, keepDims: true)), 1e-12)).asType(a.dtype)
        }
        let (q, k, v) = (l2(chan(0)), l2(chan(1)), chan(2))
        let attn = softmax(matmul(q, k.transposed(0, 1, 3, 2)) * temperature, axis: -1)
        let attended = matmul(attn, v).transposed(0, 3, 1, 2).reshaped(1, h, w, c)       // [1,H,W,C]
        let vImg = t[0..., 0..., 2].reshaped(1, h, w, c)
        let convX = dwconv(vImg)
        let channelMap = maps.channelMap(attended)     // [1,1,1,C]
        let spatialMap = maps.spatialMap(convX)        // [1,H,W,1]
        let y = attended * sigmoid(spatialMap) + convX * sigmoid(channelMap)
        return proj(y)
    }
}

/// Spatial-gate feed-forward: fc1, GELU, gate (LayerNorm + depthwise conv on the second half, multiplied into the first), fc2.
struct SGFN {
    let fc1: Linear, fc2: Linear, norm: LayerNormW, conv: DepthwiseConv3
    init(prefix p: String, dim: Int, hidden: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        fc1 = Linear(wT: try store.take("\(p).fc1.weight", shape: [hidden, dim]).asType(dtype).T, b: try store.take("\(p).fc1.bias", shape: [hidden]).asType(dtype))
        fc2 = Linear(wT: try store.take("\(p).fc2.weight", shape: [dim, hidden / 2]).asType(dtype).T, b: try store.take("\(p).fc2.bias", shape: [dim]).asType(dtype))
        norm = LayerNormW(w: try store.take("\(p).sg.norm.weight", shape: [hidden / 2]).asType(dtype),
                          b: try store.take("\(p).sg.norm.bias", shape: [hidden / 2]).asType(dtype), eps: cfg.lnEps)
        conv = try DepthwiseConv3(prefix: "\(p).sg.conv", dim: hidden / 2, ws: store, dtype: dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let a = gelu(fc1(x))
        let half = a.dim(-1) / 2
        let x1 = a[0..., 0..., 0..., 0 ..< half], x2 = a[0..., 0..., 0..., half...]
        return fc2(x1 * conv(norm(x2)))
    }
}

/// The residual stream runs in float32 whatever the compute dtype: DAT-2 RealWebPhoto's last group ends in a convolution whose output reaches
/// about 5e5 (measured on the official network, max over three pictures 537095), far above float16's 65504, before the final LayerNorm brings it
/// back to unit scale. The LayerNorms and that convolution are float32; the branches (attention, feed-forward) compute in `dtype`.
final class DATBlock {
    let norm1: LayerNormW, norm2: LayerNormW, ffn: SGFN
    let spatial: AdaptiveSpatialAttention?, channel: AdaptiveChannelAttention?
    let dtype: DType

    init(prefix p: String, group g: Int, block b: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        let d = cfg.embedDim
        self.dtype = dtype
        norm1 = LayerNormW(w: try store.take("\(p).norm1.weight", shape: [d]).asType(.float32), b: try store.take("\(p).norm1.bias", shape: [d]).asType(.float32), eps: cfg.lnEps)
        norm2 = LayerNormW(w: try store.take("\(p).norm2.weight", shape: [d]).asType(.float32), b: try store.take("\(p).norm2.bias", shape: [d]).asType(.float32), eps: cfg.lnEps)
        if b % 2 == 0 {
            spatial = try AdaptiveSpatialAttention(prefix: "\(p).attn", group: g, block: b, cfg: cfg, ws: store, dtype: dtype); channel = nil
        } else {
            channel = try AdaptiveChannelAttention(prefix: "\(p).attn", group: g, cfg: cfg, ws: store, dtype: dtype); spatial = nil
        }
        ffn = try SGFN(prefix: "\(p).ffn", dim: d, hidden: Int(Double(d) * cfg.expansion), cfg: cfg, ws: store, dtype: dtype)
    }

    func callAsFunction(_ x: MLXArray, masks: (MLXArray, MLXArray)?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        let n1 = norm1(x).asType(dtype)
        let a = (spatial.map { $0(n1, masks: masks) } ?? channel!(n1)).asType(.float32)
        trace?("\(name)_attn", a)
        let r = x + a
        let f = ffn(norm2(r).asType(dtype)).asType(.float32)
        trace?("\(name)_ffn", f)
        return r + f
    }
}

final class DATGroup {
    let blocks: [DATBlock]
    let conv: Conv3
    let shiftedBlocks: Bool

    init(group g: Int, cfg: DATConfig, ws store: DRCTWeights, dtype: DType) throws {
        var bl = [DATBlock]()
        for b in 0 ..< cfg.depths[g] { bl.append(try DATBlock(prefix: "layers.\(g).blocks.\(b)", group: g, block: b, cfg: cfg, ws: store, dtype: dtype)) }
        blocks = bl
        let d = cfg.embedDim
        conv = Conv3(w: try store.take("layers.\(g).conv.weight", shape: [d, d, 3, 3]).transposed(0, 2, 3, 1).asType(.float32),
                     b: try store.take("layers.\(g).conv.bias", shape: [d]).asType(.float32))
        shiftedBlocks = (0 ..< cfg.depths[g]).contains { $0 % 2 == 0 && DATConfig.shifted(group: g, block: $0) }
    }

    func callAsFunction(_ x: MLXArray, masks: (MLXArray, MLXArray)?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        var y = x
        for (j, b) in blocks.enumerated() {
            y = b(y, masks: masks, trace: trace, name: "\(name)_b\(j)")
            trace?("\(name)_b\(j)", y)
        }
        return x + conv(y)
    }
}

public final class DAT {
    public let config: DATConfig
    public let dtype: DType
    let convFirst: Conv3, convAfter: Conv3, convBefore: Conv3, convLast: Conv3
    let up: [Conv3]
    let beforeNorm: LayerNormW, finalNorm: LayerNormW
    let groups: [DATGroup]
    let mean: MLXArray

    public init(weights store: DRCTWeights, config cfg: DATConfig = .dat2, dtype: DType = .float32) throws {
        config = cfg; self.dtype = dtype
        let d = cfg.embedDim
        func conv(_ p: String, o: Int, i: Int) throws -> Conv3 {
            Conv3(w: try store.take("\(p).weight", shape: [o, i, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).bias", shape: [o]).asType(dtype))
        }
        func ln(_ p: String) throws -> LayerNormW {   // float32: they act on the float32 residual stream
            LayerNormW(w: try store.take("\(p).weight", shape: [d]).asType(.float32), b: try store.take("\(p).bias", shape: [d]).asType(.float32), eps: cfg.lnEps)
        }
        convFirst = try conv("conv_first", o: d, i: cfg.inChans)
        beforeNorm = try ln("before_RG.1")
        var gs = [DATGroup]()
        for g in 0 ..< cfg.depths.count { gs.append(try DATGroup(group: g, cfg: cfg, ws: store, dtype: dtype)) }
        groups = gs
        finalNorm = try ln("norm")
        convAfter = try conv("conv_after_body", o: d, i: d)
        convBefore = try conv("conv_before_upsample.0", o: cfg.numFeat, i: d)
        up = [try conv("upsample.0", o: 4 * cfg.numFeat, i: cfg.numFeat), try conv("upsample.2", o: 4 * cfg.numFeat, i: cfg.numFeat)]
        convLast = try conv("conv_last", o: cfg.inChans, i: cfg.numFeat)
        mean = MLXArray(cfg.rgbMean).reshaped(1, 1, 1, 3).asType(dtype)
        try store.finish()
    }

    public convenience init(safetensors url: URL, config: DATConfig = .dat2, dtype: DType = .float32) throws {
        try self.init(weights: try DRCTWeights(safetensors: url), config: config, dtype: dtype)
    }

    /// Input [1,H,W,3] float32 in [0,1] -> [1,4H,4W,3] float32, not clamped. Any H, W >= 1 (the reference pads inside its attention).
    public func upscale4x(_ x: MLXArray) -> MLXArray { upscale4x(x, trace: nil) }

    /// Same, reporting stage tensors through `trace`: conv_first, before_rg, rgNN (+ rg00_bN, rg00_bN_attn, rg00_bN_ffn), norm,
    /// after_body, before_upsample, upsample.
    public func upscale4x(_ x: MLXArray, trace: ((String, MLXArray) -> Void)?) -> MLXArray {
        precondition(x.ndim == 4 && x.dim(0) == 1 && x.dim(3) == config.inChans, "expected [1,H,W,3]")
        let (h, w) = (x.dim(1), x.dim(2))
        let cfg = config
        // masks of the (padded) size, shared by every shifted block
        let m = max(cfg.splitSize.0, cfg.splitSize.1)
        let (hp, wp) = (h + (m - h % m) % m, w + (m - w % m) % m)
        var masks: (MLXArray, MLXArray)?
        if groups.contains(where: { $0.shiftedBlocks }) {
            let s = (cfg.splitSize.0 / 2, cfg.splitSize.1 / 2)
            let (a, b) = AdaptiveSpatialAttention.masks(h: hp, w: wp, split: cfg.splitSize, shift: s)
            let n = cfg.splitSize.0 * cfg.splitSize.1
            masks = (MLXArray(a, [(hp / cfg.splitSize.0) * (wp / cfg.splitSize.1), 1, n, n]).asType(dtype),
                     MLXArray(b, [(hp / cfg.splitSize.1) * (wp / cfg.splitSize.0), 1, n, n]).asType(dtype))
        }
        var y = (x.asType(dtype) - mean) * cfg.imgRange
        let first = convFirst(y).asType(.float32)
        trace?("conv_first", first)
        y = beforeNorm(first)
        trace?("before_rg", y)
        var cur = y
        for (i, g) in groups.enumerated() {
            let name = String(format: "rg%02d", i)
            cur = g(cur, masks: masks, trace: trace, name: name)
            if trace != nil { trace?(name, cur) } else if i % 2 == 1 { eval(cur) }
        }
        let feat = finalNorm(cur)
        trace?("norm", feat)
        y = convAfter(feat.asType(dtype)).asType(.float32) + first
        trace?("after_body", y)
        y = leakyRelu(convBefore(y.asType(dtype)), negativeSlope: cfg.upLrelu)
        trace?("before_upsample", y)
        for u in up { y = DRCTGeometry.pixelShuffle2(u(y)) }
        trace?("upsample", y)
        y = convLast(y)
        y = y / cfg.imgRange + mean
        return y.asType(.float32)
    }
}

extension DAT: @unchecked Sendable {}
