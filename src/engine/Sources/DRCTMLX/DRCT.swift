// DRCT-L port (official ming053l/DRCT arch as vendored in spandrel==0.4.2), channels-last.
import Foundation
import MLX
import MLXFast
import MLXNN

struct Conv3 {
    let w: MLXArray   // [O,3,3,I]
    let b: MLXArray
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv2d(x, w, stride: 1, padding: 1) + b }
}

struct Linear {
    let wT: MLXArray  // [I,O]
    let b: MLXArray?
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = matmul(x, wT)
        return b.map { y + $0 } ?? y
    }
}

struct LayerNormW {
    let w: MLXArray, b: MLXArray, eps: Float
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: w, bias: b, eps: eps) }
}

/// Swin block on [1,H,W,C] maps (the reference works on [1,HW,C] tokens; same math).
final class SwinBlock {
    let dim: Int, heads: Int, shift: Int, ws: Int
    let norm1: LayerNormW, norm2: LayerNormW
    let qkv: Linear, proj: Linear, fc1: Linear, fc2: Linear
    let relBias: MLXArray   // [1, heads, N, N]
    let scale: Float

    init(prefix p: String, dim: Int, heads: Int, shift: Int, mlpHidden: Int, cfg: DRCTConfig,
         ws store: DRCTWeights, dtype: DType) throws {
        self.dim = dim; self.heads = heads; self.shift = shift; self.ws = cfg.windowSize
        let n = cfg.windowSize * cfg.windowSize
        func cast(_ a: MLXArray) -> MLXArray { a.asType(dtype) }
        norm1 = LayerNormW(w: cast(try store.take("\(p).norm1.weight", shape: [dim])),
                           b: cast(try store.take("\(p).norm1.bias", shape: [dim])), eps: cfg.lnEps)
        norm2 = LayerNormW(w: cast(try store.take("\(p).norm2.weight", shape: [dim])),
                           b: cast(try store.take("\(p).norm2.bias", shape: [dim])), eps: cfg.lnEps)
        qkv = Linear(wT: cast(try store.take("\(p).attn.qkv.weight", shape: [3 * dim, dim])).T,
                     b: cast(try store.take("\(p).attn.qkv.bias", shape: [3 * dim])))
        proj = Linear(wT: cast(try store.take("\(p).attn.proj.weight", shape: [dim, dim])).T,
                      b: cast(try store.take("\(p).attn.proj.bias", shape: [dim])))
        fc1 = Linear(wT: cast(try store.take("\(p).mlp.fc1.weight", shape: [mlpHidden, dim])).T,
                     b: cast(try store.take("\(p).mlp.fc1.bias", shape: [mlpHidden])))
        fc2 = Linear(wT: cast(try store.take("\(p).mlp.fc2.weight", shape: [dim, mlpHidden])).T,
                     b: cast(try store.take("\(p).mlp.fc2.bias", shape: [dim])))
        let tableSize = (2 * cfg.windowSize - 1) * (2 * cfg.windowSize - 1)
        let table = try store.take("\(p).attn.relative_position_bias_table", shape: [tableSize, heads])
        let index = try store.take("\(p).attn.relative_position_index", shape: [n, n])
        // The stored index must equal the reference construction (checked, then used).
        let expected = DRCTGeometry.relativePositionIndex(window: cfg.windowSize)
        guard index.asType(.int32).asArray(Int32.self) == expected else {
            throw DRCTWeightError.inconsistent("\(p).attn.relative_position_index differs from the reference construction")
        }
        let bias = table[index.asType(.int32).reshaped(-1)].reshaped(n, n, heads).transposed(2, 0, 1)
        relBias = cast(bias).expandedDimensions(axis: 0)
        scale = Float(pow(Double(dim / heads), -0.5))
        if shift > 0 {
            // Stored mask belongs to img_size x img_size; it must equal the reference construction.
            let m = try store.take("\(p).attn_mask", shape: [(cfg.imgSize / cfg.windowSize) * (cfg.imgSize / cfg.windowSize), n, n])
            let ours = DRCTGeometry.shiftMask(h: cfg.imgSize, w: cfg.imgSize, window: cfg.windowSize, shift: shift)
            guard m.asArray(Float.self) == ours else {
                throw DRCTWeightError.inconsistent("\(p).attn_mask differs from the reference construction")
            }
        }
    }

    /// x: [1,H,W,C]; mask: [nW,1,N,N] (shifted blocks only).
    func callAsFunction(_ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        var y = norm1(x)
        if shift > 0 { y = roll(roll(y, shift: -shift, axis: 1), shift: -shift, axis: 2) }
        // window_partition -> [nW*B, N, C]
        let nh = h / ws, nw = w / ws, n = ws * ws
        var win = y.reshaped(b, nh, ws, nw, ws, c).transposed(0, 1, 3, 2, 4, 5).reshaped(b * nh * nw, n, c)
        let bw = win.dim(0)
        let q3 = qkv(win).reshaped(bw, n, 3, heads, c / heads).transposed(2, 0, 3, 1, 4)  // [3,B_,heads,N,hd]
        var attnBias = relBias
        if let m = mask { attnBias = relBias + m }  // [nW,heads,N,N]
        let o = MLXFast.scaledDotProductAttention(queries: q3[0], keys: q3[1], values: q3[2], scale: scale, mask: .array(attnBias))
        win = proj(o.transposed(0, 2, 1, 3).reshaped(bw, n, c))
        // window_reverse
        y = win.reshaped(b, nh, nw, ws, ws, c).transposed(0, 1, 3, 2, 4, 5).reshaped(b, h, w, c)
        if shift > 0 { y = roll(roll(y, shift: shift, axis: 1), shift: shift, axis: 2) }
        let r = x + y
        return r + fc2(gelu(fc1(norm2(r))))
    }
}

/// Dense residual group: 5 Swin blocks with 1x1 adjust convs and dense concatenation.
final class RDG {
    let blocks: [SwinBlock]
    let adjust: [Linear]   // 1x1 convs as matmuls
    let lrelu: Float

    init(layer i: Int, cfg: DRCTConfig, ws store: DRCTWeights, dtype: DType) throws {
        let p = "layers.\(i)"
        var bl = [SwinBlock](), ad = [Linear]()
        for j in 1...5 {
            let d = cfg.block(j)
            bl.append(try SwinBlock(prefix: "\(p).swin\(j)", dim: d.dim, heads: d.heads, shift: d.shift,
                                    mlpHidden: Int(Double(d.dim) * d.mlp), cfg: cfg, ws: store, dtype: dtype))
            let out = j == 5 ? cfg.embedDim : cfg.gc
            let w = try store.take("\(p).adjust\(j).weight", shape: [out, d.dim, 1, 1]).reshaped(out, d.dim)
            let b = try store.take("\(p).adjust\(j).bias", shape: [out])
            ad.append(Linear(wT: w.asType(dtype).T, b: b.asType(dtype)))
        }
        blocks = bl; adjust = ad; lrelu = cfg.lrelu
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        var feats = [x]
        for j in 0..<5 {
            let inp = feats.count == 1 ? x : concatenated(feats, axis: -1)
            let s = blocks[j](inp, mask: (j == 1 || j == 3) ? mask : nil)
            trace?("\(name)_swin\(j + 1)", s)
            var a = adjust[j](s)
            if j < 4 { a = leakyRelu(a, negativeSlope: lrelu) }
            feats.append(a)
        }
        return feats[5] * 0.2 + x
    }
}

public final class DRCT {
    public let config: DRCTConfig
    public let dtype: DType
    let convFirst: Conv3, convAfter: Conv3, convBefore: Conv3, convLast: Conv3
    let up: [Conv3]
    let layers: [RDG]
    let patchNorm: LayerNormW, finalNorm: LayerNormW
    let mean: MLXArray

    /// - Parameter dtype: compute dtype. `.float32` is the parity path; `.float16` casts the weights at load.
    public init(weights store: DRCTWeights, config cfg: DRCTConfig = .nomos2L, dtype: DType = .float32) throws {
        config = cfg; self.dtype = dtype
        func conv(_ p: String, o: Int, i: Int) throws -> Conv3 {
            Conv3(w: try store.take("\(p).weight", shape: [o, i, 3, 3]).transposed(0, 2, 3, 1).asType(dtype),
                  b: try store.take("\(p).bias", shape: [o]).asType(dtype))
        }
        func ln(_ p: String, _ d: Int) throws -> LayerNormW {
            LayerNormW(w: try store.take("\(p).weight", shape: [d]).asType(dtype),
                       b: try store.take("\(p).bias", shape: [d]).asType(dtype), eps: cfg.lnEps)
        }
        convFirst = try conv("conv_first", o: cfg.embedDim, i: cfg.inChans)
        patchNorm = try ln("patch_embed.norm", cfg.embedDim)
        var ls = [RDG]()
        for i in 0..<cfg.numLayers { ls.append(try RDG(layer: i, cfg: cfg, ws: store, dtype: dtype)) }
        layers = ls
        finalNorm = try ln("norm", cfg.embedDim)
        convAfter = try conv("conv_after_body", o: cfg.embedDim, i: cfg.embedDim)
        convBefore = try conv("conv_before_upsample.0", o: cfg.numFeat, i: cfg.embedDim)
        // Upsample = [conv, shuffle(2), conv, shuffle(2)] -> checkpoint keys upsample.0 and upsample.2
        up = [try conv("upsample.0", o: 4 * cfg.numFeat, i: cfg.numFeat),
              try conv("upsample.2", o: 4 * cfg.numFeat, i: cfg.numFeat)]
        convLast = try conv("conv_last", o: cfg.inChans, i: cfg.numFeat)
        mean = MLXArray(cfg.rgbMean).reshaped(1, 1, 1, 3).asType(dtype)
        try store.finish()
    }

    public convenience init(safetensors url: URL, config: DRCTConfig = .nomos2L, dtype: DType = .float32) throws {
        try self.init(weights: try DRCTWeights(safetensors: url), config: config, dtype: dtype)
    }

    /// Input [1,H,W,3] float32 in [0,1] -> [1,4H,4W,3] float32, not clamped. Any H,W >= 1.
    public func upscale4x(_ x: MLXArray) -> MLXArray { upscale4x(x, trace: nil) }

    /// Same as `upscale4x`, reporting stage tensors (channels-last, padded size) through `trace`:
    /// padded_input, conv_first, rdgNN (+ rdg00_swin1...5), norm_unembed, after_body, before_upsample, upsample.
    public func upscale4x(_ x: MLXArray, trace: ((String, MLXArray) -> Void)?) -> MLXArray {
        precondition(x.ndim == 4 && x.dim(0) == 1 && x.dim(3) == config.inChans, "expected [1,H,W,3]")
        let (h, w) = (x.dim(1), x.dim(2))
        let padded = DRCTGeometry.padBottomRight(x, multiple: config.windowSize).asType(dtype)
        trace?("padded_input", padded)
        let (hp, wp) = (padded.dim(1), padded.dim(2))
        var mask: MLXArray?
        if config.windowSize / 2 > 0 {
            let m = DRCTGeometry.shiftMask(h: hp, w: wp, window: config.windowSize, shift: config.windowSize / 2)
            let nW = (hp / config.windowSize) * (wp / config.windowSize)
            let n = config.windowSize * config.windowSize
            mask = MLXArray(m, [nW, 1, n, n]).asType(dtype)
        }
        var y = (padded - mean) * config.imgRange
        let first = convFirst(y)
        trace?("conv_first", first)
        y = patchNorm(first)   // PatchEmbed (norm only, tokens == pixels)
        var cur = y
        for (i, l) in layers.enumerated() {
            let name = String(format: "rdg%02d", i)
            cur = l(cur, mask: mask, trace: i == 0 ? trace : nil, name: name)
            if trace != nil { trace?(name, cur) } else if i % 4 == 3 { eval(cur) }
        }
        let feat = finalNorm(cur)
        trace?("norm_unembed", feat)
        y = convAfter(feat) + first
        trace?("after_body", y)
        y = leakyRelu(convBefore(y), negativeSlope: config.upLrelu)
        trace?("before_upsample", y)
        for u in up { y = DRCTGeometry.pixelShuffle2(u(y)) }
        trace?("upsample", y)
        y = convLast(y)
        y = y / config.imgRange + mean
        let out = y[0..., 0 ..< (4 * h), 0 ..< (4 * w), 0...]
        return out.asType(.float32)
    }
}

extension DRCT: @unchecked Sendable {}
