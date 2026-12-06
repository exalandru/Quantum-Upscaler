import Foundation
import MLX
import MLXFast
import MLXNN

public struct DINOv2Config: Sendable {
    public var embedDim = 1024
    public var depth = 24
    public var numHeads = 16
    public var patchSize = 14
    public var mlpRatio = 4
    public var posGrid = 37            // pretrain img_size 518 / 14
    public var eps: Float = 1e-6       // norm_layer = partial(nn.LayerNorm, eps=1e-6)
    public var interpolateOffset: Float = 0.1
    public init() {}
    /// ViT-L/14 as built by `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')`.
    public static let vitL14 = DINOv2Config()
}

private final class Linear {
    let w: MLXArray, b: MLXArray
    init(_ ws: VOSRWeights, _ p: String, inF: Int, outF: Int, dt: DType) throws {
        w = try ws.take("\(p).weight", shape: [outF, inF]).asType(dt)
        b = try ws.take("\(p).bias", shape: [outF]).asType(dt)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { addMM(b, x, w.T) }
}

private final class LayerNormP {
    let w: MLXArray, b: MLXArray, eps: Float
    init(_ ws: VOSRWeights, _ p: String, dim: Int, eps: Float, dt: DType) throws {
        w = try ws.take("\(p).weight", shape: [dim]).asType(dt)
        b = try ws.take("\(p).bias", shape: [dim]).asType(dt)
        self.eps = eps
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: w, bias: b, eps: eps) }
}

private final class DinoBlock {
    let norm1: LayerNormP, qkv: Linear, proj: Linear, ls1: MLXArray
    let norm2: LayerNormP, fc1: Linear, fc2: Linear, ls2: MLXArray
    let heads: Int
    init(_ w: VOSRWeights, _ p: String, cfg: DINOv2Config, dt: DType) throws {
        let d = cfg.embedDim
        heads = cfg.numHeads
        norm1 = try LayerNormP(w, "\(p).norm1", dim: d, eps: cfg.eps, dt: dt)
        qkv = try Linear(w, "\(p).attn.qkv", inF: d, outF: 3 * d, dt: dt)
        proj = try Linear(w, "\(p).attn.proj", inF: d, outF: d, dt: dt)
        ls1 = try w.take("\(p).ls1.gamma", shape: [d]).asType(dt)
        norm2 = try LayerNormP(w, "\(p).norm2", dim: d, eps: cfg.eps, dt: dt)
        fc1 = try Linear(w, "\(p).mlp.fc1", inF: d, outF: d * cfg.mlpRatio, dt: dt)
        fc2 = try Linear(w, "\(p).mlp.fc2", inF: d * cfg.mlpRatio, outF: d, dt: dt)
        ls2 = try w.take("\(p).ls2.gamma", shape: [d]).asType(dt)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), c = x.dim(2), hd = c / heads
        let t = qkv(norm1(x)).reshaped(b, n, 3, heads, hd)
        let q = t[0..., 0..., 0, 0..., 0...].transposed(0, 2, 1, 3)
        let k = t[0..., 0..., 1, 0..., 0...].transposed(0, 2, 1, 3)
        let v = t[0..., 0..., 2, 0..., 0...].transposed(0, 2, 1, 3)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(hd).squareRoot(), mask: .none)
        let a = proj(o.transposed(0, 2, 1, 3).reshaped(b, n, c))
        let y = x + a * ls1
        return y + fc2(gelu(fc1(norm2(y)))) * ls2
    }
}

/// DINOv2 ViT-L/14 (official `dinov2_vitl14_pretrain`, key names unchanged by `tools/convert_dinov2.py`) with the
/// `forward_with_features` semantics VOSR monkey-patches in `inference_vosr_onestep.load_dinov2`
/// (no register tokens, no masks; per-block outputs without the cls token, final `norm` output without cls).
public final class DINOv2 {
    public static let imagenetMean: [Float] = [0.485, 0.456, 0.406]
    public static let imagenetStd: [Float] = [0.229, 0.224, 0.225]

    public let config: DINOv2Config
    public let dtype: VOSRComputeDType
    private let patchW: MLXArray, patchB: MLXArray      // conv weight [1024,14,14,3]
    private let clsToken: MLXArray                       // [1,1,1024]
    private let posEmbed: MLXArray                       // [1,1370,1024] fp32
    private let blocks: [DinoBlock]
    private let norm: LayerNormP
    public private(set) var consumedKeys: [String] = []

    public convenience init(safetensors url: URL, config: DINOv2Config = .vitL14, dtype: VOSRComputeDType = .float32) throws {
        try self.init(weights: VOSRWeights(safetensors: url), config: config, dtype: dtype)
    }

    public init(weights w: VOSRWeights, config: DINOv2Config = .vitL14, dtype: VOSRComputeDType = .float32) throws {
        self.config = config
        self.dtype = dtype
        let dt = dtype.mlx, d = config.embedDim, ps = config.patchSize
        patchW = contiguous(try w.take("patch_embed.proj.weight", shape: [d, 3, ps, ps]).transposed(0, 2, 3, 1)).asType(dt)
        patchB = try w.take("patch_embed.proj.bias", shape: [d]).asType(dt)
        clsToken = try w.take("cls_token", shape: [1, 1, d]).asType(dt)
        posEmbed = try w.take("pos_embed", shape: [1, config.posGrid * config.posGrid + 1, d]).asType(.float32)
        // mask_token exists in the checkpoint but is only used with `masks != nil`, which VOSR never passes:
        // consumed (shape-checked) and dropped.
        _ = try w.take("mask_token", shape: [1, d])
        var bs: [DinoBlock] = []
        for i in 0 ..< config.depth { bs.append(try DinoBlock(w, "blocks.\(i)", cfg: config, dt: dt)) }
        blocks = bs
        norm = try LayerNormP(w, "norm", dim: d, eps: config.eps, dt: dt)
        try w.finish()
        consumedKeys = w.consumed
    }

    /// `preprocess_raw_image(raw, args)` applied to `raw = (0.5*lq + 0.5) * 255`: `/255`, bicubic (no antialias) to
    /// `size x size`, clip [0,1], ImageNet normalise. `lq` is `[B,H,W,3]` in [-1,1]; returns NHWC float32.
    public static func preprocess(_ lq: MLXArray, size: Int) -> MLXArray {
        let raw = (0.5 * lq.asType(.float32) + 0.5) * 255
        var x = raw / 255
        x = TorchBicubic.resize(x, height: size, width: size)
        x = clip(x, min: 0, max: 1)
        return (x - MLXArray(imagenetMean)) / MLXArray(imagenetStd)
    }

    /// `interpolate_pos_encoding` for an `h x w` pixel input (patch grid `gh x gw`).
    func positionEmbedding(gridH: Int, gridW: Int) -> MLXArray {
        let m = config.posGrid
        if gridH * gridW == m * m && gridH == gridW { return posEmbed }
        let d = config.embedDim
        let cls = posEmbed[0..., 0 ..< 1, 0...]
        let patch = posEmbed[0..., 1..., 0...].reshaped(1, m, m, d)
        let sy = (Float(gridH) + config.interpolateOffset) / Float(m)
        let sx = (Float(gridW) + config.interpolateOffset) / Float(m)
        let oh = Int((Float(m) * sy).rounded(.down)), ow = Int((Float(m) * sx).rounded(.down))
        precondition(oh == gridH && ow == gridW, "pos-embed interpolation size mismatch")
        let r = TorchBicubic.apply(patch, ry: TorchBicubic.matrix(inSize: m, outSize: oh, scaleFactor: sy),
                                   rx: TorchBicubic.matrix(inSize: m, outSize: ow, scaleFactor: sx))
        return concatenated([cls, r.reshaped(1, oh * ow, d)], axis: 1)
    }

    /// `forward_with_features`: returns (per-block patch-token outputs `[B,N,C]` for all blocks, `norm(x)[:,1:]`).
    /// `x` is the preprocessed NHWC image (`H`, `W` multiples of 14).
    public func forwardWithFeatures(_ x: MLXArray, trace: VOSRTrace? = nil) -> (features: [MLXArray], xNorm: MLXArray) {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), d = config.embedDim, ps = config.patchSize
        precondition(h % ps == 0 && w % ps == 0, "DINOv2 input must be a multiple of \(ps)")
        let gh = h / ps, gw = w / ps
        var t = conv2d(x.asType(dtype.mlx), patchW, stride: IntOrPair(ps), padding: IntOrPair(0)) + patchB
        t = t.reshaped(b, gh * gw, d)
        t = concatenated([broadcast(clsToken, to: [b, 1, d]), t], axis: 1)
        t = t + positionEmbedding(gridH: gh, gridW: gw).asType(dtype.mlx)
        var feats: [MLXArray] = []
        for (i, blk) in blocks.enumerated() {
            t = blk(t)
            let f = t[0..., 1..., 0...]
            feats.append(f)
            trace?(String(format: "dino_block%02d", i), f)
        }
        let xn = norm(t)[0..., 1..., 0...]
        trace?("dino_x_norm", xn)
        return (feats, xn)
    }

    /// `get_venc_features`: preprocess, run, replace the last feature by the normed output, select `layerList`.
    public func vencFeatures(_ lq: MLXArray, size: Int, layerList: [Int], trace: VOSRTrace? = nil) -> [MLXArray] {
        let x = Self.preprocess(lq, size: size)
        trace?("dino_input", x)
        let (feats, xn) = forwardWithFeatures(x, trace: trace)
        var z = feats
        z[z.count - 1] = xn
        return layerList.map { z[$0] }
    }
}
