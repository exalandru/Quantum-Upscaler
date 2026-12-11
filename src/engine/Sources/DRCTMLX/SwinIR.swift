// SwinIR-L (real-world SR, GAN) port: official JingyunLiang/SwinIR network_swinir.py, channels-last [1,H,W,C].
// Residual Swin Transformer blocks of the shared `SwinBlock` (the DRCT / HAT window attention), 3conv residual convolutions and the
// nearest + conv reconstruction head.
import Foundation
import MLX
import MLXNN

public struct SwinIRConfig: Sendable, Equatable {
    public var inChans = 3
    public var embedDim = 240
    public var depths = [Int](repeating: 6, count: 9)
    public var numHeads = [Int](repeating: 8, count: 9)
    public var windowSize = 8
    public var mlpRatio = 2.0
    public var upscale = 4
    public var numFeat = 64
    public var imgSize = 64                 // resolution the stored attn_mask buffers were built for
    public var imgRange: Float = 1.0
    public var rgbMean: [Float] = [0.4488, 0.4371, 0.4040]
    public var lnEps: Float = 1e-5

    public init() {}
    /// 003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN: `define_model` of main_test_swinir.py for `--task real_sr --large_model`.
    public static let realLargeGAN = SwinIRConfig()

    /// The Swin blocks read their window / mask geometry from a `DRCTConfig`: only these fields are used by `SwinBlock`.
    var blockConfig: DRCTConfig {
        var c = DRCTConfig()
        c.windowSize = windowSize; c.imgSize = imgSize; c.lnEps = lnEps
        return c
    }
}

/// `3conv` residual convolution: conv3x3 (C -> C/4), LeakyReLU 0.2, conv1x1, LeakyReLU 0.2, conv3x3 (C/4 -> C).
struct ThreeConv {
    let c1: Conv3, mid: Linear, c3: Conv3
    init(prefix p: String, dim: Int, ws store: DRCTWeights, dtype: DType) throws {
        let q = dim / 4
        c1 = Conv3(w: try store.take("\(p).0.weight", shape: [q, dim, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).0.bias", shape: [q]).asType(dtype))
        mid = try pointwise(store, "\(p).2", out: q, inp: q, dtype: dtype)
        c3 = Conv3(w: try store.take("\(p).4.weight", shape: [dim, q, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).4.bias", shape: [dim]).asType(dtype))
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        c3(leakyRelu(mid(leakyRelu(c1(x), negativeSlope: 0.2)), negativeSlope: 0.2))
    }
}

/// The residual stream between the groups runs in float32 whatever the compute dtype (as in `DATBlock` / `HAB`): SwinIR-L's last group ends
/// in a convolution whose output reaches 5.5e4 on the pictures measured (float16's limit is 65504). The groups' blocks compute in `dtype`;
/// the group convolution, the residual add and the LayerNorms on the stream are float32.
final class RSTB {
    let blocks: [SwinBlock], conv: ThreeConv
    let dtype: DType
    init(group g: Int, cfg: SwinIRConfig, ws store: DRCTWeights, dtype: DType) throws {
        self.dtype = dtype
        let d = cfg.embedDim, bc = cfg.blockConfig
        var bl = [SwinBlock]()
        for j in 0 ..< cfg.depths[g] {
            bl.append(try SwinBlock(prefix: "layers.\(g).residual_group.blocks.\(j)", dim: d, heads: cfg.numHeads[g], shift: j % 2 == 0 ? 0 : cfg.windowSize / 2,
                                    mlpHidden: Int(Double(d) * cfg.mlpRatio), cfg: bc, ws: store, dtype: dtype))
        }
        blocks = bl
        conv = try ThreeConv(prefix: "layers.\(g).conv", dim: d, ws: store, dtype: .float32)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, trace: ((String, MLXArray) -> Void)?, name: String) -> MLXArray {
        var y = x.asType(dtype)
        for (j, b) in blocks.enumerated() {
            y = b(y, mask: b.shift > 0 ? mask : nil)
            trace?("\(name)_b\(j)", y)
        }
        let c = conv(y.asType(.float32))
        trace?("\(name)_conv", c)
        return c + x
    }
}

public final class SwinIR {
    public let config: SwinIRConfig
    public let dtype: DType
    let convFirst: Conv3, convBefore: Conv3, convUp1: Conv3, convUp2: Conv3, convHR: Conv3, convLast: Conv3
    let convAfter: ThreeConv
    let patchNorm: LayerNormW, finalNorm: LayerNormW
    let groups: [RSTB]
    let mean: MLXArray

    public init(weights store: DRCTWeights, config cfg: SwinIRConfig = .realLargeGAN, dtype: DType = .float32) throws {
        config = cfg; self.dtype = dtype
        let d = cfg.embedDim, f = cfg.numFeat
        func conv(_ p: String, o: Int, i: Int) throws -> Conv3 {
            Conv3(w: try store.take("\(p).weight", shape: [o, i, 3, 3]).transposed(0, 2, 3, 1).asType(dtype), b: try store.take("\(p).bias", shape: [o]).asType(dtype))
        }
        func ln(_ p: String) throws -> LayerNormW {   // float32: they act on the float32 residual stream
            LayerNormW(w: try store.take("\(p).weight", shape: [d]).asType(.float32), b: try store.take("\(p).bias", shape: [d]).asType(.float32), eps: cfg.lnEps)
        }
        convFirst = try conv("conv_first", o: d, i: cfg.inChans)
        patchNorm = try ln("patch_embed.norm")
        var gs = [RSTB]()
        for g in 0 ..< cfg.depths.count { gs.append(try RSTB(group: g, cfg: cfg, ws: store, dtype: dtype)) }
        groups = gs
        finalNorm = try ln("norm")
        convAfter = try ThreeConv(prefix: "conv_after_body", dim: d, ws: store, dtype: dtype)
        convBefore = try conv("conv_before_upsample.0", o: f, i: d)
        convUp1 = try conv("conv_up1", o: f, i: f)
        convUp2 = try conv("conv_up2", o: f, i: f)
        convHR = try conv("conv_hr", o: f, i: f)
        convLast = try conv("conv_last", o: cfg.inChans, i: f)
        mean = MLXArray(cfg.rgbMean).reshaped(1, 1, 1, 3).asType(dtype)
        try store.finish()
    }

    public convenience init(safetensors url: URL, config: SwinIRConfig = .realLargeGAN, dtype: DType = .float32) throws {
        try self.init(weights: try DRCTWeights(safetensors: url), config: config, dtype: dtype)
    }

    /// The model's own forward: bottom / right reflect padding to a multiple of the window (`check_image_size`), the network, the crop to
    /// 4H x 4W. Input [1,H,W,3] float32 in [0,1] -> [1,4H,4W,3] float32, not clamped.
    public func upscale4x(_ x: MLXArray) -> MLXArray { upscale4x(x, trace: nil) }

    /// Same, reporting stage tensors through `trace`: padded_input, conv_first, patch_embed, rstbNN (+ rstb00_bN, rstb00_conv), norm,
    /// conv_after_body, before_upsample, conv_up1, conv_up2, conv_hr, conv_last.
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
            let name = String(format: "rstb%02d", i)
            cur = g(cur, mask: mask, trace: i == 0 ? trace : nil, name: name)
            if trace != nil { trace?(name, cur) } else if i % 3 == 2 { eval(cur) }
        }
        let feat = finalNorm(cur)
        trace?("norm", feat)
        let body = convAfter(feat.asType(dtype)).asType(.float32)
        trace?("conv_after_body", body)
        y = body + first
        y = leakyRelu(convBefore(y.asType(dtype)), negativeSlope: 0.01)
        trace?("before_upsample", y)
        func nearest2(_ a: MLXArray) -> MLXArray { MLX.repeated(MLX.repeated(a, count: 2, axis: 1), count: 2, axis: 2) }
        let up1 = convUp1(nearest2(y))
        trace?("conv_up1", up1)
        y = leakyRelu(up1, negativeSlope: 0.2)
        let up2 = convUp2(nearest2(y))
        trace?("conv_up2", up2)
        y = leakyRelu(up2, negativeSlope: 0.2)
        let hr = convHR(y)
        trace?("conv_hr", hr)
        y = convLast(leakyRelu(hr, negativeSlope: 0.2))
        trace?("conv_last", y)
        y = y / config.imgRange + mean
        return y[0..., 0 ..< (4 * h), 0 ..< (4 * w), 0...].asType(.float32)
    }
}

extension SwinIR: @unchecked Sendable {}
