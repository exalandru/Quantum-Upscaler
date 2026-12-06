// Structure adapted from Quantum-Image-Studio @ 2371f06 (src/engine/Sources/QISEngine/VAE/QwenImageVAE.swift, building
// blocks / RMSNorm / attention / resample), re-derived for the 2D VOSR variant `models/qwenimage_vae2d.py`
// (cswry/VOSR @ 516f292): plain 2D convs (no 3D/time_conv), flat encoder `down_blocks`, `latents_mean/std` from config.json.
import Foundation
import MLX
import MLXFast
import MLXNN

public struct QwenVAE2DConfig: Sendable {
    public var baseDim = 96
    public var zDim = 16
    public var dimMult = [1, 2, 4, 4]
    public var numResBlocks = 2
    public var latentsMean: [Float]
    public var latentsStd: [Float]

    public init(latentsMean: [Float], latentsStd: [Float]) {
        self.latentsMean = latentsMean
        self.latentsStd = latentsStd
    }

    /// Reads `Qwen-Image-vae-2d/config.json` (the reference uses `vae.config.latents_mean/std`).
    public init(configURL: URL) throws {
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as! [String: Any]
        func fl(_ k: String) -> [Float] { (j[k] as! [NSNumber]).map { $0.floatValue } }
        self.init(latentsMean: fl("latents_mean"), latentsStd: fl("latents_std"))
        baseDim = j["base_dim"] as! Int
        zDim = j["z_dim"] as! Int
        dimMult = (j["dim_mult"] as! [NSNumber]).map { $0.intValue }
        numResBlocks = j["num_res_blocks"] as! Int
        precondition((j["attn_scales"] as! [Any]).isEmpty, "attn_scales unsupported")
        precondition(latentsMean.count == zDim && latentsStd.count == zDim)
    }
}

/// Stage recorder used by tests / bisection; keys are the golden names (`vae_enc_down3`, ...).
public typealias VOSRTrace = (String, MLXArray) -> Void

private func convWeight(_ w: MLXArray, _ dt: DType) -> MLXArray {
    precondition(w.ndim == 4)
    return contiguous(w.transposed(0, 2, 3, 1)).asType(dt)
}

/// `F.normalize(x, dim=1) * sqrt(C) * gamma` per pixel, channels last. Computed in fp32 (fp16 sums overflow).
private final class RMSNorm2D {
    let gamma: MLXArray
    let scale: Float
    let dt: DType
    init(_ w: VOSRWeights, _ key: String, dim: Int, dt: DType) throws {
        gamma = try w.take(key, shape: [dim, 1, 1]).reshaped(dim).asType(.float32)
        scale = Float(dim).squareRoot()
        self.dt = dt
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let n = sqrt((xf * xf).sum(axis: -1, keepDims: true))
        let y = xf / maximum(n, MLXArray(Float(1e-12))) * scale * gamma
        return y.asType(dt)
    }
}

private final class Conv2D {
    let w: MLXArray, b: MLXArray
    let stride: Int, pad: Int
    init(_ w: VOSRWeights, _ prefix: String, inC: Int, outC: Int, k: Int, stride: Int = 1, pad: Int, dt: DType) throws {
        self.w = convWeight(try w.take("\(prefix).weight", shape: [outC, inC, k, k]), dt)
        self.b = try w.take("\(prefix).bias", shape: [outC]).asType(dt)
        self.stride = stride
        self.pad = pad
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv2d(x, w, stride: IntOrPair(stride), padding: IntOrPair(pad)) + b
    }
}

private final class ResBlock {
    let norm1: RMSNorm2D, conv1: Conv2D, norm2: RMSNorm2D, conv2: Conv2D, shortcut: Conv2D?
    init(_ w: VOSRWeights, _ p: String, inC: Int, outC: Int, dt: DType) throws {
        norm1 = try RMSNorm2D(w, "\(p).norm1.gamma", dim: inC, dt: dt)
        conv1 = try Conv2D(w, "\(p).conv1", inC: inC, outC: outC, k: 3, pad: 1, dt: dt)
        norm2 = try RMSNorm2D(w, "\(p).norm2.gamma", dim: outC, dt: dt)
        conv2 = try Conv2D(w, "\(p).conv2", inC: outC, outC: outC, k: 3, pad: 1, dt: dt)
        shortcut = inC != outC ? try Conv2D(w, "\(p).conv_shortcut", inC: inC, outC: outC, k: 1, pad: 0, dt: dt) : nil
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = shortcut.map { $0(x) } ?? x
        var y = silu(norm1(x))
        y = conv1(y)
        y = silu(norm2(y))
        y = conv2(y)
        return y + h
    }
}

private final class AttnBlock {
    let norm: RMSNorm2D, qkv: Conv2D, proj: Conv2D
    let dim: Int
    init(_ w: VOSRWeights, _ p: String, dim: Int, dt: DType) throws {
        self.dim = dim
        norm = try RMSNorm2D(w, "\(p).norm.gamma", dim: dim, dt: dt)
        qkv = try Conv2D(w, "\(p).to_qkv", inC: dim, outC: dim * 3, k: 1, pad: 0, dt: dt)
        proj = try Conv2D(w, "\(p).proj", inC: dim, outC: dim, k: 1, pad: 0, dt: dt)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = dim
        let t = qkv(norm(x)).reshaped(b, h * w, 3, c)       // reference: reshape(b, 3, c, h*w) over the channel axis
        let q = t[0..., 0..., 0, 0...].expandedDimensions(axis: 1)
        let k = t[0..., 0..., 1, 0...].expandedDimensions(axis: 1)
        let v = t[0..., 0..., 2, 0...].expandedDimensions(axis: 1)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(c).squareRoot(), mask: .none)
        return proj(o.squeezed(axis: 1).reshaped(b, h, w, c)) + x
    }
}

private final class MidBlock {
    let r0: ResBlock, attn: AttnBlock, r1: ResBlock
    init(_ w: VOSRWeights, _ p: String, dim: Int, dt: DType) throws {
        r0 = try ResBlock(w, "\(p).resnets.0", inC: dim, outC: dim, dt: dt)
        attn = try AttnBlock(w, "\(p).attentions.0", dim: dim, dt: dt)
        r1 = try ResBlock(w, "\(p).resnets.1", inC: dim, outC: dim, dt: dt)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { r1(attn(r0(x))) }
}

private enum EncLayer {
    case res(ResBlock)
    case down(Conv2D)
}

private final class Encoder2D {
    let convIn: Conv2D
    var layers: [EncLayer] = []
    let mid: MidBlock
    let normOut: RMSNorm2D
    let convOut: Conv2D

    init(_ w: VOSRWeights, cfg: QwenVAE2DConfig, dt: DType) throws {
        let dims = ([1] + cfg.dimMult).map { cfg.baseDim * $0 }
        convIn = try Conv2D(w, "encoder.conv_in", inC: 3, outC: dims[0], k: 3, pad: 1, dt: dt)
        var idx = 0
        var outDim = dims[0]
        for i in 0 ..< cfg.dimMult.count {
            var inDim = dims[i]
            outDim = dims[i + 1]
            for _ in 0 ..< cfg.numResBlocks {
                layers.append(.res(try ResBlock(w, "encoder.down_blocks.\(idx)", inC: inDim, outC: outDim, dt: dt)))
                idx += 1
                inDim = outDim
            }
            if i != cfg.dimMult.count - 1 {
                layers.append(.down(try Conv2D(w, "encoder.down_blocks.\(idx).resample.1", inC: outDim, outC: outDim, k: 3, stride: 2, pad: 0, dt: dt)))
                idx += 1
            }
        }
        mid = try MidBlock(w, "encoder.mid_block", dim: outDim, dt: dt)
        normOut = try RMSNorm2D(w, "encoder.norm_out.gamma", dim: outDim, dt: dt)
        convOut = try Conv2D(w, "encoder.conv_out", inC: outDim, outC: cfg.zDim * 2, k: 3, pad: 1, dt: dt)
    }

    func callAsFunction(_ x: MLXArray, trace: VOSRTrace?) -> MLXArray {
        var h = convIn(x)
        trace?("vae_enc_conv_in", h)
        for (i, l) in layers.enumerated() {
            switch l {
            case .res(let r): h = r(h)
            case .down(let c):
                h = padded(h, widths: [IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)])  // ZeroPad2d((0,1,0,1))
                h = c(h)
            }
            trace?("vae_enc_down\(i)", h)
        }
        h = mid(h)
        trace?("vae_enc_mid", h)
        h = convOut(silu(normOut(h)))
        trace?("vae_enc_normout_silu_convout", h)
        return h
    }
}

private final class UpBlock {
    let resnets: [ResBlock]
    let up: Conv2D?
    init(_ w: VOSRWeights, _ p: String, inC: Int, outC: Int, numRes: Int, upsample: Bool, dt: DType) throws {
        var rs: [ResBlock] = []
        var cur = inC
        for j in 0 ..< numRes + 1 {
            rs.append(try ResBlock(w, "\(p).resnets.\(j)", inC: cur, outC: outC, dt: dt))
            cur = outC
        }
        resnets = rs
        up = upsample ? try Conv2D(w, "\(p).upsamplers.0.resample.1", inC: outC, outC: outC / 2, k: 3, pad: 1, dt: dt) : nil
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for r in resnets { h = r(h) }
        if let up {
            h = repeated(repeated(h, count: 2, axis: 1), count: 2, axis: 2)   // nn.Upsample(2, nearest)
            h = up(h)
        }
        return h
    }
}

private final class Decoder2D {
    let convIn: Conv2D
    let mid: MidBlock
    let ups: [UpBlock]
    let normOut: RMSNorm2D
    let convOut: Conv2D

    init(_ w: VOSRWeights, cfg: QwenVAE2DConfig, dt: DType) throws {
        let dims = ([cfg.dimMult.last!] + cfg.dimMult.reversed()).map { cfg.baseDim * $0 }
        convIn = try Conv2D(w, "decoder.conv_in", inC: cfg.zDim, outC: dims[0], k: 3, pad: 1, dt: dt)
        mid = try MidBlock(w, "decoder.mid_block", dim: dims[0], dt: dt)
        var u: [UpBlock] = []
        var outDim = dims[0]
        for i in 0 ..< cfg.dimMult.count {
            var inDim = dims[i]
            outDim = dims[i + 1]
            if i > 0 { inDim /= 2 }
            u.append(try UpBlock(w, "decoder.up_blocks.\(i)", inC: inDim, outC: outDim, numRes: cfg.numResBlocks,
                                 upsample: i != cfg.dimMult.count - 1, dt: dt))
        }
        ups = u
        normOut = try RMSNorm2D(w, "decoder.norm_out.gamma", dim: outDim, dt: dt)
        convOut = try Conv2D(w, "decoder.conv_out", inC: outDim, outC: 3, k: 3, pad: 1, dt: dt)
    }

    func callAsFunction(_ x: MLXArray, trace: VOSRTrace?) -> MLXArray {
        var h = convIn(x)
        trace?("vae_dec_conv_in", h)
        h = mid(h)
        trace?("vae_dec_mid", h)
        for (i, u) in ups.enumerated() {
            h = u(h)
            trace?("vae_dec_up\(i)", h)
        }
        h = convOut(silu(normOut(h)))
        trace?("vae_dec_raw", h)
        return h
    }
}

/// Qwen-Image 2D VAE (VOSR's `AutoencoderKLQwenImage2D`), channels-last. Images are `[B,H,W,3]` in [-1,1];
/// latents `[B,H/8,W/8,16]`, already normalised exactly as `tiled_vae.encode_latent/decode_latent`
/// (`(z - mean) * (1/std)` / `z * std + mean`).
public final class QwenVAE2D {
    public let config: QwenVAE2DConfig
    public let dtype: VOSRComputeDType
    private let encoder: Encoder2D
    private let decoder: Decoder2D
    private let quantConv: Conv2D
    private let postQuantConv: Conv2D
    private let mean: MLXArray      // [16] fp32
    private let stdInv: MLXArray    // [16] fp32 (the reference's `latents_std = 1 / std`)
    public private(set) var consumedKeys: [String] = []

    public convenience init(safetensors url: URL, config: QwenVAE2DConfig, dtype: VOSRComputeDType = .float32) throws {
        try self.init(weights: VOSRWeights(safetensors: url), config: config, dtype: dtype)
    }

    public init(weights w: VOSRWeights, config: QwenVAE2DConfig, dtype: VOSRComputeDType = .float32) throws {
        self.config = config
        self.dtype = dtype
        let dt = dtype.mlx
        encoder = try Encoder2D(w, cfg: config, dt: dt)
        quantConv = try Conv2D(w, "quant_conv", inC: config.zDim * 2, outC: config.zDim * 2, k: 1, pad: 0, dt: dt)
        postQuantConv = try Conv2D(w, "post_quant_conv", inC: config.zDim, outC: config.zDim, k: 1, pad: 0, dt: dt)
        decoder = try Decoder2D(w, cfg: config, dt: dt)
        try w.finish()
        consumedKeys = w.consumed
        mean = MLXArray(config.latentsMean)
        stdInv = 1.0 / MLXArray(config.latentsStd)
    }

    /// `posterior.mode()` of `encode(x)`, normalised: `(mode - mean) * (1/std)`. Returns `[B,h,w,16]` float32.
    public func encode(_ x: MLXArray, trace: VOSRTrace? = nil) -> MLXArray {
        var h = encoder(x.asType(dtype.mlx), trace: trace)
        h = quantConv(h)
        trace?("vae_enc_moments", h)
        let mode = h[0..., 0..., 0..., 0 ..< config.zDim].asType(.float32)   // DiagonalGaussianDistribution.mode() = mean half
        trace?("lq_latent_raw", mode)
        return (mode - mean) * stdInv
    }

    /// `decode_latent`: `z / (1/std) + mean`, post_quant_conv, decoder, clamp(-1, 1). Returns `[B,8h,8w,3]` float32.
    public func decode(_ z: MLXArray, trace: VOSRTrace? = nil) -> MLXArray {
        let zr = z.asType(.float32) / stdInv + mean
        let p = postQuantConv(zr.asType(dtype.mlx))
        trace?("vae_dec_post_quant", p)
        let d = decoder(p, trace: trace)
        return clip(d.asType(.float32), min: -1, max: 1)
    }
}
