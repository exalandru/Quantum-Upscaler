// Kandinsky 6.0 VSR 2.0 K-VAE (causal 3D video VAE, 16x spatial, 4x temporal), MLX port.
// Reference: diffusers 12d5c7a53a7c7673c07f834d7f4149973fe94455,
//   src/diffusers/models/autoencoders/autoencoder_kandinsky6_sr.py (Kandinsky6SREncoder3D, Kandinsky6SRDecoder3D,
//   Kandinsky6SRVAE.encode/decode) and src/diffusers/pipelines/kandinsky6/pipeline_kandinsky6_sr.py (encode_video,
//   decode_latents: the input/output pixel mapping and the latent scaling).
// Weights: the upstream `vae/diffusion_pytorch_model.safetensors` (float32 tensors, loaded directly, no conversion).
import Foundation
import MLX
import MLXNN
import class SeedVR2MLX.WeightStore

/// Tensors are channels-last: video [1, T, H, W, 3], latents [1, T', H/16, W/16, 64]; T = 1 + 4k.
///
/// Both directions run in causal segments of `config.segmentFrames` pixel frames (the first one carries the leading
/// frame), so the peak memory of a call depends on the frame size and the segment, not on the clip length. Every
/// segment is evaluated before the next starts and the hook `onSegment` runs between segments (progress and
/// cancellation, like `SeedVR2VAE.onSlice`): a throwing hook aborts the call and leaves no state behind.
public final class KandinskyVAE {
    public let config: KVAEConfig
    public let dtype: DType
    /// Called after each completed segment: (stage "encode" | "decode", 1-based index, count).
    public var onSegment: ((String, Int, Int) throws -> Void)?

    private let encoder: Encoder
    private let decoder: Decoder
    /// Checkpoint keys taken by the loader, in order (witness for the exactly-once key test).
    public let consumedKeys: [String]

    public init(weights store: WeightStore, config: KVAEConfig = KVAEConfig(), dtype: DType = .float32) throws {
        self.config = config; self.dtype = dtype
        guard config.segmentFrames >= config.temporalCompression, config.segmentFrames % config.temporalCompression == 0 else {
            throw KVAEError.badConfig("segmentFrames must be a positive multiple of \(config.temporalCompression)")
        }
        let ws = KVAEWeights(store)
        encoder = try Encoder(config, ws, dtype)
        decoder = try Decoder(config, ws, dtype)
        try ws.finish()
        consumedKeys = ws.taken
    }

    /// - Parameter directory: the upstream `vae/` folder (`config.json` + `diffusion_pytorch_model.safetensors`).
    public static func load(directory: URL, segmentFrames: Int? = nil, dtype: DType = .float32) throws -> KandinskyVAE {
        var cfg = try KVAEConfig(configJSON: directory.appendingPathComponent("config.json"))
        if let s = segmentFrames { cfg.segmentFrames = s }
        let store = try WeightStore(safetensors: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        return try KandinskyVAE(weights: store, config: cfg, dtype: dtype)
    }

    // MARK: encode

    /// `x`: [1, T, H, W, 3] already in the VAE's input range -> moments [1, T', H/16, W/16, 2 * 64] (mean | logvar).
    public func encodeMoments(_ x: MLXArray) throws -> MLXArray {
        try checkVideo(x)
        let t = x.dim(1), seg = config.segmentFrames
        var lengths = [min(seg + 1, t)]
        var remaining = t - lengths[0]
        while remaining > 0 { lengths.append(min(seg, remaining)); remaining -= seg }
        encoder.reset()
        defer { encoder.reset() }
        var outs: [MLXArray] = []
        var start = 0
        for (i, n) in lengths.enumerated() {
            let m = encoder(x[0..., start ..< (start + n)].asType(dtype))
            eval(m)
            outs.append(m)
            start += n
            try onSegment?("encode", i + 1, lengths.count)
        }
        let z = outs.count == 1 ? outs[0] : concatenated(outs, axis: 1)
        eval(z)
        return z
    }

    /// The mode of the latent distribution (its mean): [1, T', H/16, W/16, 64], not scaled.
    public func encodeMode(_ x: MLXArray) throws -> MLXArray {
        try encodeMoments(x)[0..., 0..., 0..., 0..., 0 ..< config.latentChannels]
    }

    /// Pipeline `encode_video`: `video` in [-1, 1] (x / 127.5 - 1) -> (v + 1) * 127.5 / 128 - 1 -> mode -> * scaling_factor.
    public func encodeVideo(_ video: MLXArray) throws -> MLXArray {
        let v = (video.asType(.float32) + 1) * (127.5 / 128) - 1
        return try encodeMode(v).asType(.float32) * config.scalingFactor
    }

    // MARK: decode

    /// `z`: [1, T', h, w, 64], already divided by the scaling factor -> the raw decoder output [1, T, 16h, 16w, 3].
    public func decode(_ z: MLXArray) throws -> MLXArray {
        guard z.ndim == 5, z.dim(0) == 1, z.dim(4) == config.latentChannels else {
            throw KVAEError.badInput("latents must be [1, T, h, w, \(config.latentChannels)], got \(z.shape)")
        }
        let tz = z.dim(1)
        let perSegment = config.segmentFrames / config.temporalCompression
        var lengths: [Int]
        if tz == 1 {
            lengths = [1]
        } else {
            // The leading latent frame decodes to one pixel frame, every other to `temporalCompression` frames.
            lengths = Array(repeating: perSegment, count: (tz - 1) / perSegment)
            if (tz - 1) % perSegment != 0 { lengths.append((tz - 1) % perSegment) }
            lengths[0] += 1
        }
        decoder.reset()
        defer { decoder.reset() }
        var outs: [MLXArray] = []
        var start = 0
        for (i, n) in lengths.enumerated() {
            let y = decoder(z[0..., start ..< (start + n)].asType(dtype))
            dbgEval("decseg", y)
            outs.append(y)
            start += n
            try onSegment?("decode", i + 1, lengths.count)
        }
        let y = outs.count == 1 ? outs[0] : concatenated(outs, axis: 1)
        dbgEval("decconcat", y)
        return y
    }

    /// Pipeline `decode_latents`: scaled latents -> / scaling_factor -> decode -> (v + 1) * 128 / 127.5 - 1 -> clamp [-1, 1].
    public func decodeLatents(_ scaled: MLXArray) throws -> MLXArray {
        let y = try decode(scaled.asType(dtype) / config.scalingFactor)
        return clip((y.asType(.float32) + 1) * (128 / 127.5) - 1, min: -1, max: 1)
    }

    private func checkVideo(_ x: MLXArray) throws {
        let f = config.spatialCompression
        guard x.ndim == 5, x.dim(0) == 1, x.dim(4) == config.inChannels else {
            throw KVAEError.badInput("video must be [1, T, H, W, \(config.inChannels)], got \(x.shape)")
        }
        guard x.dim(1) % config.temporalCompression == 1 else {
            throw KVAEError.badInput("frame count must be 1 + \(config.temporalCompression)k, got \(x.dim(1))")
        }
        guard x.dim(2) % f == 0, x.dim(3) % f == 0 else {
            throw KVAEError.badInput("height and width must be multiples of \(f), got \(x.dim(2))x\(x.dim(3))")
        }
    }

    // MARK: networks

    final class Encoder {
        let convIn: KCausalConv3d
        let levels: [(blocks: [KResnetBlock3D], down: KDownsample?)]
        let mid1: KResnetBlock3D, mid2: KResnetBlock3D
        let normOut: KRMSNorm
        let convOut: KCausalConv3d
        private let stateful: [KStateful]

        init(_ c: KVAEConfig, _ ws: KVAEWeights, _ dtype: DType) throws {
            let n = c.encoderBlockOut.count
            convIn = try KCausalConv3d("encoder.conv_in", cin: c.inChannels, cout: c.encoderBlockOut[0], kernel: (3, 3, 3), ws: ws, dtype: dtype)
            var lv: [(blocks: [KResnetBlock3D], down: KDownsample?)] = []
            var blockIn = c.encoderBlockOut[0]
            for level in 0 ..< n {
                blockIn = c.encoderBlockIn(level: level)
                var blocks: [KResnetBlock3D] = []
                for b in 0 ..< c.layersPerBlock {
                    blocks.append(try KResnetBlock3D("encoder.down.\(level).block.\(b)", cin: blockIn, cout: c.encoderBlockOut[level], zq: nil, ws: ws, dtype: dtype))
                    blockIn = c.encoderBlockOut[level]
                }
                let down = level == n - 1 ? nil
                    : try KDownsample("encoder.down.\(level).downsample", c: blockIn, compressTime: c.encoderCompressesTime(level: level), ws: ws, dtype: dtype)
                lv.append((blocks, down))
            }
            levels = lv
            mid1 = try KResnetBlock3D("encoder.mid.block_1", cin: blockIn, cout: blockIn, zq: nil, ws: ws, dtype: dtype)
            mid2 = try KResnetBlock3D("encoder.mid.block_2", cin: blockIn, cout: blockIn, zq: nil, ws: ws, dtype: dtype)
            normOut = try KRMSNorm("encoder.norm_out", c: blockIn, ws: ws)
            convOut = try KCausalConv3d("encoder.conv_out", cin: blockIn, cout: 2 * c.latentChannels, kernel: (3, 3, 3), ws: ws, dtype: dtype)
            stateful = [convIn, mid1, mid2, convOut] + lv.flatMap { l in l.blocks as [KStateful] + (l.down.map { [$0] } ?? []) }
        }

        func reset() { stateful.forEach { $0.reset() } }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = convIn(x)
            for l in levels {
                for b in l.blocks { h = b(h) }
                if let d = l.down { h = d(h) }
                eval(h)
            }
            h = mid2(mid1(h))
            return convOut(silu(normOut(h)))
        }
    }

    final class Decoder {
        let convIn: KCausalConv3d
        let mid1: KResnetBlock3D, mid2: KResnetBlock3D
        let levels: [(blocks: [KResnetBlock3D], up: KUpsample?)]     // index = level
        let normOut: KSpatialNorm3D
        let convOut: KCausalConv3d
        private let stateful: [KStateful]

        init(_ c: KVAEConfig, _ ws: KVAEWeights, _ dtype: DType) throws {
            let n = c.decoderBlockOut.count
            var up = c.decoderBlockOut.last!
            convIn = try KCausalConv3d("decoder.conv_in", cin: c.latentChannels, cout: up, kernel: (3, 3, 3), ws: ws, dtype: dtype)
            mid1 = try KResnetBlock3D("decoder.mid.block_1", cin: up, cout: up, zq: c.latentChannels, ws: ws, dtype: dtype)
            mid2 = try KResnetBlock3D("decoder.mid.block_2", cin: up, cout: up, zq: c.latentChannels, ws: ws, dtype: dtype)
            var lv = [(blocks: [KResnetBlock3D], up: KUpsample?)](repeating: ([], nil), count: n)
            for level in (0 ..< n).reversed() {
                var blocks: [KResnetBlock3D] = []
                for b in 0 ..< c.layersPerBlock + 1 {
                    blocks.append(try KResnetBlock3D("decoder.up.\(level).block.\(b)", cin: up, cout: c.decoderBlockOut[level], zq: c.latentChannels, ws: ws, dtype: dtype))
                    up = c.decoderBlockOut[level]
                }
                let u = level == 0 ? nil
                    : try KUpsample("decoder.up.\(level).upsample", c: up, compressTime: c.decoderCompressesTime(level: level), ws: ws, dtype: dtype)
                lv[level] = (blocks, u)
            }
            levels = lv
            normOut = try KSpatialNorm3D("decoder.norm_out", c: up, zq: c.latentChannels, ws: ws, dtype: dtype)
            convOut = try KCausalConv3d("decoder.conv_out", cin: up, cout: c.inChannels, kernel: (3, 3, 3), ws: ws, dtype: dtype)
            stateful = [convIn, mid1, mid2, normOut, convOut] + lv.flatMap { l in l.blocks as [KStateful] + (l.up.map { [$0] } ?? []) }
        }

        func reset() { stateful.forEach { $0.reset() } }

        func callAsFunction(_ z: MLXArray) -> MLXArray {
            var h = convIn(z)
            h = mid2(mid1(h, zq: z), zq: z)
            for level in (0 ..< levels.count).reversed() {
                for b in levels[level].blocks { h = b(h, zq: z) }
                if let u = levels[level].up { h = u(h) }
                dbgEval("declevel\(level)", h)
            }
            return convOut(silu(normOut(h, zq: z)))
        }
    }
}
