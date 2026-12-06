// Kandinsky 6.0 VSR 2.0 K-VAE (causal 3D video VAE), MLX port.
// Reference: diffusers 12d5c7a53a7c7673c07f834d7f4149973fe94455,
//   src/diffusers/models/autoencoders/autoencoder_kandinsky6_sr.py (Kandinsky6SRVAE) and the input/output mapping in
//   src/diffusers/pipelines/kandinsky6/pipeline_kandinsky6_sr.py (encode_video / decode_latents).
// Weights: kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers @ 8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4, vae/.
import Foundation

public enum KVAEError: Error, CustomStringConvertible {
    case badConfig(String)
    case badInput(String)
    case duplicateTake(String)

    public var description: String {
        switch self {
        case .badConfig(let m): return "K-VAE config: \(m)"
        case .badInput(let m): return "K-VAE input: \(m)"
        case .duplicateTake(let k): return "K-VAE weight key consumed twice: \(k)"
        }
    }
}

/// Architecture of the K-VAE (the values of the shipped `vae/config.json`).
public struct KVAEConfig: Sendable, Equatable {
    public var inChannels = 3
    public var latentChannels = 64
    /// Per-level residual-block widths (`ch * ch_mult`, `decoder_ch * decoder_ch_mult`).
    public var encoderBlockOut = [16, 128, 256, 512, 1024]
    public var decoderBlockOut = [16, 256, 512, 1024, 2048]
    public var layersPerBlock = 2              // encoder; the decoder uses one more per level
    public var temporalCompression = 4
    public var temporalCompressionStartLevel = 1
    public var scalingFactor: Float = 0.910344004631042
    /// Pixel frames per causal segment (a multiple of the temporal compression). Segmentation only bounds peak
    /// memory: the reference proves it bit-identical to its default of 16 (goldens README, equivalence proof 2).
    /// 4 = one latent frame per segment, the smallest, which keeps peak memory independent of clip length.
    public var segmentFrames = 4
    public init() {}

    public var spatialCompression: Int { 1 << (encoderBlockOut.count - 1) }

    /// Reads `ch`, `ch_mult`, `decoder_ch`, `decoder_ch_mult`, `num_res_blocks`, `z_channels`, ... of a diffusers
    /// `vae/config.json`.
    public init(configJSON url: URL) throws {
        guard let j = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
            throw KVAEError.badConfig("not a JSON object: \(url.path)")
        }
        func int(_ k: String) throws -> Int {
            guard let v = j[k] as? NSNumber else { throw KVAEError.badConfig("missing \(k)") }
            return v.intValue
        }
        func widths(_ base: String, _ mult: String) throws -> [Int] {
            guard let m = j[mult] as? [NSNumber] else { throw KVAEError.badConfig("missing \(mult)") }
            let b = Double(try int(base))
            return m.map { Int((b * $0.doubleValue).rounded()) }
        }
        guard (j["vae_type"] as? String) == "video-kvae", (j["norm_type"] as? String) == "rms_norm",
              (j["padding_mode"] as? String) == "zeros" else {
            throw KVAEError.badConfig("not a video-kvae / rms_norm / zeros-padding config")
        }
        inChannels = try int("in_channels")
        latentChannels = try int("z_channels")
        encoderBlockOut = try widths("ch", "ch_mult")
        decoderBlockOut = try widths("decoder_ch", "decoder_ch_mult")
        layersPerBlock = try int("num_res_blocks")
        temporalCompression = try int("temporal_compress_times")
        temporalCompressionStartLevel = try int("temporal_compress_start_level")
        guard let s = j["scaling_factor"] as? NSNumber else { throw KVAEError.badConfig("missing scaling_factor") }
        scalingFactor = s.floatValue
        guard encoderBlockOut.count == decoderBlockOut.count else { throw KVAEError.badConfig("level count mismatch") }
        guard try int("spatial_factor") == spatialCompression else { throw KVAEError.badConfig("spatial_factor mismatch") }
    }

    var temporalCompressionEndLevel: Int { Int(log2(Double(temporalCompression))) + temporalCompressionStartLevel }
    func encoderCompressesTime(level: Int) -> Bool {
        temporalCompressionStartLevel <= level && level < temporalCompressionEndLevel
    }
    func decoderCompressesTime(level: Int) -> Bool {
        let n = decoderBlockOut.count
        return n - temporalCompressionStartLevel > level && level >= n - temporalCompressionEndLevel
    }
    /// Input width of encoder level `level`'s first residual block.
    func encoderBlockIn(level: Int) -> Int { level == 0 ? encoderBlockOut[0] : 2 * encoderBlockOut[level - 1] }
}

/// Every checkpoint key the K-VAE consumes (diffusers naming), each exactly once. The loader asserts the checkpoint
/// holds exactly this set (KVAEWeightKeysTests).
public func kvaeExpectedKeys(_ c: KVAEConfig = KVAEConfig()) -> [String] {
    var ks: [String] = []
    func plain(_ p: String) { ks += ["\(p).weight", "\(p).bias"] }               // nn.Conv3d
    func causal(_ p: String) { ks += ["\(p).conv.weight", "\(p).conv.bias"] }     // Kandinsky6SRCausalConv3d
    func resnet(_ p: String, cin: Int, cout: Int, spatial: Bool) {
        for n in ["norm1", "norm2"] {
            if spatial {
                ks += ["\(p).\(n).norm_layer.gamma"]; plain("\(p).\(n).conv_y"); plain("\(p).\(n).conv_b")
            } else { ks += ["\(p).\(n).gamma"] }
        }
        causal("\(p).conv1"); causal("\(p).conv2")
        if cin != cout { plain("\(p).nin_shortcut") }
    }
    let levels = c.encoderBlockOut.count
    causal("encoder.conv_in")
    var blockIn = c.encoderBlockOut[0]
    for level in 0 ..< levels {
        blockIn = c.encoderBlockIn(level: level)
        for b in 0 ..< c.layersPerBlock {
            resnet("encoder.down.\(level).block.\(b)", cin: blockIn, cout: c.encoderBlockOut[level], spatial: false)
            blockIn = c.encoderBlockOut[level]
        }
        if level != levels - 1 {
            let p = "encoder.down.\(level).downsample"
            plain("\(p).spatial_conv"); plain("\(p).linear")
            if c.encoderCompressesTime(level: level) { causal("\(p).temporal_conv.0"); causal("\(p).temporal_conv.1") }
        }
    }
    resnet("encoder.mid.block_1", cin: blockIn, cout: blockIn, spatial: false)
    resnet("encoder.mid.block_2", cin: blockIn, cout: blockIn, spatial: false)
    ks += ["encoder.norm_out.gamma"]
    causal("encoder.conv_out")

    causal("decoder.conv_in")
    var up = c.decoderBlockOut.last!
    resnet("decoder.mid.block_1", cin: up, cout: up, spatial: true)
    resnet("decoder.mid.block_2", cin: up, cout: up, spatial: true)
    for level in (0 ..< levels).reversed() {
        for b in 0 ..< c.layersPerBlock + 1 {
            resnet("decoder.up.\(level).block.\(b)", cin: up, cout: c.decoderBlockOut[level], spatial: true)
            up = c.decoderBlockOut[level]
        }
        if level != 0 {
            let p = "decoder.up.\(level).upsample"
            plain("\(p).spatial_conv"); plain("\(p).linear")
            if c.decoderCompressesTime(level: level) { causal("\(p).temporal_conv") }
        }
    }
    ks += ["decoder.norm_out.norm_layer.gamma"]; plain("decoder.norm_out.conv_y"); plain("decoder.norm_out.conv_b")
    causal("decoder.conv_out")
    return ks
}
