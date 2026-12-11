import Foundation
import MLX
import SeedVR2MLX

/// Real-ESRGAN's SRVGGNetCompact (Hone, realesr-animevideov3, 2xHFA2kCompact, ...) on MLX with the shape taken from the weights:
/// `body.0` conv 3 -> numFeat, then `numConv` x (activation, conv numFeat -> numFeat), activation, a last conv numFeat -> 3 x scale^2,
/// PixelShuffle(scale), plus the nearest-upsampled input. Keys are the upstream names (`body.<n>.weight` / `.bias`, conv weights in
/// MLX layout [out, 3, 3, in]; `body.<2k + 1>.weight` is the PReLU slope [numFeat]). `HoneNet` builds one for realesr-general-x4v3.
public final class CompactNet {
    public enum Activation: Equatable {
        case prelu, relu, leakyRelu(slope: Float)

        /// The upstream `act_type` names ('leakyrelu' has slope 0.1 in srvgg_arch.py).
        public static func named(_ name: String) throws -> Activation {
            switch name {
            case "prelu": return .prelu
            case "relu": return .relu
            case "leakyrelu": return .leakyRelu(slope: 0.1)
            default: throw EngineError("unknown activation '\(name)' (prelu, relu or leakyrelu)")
            }
        }
    }

    /// The architecture constants the upstream class takes as arguments.
    public struct Config: Equatable {
        public var numFeat: Int
        public var numConv: Int
        public var scale: Int
        public var act: Activation

        public init(numFeat: Int, numConv: Int, scale: Int, act: Activation) {
            self.numFeat = numFeat; self.numConv = numConv; self.scale = scale; self.act = act
        }

        /// Reads the constants off the tensors: the conv count from the 4-D `body.<even>.weight` keys, `numFeat` from the first conv,
        /// `scale` from the last conv's 3 x scale^2 outputs, PReLU from the 1-D `body.1.weight`. A net without PReLU slopes has no
        /// tensor that says relu or leakyrelu, so `act` (the job's `act` param) names it, default relu.
        public static func infer(from tensors: [String: MLXArray], act: String? = nil) throws -> Config {
            var convs: [Int] = []
            for (k, v) in tensors where k.hasPrefix("body.") && k.hasSuffix(".weight") && v.ndim == 4 {
                guard let n = Int(k.dropFirst(5).dropLast(7)) else { throw EngineError("compact net: unexpected key '\(k)'") }
                convs.append(n)
            }
            convs.sort()
            guard convs.count >= 3, convs == (0 ..< convs.count).map({ 2 * $0 }) else {
                throw EngineError("compact net: the conv layers are not body.0, body.2, ... (found \(convs.count) convs)")
            }
            guard let first = tensors["body.0.weight"], let last = tensors["body.\(convs.last!).weight"] else { throw EngineError("compact net: weights missing") }
            let numFeat = first.dim(0)
            let outC = last.dim(0)
            let s = Int((Double(outC / 3)).squareRoot().rounded())
            guard outC % 3 == 0, s >= 1, 3 * s * s == outC else { throw EngineError("compact net: last conv has \(outC) outputs, not 3 x scale^2") }
            let hasPrelu = tensors["body.1.weight"].map { $0.ndim == 1 } ?? false
            let activation: Activation
            if hasPrelu {
                if let act, act != "prelu" { throw EngineError("compact net: the weights hold PReLU slopes but the job asks for '\(act)'") }
                activation = .prelu
            } else {
                let name = act ?? "relu"
                guard name != "prelu" else { throw EngineError("compact net: the job asks for prelu but the weights hold no PReLU slopes") }
                activation = try .named(name)
            }
            return Config(numFeat: numFeat, numConv: convs.count - 2, scale: s, act: activation)
        }
    }

    public let config: Config
    let convW: [MLXArray]        // [out, 3, 3, in]
    let convB: [MLXArray]
    let prelu: [MLXArray]        // [numFeat] each (empty unless PReLU)

    /// Takes ownership of already prepared arrays (HoneNet blends and casts its two files first).
    public init(config: Config, convW: [MLXArray], convB: [MLXArray], prelu: [MLXArray]) throws {
        guard convW.count == config.numConv + 2, convB.count == convW.count,
              prelu.count == (config.act == .prelu ? config.numConv + 1 : 0) else { throw EngineError("compact net: layer counts do not match the config") }
        self.config = config; self.convW = convW; self.convB = convB; self.prelu = prelu
    }

    /// Loads a weight file in the engine format, casting every tensor to `dtype`; the config comes from the tensors (see `Config.infer`).
    public convenience init(tensors: [String: MLXArray], act: String? = nil, dtype: DType) throws {
        let config = try Config.infer(from: tensors, act: act)
        let store = WeightStore(tensors: tensors)
        var cw: [MLXArray] = [], cb: [MLXArray] = [], pr: [MLXArray] = []
        for k in 0 ... config.numConv + 1 {
            let inC = k == 0 ? 3 : config.numFeat, outC = k == config.numConv + 1 ? 3 * config.scale * config.scale : config.numFeat
            cw.append(try store.take("body.\(2 * k).weight", shape: [outC, 3, 3, inC]).asType(dtype))
            cb.append(try store.take("body.\(2 * k).bias", shape: [outC]).asType(dtype))
            if k <= config.numConv && config.act == .prelu { pr.append(try store.take("body.\(2 * k + 1).weight", shape: [config.numFeat]).asType(dtype)) }
        }
        try store.finish()
        try self.init(config: config, convW: cw, convB: cb, prelu: pr)
        eval(convW + convB + prelu)
    }

    public convenience init(file: URL, act: String? = nil, dtype: DType) throws {
        guard FileManager.default.fileExists(atPath: file.path) else { throw EngineError("weights are not installed: \(file.path) is missing") }
        try self.init(tensors: try loadSafetensors(file), act: act, dtype: dtype)
    }

    func activate(_ h: MLXArray, _ k: Int) -> MLXArray {
        switch config.act {
        case .prelu: return maximum(h, 0) + prelu[k] * minimum(h, 0)
        case .relu: return maximum(h, 0)
        case .leakyRelu(let slope): return maximum(h, 0) + slope * minimum(h, 0)
        }
    }

    /// x: [N, H, W, 3] -> [N, scale H, scale W, 3] (unclamped), as SRVGGNetCompact.forward. `tap` (tests) sees each layer's output
    /// under `conv<k>` (conv + activation; the last conv without), `shuffle` and `out`.
    func forward(_ x: MLXArray, tap: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var h = x
        for k in 0 ... config.numConv + 1 {
            h = conv2d(h, convW[k], stride: 1, padding: 1) + convB[k]
            if k <= config.numConv { h = activate(h, k) }
            tap?("conv\(k)", h)
        }
        let n = x.dim(0), H = x.dim(1), W = x.dim(2), s = config.scale
        // PixelShuffle(s): channel c*s*s + i*s + j -> pixel (s y + i, s x + j) of colour c
        let up = h.reshaped(n, H, W, 3, s, s).transposed(0, 1, 4, 2, 5, 3).reshaped(n, H * s, W * s, 3)
        tap?("shuffle", up)
        // + nearest upsampled input
        let base = repeated(repeated(x, count: s, axis: 1), count: s, axis: 2)
        let out = up + base
        tap?("out", out)
        return out
    }

    /// Tiled run (`TiledSuperResolution.run`) of this network: float32 [H, W, 3] in 0...1 -> float32 [scale H, scale W, 3].
    public func srTiled(_ rgb: MLXArray, core: Int, pad: Int, edge: TiledSuperResolution.Edge, dtype: DType, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        try TiledSuperResolution.run(rgb, scale: config.scale, core: core, pad: pad, edge: edge, dtype: dtype, forward: { self.forward($0) }, onTiles: onTiles)
    }
}
