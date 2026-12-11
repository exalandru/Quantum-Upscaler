import Foundation
import MLX
import SeedVR2MLX

/// ESRGAN's RRDBNet (x4) on MLX: `conv_first`, `numBlock` RRDBs (3 residual dense blocks of 5 convs, dense concatenation, residual
/// scale 0.2 at both levels), `conv_body` with a skip from `conv_first`, two nearest-x2 + conv + LeakyReLU(0.2) steps (`conv_up1`,
/// `conv_up2`), `conv_hr`, `conv_last`. Used for RealESRGAN_x4plus (23 blocks), RealESRGAN_x4plus_anime_6B (6 blocks) and 4xHFA2k
/// (23 blocks). Keys are the BasicSR names (`body.<i>.rdb<j>.conv<k>.weight`, ...) with conv weights in MLX layout [out, 3, 3, in];
/// tools/anime_convert.py remaps the old ESRGAN layout (`model.N...`) to them. The shape (feature width, growth channels, block count)
/// comes from the tensors.
public final class RRDBNet {
    public struct Config: Equatable {
        public var numFeat: Int
        public var numGrowCh: Int
        public var numBlock: Int
        public let scale = 4

        public init(numFeat: Int, numGrowCh: Int, numBlock: Int) { self.numFeat = numFeat; self.numGrowCh = numGrowCh; self.numBlock = numBlock }

        /// The block count is the number of `body.<i>.rdb1.conv1.weight` keys, the widths come from `conv_first` and the first dense conv.
        /// A `conv_first` with other than 3 inputs (the pixel-unshuffled x1 / x2 variants) is refused: those are not x4 nets.
        public static func infer(from tensors: [String: MLXArray]) throws -> Config {
            guard let first = tensors["conv_first.weight"], first.ndim == 4 else { throw EngineError("rrdb: conv_first.weight is missing") }
            guard first.dim(3) == 3 else { throw EngineError("rrdb: conv_first has \(first.dim(3)) input channels; only the 3-channel x4 net is supported") }
            let nb = tensors.keys.filter { $0.hasPrefix("body.") && $0.hasSuffix(".rdb1.conv1.weight") }.count
            guard nb > 0, let grow = tensors["body.0.rdb1.conv1.weight"] else { throw EngineError("rrdb: no body.<i>.rdb1.conv1.weight keys") }
            return Config(numFeat: first.dim(0), numGrowCh: grow.dim(0), numBlock: nb)
        }
    }

    struct Conv {
        let w: MLXArray, b: MLXArray
        func callAsFunction(_ x: MLXArray) -> MLXArray { conv2d(x, w, stride: 1, padding: 1) + b }
    }

    static let slope: Float = 0.2          // LeakyReLU of every activation
    static let residualScale: Float = 0.2  // RDB and RRDB residual branches

    public let config: Config
    let convFirst: Conv, convBody: Conv, convUp1: Conv, convUp2: Conv, convHR: Conv, convLast: Conv
    let blocks: [[[Conv]]]     // [block][rdb][conv 1...5]

    public convenience init(file: URL, dtype: DType) throws {
        guard FileManager.default.fileExists(atPath: file.path) else { throw EngineError("weights are not installed: \(file.path) is missing") }
        try self.init(tensors: try loadSafetensors(file), dtype: dtype)
    }

    /// Takes every tensor with its expected shape (a missing, mis-shaped or left-over tensor is an error) and casts it to `dtype`.
    public init(tensors: [String: MLXArray], dtype: DType) throws {
        let c = try Config.infer(from: tensors)
        let store = WeightStore(tensors: tensors)
        func conv(_ name: String, _ inC: Int, _ outC: Int) throws -> Conv {
            Conv(w: try store.take("\(name).weight", shape: [outC, 3, 3, inC]).asType(dtype), b: try store.take("\(name).bias", shape: [outC]).asType(dtype))
        }
        let nf = c.numFeat, ng = c.numGrowCh
        convFirst = try conv("conv_first", 3, nf)
        var bs: [[[Conv]]] = []
        for i in 0 ..< c.numBlock {
            bs.append(try (1 ... 3).map { j in
                try (1 ... 5).map { k in try conv("body.\(i).rdb\(j).conv\(k)", nf + (k - 1) * ng, k == 5 ? nf : ng) }
            })
        }
        blocks = bs
        convBody = try conv("conv_body", nf, nf)
        convUp1 = try conv("conv_up1", nf, nf)
        convUp2 = try conv("conv_up2", nf, nf)
        convHR = try conv("conv_hr", nf, nf)
        convLast = try conv("conv_last", nf, 3)
        try store.finish()
        config = c
        eval(allArrays())
    }

    func allArrays() -> [MLXArray] {
        let singles = [convFirst, convBody, convUp1, convUp2, convHR, convLast]
        return (singles + blocks.flatMap { $0.flatMap { $0 } }).flatMap { [$0.w, $0.b] }
    }

    func leaky(_ x: MLXArray) -> MLXArray { maximum(x, 0) + RRDBNet.slope * minimum(x, 0) }

    /// Nearest-neighbour x2 of an NHWC tensor by pixel replication.
    static func nearest2x(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        return broadcast(x.reshaped(b, h, 1, w, 1, c), to: [b, h, 2, w, 2, c]).reshaped(b, h * 2, w * 2, c)
    }

    func rdb(_ cv: [Conv], _ x: MLXArray) -> MLXArray {
        let x1 = leaky(cv[0](x))
        let x2 = leaky(cv[1](concatenated([x, x1], axis: -1)))
        let x3 = leaky(cv[2](concatenated([x, x1, x2], axis: -1)))
        let x4 = leaky(cv[3](concatenated([x, x1, x2, x3], axis: -1)))
        let x5 = cv[4](concatenated([x, x1, x2, x3, x4], axis: -1))
        return x5 * RRDBNet.residualScale + x
    }

    /// x: [N, H, W, 3] -> [N, 4H, 4W, 3] (unclamped). `tap` (tests) sees `conv_first`, `block<i>`, `conv_body`, `conv_up1`, `conv_up2`,
    /// `conv_hr` (convolution outputs before the activation) and `conv_last` (= the output).
    func forward(_ x: MLXArray, tap: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let feat0 = convFirst(x)
        tap?("conv_first", feat0)
        var b = feat0
        for (i, block) in blocks.enumerated() {
            let out = rdb(block[2], rdb(block[1], rdb(block[0], b)))
            b = out * RRDBNet.residualScale + b
            tap?("block\(i)", b)
        }
        let body = convBody(b)
        tap?("conv_body", body)
        let up1 = convUp1(RRDBNet.nearest2x(feat0 + body))
        tap?("conv_up1", up1)
        let up2 = convUp2(RRDBNet.nearest2x(leaky(up1)))
        tap?("conv_up2", up2)
        let hr = convHR(leaky(up2))
        tap?("conv_hr", hr)
        let out = convLast(leaky(hr))
        tap?("conv_last", out)
        return out
    }

    /// Tiled run (`TiledSuperResolution.run`): float32 [H, W, 3] in 0...1 -> float32 [4H, 4W, 3].
    public func srTiled(_ rgb: MLXArray, core: Int, pad: Int, edge: TiledSuperResolution.Edge, dtype: DType, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        try TiledSuperResolution.run(rgb, scale: config.scale, core: core, pad: pad, edge: edge, dtype: dtype, forward: { self.forward($0) }, onTiles: onTiles)
    }
}
