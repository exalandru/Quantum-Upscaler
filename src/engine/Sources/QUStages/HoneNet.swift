import Foundation
import MLX
import SeedVR2MLX

/// Real-ESRGAN SRVGGNetCompact (realesr-general-x4v3, num_feat 64, num_conv 32, x4, PReLU) on MLX, fp16 like the torch stage.
/// Weights: two fp16 safetensors files (the upstream key names, conv weights in MLX layout [out, 3, 3, in]): realesr-general-x4v3
/// (`params.weights`) and its denoise twin realesr-general-wdn-x4v3 (`params.weights_wdn`, read only when the DNI weight is
/// below 0.999). The app names both files in the stage job; the engine knows nothing about where they are stored.
/// Tiling identical to the reference hone.sr_x4: 320 px input tiles with a 32 px replicate-padded overlap that is discarded.
public final class HoneNet {
    public static let tileCore = 320
    public static let tilePad = 32
    public static let scale = 4
    static let numConv = 32

    /// The shared compact network (num_feat 64, num_conv 32, x4, PReLU), fp16.
    let net: CompactNet
    public let dniWeight: Double

    /// Loads 'general' blended with 'wdn' by `w` (DNI: w * general + (1 - w) * wdn in float32; wdn is not read when w >= 0.999).
    /// `general` and `wdn` are weight files; `wdn` may be nil when `w >= 0.999`.
    public init(dniWeight w: Double, general gURL: URL?, wdn dURL: URL?) throws {
        dniWeight = w
        guard let gURL else { throw EngineError("Hone weights are not installed (the job names no \"weights\" file)") }
        guard FileManager.default.fileExists(atPath: gURL.path) else { throw EngineError("Hone weights are not installed: \(gURL.path) is missing") }
        let general = WeightStore(tensors: try loadSafetensors(gURL))
        var wdn: WeightStore? = nil
        if w < 0.999 {
            guard let dURL else { throw EngineError("Hone denoise weights are needed for this noise level (the job names no \"weights_wdn\" file)") }
            guard FileManager.default.fileExists(atPath: dURL.path) else { throw EngineError("Hone weights are not installed: \(dURL.path) is missing") }
            wdn = WeightStore(tensors: try loadSafetensors(dURL))
        }
        func t(_ key: String, _ shape: [Int]) throws -> MLXArray {
            let a = try general.take(key, shape: shape).asType(.float32)
            guard let b = try wdn?.take(key, shape: shape) else { return a }
            return a * Float(w) + b.asType(.float32) * Float(1 - w)
        }
        var cw: [MLXArray] = [], cb: [MLXArray] = [], pr: [MLXArray] = []
        for k in 0 ... HoneNet.numConv + 1 {
            let inC = k == 0 ? 3 : 64, outC = k == HoneNet.numConv + 1 ? 48 : 64
            cw.append(try t("body.\(2 * k).weight", [outC, 3, 3, inC]).asType(.float16))
            cb.append(try t("body.\(2 * k).bias", [outC]).asType(.float16))
            if k <= HoneNet.numConv { pr.append(try t("body.\(2 * k + 1).weight", [64]).asType(.float16)) }
        }
        try general.finish()
        try wdn?.finish()
        net = try CompactNet(config: CompactNet.Config(numFeat: 64, numConv: HoneNet.numConv, scale: HoneNet.scale, act: .prelu),
                             convW: cw, convB: cb, prelu: pr)
        eval(cw + cb + pr)
    }

    /// x: [N, H, W, 3] fp16 -> [N, 4H, 4W, 3] (fp16, unclamped), as spandrel's SRVGGNetCompact.forward.
    public func forward(_ x: MLXArray) -> MLXArray { net.forward(x) }

    /// hone.sr_x4: rgb float32 [H, W, 3] 0..1 -> float32 [4H, 4W, 3] (each tile clamped to 0..1 and rounded to fp16, as torch).
    /// `onTiles` (optional) is called after each batch of tiles with the number of tiles finished so far, after the batch has
    /// been evaluated; it may throw to stop the run.
    public func srX4(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        try net.srTiled(rgb, core: HoneNet.tileCore, pad: HoneNet.tilePad, edge: .replicate, dtype: .float16, onTiles: onTiles)
    }
}
