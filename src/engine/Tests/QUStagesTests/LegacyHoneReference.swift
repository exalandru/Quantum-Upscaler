import Foundation
import MLX
import SeedVR2MLX
@testable import QUStages

/// HoneNet exactly as it was at HEAD 6742321 (before the compact net was generalised), frozen here as the byte-identity reference
/// for pictures that need several tiles. Test-only; weights loaded as the old init did (DNI weight 1: general only).
final class LegacyHoneReference {
    static let tileCore = 320
    static let tilePad = 32
    static let scale = 4
    static let numConv = 32
    let convW: [MLXArray]
    let convB: [MLXArray]
    let prelu: [MLXArray]

    init(general gURL: URL) throws {
        let general = WeightStore(tensors: try loadSafetensors(gURL))
        func t(_ key: String, _ shape: [Int]) throws -> MLXArray { try general.take(key, shape: shape).asType(.float32) }
        var cw: [MLXArray] = [], cb: [MLXArray] = [], pr: [MLXArray] = []
        for k in 0 ... LegacyHoneReference.numConv + 1 {
            let inC = k == 0 ? 3 : 64, outC = k == LegacyHoneReference.numConv + 1 ? 48 : 64
            cw.append(try t("body.\(2 * k).weight", [outC, 3, 3, inC]).asType(.float16))
            cb.append(try t("body.\(2 * k).bias", [outC]).asType(.float16))
            if k <= LegacyHoneReference.numConv { pr.append(try t("body.\(2 * k + 1).weight", [64]).asType(.float16)) }
        }
        try general.finish()
        convW = cw; convB = cb; prelu = pr
        eval(convW + convB + prelu)
    }

    /// x: [N, H, W, 3] fp16 -> [N, 4H, 4W, 3] (fp16, unclamped), as spandrel's SRVGGNetCompact.forward.
    func forward(_ x: MLXArray) -> MLXArray {
        var h = x
        for k in 0 ... LegacyHoneReference.numConv + 1 {
            h = conv2d(h, convW[k], stride: 1, padding: 1) + convB[k]
            if k <= LegacyHoneReference.numConv { h = maximum(h, 0) + prelu[k] * minimum(h, 0) }
        }
        let n = x.dim(0), H = x.dim(1), W = x.dim(2), s = LegacyHoneReference.scale
        // PixelShuffle(4): channel c*16 + i*4 + j -> pixel (4y + i, 4x + j) of colour c
        let up = h.reshaped(n, H, W, 3, s, s).transposed(0, 1, 4, 2, 5, 3).reshaped(n, H * s, W * s, 3)
        // + nearest x4 upsampled input
        let base = repeated(repeated(x, count: s, axis: 1), count: s, axis: 2)
        return up + base
    }

    /// hone.sr_x4: rgb float32 [H, W, 3] 0..1 -> float32 [4H, 4W, 3] (each tile clamped to 0..1 and rounded to fp16, as torch).
    /// `onTiles` (optional) is called after each batch of tiles with the number of tiles finished so far, after the batch has
    /// been evaluated; it may throw to stop the run.
    func srX4(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        let H = rgb.dim(0), W = rgb.dim(1), p = LegacyHoneReference.tilePad, s = LegacyHoneReference.scale
        // replicate pad
        let rows = MLXArray((-p ..< H + p).map { Int32(min(max($0, 0), H - 1)) })
        let cols = MLXArray((-p ..< W + p).map { Int32(min(max($0, 0), W - 1)) })
        let xp = rgb.take(rows, axis: 0).take(cols, axis: 1).asType(.float16)
        let ys = HoneMath.tileRanges(H, core: LegacyHoneReference.tileCore), xs = HoneMath.tileRanges(W, core: LegacyHoneReference.tileCore)
        // tiles of the same size run as one batch (identical per-tile results: convolution has no cross-batch terms)
        var groups: [String: [(Int, Int, Int, Int)]] = [:]
        var order: [String] = []
        for (y0, y1) in ys { for (x0, x1) in xs {
            let key = "\(y1 - y0)x\(x1 - x0)"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append((y0, y1, x0, x1))
        } }
        var rowsOut: [Int: [Int: MLXArray]] = [:]
        var finished = 0
        for key in order {
            let tiles = groups[key]!
            let batch = stacked(tiles.map { (y0, y1, x0, x1) in xp[y0 ..< y1 + 2 * p, x0 ..< x1 + 2 * p] }, axis: 0)
            let res = forward(batch)
            if onTiles != nil { eval(res) }
            finished += tiles.count
            try onTiles?(finished)
            for (i, (y0, y1, x0, x1)) in tiles.enumerated() {
                let core = res[i, p * s ..< (p + y1 - y0) * s, p * s ..< (p + x1 - x0) * s]
                rowsOut[y0, default: [:]][x0] = clip(core, min: 0, max: 1)
            }
        }
        let band = ys.map { (y0, _) in concatenated(xs.map { (x0, _) in rowsOut[y0]![x0]! }, axis: 1) }
        return concatenated(band, axis: 0).asType(.float32)
    }
}
