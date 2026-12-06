// DRCT-L (4xNomos2_hq_drct-l) hyperparameters, as detected by spandrel==0.4.2 from the checkpoint
// (HF Phips/4xNomos2_hq_drct-l @ b2a537e13edc4c1108506df04ee0807ffc927d74). Not guessed.
import Foundation

public struct DRCTConfig: Sendable, Equatable {
    public var inChans = 3
    public var embedDim = 180
    public var numLayers = 12            // RDG count (spandrel `depths` = (6,)*12; each RDG has 5 Swin blocks)
    public var numHeads = 6              // heads of every RDG's first block
    public var windowSize = 16
    public var mlpRatio: Double = 2.0    // swin1-3; swin4/5 use ratio 1 (hard-wired in the reference RDG)
    public var gc = 32
    public var upscale = 4
    public var numFeat = 64
    public var imgSize = 64              // input resolution the stored attn_mask buffers were built for
    public var imgRange: Float = 1.0
    public var rgbMean: [Float] = [0.4488, 0.4371, 0.4040]
    public var lrelu: Float = 0.2        // RDG LeakyReLU
    public var upLrelu: Float = 0.01     // conv_before_upsample LeakyReLU (torch default slope)
    public var lnEps: Float = 1e-5

    public init() {}
    public static let nomos2L = DRCTConfig()

    /// Swin block `j` (1...5) of an RDG: (dim, heads, shift, mlp ratio) — mirrors the reference RDG constructor.
    func block(_ j: Int) -> (dim: Int, heads: Int, shift: Int, mlp: Double) {
        let dim = embedDim + (j - 1) * gc
        let heads = j == 1 ? numHeads : numHeads - (dim % numHeads)
        let shift = (j == 2 || j == 4) ? windowSize / 2 : 0
        let mlp = j <= 3 ? mlpRatio : 1.0
        return (dim, heads, shift, mlp)
    }
}
