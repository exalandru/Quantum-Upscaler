// The shifted-window multi-head self-attention shared by the Swin-type ports (DRCT, HAT, SwinIR): the part of a Swin block between the
// block's input LayerNorm and its residual add. Maps are channels-last [1,H,W,C], H and W multiples of the window.
import Foundation
import MLX
import MLXFast

struct SwinWindowAttention {
    let heads: Int, ws: Int
    let qkv: Linear, proj: Linear
    let relBias: MLXArray       // [1, heads, N, N], N = ws * ws
    let scale: Float

    /// - Parameters:
    ///   - table: relative_position_bias_table [(2 ws - 1)^2, heads]; index: the [N, N] index into it (already checked by the caller).
    init(qkv: Linear, proj: Linear, table: MLXArray, index: MLXArray, heads: Int, ws: Int, dim: Int, dtype: DType) {
        self.heads = heads; self.ws = ws; self.qkv = qkv; self.proj = proj
        let n = ws * ws
        let bias = table[index.asType(.int32).reshaped(-1)].reshaped(n, n, heads).transposed(2, 0, 1)
        relBias = bias.asType(dtype).expandedDimensions(axis: 0)
        scale = Float(pow(Double(dim / heads), -0.5))
    }

    /// `y`: the normalised input [1,H,W,C]; rolls it by -shift (shifted blocks), partitions into windows, attends with the relative position
    /// bias (+ `mask` [nW,1,N,N] for shifted blocks), merges the windows and rolls back. Returns the projected result [1,H,W,C].
    func callAsFunction(_ input: MLXArray, shift: Int, mask: MLXArray?) -> MLXArray {
        let (b, h, w, c) = (input.dim(0), input.dim(1), input.dim(2), input.dim(3))
        var y = input
        if shift > 0 { y = roll(roll(y, shift: -shift, axis: 1), shift: -shift, axis: 2) }
        // window_partition -> [nW*B, N, C]
        let nh = h / ws, nw = w / ws, n = ws * ws
        var win = y.reshaped(b, nh, ws, nw, ws, c).transposed(0, 1, 3, 2, 4, 5).reshaped(b * nh * nw, n, c)
        let bw = win.dim(0)
        let q3 = qkv(win).reshaped(bw, n, 3, heads, c / heads).transposed(2, 0, 3, 1, 4)  // [3,B_,heads,N,hd]
        var attnBias = relBias
        if let m = mask { attnBias = relBias + m }  // [nW,heads,N,N]
        let o = MLXFast.scaledDotProductAttention(queries: q3[0], keys: q3[1], values: q3[2], scale: scale, mask: .array(attnBias))
        win = proj(o.transposed(0, 2, 1, 3).reshaped(bw, n, c))
        // window_reverse
        y = win.reshaped(b, nh, nw, ws, ws, c).transposed(0, 1, 3, 2, 4, 5).reshaped(b, h, w, c)
        if shift > 0 { y = roll(roll(y, shift: shift, axis: 1), shift: shift, axis: 2) }
        return y
    }
}
