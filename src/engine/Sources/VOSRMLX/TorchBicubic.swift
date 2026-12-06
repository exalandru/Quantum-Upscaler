import Foundation
import MLX

/// PyTorch `F.interpolate(mode="bicubic", align_corners=False, antialias=False)` as separable [out, in] matrices
/// (A = -0.75, taps clamped to the border, no clamp of the source coordinate). Coordinates and weights are computed
/// in Float exactly like ATen's `upsample_bicubic2d` (opmath float).
public enum TorchBicubic {
    /// - Parameter scaleFactor: the Python `scale_factor` for this axis if the call passed one (then ATen maps with
    ///   `1/scale_factor`), nil when the call passed `size` (then `in/out`).
    public static func matrix(inSize: Int, outSize: Int, scaleFactor: Float? = nil) -> MLXArray {
        let a: Float = -0.75
        func cc1(_ x: Float) -> Float { ((a + 2) * x - (a + 3)) * x * x + 1 }
        func cc2(_ x: Float) -> Float { ((a * x - 5 * a) * x + 8 * a) * x - 4 * a }
        let scale: Float = scaleFactor.map { 1 / $0 } ?? (Float(inSize) / Float(outSize))
        var m = [Float](repeating: 0, count: outSize * inSize)
        for o in 0 ..< outSize {
            let real = scale * (Float(o) + 0.5) - 0.5
            let fl = real.rounded(.down)
            let t = real - fl
            let x0 = Int(fl)
            let coeffs: [Float] = [cc2(t + 1), cc1(t), cc1(1 - t), cc2((1 - t) + 1)]
            for k in 0 ..< 4 {
                let idx = min(max(x0 - 1 + k, 0), inSize - 1)
                m[o * inSize + idx] += coeffs[k]
            }
        }
        return MLXArray(m, [outSize, inSize])
    }

    /// Resize an NHWC array. `size` form (no scale factors).
    public static func resize(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
        apply(x, ry: matrix(inSize: x.dim(1), outSize: height), rx: matrix(inSize: x.dim(2), outSize: width))
    }

    /// out[b,i,j,c] = sum_{p,q} ry[i,p] * x[b,p,q,c] * rx[j,q]; width first, then height (as ATen).
    public static func apply(_ x: MLXArray, ry: MLXArray, rx: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let w = tensordot(xf, rx, axes: ([2], [1]))           // [B,H,C,outW]
        let h = tensordot(ry, w, axes: ([1], [1]))            // [outH,B,C,outW]
        return h.transposed(1, 0, 3, 2)                       // [B,outH,outW,C]
    }
}
