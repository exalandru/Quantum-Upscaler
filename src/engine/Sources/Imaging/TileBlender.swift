import Foundation
import MLX

/// Accumulates overlapping tiles into one image: `result() = sum(w*x) / sum(w)`.
///
/// Weight of a pixel = `wx(x) * wy(y)`. Each factor is 1 inside the tile; on a side that
/// touches ANOTHER tile of the grid (i.e. not an image border) it ramps over `overlap` px
/// with `0.5 - 0.5*cos(pi*(i+0.5)/overlap)`, where `i = 0` is the edge pixel.
public final class TileBlender {
    private let width: Int
    private let height: Int
    private let overlap: Int
    private var numerator: [Float]      // [height, width, 3]
    private var denominator: [Float]    // [height, width]

    public init(width: Int, height: Int, overlap: Int) {
        self.width = width
        self.height = height
        self.overlap = overlap
        self.numerator = [Float](repeating: 0, count: width * height * 3)
        self.denominator = [Float](repeating: 0, count: width * height)
    }

    /// Adds one tile. `pixels` must be `[t.h, t.w, 3]` float32.
    public func add(_ pixels: MLXArray, at t: Tile) {
        let values = pixels.asArray(Float.self)
        precondition(values.count == t.w * t.h * 3, "tile pixels must hold t.w*t.h*3 floats")

        let wx = ramp(length: t.w, rampsAtStart: t.x > 0, rampsAtEnd: t.x + t.w < width)
        let wy = ramp(length: t.h, rampsAtStart: t.y > 0, rampsAtEnd: t.y + t.h < height)

        for ty in 0..<t.h {
            let gy = t.y + ty
            let wyv = wy[ty]
            for tx in 0..<t.w {
                let gx = t.x + tx
                let w = wx[tx] * wyv
                let di = gy * width + gx
                denominator[di] += w
                let si = (ty * t.w + tx) * 3
                let db = di * 3
                numerator[db] += w * values[si]
                numerator[db + 1] += w * values[si + 1]
                numerator[db + 2] += w * values[si + 2]
            }
        }
    }

    /// `[height, width, 3] = sum(w*x) / sum(w)`; evaluates.
    public func result() -> MLXArray {
        var out = [Float](repeating: 0, count: numerator.count)
        for p in 0..<(width * height) {
            let d = denominator[p]
            precondition(d > 0, "pixel (\(p % width), \(p / width)) is not covered by any tile")
            let db = p * 3
            out[db] = numerator[db] / d
            out[db + 1] = numerator[db + 1] / d
            out[db + 2] = numerator[db + 2] / d
        }
        let array = out.withUnsafeBufferPointer { MLXArray($0, [height, width, 3]) }
        array.eval()
        return array
    }

    /// 1 inside; on a side that ramps (touches another tile), `0.5 - 0.5*cos(pi*(i+0.5)/overlap)`
    /// over `overlap` px with `i = 0` at the edge.
    private func ramp(length: Int, rampsAtStart: Bool, rampsAtEnd: Bool) -> [Float] {
        var w = [Float](repeating: 1, count: length)
        guard overlap > 0 else { return w }
        if rampsAtStart {
            for i in 0..<min(overlap, length) {
                w[i] = 0.5 - 0.5 * cos(Float.pi * (Float(i) + 0.5) / Float(overlap))
            }
        }
        if rampsAtEnd {
            for i in 0..<min(overlap, length) {
                w[length - 1 - i] = 0.5 - 0.5 * cos(Float.pi * (Float(i) + 0.5) / Float(overlap))
            }
        }
        return w
    }
}