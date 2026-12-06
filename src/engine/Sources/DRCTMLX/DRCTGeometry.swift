import Foundation
import MLX

/// Index/mask/pad helpers mirroring the reference (`calculate_mask`, relative_position_index, spandrel pad_tensor).
enum DRCTGeometry {
    static func relativePositionIndex(window ws: Int) -> [Int32] {
        let n = ws * ws
        var out = [Int32](repeating: 0, count: n * n)
        for a in 0..<n {
            for b in 0..<n {
                let dh = a / ws - b / ws + ws - 1
                let dw = a % ws - b % ws + ws - 1
                out[a * n + b] = Int32(dh * (2 * ws - 1) + dw)
            }
        }
        return out
    }

    /// Shifted-window mask [nW, N, N] flattened: 0 where two tokens share a region id, -100 otherwise.
    static func shiftMask(h: Int, w: Int, window ws: Int, shift s: Int) -> [Float] {
        var region = [Int](repeating: 0, count: h * w)
        func slices(_ n: Int) -> [Range<Int>] { [0 ..< (n - ws), (n - ws) ..< (n - s), (n - s) ..< n] }
        var cnt = 0
        for hs in slices(h) {
            for wsl in slices(w) {
                for y in hs { for x in wsl { region[y * w + x] = cnt } }
                cnt += 1
            }
        }
        let nh = h / ws, nw = w / ws, n = ws * ws
        var out = [Float](repeating: 0, count: nh * nw * n * n)
        for wy in 0..<nh {
            for wx in 0..<nw {
                let base = (wy * nw + wx) * n * n
                var ids = [Int](repeating: 0, count: n)
                for t in 0..<n { ids[t] = region[(wy * ws + t / ws) * w + wx * ws + t % ws] }
                for i in 0..<n { for j in 0..<n where ids[j] != ids[i] { out[base + i * n + j] = -100 } }
            }
        }
        return out
    }

    /// spandrel `pad_tensor`: bottom/right to a multiple, reflect (clamped to size-1) then replicate. x: [1,H,W,C].
    static func padBottomRight(_ x: MLXArray, multiple m: Int) -> MLXArray {
        func src(_ n: Int) -> [Int32]? {
            let target = (n + m - 1) / m * m
            if target == n { return nil }
            let reflect = min(target - n, n - 1)
            var idx = [Int32]()
            for j in 0..<target {
                if j < n { idx.append(Int32(j)) }
                else if j < n + reflect { idx.append(Int32(2 * n - 2 - j)) }
                else { idx.append(Int32(reflect > 0 ? n - 1 - reflect : n - 1)) }   // replicate the padded edge
            }
            return idx
        }
        var y = x
        if let i = src(x.dim(1)) { y = y.take(MLXArray(i), axis: 1) }
        if let i = src(x.dim(2)) { y = y.take(MLXArray(i), axis: 2) }
        return y
    }

    /// torch PixelShuffle(2) on channels-last: channel index = c*4 + i*2 + j.
    static func pixelShuffle2(_ x: MLXArray) -> MLXArray {
        let (b, h, w, c4) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return x.reshaped(b, h, w, c4 / 4, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(b, 2 * h, 2 * w, c4 / 4)
    }
}
