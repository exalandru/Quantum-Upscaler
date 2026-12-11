// Window helpers of the transformer ports with rectangular windows (DAT; HAT and SwinIR use the square case): partition / reverse on
// channels-last maps and the reference's index and mask constructions.
import Foundation
import MLX

enum WindowOps {
    /// [1,H,W,C] -> [nW, hs*ws, C], windows in row-major order, tokens row-major inside a window (H, W multiples of hs, ws).
    static func partition(_ x: MLXArray, _ hs: Int, _ ws: Int) -> MLXArray {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3))
        return x.reshaped(h / hs, hs, w / ws, ws, c).transposed(0, 2, 1, 3, 4).reshaped(-1, hs * ws, c)
    }

    /// [nW, hs*ws, C] -> [1,H,W,C]
    static func reverse(_ win: MLXArray, _ hs: Int, _ ws: Int, _ h: Int, _ w: Int) -> MLXArray {
        win.reshaped(h / hs, w / ws, hs, ws, -1).transposed(0, 2, 1, 3, 4).reshaped(1, h, w, -1)
    }

    /// DAT `rpe_biases`: the (2h-1)(2w-1) relative coordinates (dy, dx), row-major in dy, as [n, 2] flattened.
    static func rpeBiases(h: Int, w: Int) -> [Float] {
        var out = [Float]()
        for dy in (1 - h) ..< h { for dx in (1 - w) ..< w { out.append(Float(dy)); out.append(Float(dx)) } }
        return out
    }

    /// Index into the (2h-1)(2w-1) bias table of every token pair of an h x w window.
    static func rectRelativeIndex(h: Int, w: Int) -> [Int32] {
        let n = h * w
        var out = [Int32](repeating: 0, count: n * n)
        for a in 0 ..< n {
            for b in 0 ..< n {
                let dy = a / w - b / w + h - 1, dx = a % w - b % w + w - 1
                out[a * n + b] = Int32(dy * (2 * w - 1) + dx)
            }
        }
        return out
    }

    /// Shifted-window mask [nW, N, N] flattened for windows of `windowH x windowW` over an h x w map shifted by (shiftH, shiftW): 0 where two
    /// tokens share a region id, -100 otherwise. Regions are the reference's slices (0..<n-window, n-window..<n-shift, n-shift..<n) per axis.
    static func shiftMask(h: Int, w: Int, windowH: Int, windowW: Int, shiftH: Int, shiftW: Int) -> [Float] {
        func slices(_ n: Int, _ win: Int, _ s: Int) -> [Range<Int>] { [0 ..< (n - win), (n - win) ..< (n - s), (n - s) ..< n] }
        var region = [Int](repeating: 0, count: h * w)
        var cnt = 0
        for hr in slices(h, windowH, shiftH) {
            for wr in slices(w, windowW, shiftW) {
                for y in hr { for x in wr { region[y * w + x] = cnt } }
                cnt += 1
            }
        }
        let nh = h / windowH, nw = w / windowW, n = windowH * windowW
        var out = [Float](repeating: 0, count: nh * nw * n * n)
        var ids = [Int](repeating: 0, count: n)
        for wy in 0 ..< nh {
            for wx in 0 ..< nw {
                let base = (wy * nw + wx) * n * n
                for t in 0 ..< n { ids[t] = region[(wy * windowH + t / windowW) * w + wx * windowW + t % windowW] }
                for i in 0 ..< n { for j in 0 ..< n where ids[j] != ids[i] { out[base + i * n + j] = -100 } }
            }
        }
        return out
    }
}
