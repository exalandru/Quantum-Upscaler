import Foundation
import MLX

/// Pillow `Image.resize(size, Image.BICUBIC)` for 8-bit RGB, bit-exact port of `Resample.c`
/// (`a = -0.5` cubic, support 2 (x filterscale when downscaling), window truncated at the borders and renormalised,
/// 22-bit fixed point coefficients, horizontal pass then vertical pass, each rounded + clipped to uint8).
/// The VOSR reference builds its LQ input this way (`raw_img.resize((w*s, h*s), Image.BICUBIC)`), not with torch.
public enum PILBicubic {
    static let precisionBits = 22

    private static func filter(_ xIn: Double) -> Double {
        let a = -0.5
        let x = abs(xIn)
        if x < 1.0 { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1 }
        if x < 2.0 { return (((x - 5.0) * x + 8.0) * x - 4.0) * a }
        return 0
    }

    /// Per output index: (xmin, fixed-point coefficients).
    static func coefficients(inSize: Int, outSize: Int) -> [(min: Int, k: [Int32])] {
        let scale = Double(inSize) / Double(outSize)
        let filterscale = max(scale, 1.0)
        let support = 2.0 * filterscale
        let ksize = Int(support.rounded(.up)) * 2 + 1
        var out: [(Int, [Int32])] = []
        out.reserveCapacity(outSize)
        for xx in 0 ..< outSize {
            let center = (Double(xx) + 0.5) * scale
            let ss = 1.0 / filterscale
            var xmin = Int(center - support + 0.5)
            if xmin < 0 { xmin = 0 }
            var xmax = Int(center + support + 0.5)
            if xmax > inSize { xmax = inSize }
            xmax -= xmin
            var k = [Double](repeating: 0, count: ksize)
            var ww = 0.0
            for x in 0 ..< xmax {
                let w = filter((Double(x + xmin) - center + 0.5) * ss)
                k[x] = w
                ww += w
            }
            for x in 0 ..< xmax where ww != 0 { k[x] /= ww }
            let one = Double(1 << precisionBits)
            let fixed: [Int32] = k.map { Int32(truncatingIfNeeded: Int($0 < 0 ? -0.5 + $0 * one : 0.5 + $0 * one)) }
            out.append((xmin, Array(fixed[0 ..< max(xmax, 0)])))
        }
        return out
    }

    private static func clip8(_ v: Int) -> UInt8 {
        let s = v >> precisionBits
        return UInt8(min(max(s, 0), 255))
    }

    /// `src` is `[h, w, 3]` row-major uint8.
    public static func resize(_ src: [UInt8], height h: Int, width w: Int, toHeight oh: Int, toWidth ow: Int, channels c: Int = 3) -> [UInt8] {
        precondition(src.count == h * w * c)
        if oh == h && ow == w { return src }
        var cur = src
        var curW = w
        if ow != w {
            let co = coefficients(inSize: w, outSize: ow)
            var tmp = [UInt8](repeating: 0, count: h * ow * c)
            let half = 1 << (precisionBits - 1)
            cur.withUnsafeBufferPointer { sp in
                tmp.withUnsafeMutableBufferPointer { tp in
                    for y in 0 ..< h {
                        for x in 0 ..< ow {
                            let (xmin, k) = co[x]
                            for ch in 0 ..< c {
                                var ss = half
                                for i in 0 ..< k.count { ss += Int(sp[(y * w + xmin + i) * c + ch]) * Int(k[i]) }
                                tp[(y * ow + x) * c + ch] = clip8(ss)
                            }
                        }
                    }
                }
            }
            cur = tmp
            curW = ow
        }
        if oh != h {
            let co = coefficients(inSize: h, outSize: oh)
            var tmp = [UInt8](repeating: 0, count: oh * curW * c)
            let half = 1 << (precisionBits - 1)
            let rowLen = curW * c
            cur.withUnsafeBufferPointer { sp in
                tmp.withUnsafeMutableBufferPointer { tp in
                    for y in 0 ..< oh {
                        let (ymin, k) = co[y]
                        for xc in 0 ..< rowLen {
                            var ss = half
                            for i in 0 ..< k.count { ss += Int(sp[(ymin + i) * rowLen + xc]) * Int(k[i]) }
                            tp[y * rowLen + xc] = clip8(ss)
                        }
                    }
                }
            }
            cur = tmp
        }
        return cur
    }
}

/// `wavelet_color_fix(target, source)` of `inference_vosr_onestep.py`, 1:1:
/// `clip(blur(source) + (target - blur(target)), 0, 1) * 255 -> uint8 (truncation)`, `blur` =
/// `cv2.GaussianBlur(float32, (0,0), sigma=5)` (ksize = round(sigma*8+1)|1 = 41, BORDER_REFLECT_101, rows then columns).
/// The source is the LQ image at target size (PIL `resize` to the same size is a copy).
public enum VOSRColorFix {
    public static let sigma: Double = 5

    static func kernel() -> [Float] {
        let n = Int((sigma * 8 + 1).rounded()) | 1
        let r = n / 2
        var k = [Double](repeating: 0, count: n)
        var sum = 0.0
        for i in 0 ..< n {
            let x = Double(i - r)
            k[i] = exp(-x * x / (2 * sigma * sigma))
            sum += k[i]
        }
        return k.map { Float($0 / sum) }
    }

    /// cv::borderInterpolate(BORDER_REFLECT_101).
    static func reflect101(_ pIn: Int, _ n: Int) -> Int {
        if n == 1 { return 0 }
        var p = pIn
        while p < 0 || p >= n {
            p = p < 0 ? -p : n - 1 - (p - (n - 1))
        }
        return p
    }

    /// `x` `[H,W,C]` float32.
    static func blur(_ x: MLXArray) -> MLXArray {
        let k = kernel()
        let r = k.count / 2
        let h = x.dim(0), w = x.dim(1)
        // horizontal
        let xi = MLXArray((-r ..< w + r).map { Int32(reflect101($0, w)) })
        let padW = x.take(xi, axis: 1)                                           // [H, W+2r, C]
        var acc = padW[0..., 0 ..< w, 0...] * k[0]
        for i in 1 ..< k.count { acc = acc + padW[0..., i ..< i + w, 0...] * k[i] }
        // vertical
        let yi = MLXArray((-r ..< h + r).map { Int32(reflect101($0, h)) })
        let padH = acc.take(yi, axis: 0)                                          // [H+2r, W, C]
        var out = padH[0 ..< h, 0..., 0...] * k[0]
        for i in 1 ..< k.count { out = out + padH[i ..< i + h, 0..., 0...] * k[i] }
        return out
    }

    /// target/source `[H,W,3]` uint8-valued (any dtype) arrays holding 0...255; returns uint8-valued float `[H,W,3]`.
    public static func wavelet(target: MLXArray, source: MLXArray) -> MLXArray {
        let t = target.asType(.float32) / 255
        let s = source.asType(.float32) / 255
        let sLow = blur(s), tLow = blur(t)
        let high = t - tLow
        let res = clip(sLow + high, min: 0, max: 1) * 255
        return floor(res)
    }
}
