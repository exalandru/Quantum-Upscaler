import MLXTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QUStages

/// The fp32 noise of MLX's convolutions against naive float64 references (3x3 conv, ConvTranspose2d 2x2/s2, 4x4/s2/p3, 5x5/s3/p2, 64 input
/// channels, values in -1 ... 1): the measure `AnimeParity.opNoise` is taken from. It also checks the ConvTranspose output size and
/// padding semantics the Real-CUGAN port relies on (torch's: (H - 1) s - 2 p + k).
final class ConvolutionNoiseTests: MLXTestCase {
    /// naive float64 ConvTranspose2d, NHWC, weight [out, kh, kw, in], torch semantics (stride, padding)
    func refConvT(_ x: [Float], _ w: [Float], H: Int, W: Int, cin: Int, cout: Int, k: Int, s: Int, p: Int) -> ([Double], Int, Int) {
        let oh = (H - 1) * s - 2 * p + k, ow = (W - 1) * s - 2 * p + k
        var out = [Double](repeating: 0, count: oh * ow * cout)
        for y in 0 ..< H { for xx in 0 ..< W { for ci in 0 ..< cin {
            let v = Double(x[(y * W + xx) * cin + ci])
            for ky in 0 ..< k { for kx in 0 ..< k {
                let oy = y * s + ky - p, ox = xx * s + kx - p
                if oy < 0 || ox < 0 || oy >= oh || ox >= ow { continue }
                for co in 0 ..< cout { out[(oy * ow + ox) * cout + co] += v * Double(w[((co * k + ky) * k + kx) * cin + ci]) }
            } }
        } } }
        return (out, oh, ow)
    }

    func testConvolutionNoiseLevel() throws {
        var s: UInt32 = 7
        func rnd() -> Float { s = s &* 1664525 &+ 1013904223; return Float(Int(s >> 8) % 2001 - 1000) / 1000 }
        for (k, st, p, cout) in [(2, 2, 0, 64), (4, 2, 3, 3), (5, 3, 2, 3)] {
            let H = 30, W = 34, cin = 64
            let x = (0 ..< H * W * cin).map { _ in rnd() }, w = (0 ..< cout * k * k * cin).map { _ in rnd() * 0.1 }
            let (ref, oh, ow) = refConvT(x, w, H: H, W: W, cin: cin, cout: cout, k: k, s: st, p: p)
            for dev in [Device.gpu, Device.cpu] {
                Device.withDefaultDevice(dev) {
                    let y = convTransposed2d(MLXArray(x, [1, H, W, cin]), MLXArray(w, [cout, k, k, cin]), stride: IntOrPair(st), padding: IntOrPair(p))
                    eval(y)
                    let got = y.asArray(Float.self)
                    var d = 0.0, m = 0.0
                    for i in 0 ..< ref.count { d = max(d, abs(Double(got[i]) - ref[i])); m = max(m, abs(ref[i])) }
                    print("[parity] convT k\(k) s\(st) p\(p) \(dev) shape \(y.shape) vs \(oh)x\(ow): max rel to float64 \(d / m)")
                    XCTAssertEqual([y.dim(1), y.dim(2)], [oh, ow])
                    XCTAssertLessThanOrEqual(d / m, 2 * AnimeParity.opNoise)
                }
            }
        }
        // plain conv
        let H = 40, W = 44, cin = 64
        let x = (0 ..< H * W * cin).map { _ in rnd() }, w = (0 ..< 64 * 9 * cin).map { _ in rnd() * 0.1 }
        var out = [Double](repeating: 0, count: (H - 2) * (W - 2) * 64)
        for y in 0 ..< H - 2 { for xx in 0 ..< W - 2 { for co in 0 ..< 64 {
            var a = 0.0
            for ky in 0 ..< 3 { for kx in 0 ..< 3 { for ci in 0 ..< cin { a += Double(x[((y + ky) * W + xx + kx) * cin + ci]) * Double(w[((co * 3 + ky) * 3 + kx) * cin + ci]) } } }
            out[(y * (W - 2) + xx) * 64 + co] = a
        } } }
        for dev in [Device.gpu, Device.cpu] {
            Device.withDefaultDevice(dev) {
                let y = conv2d(MLXArray(x, [1, H, W, cin]), MLXArray(w, [64, 3, 3, cin]))
                eval(y)
                let got = y.asArray(Float.self)
                var d = 0.0, m = 0.0
                for i in 0 ..< out.count { d = max(d, abs(Double(got[i]) - out[i])); m = max(m, abs(out[i])) }
                print("[parity] conv3x3 \(dev): max rel to float64 \(d / m)")
                XCTAssertLessThanOrEqual(d / m, 2 * AnimeParity.opNoise)
            }
        }
    }
}
