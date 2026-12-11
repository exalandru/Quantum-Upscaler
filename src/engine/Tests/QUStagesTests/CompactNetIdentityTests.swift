import CryptoKit
import MLXTestSupport
import XCTest
import MLX
@testable import QUStages

/// Hone's output must not change when the compact network is generalised: the SHA-256 of the bytes `HoneNet.srX4` returns for a
/// fixed synthetic picture (a 70 x 50 pattern from an integer generator, so it needs no file) is pinned. The pinned values were
/// taken from the engine BEFORE the generalisation (HEAD 6742321's HoneNet) with the published store blobs.
final class HoneByteIdentityTests: MLXTestCase {
    static func picture(h: Int = 50, w: Int = 70) -> MLXArray {
        var s: UInt32 = 12345
        var px = [Float](repeating: 0, count: h * w * 3)
        for i in 0 ..< px.count {
            s = s &* 1664525 &+ 1013904223
            let noise = Float(s >> 24) / 255
            let ramp = Float((i / 3) % w) / Float(w)
            px[i] = min(max(0.6 * ramp + 0.4 * noise, 0), 1)
        }
        return MLXArray(px, [h, w, 3])
    }

    static func sha(_ a: MLXArray) -> String {
        let f = a.asType(.float32)
        eval(f)
        return SHA256.hash(data: f.asData()).map { String(format: "%02x", $0) }.joined()
    }

    /// DNI weight 1.0 (general only) and 0.6 (blended with the wdn twin at load).
    static let pinned: [Double: String] = [
        1.0: "fe29fb60978744dc84357697286030c89670d2a07dd7273f6784159d6b56e8b7",
        0.6: "4dcc1a4b9910ea01f139cdef5a2a8acfa6b131501cc82a001d9a1af876bac09d",
    ]

    func testSRx4BytesAreUnchanged() throws {
        let w = try HoneWeights.installed()
        for dni in [1.0, 0.6] {
            let net = try HoneNet(dniWeight: dni, general: w.general, wdn: w.wdn)
            let got = Self.sha(net.srX4(Self.picture()))
            print("[identity] dni \(dni) \(got)")
            XCTAssertEqual(got, Self.pinned[dni], "dni \(dni)")
        }
    }

    /// A picture of 3 x 2 tiles of different sizes (700 x 350 source pixels): the tiled path equals the frozen pre-generalisation code.
    func testMultiTileBytesEqualTheFrozenReference() throws {
        let w = try HoneWeights.installed()
        let legacy = try LegacyHoneReference(general: w.general)
        let net = try HoneNet(dniWeight: 1.0, general: w.general, wdn: nil)
        let pic = Self.picture(h: 350, w: 700)
        XCTAssertEqual(Self.sha(net.srX4(pic)), Self.sha(legacy.srX4(pic)))
    }
}
