import MLXTestSupport
import XCTest
import MLX
import KandinskyMLX
import SeedVR2MLX

/// Segmentation is a memory knob only: any segment size gives the same result (causal caches carry across segments),
/// including 16, the reference default, whose first segment boundary x2_21f (6 latent frames) crosses.
final class KVAESegmentTests: MLXTestCase {
    let tol: Float = 1e-6

    func testEncodeSegmentInvariance() throws {
        let e = try loadArrays(url: try KPaths.golden("x2_21f", "vae_encode.safetensors"))
        let x = toNTHWC(e["encode.vae_in"]!)     // 21 frames: segments [5,4,4,4,4] / [9,8,4] / [17,4]
        let base = try KPaths.loadVAE(segmentFrames: 4).encodeMoments(x)
        for s in [8, 16] {
            let p = parity(try KPaths.loadVAE(segmentFrames: s).encodeMoments(x), base)
            print("[kvae-seg] encode segment \(s) vs 4: \(p)")
            XCTAssertLessThanOrEqual(p.maxAbs, tol, "encode, segment \(s)")
        }
    }

    /// Decode of a 16x24-latent crop of tile 0 (6 latent frames; full tiles at segment 16 would need ~70 GB).
    func testDecodeSegmentInvariance() throws {
        let d = try loadArrays(url: try KPaths.golden("x2_21f", "vae_decode_and_blend.safetensors"))
        let z = toNTHWC(d["tile0.decode_in_latents_BCTHW"]!)[0..., 0..., 0 ..< 16, 0 ..< 24]
        XCTAssertEqual(z.dim(1), 6)
        let base = try KPaths.loadVAE(segmentFrames: 4).decode(z)          // latent segments [2,1,1,1,1]
        for s in [8, 16] {                                                // [3,2,1] / [5,1]
            let p = parity(try KPaths.loadVAE(segmentFrames: s).decode(z), base)
            print("[kvae-seg] decode segment \(s) vs 4: \(p)")
            XCTAssertLessThanOrEqual(p.maxAbs, tol, "decode, segment \(s)")
        }
    }

    /// The hook runs between segments; a throw aborts the call, and the VAE is clean for the next one.
    func testCancellationBetweenSegments() throws {
        let d = try loadArrays(url: try KPaths.golden("x2_21f", "vae_decode_and_blend.safetensors"))
        let z = toNTHWC(d["tile0.decode_in_latents_BCTHW"]!)[0..., 0..., 0 ..< 8, 0 ..< 8]
        let vae = try KPaths.loadVAE()
        let clean = try vae.decode(z)
        struct Cancelled: Error {}
        var seen: [Int] = []
        vae.onSegment = { stage, i, n in
            XCTAssertEqual(stage, "decode"); XCTAssertEqual(n, 5)
            seen.append(i)
            if i == 2 { throw Cancelled() }
        }
        XCTAssertThrowsError(try vae.decode(z)) { XCTAssertTrue($0 is Cancelled) }
        XCTAssertEqual(seen, [1, 2], "no segment may run after the hook threw")
        vae.onSegment = nil
        let p = parity(try vae.decode(z), clean)
        XCTAssertEqual(p.maxAbs, 0, "a cancelled call must not leave cache state behind")
    }
}
