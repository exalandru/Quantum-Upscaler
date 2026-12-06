import MLXTestSupport
import XCTest
import MLX
import KandinskyMLX

/// I3: the peak memory of a decode depends on the tile size and the segment, not on the number of frames.
final class KVAEMemoryTests: MLXTestCase {
    func peakGB(_ vae: KandinskyVAE, _ z: MLXArray) throws -> Double {
        Memory.clearCache()
        Memory.peakMemory = 0
        let y = try vae.decode(z)
        eval(y)
        return Double(Memory.peakMemory) / 1e9
    }

    func testDecodePeakIndependentOfClipLength() throws {
        let d = try loadArrays(url: try KPaths.golden("x2_21f", "vae_decode_and_blend.safetensors"))
        let z = toNTHWC(d["tile0.decode_in_latents_BCTHW"]!)                // 6 latent frames, 21 frames of 512x768
        let long = concatenated([z, z, z, z], axis: 1)                       // synthetic: 24 latent frames, 93 frames
        let vae = try KPaths.loadVAE()
        eval(z)
        let weightsGB = Double(Memory.activeMemory) / 1e9
        XCTAssertGreaterThan(weightsGB, 6, "weights should be resident after load")
        let short = try peakGB(vae, z)
        let longer = try peakGB(vae, long)
        print("[kvae-mem] weights resident \(weightsGB) GB; decode peak, 6 latent frames (21 px): \(short) GB; 24 latent frames (93 px): \(longer) GB")
        // The decoded video itself grows with the clip (93 x 512 x 768 x 3 x 4 B = 0.44 GB vs 0.10 GB); allow that
        // plus 2%, nothing proportional to the length.
        XCTAssertLessThan(longer, short * 1.02 + 0.5, "peak grew with clip length")
    }

    /// Same for encode: 21 frames of 256x480 (x2_21f) against a synthetic 81-frame clip (the same frames repeated).
    func testEncodePeakIndependentOfClipLength() throws {
        let e = try loadArrays(url: try KPaths.golden("x2_21f", "vae_encode.safetensors"))
        let x = toNTHWC(e["encode.vae_in"]!)                                  // 21 frames
        let long = concatenated([x, x, x, x], axis: 1)[0..., 0 ..< 81]
        let vae = try KPaths.loadVAE()
        eval(x, long)
        func peak(_ v: MLXArray) throws -> Double {
            Memory.clearCache(); Memory.peakMemory = 0
            eval(try vae.encodeMoments(v))
            return Double(Memory.peakMemory) / 1e9
        }
        let short = try peak(x), longer = try peak(long)
        print("[kvae-mem] weights resident \(Double(Memory.activeMemory) / 1e9) GB; encode peak, 21 frames: \(short) GB; 81 frames: \(longer) GB")
        XCTAssertLessThan(longer, short * 1.02 + 0.5, "encode peak grew with clip length")
    }
}
