import MLXTestSupport
import XCTest
import MLX
import KandinskyMLX
import SeedVR2MLX

/// K-VAE parity against the K0 goldens (diffusers 12d5c7a, torch fp32 CPU), fp32 compute in MLX, segment size 4.
///
/// Tolerances (max abs / mean abs), set from the numbers measured on the three cases (worst case in brackets) with a
/// margin of 3-5x; the differences are fp32 summation-order noise accumulated over ~150 layers, not a modelling
/// difference (layer-by-layer traces of the decoder on cropped latents, taken while bringing this up, drifted smoothly
/// from 1e-6 to 1e-5 with no step, ending at 5e-7 relative L2):
///   encode moments (range +-15):   max 1.65e-4, mean 1.4e-5   -> 5e-4 / 5e-5
///   encode mode / scaled latents:  max 3.1e-5,  mean 1.9e-6   -> 1e-4 / 6e-6
///   decode raw / clamped (+-1.3):  max 1.42e-5, mean 2.3e-7   -> 5e-5 / 1e-6
final class KVAEParityTests: MLXTestCase {
    static let encodeMomentsTol: (max: Float, mean: Float) = (5e-4, 5e-5)
    static let encodeModeTol: (max: Float, mean: Float) = (1e-4, 6e-6)
    static let decodeTol: (max: Float, mean: Float) = (5e-5, 1e-6)

    func check(_ what: String, _ a: MLXArray, _ ref: MLXArray, _ tol: (max: Float, mean: Float), file: StaticString = #filePath, line: UInt = #line) {
        let p = parity(a, ref)
        print("[kvae-parity] \(what): maxAbs=\(p.maxAbs) meanAbs=\(p.meanAbs) relL2=\(p.relL2) (tol \(tol.max) / \(tol.mean))")
        XCTAssertLessThan(p.maxAbs, tol.max, "\(what) max abs", file: file, line: line)
        XCTAssertLessThan(p.meanAbs, tol.mean, "\(what) mean abs", file: file, line: line)
    }

    func testEncode() throws {
        let vae = try KPaths.loadVAE()
        for c in KPaths.cases {
            let e = try loadArrays(url: try KPaths.golden(c, "vae_encode.safetensors"))
            let vaeIn = toNTHWC(e["encode.vae_in"]!)
            check("\(c) encode moments", try vae.encodeMoments(vaeIn), toNTHWC(e["encode.moments"]!), Self.encodeMomentsTol)
            check("\(c) encode mode", try vae.encodeMode(vaeIn), toNTHWC(e["encode.mode"]!), Self.encodeModeTol)

            // Pipeline mapping from the [-1, 1] video: (v + 1) * 127.5 / 128 - 1, mode, * scaling_factor.
            let iv = try loadArrays(url: try KPaths.golden(c, "input_video.safetensors"))
            let video = iv["encode.in_video_scaled_prescaled"]!
            let mapped = (video + 1) * (127.5 / 128) - 1
            check("\(c) input mapping", mapped, e["encode.vae_in"]!, (1e-7, 1e-8))
            check("\(c) encodeVideo (scaled latents)", try vae.encodeVideo(toNTHWC(video)), toNTHWC(e["encode.latents_scaled"]!), Self.encodeModeTol)
        }
    }

    /// `tile{i}.decode_in_latents_BCTHW` is the tensor handed to `vae.decode` (already divided by the scaling factor;
    /// the K0 README says otherwise, but `decode_in == scheduler prev_sample / scaling_factor` bit-exactly and
    /// decoding it undivided reproduces `vae_decode_raw` while decoding it divided again does not).
    func testDecode() throws {
        let vae = try KPaths.loadVAE()
        for c in KPaths.cases {
            let d = try loadArrays(url: try KPaths.golden(c, "vae_decode_and_blend.safetensors"))
            for tile in 0 ..< 2 {
                guard let zin = d["tile\(tile).decode_in_latents_BCTHW"] else { continue }
                let z = toNTHWC(zin)
                check("\(c) tile\(tile) decode raw", try vae.decode(z), toNTHWC(d["tile\(tile).vae_decode_raw"]!), Self.decodeTol)
                // decode_latents: scaled latents -> / scaling_factor -> decode -> (v + 1) * 128 / 127.5 - 1 -> clamp.
                let scaled = z * vae.config.scalingFactor
                check("\(c) tile\(tile) decodeLatents (clamped)", try vae.decodeLatents(scaled), toNTHWC(d["tile\(tile).decode_latents_out_clamped"]!), Self.decodeTol)
            }
        }
    }
}
