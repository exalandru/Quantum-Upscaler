import Foundation
import MLX
import SeedVR2MLX

/// The per-frame pieces of the Hone pipeline shared by `HoneStage` (video) and `HoneImageRunner` (one still picture), so both
/// run the same code: the lanczos reference of the source, the x4 network resized to the target, the grain normals of a frame.
/// Geometry is the stage's: the target `tw x th`, the source `w x h`, the cover geometry `MediaGeometry.coverGeometry`.
public enum HoneFrame {
    /// The stage's default grain seed (job param `seed`). Frame `i` draws its grain normals with `seed * 100003 + i`.
    public static let defaultSeed = 42

    /// rgb48le bytes -> interleaved 0...1 Floats (the estimators' input).
    public static func unitSamples(rgb48 data: Data) -> [Float] {
        data.withUnsafeBytes { $0.bindMemory(to: UInt16.self).map { Float($0) / 65535 } }
    }

    /// The grain normals of frame `index`: `count` numpy standard normals (the stage's RNG stream, bit-exact).
    public static func grainNormals(seed: Int, index: Int, count: Int) -> [Float] {
        var rng = NumpyRNG(seed: UInt64(max(0, seed * 100003 + index)))
        return rng.standardNormalFloat32(count: count)
    }

    /// The lanczos reference of the stage: the source resized (lanczos4) to the cover size and cropped to the target; the source
    /// itself when the sizes match.
    public static func lanczosReference(_ rgb: MLXArray, width w: Int, height h: Int, tw: Int, th: Int) -> MLXArray {
        if (tw, th) == (w, h) { return rgb }
        let g = MediaGeometry.coverGeometry(w: w, h: h, tw: tw, th: th)
        return CV.resize(rgb, width: g.rw, height: g.rh, .lanczos4)[g.y0 ..< g.y0 + th, g.x0 ..< g.x0 + tw]
    }

    /// The network output `x4` ([4h, 4w, 3]) resized to the target: torch-style antialiased bicubic to the cover size, then the
    /// centred crop to the target.
    public static func resizeToTarget(_ x4: MLXArray, width w: Int, height h: Int, tw: Int, th: Int) -> MLXArray {
        let g = MediaGeometry.coverGeometry(w: w, h: h, tw: tw, th: th)
        var sr = CV.torchResizeBicubicAA(x4, width: g.rw, height: g.rh)
        if (tw, th) != (g.rw, g.rh) { sr = sr[g.y0 ..< g.y0 + th, g.x0 ..< g.x0 + tw] }
        return sr
    }
}
