import Foundation
import MLX
import XCTest
import KandinskyMLX

enum KPaths {
    /// Goldens root ($QVU_GOLDENS, same default as the SeedVR2 tests); the Kandinsky cases live in `kandinsky6/`.
    static let goldens = ProcessInfo.processInfo.environment["QVU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QVU/goldens"
    /// Upstream `vae/` folder of the pinned Kandinsky weights ($QVU_KANDINSKY_VAE).
    static let vaeDir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QVU_KANDINSKY_VAE"]
        ?? "$QUANTUM_DEV_DATA/QVU/spike-kandinsky/model/vae")
    static let vaeWeights = vaeDir.appendingPathComponent("diffusion_pytorch_model.safetensors")
    static let cases = ["x4_9f", "x2.25_9f", "x2_21f"]

    static func golden(_ case_: String, _ file: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(goldens)/kandinsky6/\(case_)/\(file)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "golden missing: \(u.path)")
        return u
    }
    static func requireVAE() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: vaeWeights.path), "Kandinsky VAE weights missing: \(vaeWeights.path)")
    }
    static func loadVAE(segmentFrames: Int? = nil) throws -> KandinskyVAE {
        try requireVAE()
        return try KandinskyVAE.load(directory: vaeDir, segmentFrames: segmentFrames, dtype: .float32)
    }
}

/// Golden tensors are [B, C, T, H, W]; the VAE is channels-last [B, T, H, W, C].
func toNTHWC(_ a: MLXArray) -> MLXArray { a.transposed(0, 2, 3, 4, 1) }
