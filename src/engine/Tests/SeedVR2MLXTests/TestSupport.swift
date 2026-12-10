import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import SeedVR2MLX

enum Paths {
    /// Repository root (from this file's location).
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    /// Key tables derived from numz's model definition (commit 4490bd1): the contract of the loader and the converter.
    static func keyTable(_ arch: String) throws -> Set<String> {
        let f = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/keys/\(arch).txt")
        return Set(try String(contentsOf: f, encoding: .utf8).split(separator: "\n").map(String.init))
    }
    /// The text embedding Upscaler bundles (src/app/Sources/QUCore/Resources).
    static let textPos = repo.appendingPathComponent("src/app/Sources/QUCore/Resources/text_pos.safetensors")

    // MARK: dev store

    /// The logical paths of a seedvr2 store manifest (the app's `StoreModels`): every variant ships its DiT and
    /// its fp16 VAE in the same manifest.
    static let ditPath = "dit/dit.safetensors"
    static let vaePath = "vae/vae.safetensors"

    /// An installed SeedVR2 DiT (modelId, variant), or nil when the model is not installed in the dev store
    /// (`$QP_STORE_ROOT`, else ~/Library/Application Support/com.exalandru.common — see `DevStore`).
    static func installedDiT(modelId: String, variant: String) -> URL? {
        DevStore.file(modelId: modelId, variant: variant, logicalPath: ditPath)
    }
    /// An installed SeedVR2 VAE (modelId, variant), or nil when the model is not installed in the dev store.
    static func installedVAE(modelId: String, variant: String) -> URL? {
        DevStore.file(modelId: modelId, variant: variant, logicalPath: vaePath)
    }

    /// The SeedVR2 models to try, smallest first, each at q8 then q6: (engine model name, store modelId).
    static let seedModels: [(model: String, modelId: String)] =
        [("3b", "seedvr2-3b"), ("7b_sharp", "seedvr2-7b-sharp"), ("7b", "seedvr2-7b")]
    static let seedVariants = ["q8", "q6"]

    /// An installed SeedVR2 model as engine params, or nil when none is installed.
    static func installedSeedParams() -> [String: String]? {
        for (model, modelId) in seedModels {
            for q in seedVariants {
                guard let dit = installedDiT(modelId: modelId, variant: q),
                      let vae = installedVAE(modelId: modelId, variant: q) else { continue }
                return ["model": model, "precision": q, "bits": String(q.dropFirst()), "group_size": "64",
                        "dit": dit.path, "vae": vae.path, "text_pos": textPos.path]
            }
        }
        return nil
    }

    /// The VAE of the first installed SeedVR2 model (same order as `installedSeedParams`); `$QU_VAE` overrides.
    /// nil when no SeedVR2 model is installed in the dev store.
    static var vae: URL? {
        if let v = ProcessInfo.processInfo.environment["QU_VAE"] { return URL(fileURLWithPath: v) }
        for (_, modelId) in seedModels {
            for q in seedVariants { if let v = installedVAE(modelId: modelId, variant: q) { return v } }
        }
        return nil
    }
    /// `Paths.vae` with a skip naming the dev store when no SeedVR2 model is installed.
    static func requireVAE() throws -> URL {
        guard let v = vae else { throw XCTSkip("SeedVR2 VAE not installed in the dev store \(DevStore.root.path)") }
        return v
    }

    static let goldens = ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens"
    static func golden(_ case_: String, _ file: String) throws -> URL {
        let u = URL(fileURLWithPath: "\(goldens)/\(case_)/\(file)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "golden missing: \(u.path) (goldens are frozen; no generator script is kept)")
        return u
    }
}

/// The key table of a CONVERTED (quantised) checkpoint: every key of `ditExpectedKeys`, plus the `.scales`
/// and `.biases` the converter writes next to each weight it quantises (`SeedVR2Converter.quantisable`,
/// group size 64). 1128 + 2*288 = 1704 for the 7B, 635 + 2*210 = 1055 for the 3B (the published manifests).
func ditQuantisedKeyTable(_ config: DiTConfig = .b7) -> Set<String> {
    var keys = Set(ditExpectedKeys(config))
    for k in ditExpectedKeys(config) where SeedVR2Converter.quantisable(k) {
        keys.insert(k.replacingOccurrences(of: ".weight", with: ".scales"))
        keys.insert(k.replacingOccurrences(of: ".weight", with: ".biases"))
    }
    return keys
}