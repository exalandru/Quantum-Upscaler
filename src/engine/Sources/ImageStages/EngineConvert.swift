import DRCTMLX
import Foundation
import MLX
import func SeedVR2MLX.loadSafetensors
import VOSRMLX

/// `qvu-engine convert drct|vosr <official> <out folder>` (brief B1e §3). Progress and the result
/// are JSON lines through `output`: `{"event":"convert","fraction":f}`, a final
/// `{"event":"converted","files":[...]}` or `{"event":"error","message":...}`. The folder is written
/// as `<out>.part` and renamed on success.
public enum EngineConvert {
    public static let drctRepo = "Phips/4xNomos2_hq_drct-l"
    public static let drctRevision = "b2a537e13edc4c1108506df04ee0807ffc927d74"
    public static let drctSourceFile = "4xNomos2_hq_drct-l.safetensors"
    /// The publish-time manifest the converters write next to the weights (QuantumPublish packs it as `meta/qiu-model.json`).
    public static let manifestName = "qiu-model.json"
    public static let vosrRepo = "CSWRY/VOSR"
    public static let vosrRevision = "f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3"

    /// Returns the process exit code (0 ok, 1 conversion error, 2 usage).
    public static func run(arguments: [String], output: EngineOutput) -> Int32 {
        func emit(_ o: [String: Any]) {
            if let d = try? JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes]) {
                output.write(String(decoding: d, as: UTF8.self))
            }
        }
        guard arguments.count == 3, ["drct", "vosr"].contains(arguments[0]) else {
            emit(["event": "error", "message": "usage: qvu-engine convert drct <official .safetensors> <out folder> | convert vosr <official folder> <out folder>"])
            return 2
        }
        let source = URL(fileURLWithPath: arguments[1]), out = URL(fileURLWithPath: arguments[2])
        do {
            emit(["event": "convert", "fraction": 0.0])
            let manifest: [String: Any]
            let progress: (Double) -> Void = { emit(["event": "convert", "fraction": $0]) }
            if arguments[0] == "drct" {
                manifest = try convertDRCT(source: source, out: out, progress: progress)
            } else {
                manifest = try convertVOSR(officialFolder: source, out: out, progress: progress)
            }
            emit(["event": "convert", "fraction": 1.0])
            emit(["event": "converted", "files": manifest["files"] ?? []])
            return 0
        } catch {
            emit(["event": "error", "message": "\(error)"])
            return 1
        }
    }

    // MARK: DRCT

    @discardableResult
    public static func convertDRCT(source: URL, out: URL, progress: ((Double) -> Void)? = nil) throws -> [String: Any] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: source.path) else { throw VOSRConverterError.badFile("source not found: \(source.path)") }
        if fm.fileExists(atPath: out.path) { throw VOSRConverterError.exists(out.path) }
        let part = out.deletingLastPathComponent().appendingPathComponent(out.lastPathComponent + ".part")
        try? fm.removeItem(at: part)
        try fm.createDirectory(at: part, withIntermediateDirectories: true)
        do {
            let raw = try loadSafetensors(source)
            // key set + shapes are validated by building the model once (throws on missing/unused/mis-shaped keys)
            _ = try DRCT(weights: DRCTWeights(tensors: raw), dtype: .float16)
            progress?(0.2)
            var t: [String: MLXArray] = [:]
            for (k, v) in raw { let f = v.asType(.float16); eval(f); t[k] = f }
            progress?(0.4)
            try VOSRConverter.writeSafetensorsF16(t, to: part.appendingPathComponent(DRCTImageRunner.modelFile))
            progress?(0.7)
            let (sha, bytes) = try VOSRConverter.sha256(of: part.appendingPathComponent(DRCTImageRunner.modelFile))
            let (srcSha, srcBytes) = try VOSRConverter.sha256(of: source)
            let manifest: [String: Any] = [
                "model": "drct-l",
                "source": ["repo": drctRepo, "revision": drctRevision,
                           "files": [["path": drctSourceFile, "sha256": srcSha, "bytes": srcBytes]]],
                "files": [["path": DRCTImageRunner.modelFile, "sha256": sha, "bytes": bytes]],
                "dtype": "float16",
            ]
            try writeManifest(manifest, into: part)
            try fm.moveItem(at: part, to: out)
            return manifest
        } catch {
            try? fm.removeItem(at: part)
            throw error
        }
    }

    // MARK: VOSR

    @discardableResult
    public static func convertVOSR(officialFolder w: URL, out: URL, revision: String = vosrRevision,
                                   progress: ((Double) -> Void)? = nil) throws -> [String: Any] {
        func u(_ p: String) -> URL { w.appendingPathComponent(p) }
        let input = VOSRConverter.Input(
            dit: u("VOSR2/checkpoints/ema_model.safetensors"),
            vae: u("Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors"),
            dino: u("dinov2_vitl14_pretrain.safetensors"),
            args: u("VOSR2/args.json"), vaeConfig: u("Qwen-Image-vae-2d/config.json"),
            sourceFiles: [
                ("VOSR2/args.json", u("VOSR2/args.json")),
                ("VOSR2/checkpoints/ema_model.safetensors", u("VOSR2/checkpoints/ema_model.safetensors")),
                ("Qwen-Image-vae-2d/config.json", u("Qwen-Image-vae-2d/config.json")),
                ("Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors", u("Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors")),
                ("torch_cache/checkpoints/dinov2_vitl14_pretrain.pth", u("torch_cache/checkpoints/dinov2_vitl14_pretrain.pth")),
                ("derived: dinov2_vitl14_pretrain.safetensors (tools/convert_dinov2.py from the .pth)", u("dinov2_vitl14_pretrain.safetensors")),
            ], repo: vosrRepo, revision: revision)
        for url in [input.dit, input.vae, input.dino, input.args, input.vaeConfig] where !FileManager.default.fileExists(atPath: url.path) {
            throw VOSRConverterError.badFile("source file not found: \(url.path)")
        }
        let expected = try VOSRConverter.Expected.official(args: input.args, vaeConfig: input.vaeConfig)
        return try VOSRConverter.convert(input, expected: expected, to: out, progress: progress)
    }

    private static func writeManifest(_ manifest: [String: Any], into folder: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: manifest,
                                              options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        try data.write(to: folder.appendingPathComponent(manifestName))
    }
}
