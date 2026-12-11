import CoreGraphics
import Foundation
import ImageStages
import Imaging
import MLXTestSupport
import XCTest

/// Shared helpers of the DRCT / VOSR / router tests.
enum ModelTestSupport {
    static let compass = Bundle.module.url(forResource: "brass-compass-src", withExtension: "jpg", subdirectory: "Fixtures")!
    /// The installed models of the dev store (`$QP_STORE_ROOT`, see `DevStore`), resolved by the same logical paths the app uses
    /// (`ModelCatalogue`); the tests map each file to its explicit weight field (the engine itself never receives a folder).
    static var drctFiles: [String: URL] { DevStore.files(modelId: "drct-l-4x-nomos2", variant: "native") }
    static var vosrFiles: [String: URL] { DevStore.files(modelId: "vosr-2.0", variant: "native") }
    static let drctModelPath = "model/model.safetensors"
    static var drctModel: URL { drctFiles[drctModelPath] ?? URL(fileURLWithPath: "/nonexistent/drct-l-4x-nomos2") }
    static var drctWeights: ModelRequest.Weights { .init(model: drctModel.path) }
    static var vosrWeights: ModelRequest.Weights {
        let f = vosrFiles
        func p(_ n: String) -> String { f[n]?.path ?? "/nonexistent/vosr-2.0/\(n)" }
        return .init(dit: p("dit/dit.safetensors"), vae: p("vae/vae.safetensors"), ditArgs: p("dit/args.json"),
                     vaeConfig: p("vae/vae-config.json"), dino: p("dino/dino.safetensors"))
    }
    static var drctPresent: Bool { drctFiles[drctModelPath] != nil }
    static var vosrPresent: Bool {
        let f = vosrFiles
        return ["dit/dit.safetensors", "dit/args.json", "vae/vae.safetensors", "vae/vae-config.json", "dino/dino.safetensors"]
            .allSatisfy { f[$0] != nil }
    }
    static let notInstalled = "not installed in the dev store \(DevStore.root.path) (set QP_STORE_ROOT)"
    /// The upstream DRCT checkpoint the converter reads (`$QU_WEIGHTS/drct/...`, default $QUANTUM_DEV_DATA/QU/weights).
    static let drctSource = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QU/weights")
        .appendingPathComponent("drct/4xNomos2_hq_drct-l.safetensors")

    static func makeTempDir(_ name: String, _ test: XCTestCase) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QU-\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        test.addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    /// A `w x h` crop of the compass photo at (x, y), written as PNG.
    static func writeCompassCrop(to url: URL, x: Int = 208, y: Int = 208, w: Int, h: Int) throws {
        let d = try ImageFile.read(compass)
        var out = Data(count: w * h * 6)
        d.rgb48.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                let s = srcRaw.bindMemory(to: UInt16.self), t = dstRaw.bindMemory(to: UInt16.self)
                for row in 0..<h { for c in 0..<(w * 3) { t[row * w * 3 + c] = s[((y + row) * d.width + x) * 3 + c] } }
            }
        }
        try ImageFile.write(rgb48: out, width: w, height: h, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                            format: .png, to: url)
    }

    static func request(model: String, input: URL, output: URL, format: String = "png", scale: Int,
                        seed: UInt64? = nil, colourFix: Bool? = nil, region: ModelRequest.Region? = nil,
                        tileSize: Int = 0, weights: ModelRequest.Weights) -> ModelRequest {
        ModelRequest(model: model, variant: nil, input: input.path, output: output.path, format: format,
                      quality: nil, scale: scale, seed: seed, colourFix: colourFix, region: region,
                      tile: ModelRequest.TileSpec(size: tileSize), weights: weights)
    }

    /// Pixels of an image file as rgb48 (UInt16 per channel).
    static func pixels(_ url: URL) throws -> (w: Int, h: Int, px: [UInt16]) {
        let d = try ImageFile.read(url)
        let px = d.rgb48.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        return (d.width, d.height, px)
    }

    /// Writes dummy weight files (name -> byte count) into `dir` and returns name -> path (the files exist; their content is not read).
    static func writeFiles(_ dir: URL, _ files: [(String, Int)]) throws -> [String: String] {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var out: [String: String] = [:]
        for (name, n) in files {
            let u = dir.appendingPathComponent(name)
            try Data(count: n).write(to: u)
            out[name] = u.path
        }
        return out
    }

    /// The JSON `weights` object of a drct request over dummy files.
    static func drctJSON(_ dir: URL) throws -> [String: Any] {
        ["model": try writeFiles(dir, [("model", 64)])["model"]!]
    }

    /// The JSON `weights` object of a vosr request over dummy files.
    static func vosrJSON(_ dir: URL) throws -> [String: Any] {
        let f = try writeFiles(dir, ["dit", "ditArgs", "vae", "vaeConfig", "dino"].map { ($0, 16) })
        return f
    }

    /// The per-stage keys of a (flat, single-model) request dictionary.
    static let stageKeys = ["model", "variant", "scale", "seed", "colourFix", "tile", "hone", "anime", "photo", "weights", "mix"]

    /// A flat single-model request dictionary as the one-stage chain request of the wire format.
    static func chain(_ flat: [String: Any]) -> [String: Any] {
        var top = flat, stage: [String: Any] = [:]
        for k in stageKeys { if let v = top.removeValue(forKey: k) { stage[k] = v } }
        top["stages"] = [stage]
        return top
    }

    static func chainData(_ flat: [String: Any]) -> Data { try! JSONSerialization.data(withJSONObject: chain(flat)) }

    /// Parses a flat single-model request dictionary (as a one-stage chain) and returns the runner-facing request of stage 1.
    static func parseFlat(_ data: Data) throws -> ModelRequest {
        try EngineRequest.parse(data).modelRequest(forStage: 0)
    }

    /// A real 16 x 16 PNG (the server decodes the input to plan the chain).
    static func writeTinyPNG(_ url: URL, width: Int = 16, height: Int = 16) throws {
        var px = [UInt16](repeating: 0, count: width * height * 3)
        for i in px.indices { px[i] = UInt16((i * 977) % 65535) }
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        try ImageFile.write(rgb48: data, width: width, height: height, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                            format: .png, to: url)
    }
}
