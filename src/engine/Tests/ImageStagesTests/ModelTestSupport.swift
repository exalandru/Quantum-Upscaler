import CoreGraphics
import Foundation
import ImageStages
import Imaging
import XCTest

/// Shared helpers of the DRCT / VOSR / router tests.
enum ModelTestSupport {
    static let compass = Bundle.module.url(forResource: "brass-compass-src", withExtension: "jpg", subdirectory: "Fixtures")!
    /// Dev folders holding the converter output (`qvu-engine convert drct|vosr`); the tests map each file to its explicit weight field
    /// (the engine itself never receives a folder).
    static let drctFolder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIU_DRCT_MODEL"]
        ?? "$QUANTUM_DEV_DATA/QIU/models/drct-l")
    static let vosrFolder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIU_VOSR_MODEL"]
        ?? "$QUANTUM_DEV_DATA/QIU/models/vosr-2.0")
    static var drctWeights: EngineRequest.Weights { .init(model: drctFolder.appendingPathComponent("model.safetensors").path) }
    static var vosrWeights: EngineRequest.Weights {
        func p(_ n: String) -> String { vosrFolder.appendingPathComponent(n).path }
        return .init(dit: p("dit.safetensors"), vae: p("vae.safetensors"), ditArgs: p("args.json"),
                     vaeConfig: p("vae-config.json"), dino: p("dino.safetensors"))
    }
    static var drctPresent: Bool { FileManager.default.fileExists(atPath: drctFolder.appendingPathComponent("model.safetensors").path) }
    static var vosrPresent: Bool { FileManager.default.fileExists(atPath: vosrFolder.appendingPathComponent("dit.safetensors").path) }
    static let drctSource = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QIU_DRCT_WEIGHTS"]
        ?? "$QUANTUM_DEV_DATA/QIU/weights/drct/4xNomos2_hq_drct-l.safetensors")

    static func makeTempDir(_ name: String, _ test: XCTestCase) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QIU-\(name)-\(UUID().uuidString)", isDirectory: true)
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
                        seed: UInt64? = nil, colourFix: Bool? = nil, region: EngineRequest.Region? = nil,
                        tileSize: Int = 0, weights: EngineRequest.Weights) -> EngineRequest {
        EngineRequest(model: model, variant: nil, input: input.path, output: output.path, format: format,
                      quality: nil, scale: scale, seed: seed, colourFix: colourFix, region: region,
                      tile: EngineRequest.TileSpec(size: tileSize), weights: weights)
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
}
