import MLXTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QUStages

/// The RRDBNet port against goldens captured from BasicSR's official RRDBNet (fp32, CPU; tools/goldens/anime_capture.py; the tiled case
/// through the official RealESRGANer.tile_process): RealESRGAN_x4plus_anime_6B (6 blocks, BSD-3-Clause), 4xHFA2k (23 blocks, old ESRGAN
/// key layout remapped by the converter, CC-BY-4.0) and RealESRGAN_x4plus (23 blocks, BSD-3-Clause).
final class RRDBNetParityTests: MLXTestCase {
    static let fixtures = ["fix1_flat", "fix2_texture", "fix3_faces"]
    /// The engine's tiling of the RRDB nets (source pixels): the golden's tile_process runs with the same numbers.
    static let tileCore = 192, tilePad = 24

    func net(_ model: String, _ dtype: DType) throws -> RRDBNet { try RRDBNet(file: try AnimeFiles.weights(model), dtype: dtype) }

    func checkConfig(_ model: String, blocks: Int) throws {
        XCTAssertEqual(try net(model, .float16).config, RRDBNet.Config(numFeat: 64, numGrowCh: 32, numBlock: blocks))
    }

    func checkFP32(_ model: String, blocks: Int) throws {
        let n = try net(model, .float32)
        for name in Self.fixtures {
            let g = try AnimeFiles.golden(model, name)
            let exact = try AnimeFiles.golden(model, "f64_\(name)")
            var worst = 0.0, seen = 0
            var failures: [String] = [], notes: [String] = []
            let out = n.forward(g["in"]!, tap: { key, a in
                let v = AnimeParity.verdict(port: a, official: g[key]!, exact: exact[key])
                worst = max(worst, v.rel); seen += 1
                if !v.note.isEmpty { notes.append("\(key) rel \(v.rel): \(v.note)") }
                if !v.ok { failures.append("\(key) rel \(v.rel) \(v.note)") }
            })
            let e = RelError.of(out, g["out"]!)
            let outVerdict = AnimeParity.verdict(port: out, official: g["out"]!, exact: exact["out"])
            print("[parity] \(model) \(name): fp32 \(seen) taps worst rel \(worst), output \(e)\(notes.isEmpty ? "" : "; sensitivity: \(notes)")")
            XCTAssertEqual(seen, blocks + 6)
            XCTAssertTrue(failures.isEmpty, "\(model) \(name): \(failures.prefix(4))")
            XCTAssertTrue(outVerdict.ok, "\(model) \(name) output \(e) \(outVerdict.note)")
        }
    }

    /// 250 x 210 source pixels = 2 x 2 tiles of different sizes through the engine's tiling, against RealESRGANer.tile_process (clamped).
    func checkTiled(_ model: String) throws {
        let n = try net(model, .float32)
        let g = try AnimeFiles.golden(model, "tiled")
        let rgb = g["in"]![0]
        XCTAssertGreaterThan(max(rgb.dim(0), rgb.dim(1)), Self.tileCore)
        let out = n.srTiled(rgb, core: Self.tileCore, pad: Self.tilePad, edge: .clip, dtype: .float32)
        let e = RelError.of(out, clip(g["out"]![0], min: 0, max: 1))
        print("[parity] \(model) tiled \(rgb.dim(1))x\(rgb.dim(0)) -> \(out.dim(1))x\(out.dim(0)): fp32 \(e)")
        XCTAssertLessThanOrEqual(e.rel, AnimeParity.bound, model)
    }

    /// Production fp16 against the fp32 port, max abs error on 0...1 pictures (whole fixtures, and the tiled picture clamped). Bounds are
    /// 1.25 x the measured maxima: 6B 0.0095, 4xHFA2k 0.01134, x4plus 0.00688, AnimeSharp 0.00592, IllustrationJaNai 0.00601.
    func checkFP16(_ model: String, bound: Double) throws {
        let n32 = try net(model, .float32), n16 = try net(model, .float16)
        var worst = 0.0
        for name in Self.fixtures {
            let x = try AnimeFiles.golden(model, name)["in"]!
            worst = max(worst, RelError.of(n16.forward(x.asType(.float16)).asType(.float32), n32.forward(x)).maxAbs)
        }
        let g = try AnimeFiles.golden(model, "tiled")["in"]![0]
        let t = RelError.of(n16.srTiled(g, core: Self.tileCore, pad: Self.tilePad, edge: .clip, dtype: .float16),
                            n32.srTiled(g, core: Self.tileCore, pad: Self.tilePad, edge: .clip, dtype: .float32)).maxAbs
        print("[parity] \(model) fp16 vs fp32 port: whole-image max abs \(worst), tiled (clamped) max abs \(t)")
        XCTAssertLessThanOrEqual(max(worst, t), bound, model)
    }

    func testAnime6BConfig() throws { try checkConfig("RealESRGAN_x4plus_anime_6B", blocks: 6) }
    func testAnime6BFP32() throws { try checkFP32("RealESRGAN_x4plus_anime_6B", blocks: 6) }
    func testAnime6BTiled() throws { try checkTiled("RealESRGAN_x4plus_anime_6B") }
    func testAnime6BFP16() throws { try checkFP16("RealESRGAN_x4plus_anime_6B", bound: 0.01188) }

    func test4xHFA2kConfig() throws { try checkConfig("4xHFA2k", blocks: 23) }
    func test4xHFA2kFP32() throws { try checkFP32("4xHFA2k", blocks: 23) }
    func test4xHFA2kTiled() throws { try checkTiled("4xHFA2k") }
    func test4xHFA2kFP16() throws { try checkFP16("4xHFA2k", bound: 0.01419) }

    func test4xAnimeSharpConfig() throws { try checkConfig("4x-AnimeSharp", blocks: 23) }
    func test4xAnimeSharpFP32() throws { try checkFP32("4x-AnimeSharp", blocks: 23) }
    func test4xAnimeSharpTiled() throws { try checkTiled("4x-AnimeSharp") }
    func test4xAnimeSharpFP16() throws { try checkFP16("4x-AnimeSharp", bound: 0.00741) }

    func test4xIllustrationJaNaiConfig() throws { try checkConfig("4x-IllustrationJaNai-V1-ESRGAN", blocks: 23) }
    func test4xIllustrationJaNaiFP32() throws { try checkFP32("4x-IllustrationJaNai-V1-ESRGAN", blocks: 23) }
    func test4xIllustrationJaNaiTiled() throws { try checkTiled("4x-IllustrationJaNai-V1-ESRGAN") }
    func test4xIllustrationJaNaiFP16() throws { try checkFP16("4x-IllustrationJaNai-V1-ESRGAN", bound: 0.00752) }

    func testRealESRGANx4plusConfig() throws { try checkConfig("RealESRGAN_x4plus", blocks: 23) }
    func testRealESRGANx4plusFP32() throws { try checkFP32("RealESRGAN_x4plus", blocks: 23) }
    func testRealESRGANx4plusTiled() throws { try checkTiled("RealESRGAN_x4plus") }
    func testRealESRGANx4plusFP16() throws { try checkFP16("RealESRGAN_x4plus", bound: 0.00860) }
}
