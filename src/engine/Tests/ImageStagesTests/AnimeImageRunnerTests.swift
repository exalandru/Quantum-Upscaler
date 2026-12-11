import CoreGraphics
import Foundation
import Imaging
@testable import ImageStages
import MLX
import MLXTestSupport
import QUStages
import SeedVR2MLX
import XCTest

/// The `anime` model of the image protocol: request validation (no GPU), then real runs of the three families through `AnimeImageRunner`
/// on a golden picture (weights `$QU_WEIGHTS/anime/<model>/model.safetensors`, goldens `$QU_GOLDENS/anime/<model>/`; skipped with the
/// missing path when absent): output sizes at the requested scale, the native-scale result against the official golden within the fp16
/// bound of the parity tests, progress, and the model router's registration.
final class Progress: @unchecked Sendable { var tile = -1, tiles = 0 }

final class AnimeImageRunnerTests: MLXTestCase {
    private var dir: URL!
    private var inputPath = "", dummyModel = ""

    override func setUpWithError() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("QUAnime-\(UUID().uuidString)", isDirectory: true)
        self.dir = dir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        inputPath = dir.appendingPathComponent("in.tiff").path
        dummyModel = dir.appendingPathComponent("model.safetensors").path
        for p in [inputPath, dummyModel] { try Data([1, 2, 3]).write(to: URL(fileURLWithPath: p)) }
    }

    private func json(_ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var obj: [String: Any] = [
            "model": "anime", "input": inputPath, "output": dir.appendingPathComponent("out.png").path, "format": "png", "scale": 4,
            "weights": ["model": dummyModel], "anime": ["family": "compact", "netScale": 4],
        ]
        mutate(&obj)
        return ModelTestSupport.chainData(obj)
    }

    private func expectCode(_ code: String, _ data: Data, _ contains: String? = nil, file: StaticString = #filePath, line: UInt = #line) {
        do {
            _ = try EngineRequest.parse(data)
            XCTFail("expected \(code)", file: file, line: line)
        } catch let e as EngineRequestError {
            XCTAssertEqual(e.code, code, file: file, line: line)
            if let contains { XCTAssertTrue(e.message.contains(contains), "\(e.message)", file: file, line: line) }
        } catch { XCTFail("unexpected \(error)", file: file, line: line) }
    }

    // MARK: - request validation

    func testAnimeRequestParses() throws {
        let r = try ModelTestSupport.parseFlat(json {
            $0["scale"] = 3; $0["anime"] = ["family": "cugan", "netScale": 2, "tileMode": 0]
        })
        XCTAssertEqual(r.model, "anime")
        XCTAssertEqual(r.scale, 3)
        XCTAssertEqual(r.weights.model, dummyModel)
        XCTAssertNil(r.seed, "anime takes no seed")
        XCTAssertEqual(r.anime, ModelRequest.Anime(family: "cugan", netScale: 2, act: nil, tileMode: 0))
    }

    func testAnimeObjectIsRequiredAndChecked() {
        expectCode("bad_request", json { $0["anime"] = nil }, "the anime object")
        expectCode("bad_request", json { $0["anime"] = ["family": "dat", "netScale": 4] }, "anime.family")
        expectCode("bad_request", json { $0["anime"] = ["family": "compact", "netScale": 5] }, "anime.netScale")
        expectCode("bad_request", json { $0["anime"] = ["family": "rrdb", "netScale": 2] }, "family rrdb")
        expectCode("bad_request", json { $0["anime"] = ["family": "compact", "netScale": 3] }, "only for family cugan")
        expectCode("bad_request", json { $0["anime"] = ["family": "compact", "netScale": 4, "act": "gelu"] }, "anime.act")
        expectCode("bad_request", json { $0["anime"] = ["family": "compact", "netScale": 4, "tileMode": 2] }, "anime.tileMode")
        expectCode("bad_request", json { $0["tile"] = ["size": 512] }, "tile.size is not used by anime")
        expectCode("bad_request", json { $0["scale"] = 5 }, "scale 5 is not supported by anime")
        expectCode("bad_request", json { $0["model"] = "hone"; $0["weights"] = ["model": dummyModel, "wdn": dummyModel] }, "the anime object is only for model anime")
        expectCode("missing_weights", json { $0["weights"] = ["model": dir.appendingPathComponent("nope").path] })
    }

    func testRouterRunsAnimeAndNeedsOneComponent() throws {
        let router = ModelRouter()
        let r = try ModelTestSupport.parseFlat(json())
        XCTAssertNotNil(router.runners["anime"])
        XCTAssertEqual(router.componentsToLoad(for: r), ["model"])
    }

    func testTilePlanCountsComeFromTheFamilies() throws {
        let compact = try ModelTestSupport.parseFlat(json())
        XCTAssertEqual(try compact.tilePlan(sourceWidth: 700, sourceHeight: 350).count, 3 * 2)       // 320 px cores
        let rrdb = try ModelTestSupport.parseFlat(json { $0["anime"] = ["family": "rrdb", "netScale": 4] })
        XCTAssertEqual(try rrdb.tilePlan(sourceWidth: 250, sourceHeight: 210).count, 2 * 2)         // 192 px cores
        let cugan = try ModelTestSupport.parseFlat(json { $0["anime"] = ["family": "cugan", "netScale": 2] })
        XCTAssertEqual(try cugan.tilePlan(sourceWidth: 317, sourceHeight: 283).count, 4)             // auto tile_mode 2
        XCTAssertEqual(try cugan.tilePlan(sourceWidth: 200, sourceHeight: 150).count, 1)             // whole picture
    }

    // MARK: - real weights

    private func weights(_ model: String) throws -> String {
        let root = ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QU/weights"
        let p = "\(root)/anime/\(model)/model.safetensors"
        try XCTSkipUnless(FileManager.default.fileExists(atPath: p), "anime weights missing: \(p) (set QU_WEIGHTS; make them with tools/anime_convert.py \(model))")
        return p
    }

    /// The golden fixture's input (float k/255) written as a 16-bit TIFF, and the golden output clamped to 0...1.
    private func fixture(_ model: String) throws -> (input: MLXArray, golden: MLXArray) {
        let root = ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens"
        let p = "\(root)/anime/\(model)/fix1_flat.safetensors"
        try XCTSkipUnless(FileManager.default.fileExists(atPath: p), "anime golden missing: \(p) (set QU_GOLDENS; make it with tools/goldens/anime_capture.py \(model))")
        let g = try loadSafetensors(URL(fileURLWithPath: p))
        let rgb = g["in"]![0]
        let data = MediaIO.rgb48Data(rgb)
        try ImageFile.write(rgb48: data, width: rgb.dim(1), height: rgb.dim(0), colorSpace: CGColorSpaceCreateDeviceRGB(), format: .tiff16, to: URL(fileURLWithPath: inputPath))
        return (rgb, clip(g["out"]![0], min: 0, max: 1))
    }

    private func request(_ model: String, family: String, netScale: Int, scale: Int, act: String? = nil) throws -> ModelRequest {
        let w = try weights(model)
        return try ModelTestSupport.parseFlat(json {
            $0["scale"] = scale
            $0["output"] = dir.appendingPathComponent("out-\(model)-x\(scale).tiff").path
            $0["format"] = "tiff16"
            $0["weights"] = ["model": w]
            $0["anime"] = ["family": family, "netScale": netScale]
        })
    }

    /// native scale: within the fp16 bound of the official golden; other scales: the requested size, values in range.
    private func check(_ model: String, family: String, netScale: Int, scales: [Int], bound: Double) throws {
        let (rgb, golden) = try fixture(model)
        let runner = AnimeImageRunner()
        defer { runner.unload() }
        for scale in scales {
            let r = try request(model, family: family, netScale: netScale, scale: scale)
            let seen = Progress()
            let result = try runner.run(r, cancel: CancelToken()) { p in seen.tile = p.tile; seen.tiles = p.tiles }
            XCTAssertEqual(result.width, rgb.dim(1) * scale); XCTAssertEqual(result.height, rgb.dim(0) * scale)
            XCTAssertEqual(seen.tile + 1, seen.tiles, "progress ends at the last tile")
            let decoded = try ImageFile.read(URL(fileURLWithPath: r.output))
            XCTAssertEqual(decoded.width, result.width); XCTAssertEqual(decoded.height, result.height)
            let px = decoded.rgb48.withUnsafeBytes { raw in MLXArray(raw.bindMemory(to: UInt16.self), [decoded.height, decoded.width, 3]) }.asType(.float32) / 65535
            XCTAssertTrue(px.min().item(Float.self) >= 0 && px.max().item(Float.self) <= 1)
            if scale == netScale {
                let d = abs(px - golden).max()
                eval(d)
                let maxAbs = Double(d.item(Float.self))
                print("[parity] \(model) image runner x\(scale): max abs \(maxAbs) (bound \(bound))")
                XCTAssertLessThanOrEqual(maxAbs, bound, model)
            } else {
                print("[anime image] \(model) x\(scale): \(decoded.width)x\(decoded.height), \(String(format: "%.2f", result.seconds)) s")
            }
        }
    }

    func testCompactNativeAndOtherScales() throws { try check("realesr-animevideov3", family: "compact", netScale: 4, scales: [4, 2, 1], bound: 0.00388 + 1e-4) }
    func testCompactX2NetAskedForX4RunsTwice() throws { try check("2xHFA2kCompact", family: "compact", netScale: 2, scales: [2, 4], bound: 0.0038 + 1e-4) }
    func testRRDBNativeAndHalf() throws { try check("RealESRGAN_x4plus_anime_6B", family: "rrdb", netScale: 4, scales: [4, 2], bound: 0.01188 + 1e-4) }
    /// Real-ESRGAN x4plus (the photo model of the lineup) is an image model choice of the `anime` family `rrdb`: native x4 within its
    /// measured fp16 bound (0.00860), and the x2 / x1 resizes.
    func testRealESRGANx4plusIsRunnableAsAnImageModel() throws { try check("RealESRGAN_x4plus", family: "rrdb", netScale: 4, scales: [4, 2, 1], bound: 0.00860 + 1e-4) }
    func testCuganNativeAndThree() throws { try check("realcugan-up2x-conservative", family: "cugan", netScale: 2, scales: [2, 3, 4], bound: 0.00545 + 1e-4) }

    func testNetScaleMustMatchTheWeights() throws {
        _ = try fixture("realesr-animevideov3")
        let r = try request("realesr-animevideov3", family: "compact", netScale: 2, scale: 2)
        let runner = AnimeImageRunner()
        defer { runner.unload() }
        XCTAssertThrowsError(try runner.run(r, cancel: CancelToken()) { _ in }) { e in
            XCTAssertTrue("\(e)".contains("anime.netScale is 2 but the weights are a x4 network"), "\(e)")
        }
    }
}
