import Foundation
@testable import ImageStages
import MLX
import MLXTestSupport
import SeedVR2MLX
import XCTest

/// The photo models through their image runners, on the golden picture of each model (the official tile_process picture, 150 x 120):
/// the runner's production tiling (tiles with context, blended) and fp16 compute against the official fp32 output of the WHOLE
/// picture and of the official tile_process run. The two official outputs differ from each other by halo effects (`tile_process_vs_whole`
/// in meta.json); the runner is bounded against both, the bounds pinned at 1.25 x the measured max abs on the clamped 0...1 pictures.
final class PhotoRunnerTests: MLXTestCase {
    static func stageImage(_ rgb: MLXArray) -> StageImage {
        StageImage(width: rgb.dim(1), height: rgb.dim(0), rgb48: MediaIO.rgb48Data(rgb))
    }

    static func unit(_ s: StageImage) -> MLXArray {
        let a = s.rgb48.withUnsafeBytes { MLXArray($0.bindMemory(to: UInt16.self), [s.height, s.width, 3]) }
        return a.asType(.float32) / 65535
    }

    func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Double { Double(abs(a - b).max().item(Float.self)) }

    /// (output vs whole-picture golden, output vs tile_process golden) in max abs.
    func measure(_ model: String, tileSize: Int, _ make: (ModelRequest) -> ImageRunning, _ request: (Int) -> ModelRequest) throws -> (whole: Double, tiled: Double, tiles: Int) {
        let g = try PhotoFiles.golden(model, "tiled")
        let runner = make(request(tileSize))
        defer { runner.unload() }
        let pic = Self.stageImage(g["in"]![0])
        let count = Box()
        let out = try runner.render(request(tileSize), input: pic, cancel: CancelToken()) { p in count.n = max(count.n, p.tiles) }
        let got = Self.unit(out.image)
        XCTAssertEqual(got.shape, g["out"]![0].shape)
        return (maxAbs(got, clip(g["out_whole"]![0], min: 0, max: 1)), maxAbs(got, clip(g["out"]![0], min: 0, max: 1)), count.n)
    }

    final class Box: @unchecked Sendable { var n = 0 }

    func drctRequest(_ tile: Int) -> ModelRequest {
        ModelTestSupport.request(model: "drct", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: 4, tileSize: tile,
                                 weights: .init(model: (try? PhotoFiles.weights("drct-l-realwebphoto-v4").path) ?? ""))
    }

    /// Measured on the golden picture: bounds = 1.25 x the measured max abs (see the report).
    static let drctBounds: [Int: (whole: Double, tiled: Double)] = [0: (1.25 * 0.0080006, 1.25 * 0.0095131), 128: (1.25 * 0.0079022, 1.25 * 0.0075599)]

    // MARK: - the `photo` model

    func photoJSON(_ dir: URL, _ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var obj: [String: Any] = [
            "model": "photo", "input": dir.appendingPathComponent("in.tiff").path, "output": dir.appendingPathComponent("out.png").path,
            "format": "png", "scale": 4, "weights": ["model": dir.appendingPathComponent("model.safetensors").path],
            "photo": ["family": "dat", "netScale": 4],
        ]
        mutate(&obj)
        return ModelTestSupport.chainData(obj)
    }

    func expectCode(_ code: String, _ data: Data, _ contains: String? = nil, file: StaticString = #filePath, line: UInt = #line) {
        do {
            _ = try EngineRequest.parse(data)
            XCTFail("expected \(code)", file: file, line: line)
        } catch let e as EngineRequestError {
            XCTAssertEqual(e.code, code, file: file, line: line)
            if let contains { XCTAssertTrue(e.message.contains(contains), "\(e.message)", file: file, line: line) }
        } catch { XCTFail("unexpected \(error)", file: file, line: line) }
    }

    func testPhotoRequestRules() throws {
        let dir = try ModelTestSupport.makeTempDir("photo", self)
        for f in ["in.tiff", "model.safetensors"] { try Data([1, 2, 3]).write(to: dir.appendingPathComponent(f)) }
        let r = try ModelTestSupport.parseFlat(photoJSON(dir))
        XCTAssertEqual(r.photo, ModelRequest.Photo(family: "dat", netScale: 4))
        XCTAssertNil(r.seed, "photo takes no seed")
        expectCode("bad_request", photoJSON(dir) { $0["photo"] = nil }, "the photo object")
        expectCode("bad_request", photoJSON(dir) { $0["photo"] = ["family": "swin2sr", "netScale": 4] }, "photo.family 'swin2sr' is not dat, hat")
        expectCode("bad_request", photoJSON(dir) { $0["photo"] = ["family": "dat", "netScale": 2] }, "photo.netScale")
        expectCode("bad_request", photoJSON(dir) { $0["scale"] = 3 }, "scale 3 is not supported by photo")
        expectCode("bad_request", photoJSON(dir) { $0["tile"] = ["size": 512] }, "tile.size is not used by photo")
        expectCode("bad_request", photoJSON(dir) { $0["model"] = "drct"; $0["photo"] = ["family": "dat", "netScale": 4] }, "the photo object is only for model photo")
        expectCode("missing_weights", photoJSON(dir) { $0["weights"] = ["model": dir.appendingPathComponent("nope").path] })
        // the router registers the runner and it needs one component
        let router = ModelRouter()
        XCTAssertNotNil(router.runners["photo"])
        XCTAssertEqual(router.componentsToLoad(for: r), ["model"])
        // the protocol's tile count is the reference's: DAT use_chop, (h // 200 + 1) x (w // 200 + 1) partitions
        XCTAssertEqual(try r.tilePlan(sourceWidth: 250, sourceHeight: 222).count, 4)
        XCTAssertEqual(try r.tilePlan(sourceWidth: 64, sourceHeight: 48).count, 1)
        XCTAssertEqual(try r.tilePlan(sourceWidth: 450, sourceHeight: 100).count, 3)
        // HAT: tile_process with 256 px tiles on the window-padded picture
        let hat = try ModelTestSupport.parseFlat(photoJSON(dir) { $0["photo"] = ["family": "hat", "netScale": 4] })
        XCTAssertEqual(try hat.tilePlan(sourceWidth: 500, sourceHeight: 300).count, 2 * 2)
        XCTAssertEqual(try hat.tilePlan(sourceWidth: 64, sourceHeight: 48).count, 1)
        // SwinIR: one run for a small picture, tiles of 256 with a 32 px overlap beyond that (padded size 608 x 808: origins 0, 224, 352 and 0, 224, 448, 552)
        let swin = try ModelTestSupport.parseFlat(photoJSON(dir) { $0["photo"] = ["family": "swinir", "netScale": 4] })
        XCTAssertEqual(try swin.tilePlan(sourceWidth: 64, sourceHeight: 48).count, 1)
        XCTAssertEqual(try swin.tilePlan(sourceWidth: 800, sourceHeight: 600).count, 3 * 4)
    }

    func photoRequest(_ model: String, family: String, scale: Int = 4) -> ModelRequest {
        var r = ModelTestSupport.request(model: "photo", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: scale,
                                         weights: .init(model: (try? PhotoFiles.weights(model).path) ?? ""))
        r.photo = .init(family: family, netScale: 4)
        return r
    }

    /// Measured on the golden picture: bounds = 1.25 x the measured max abs against the official output of the family's own tiling.
    static let photoBounds: [String: Double] = ["dat2-realwebphoto-v4": 1.25 * 0.013422, "hat-l-nomos8k-otf": 1.25 * 0.005543, "swinir-l-real-gan-x4": 1.25 * 0.005726]

    func testPhotoRunnerFollowsTheReferenceTiling() throws {
        // HAT / SwinIR: the golden's tile settings (64), not the production ones (256), so that the 150 x 120 picture is tiled
        for (model, family) in [("dat2-realwebphoto-v4", "dat"), ("hat-l-nomos8k-otf", "hat"), ("swinir-l-real-gan-x4", "swinir")] {
            _ = try PhotoFiles.weights(model)
            let g = try PhotoFiles.golden(model, "tiled")
            let runner = PhotoServerRunner(runner: PhotoImageRunner(hatTiling: (64, 32), swinIRTileLimit: 64))
            defer { runner.unload() }
            let pic = Self.stageImage(g["in"]![0])
            let seen = Progress()
            let out = try runner.render(photoRequest(model, family: family), input: pic, cancel: CancelToken()) { p in seen.tile = p.tile; seen.tiles = p.tiles }
            XCTAssertEqual(seen.tile + 1, seen.tiles, "progress ends at the last tile")
            let got = Self.unit(out.image)
            XCTAssertEqual(got.shape, g["out"]![0].shape)
            let m = maxAbs(got, clip(g["out"]![0], min: 0, max: 1))
            print("[runner] \(model) (\(seen.tiles) tiles): vs the official tiled output \(m); the official whole-picture output differs from it by \(maxAbs(clip(g["out_whole"]![0], min: 0, max: 1), clip(g["out"]![0], min: 0, max: 1)))")
            XCTAssertLessThanOrEqual(m, Self.photoBounds[model]!)
            // x2 = the exact 2 x 2 area average of the x4 result
            let half = try runner.render(photoRequest(model, family: family, scale: 2), input: pic, cancel: CancelToken()) { _ in }
            XCTAssertEqual(half.image.width, pic.width * 2)
            let avg = got.reshaped(pic.height * 2, 2, pic.width * 2, 2, 3).mean(axes: [1, 3])
            XCTAssertLessThanOrEqual(maxAbs(Self.unit(half.image), avg), 2.0 / 65535)
        }
    }

    func testDRCTRealWebPhotoRunnerAgainstTheOfficialOutputs() throws {
        _ = try PhotoFiles.weights("drct-l-realwebphoto-v4")
        for tile in [0, 128] {
            let m = try measure("drct-l-realwebphoto-v4", tileSize: tile, { _ in DRCTServerRunner() }, drctRequest)
            print("[runner] drct-l-realwebphoto-v4 tile \(tile) (\(m.tiles) tiles): vs official whole \(m.whole), vs official tile_process \(m.tiled)")
            XCTAssertLessThanOrEqual(m.whole, Self.drctBounds[tile]!.whole, "tile \(tile) vs whole")
            XCTAssertLessThanOrEqual(m.tiled, Self.drctBounds[tile]!.tiled, "tile \(tile) vs tile_process")
        }
    }
}
