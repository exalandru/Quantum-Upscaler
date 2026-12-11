import Foundation
@testable import ImageStages
import MLX
import MLXTestSupport
import SeedVR2MLX
import XCTest

/// Hone Image's `net` field: request rules (no GPU), then real runs with DRCT-L RealWebPhoto v4 weights
/// (`$QU_WEIGHTS/photo/drct-l-realwebphoto-v4/model.safetensors`, skipped with the path when absent).
final class HoneNetChoiceTests: MLXTestCase {
    private var dir: URL!
    private var inputPath = "", dummyModel = ""

    override func setUpWithError() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("QUHoneNet-\(UUID().uuidString)", isDirectory: true)
        self.dir = dir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        inputPath = dir.appendingPathComponent("in.tiff").path
        dummyModel = dir.appendingPathComponent("model.safetensors").path
        for p in [inputPath, dummyModel] { try Data([1, 2, 3]).write(to: URL(fileURLWithPath: p)) }
    }

    private func json(_ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var obj: [String: Any] = [
            "model": "hone", "input": inputPath, "output": dir.appendingPathComponent("out.png").path, "format": "png", "scale": 4,
            "weights": ["model": dummyModel, "wdn": dummyModel],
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

    func testNetRules() throws {
        XCTAssertNil(try ModelTestSupport.parseFlat(json()).hone?.net, "absent net = compact")
        XCTAssertEqual(try ModelTestSupport.parseFlat(json { $0["hone"] = ["net": "compact"] }).hone?.net, "compact")
        // compact (or absent) still needs the wdn twin
        expectCode("bad_request", json { $0["hone"] = ["net": "compact"]; $0["weights"] = ["model": dummyModel] }, "weights.wdn is required for hone")
        // drct needs only the one DRCT file
        let r = try ModelTestSupport.parseFlat(json { $0["hone"] = ["net": "drct", "noise": 0.5]; $0["weights"] = ["model": dummyModel] })
        XCTAssertEqual(r.hone?.net, "drct")
        expectCode("bad_request", json { $0["hone"] = ["net": "drct"]; $0["weights"] = [:] }, "weights.model is required for hone")
        expectCode("bad_request", json { $0["hone"] = ["net": "dat"] }, "hone.net 'dat' is not compact or drct")
        expectCode("bad_request", json { $0["hone"] = ["net": "drct"]; $0["tile"] = ["size": 512] }, "tile.size is not used by hone")
    }

    func testTilePlanFollowsTheNet() throws {
        let compact = try ModelTestSupport.parseFlat(json())
        XCTAssertEqual(try compact.tilePlan(sourceWidth: 700, sourceHeight: 350).count, 3 * 2)       // 320 px cores
        let drct = try ModelTestSupport.parseFlat(json { $0["hone"] = ["net": "drct"]; $0["weights"] = ["model": dummyModel] })
        XCTAssertEqual(try drct.tilePlan(sourceWidth: 700, sourceHeight: 350).count,
                       try DRCTImageRunner.tilePlan(outW: 2800, outH: 1400, tileSize: 0).count)
    }

    func testRouterNeedsOnlyTheModelForDRCT() throws {
        let router = ModelRouter()
        let drct = try ModelTestSupport.parseFlat(json { $0["hone"] = ["net": "drct"]; $0["weights"] = ["model": dummyModel] })
        XCTAssertEqual(router.componentsToLoad(for: drct), ["model"])
        XCTAssertEqual(router.componentsToLoad(for: try ModelTestSupport.parseFlat(json())), ["model", "wdn"])
    }

    // MARK: - real weights

    private func fineWeights() throws -> String { try PhotoFiles.weights("drct-l-realwebphoto-v4").path }

    private func render(_ r: ModelRequest, _ pic: StageImage, runner: HoneServerRunner) throws -> StageRender {
        try runner.render(r, input: pic, cancel: CancelToken()) { _ in }
    }

    /// With every post filter off, Hone's `drct` net IS the DRCT runner (same tiles, same fp16 network): the same bytes. Noise changes nothing
    /// and `done.estimates` says it was ignored; the compact net's estimates do not carry the flag.
    func testDRCTNetWithoutPostFiltersEqualsTheDRCTRunner() throws {
        let w = try fineWeights()
        let pic = IdentityPicture.make(width: 40, height: 36)
        let hone = HoneServerRunner(), drct = DRCTServerRunner()
        defer { hone.unload(); drct.unload() }
        var base = ModelTestSupport.request(model: "drct", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: 4,
                                            weights: .init(model: w))
        let expected = try drct.render(base, input: pic, cancel: CancelToken()) { _ in }
        base.model = "hone"
        var results: [StageRender] = []
        for noise in [0.0, 0.9] {
            base.hone = .init(mode: "manual", noise: noise, details: 0, sharpen: 0, grain: 0, grainSize: 1, recover: 0, net: "drct")
            results.append(try render(base, pic, runner: hone))
        }
        XCTAssertEqual(results[0].image, expected.image, "hone drct without filters differs from the DRCT runner")
        XCTAssertEqual(results[1].image, results[0].image, "the Noise value must not change a drct result")
        XCTAssertEqual(results[0].estimates?["noiseIgnored"], 1)
        XCTAssertEqual(Set(results[0].estimates?.keys.map { $0 } ?? []), ["noise", "details", "sharpen", "noiseIgnored"])
    }

    func testDRCTNetRunsTheWholeChainAtEveryScale() throws {
        let w = try fineWeights()
        let pic = IdentityPicture.make(width: 40, height: 36)
        let hone = HoneServerRunner()
        defer { hone.unload() }
        let progress = Progress()
        for scale in [1, 2, 4] {
            var r = ModelTestSupport.request(model: "hone", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: scale,
                                             weights: .init(model: w))
            r.hone = .init(mode: "auto", grain: 0.02, recover: 0.2, net: "drct")
            let out = try hone.render(r, input: pic, cancel: CancelToken()) { _ in progress.tiles += 1 }
            XCTAssertEqual(out.image.width, 40 * scale); XCTAssertEqual(out.image.height, 36 * scale)
            XCTAssertEqual(out.estimates?["noiseIgnored"], 1)
        }
        XCTAssertGreaterThan(progress.tiles, 0)
        // switching nets reloads: the same runner runs a compact request afterwards only with its own files (here: DRCT again is warm)
        XCTAssertTrue(hone.isLoaded)
        hone.unload()
        XCTAssertFalse(hone.isLoaded)
    }
}
