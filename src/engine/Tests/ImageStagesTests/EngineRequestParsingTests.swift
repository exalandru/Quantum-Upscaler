import Foundation
import MLXTestSupport
import XCTest
import Imaging
import ImageStages

/// §4 parsing tests: every field, defaults, each error code. No GPU, no weights loaded.
final class EngineRequestParsingTests: MLXTestCase {
    private var dir: URL!
    private var inputPath = ""
    private var outputPath = ""
    private var ditPath = ""
    private var vaePath = ""
    private var textPosPath = ""

    override func setUpWithError() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QIURequest-\(UUID().uuidString)", isDirectory: true)
        self.dir = dir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        inputPath = dir.appendingPathComponent("in.png").path
        outputPath = dir.appendingPathComponent("out.png").path
        ditPath = dir.appendingPathComponent("dit.safetensors").path
        vaePath = dir.appendingPathComponent("vae.safetensors").path
        textPosPath = dir.appendingPathComponent("text_pos.safetensors").path
        for p in [inputPath, ditPath, vaePath, textPosPath] {
            try Data([1, 2, 3]).write(to: URL(fileURLWithPath: p))
        }
    }

    private func baseJSON(_ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var obj: [String: Any] = [
            "model": "seedvr2",
            "variant": "3b",
            "input": inputPath,
            "output": outputPath,
            "format": "png",
            "scale": 2,
            "seed": 214035,
            "weights": ["dit": ditPath, "vae": vaePath, "textPos": textPosPath, "bits": 8, "groupSize": 64],
        ]
        mutate(&obj)
        return ModelTestSupport.chainData(obj)
    }

    // MARK: - Every field

    func testParsesEveryField() throws {
        let json = baseJSON {
            $0["quality"] = 0.75
            $0["colourFix"] = false
            $0["region"] = ["x": 1, "y": 2, "w": 64, "h": 32]
            $0["tile"] = ["size": 512]
        }
        let r = try ModelTestSupport.parseFlat(json)
        XCTAssertEqual(r.model, "seedvr2")
        XCTAssertEqual(r.variant, "3b")
        XCTAssertEqual(r.input, inputPath)
        XCTAssertEqual(r.output, outputPath)
        XCTAssertEqual(r.format, "png")
        XCTAssertEqual(r.quality, 0.75)
        XCTAssertEqual(r.scale, 2)
        XCTAssertEqual(r.seed, 214035)
        XCTAssertEqual(r.colourFix, false)
        XCTAssertEqual(r.region?.x, 1)
        XCTAssertEqual(r.region?.y, 2)
        XCTAssertEqual(r.region?.w, 64)
        XCTAssertEqual(r.region?.h, 32)
        XCTAssertEqual(r.tile?.size, 512)
        XCTAssertEqual(r.weights.dit, ditPath)
        XCTAssertEqual(r.weights.vae, vaePath)
        XCTAssertEqual(r.weights.textPos, textPosPath)
        // Resolved views
        XCTAssertEqual(r.resolvedVariant, "3b")
        XCTAssertEqual(r.resolvedQuality, 0.75)
        XCTAssertEqual(r.resolvedColourFix, false)
        XCTAssertEqual(r.tileSize, 512)
        XCTAssertEqual(r.regionTile, Tile(x: 1, y: 2, w: 64, h: 32))
        // Formats
        XCTAssertEqual(ModelRequest(model: "seedvr2", variant: nil, input: "", output: "",
                                     format: "tiff16", quality: nil, scale: 1, seed: 0,
                                     colourFix: nil, region: nil, tile: nil,
                                     weights: .init(dit: "", vae: "", textPos: "")).imageFormat, .tiff16)
        let jpeg = ModelRequest(model: "seedvr2", variant: nil, input: "", output: "",
                                 format: "jpeg", quality: 0.5, scale: 1, seed: 0,
                                 colourFix: nil, region: nil, tile: nil,
                                 weights: .init(dit: "", vae: "", textPos: ""))
        XCTAssertEqual(jpeg.imageFormat, .jpeg(quality: 0.5))
        let heic = ModelRequest(model: "seedvr2", variant: nil, input: "", output: "",
                                 format: "heic", quality: nil, scale: 1, seed: 0,
                                 colourFix: nil, region: nil, tile: nil,
                                 weights: .init(dit: "", vae: "", textPos: ""))
        XCTAssertEqual(heic.imageFormat, .heic(quality: 0.92))
    }

    // MARK: - Defaults

    func testDefaults() throws {
        let json = baseJSON {
            $0.removeValue(forKey: "variant")
            $0.removeValue(forKey: "quality")
            $0.removeValue(forKey: "colourFix")
            $0.removeValue(forKey: "region")
            $0.removeValue(forKey: "tile")
        }
        let r = try ModelTestSupport.parseFlat(json)
        XCTAssertNil(r.variant)
        XCTAssertEqual(r.resolvedVariant, "3b")
        XCTAssertNil(r.quality)
        XCTAssertEqual(r.resolvedQuality, 0.92)
        XCTAssertNil(r.colourFix)
        XCTAssertTrue(r.resolvedColourFix)
        XCTAssertNil(r.region)
        XCTAssertNil(r.regionTile)
        XCTAssertNil(r.tile)
        XCTAssertEqual(r.tileSize, 0)
    }

    func testAllVariantsAndScales() throws {
        for v in ["3b", "7b", "7b_sharp"] {
            let r = try ModelTestSupport.parseFlat(baseJSON { $0["variant"] = v })
            XCTAssertEqual(r.resolvedVariant, v)
        }
        for s in 1...4 {
            let r = try ModelTestSupport.parseFlat(baseJSON { $0["scale"] = s })
            XCTAssertEqual(r.scale, s)
        }
    }

    // MARK: - Error codes

    private func expectCode(_ code: String, _ json: Data, file: StaticString = #filePath,
                            line: UInt = #line, messageContains: String? = nil) {
        XCTAssertThrowsError(try EngineRequest.parse(json), file: file, line: line) { err in
            guard let e = err as? EngineRequestError else {
                return XCTFail("expected EngineRequestError, got \(err)", file: file, line: line)
            }
            XCTAssertEqual(e.code, code, file: file, line: line)
            if let messageContains {
                XCTAssertTrue(e.message.contains(messageContains),
                              "'\(e.message)' does not contain '\(messageContains)'",
                              file: file, line: line)
            }
        }
    }

    func testBadJSONIsBadRequest() {
        expectCode("bad_request", Data("not json".utf8))
        expectCode("bad_request", Data("[1,2,3]".utf8))   // wrong shape
        expectCode("bad_request", Data("{}".utf8))          // missing required fields
    }

    func testUnknownModelIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["model"] = "esrgan" })
    }

    func testMissingInputFileIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["input"] = dir.appendingPathComponent("nope.png").path })
    }

    func testScaleOutsideOneToFourIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["scale"] = 0 })
        expectCode("bad_request", baseJSON { $0["scale"] = 5 })
        expectCode("bad_request", baseJSON { $0["scale"] = -1 })
    }

    func testBadVariantIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["variant"] = "1b" })
        expectCode("bad_request", baseJSON { $0["variant"] = "3B" })
    }

    func testBadFormatIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["format"] = "bmp" })
        expectCode("bad_request", baseJSON { $0["format"] = "PNG" })
    }

    func testBadQualityIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["format"] = "jpeg"; $0["quality"] = 1.5 })
        expectCode("bad_request", baseJSON { $0["format"] = "jpeg"; $0["quality"] = -0.1 })
    }

    func testRegionNonPositiveIsBadRequest() {
        expectCode("bad_request", baseJSON { $0["region"] = ["x": 0, "y": 0, "w": 0, "h": 10] })
        expectCode("bad_request", baseJSON { $0["region"] = ["x": 0, "y": 0, "w": 10, "h": -5] })
    }

    func testMissingWeightFileIsMissingWeights() {
        expectCode("missing_weights",
                   baseJSON { $0["weights"] = ["dit": ditPath, "vae": vaePath,
                                               "textPos": dir.appendingPathComponent("gone.bin").path, "bits": 8, "groupSize": 64] })
        expectCode("missing_weights",
                   baseJSON { $0["weights"] = ["dit": dir.appendingPathComponent("gone.bin").path,
                                               "vae": vaePath, "textPos": textPosPath, "bits": 8, "groupSize": 64] })
    }

    func testRelativePathsAreBadRequest() {
        expectCode("bad_request", baseJSON { $0["input"] = "relative/in.png" })
        expectCode("bad_request", baseJSON { $0["output"] = "relative/out.png" })
        expectCode("bad_request", baseJSON { $0["weights"] = ["dit": "rel/dit", "vae": vaePath, "textPos": textPosPath, "bits": 8, "groupSize": 64] })
    }

    // MARK: - Geometry derived from a request

    func testOutputSizeAndTilePlan() throws {
        // Whole image: 512x384 source at scale 2 -> 1024x768, tileSize 0 within budget -> 1 tile.
        let whole = try ModelTestSupport.parseFlat(baseJSON())
        let (w, h) = try whole.outputSize(sourceWidth: 512, sourceHeight: 384)
        XCTAssertEqual(w, 1024)
        XCTAssertEqual(h, 768)
        XCTAssertEqual(try whole.tilePlan(sourceWidth: 512, sourceHeight: 384).count, 1)

        // Region in SOURCE pixels: output = region x scale, exactly.
        let region = try ModelTestSupport.parseFlat(baseJSON {
            $0["region"] = ["x": 10, "y": 20, "w": 100, "h": 50]
        })
        let (rw, rh) = try region.outputSize(sourceWidth: 512, sourceHeight: 384)
        XCTAssertEqual(rw, 200)
        XCTAssertEqual(rh, 100)

        // Region clamped at the far border: x 460 w 100 on a 512-wide source -> 52 px -> 104 at x2.
        let clamped = try ModelTestSupport.parseFlat(baseJSON {
            $0["region"] = ["x": 460, "y": 0, "w": 100, "h": 384]
        })
        let (cw, _) = try clamped.outputSize(sourceWidth: 512, sourceHeight: 384)
        XCTAssertEqual(cw, 104)

        // tileSize forces tiling even inside the budget: 1024x768 at tile 256 ->
        // per axis n = ceil((L-128)/128) = 7 and 5 -> 35 tiles.
        let tiled = try ModelTestSupport.parseFlat(baseJSON { $0["tile"] = ["size": 256] })
        XCTAssertEqual(try tiled.tilePlan(sourceWidth: 512, sourceHeight: 384).count, 35)
    }
}