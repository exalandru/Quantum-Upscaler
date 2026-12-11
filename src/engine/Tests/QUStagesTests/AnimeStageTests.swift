import MLXTestSupport
import XCTest
import MLX
import SeedVR2MLX
@testable import QUStages

/// A clip made of given pictures (0...1 float [H, W, 3]) as a stage's frame source.
struct PictureFrameSource: FrameSource {
    let info: MediaInfo
    let frames: [Data]
    init(_ pictures: [MLXArray]) {
        let (h, w) = (pictures[0].dim(0), pictures[0].dim(1))
        frames = pictures.map { MediaGeometry.data(MediaGeometry.quantise($0)) }
        info = MediaInfo(width: w, height: h, fps: "24/1", frames: pictures.count)
    }
    func probe(_ path: String) throws -> MediaInfo { info }
    func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        for f in frames.prefix(count > 0 ? count : frames.count) { try each(f) }
    }
}

/// The `anime` stage (video frame path) through its three families on golden pictures: the stage's frames against the official fp32
/// golden within the parity tests' fp16 bound, the target-size rules (net passes, then resize), events, and the dispatch errors.
final class AnimeStageTests: MLXTestCase {
    func run(_ model: String, family: String, scale: String, fp16Bound: Double?, expect: (Int, Int)) throws {
        let weights = try AnimeFiles.weights(model)
        let g = try AnimeFiles.golden(model, "fix1_flat")
        let picture = g["in"]![0]
        var lines: [String] = []
        let stage = AnimeStage(events: EventSink.capturing { lines.append($0) })
        stage.source = PictureFrameSource([picture, picture])
        var frames: [Data] = []
        stage.frameTap = { frames.append($0) }
        let out = Repo.scratch.appendingPathComponent("anime_\(model)_\(scale).mov").path
        try stage.run(StageSpec(stage: "anime", input: "in.mov", output: out, params: ["family": family, "weights": weights.path, "scale": scale]))
        XCTAssertEqual(frames.count, 2)
        let (ew, eh) = expect
        let got = unitFrames(frames, height: eh, width: ew)
        XCTAssertEqual(got.shape, [2, eh, ew, 3])
        if let bound = fp16Bound {
            let e = RelError.of(got[0], clip(g["out"]![0], min: 0, max: 1))
            print("[parity] anime stage \(model) \(scale): max abs \(e.maxAbs) (bound \(bound))")
            XCTAssertLessThanOrEqual(e.maxAbs, bound)
        }
        XCTAssertEqual(RelError.of(got[0], got[1]).maxAbs, 0, "the same picture gives the same frame")
        let parsed = lines.compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        let done = try XCTUnwrap(parsed.last)
        XCTAssertEqual(done["event"] as? String, "done")
        XCTAssertEqual(done["frames"] as? Int, 2); XCTAssertEqual(done["width"] as? Int, ew); XCTAssertEqual(done["height"] as? Int, eh)
        XCTAssertEqual(done["family"] as? String, family)
        XCTAssertEqual(parsed.filter { $0["event"] as? String == "progress" && $0["phase"] as? String == "enhance" }.count, 3, "0 / 2, 1 / 2 and 2 / 2")
    }

    // bounds: the fp16 bounds pinned by the parity tests (+ 1e-4 for the frame's 8-bit-free 16-bit quantisation and the resize-free path)
    func testCompactNativeScale() throws { try run("realesr-animevideov3", family: "compact", scale: "256x192", fp16Bound: 0.00388 + 1e-4, expect: (256, 192)) }
    func testCompactX2NetRunsTwiceForX4() throws { try run("2xHFA2kCompact", family: "compact", scale: "256x192", fp16Bound: nil, expect: (256, 192)) }
    func testRRDBNativeScale() throws { try run("RealESRGAN_x4plus_anime_6B", family: "rrdb", scale: "192x128", fp16Bound: nil, expect: (192, 128)) }
    func testCuganNativeScale() throws { try run("realcugan-up2x-conservative", family: "cugan", scale: "128x96", fp16Bound: 0.00545 + 1e-4, expect: (128, 96)) }
    func testCuganX3NetResizedToX2Cover() throws { try run("realcugan-up3x-conservative", family: "cugan", scale: "128x96", fp16Bound: nil, expect: (128, 96)) }

    func testDispatchAndErrors() {
        let sink = EventSink.capturing { _ in }
        XCTAssertThrowsError(try NativeStages.run(StageSpec(stage: "anime", input: "a", output: "b", params: ["weights": "/x"]), events: sink)) { e in
            XCTAssertTrue("\(e)".contains("params.family must be one of compact, rrdb, cugan"), "\(e)")
        }
        XCTAssertThrowsError(try NativeStages.run(StageSpec(stage: "anime", input: "a", output: "b", params: ["family": "rrdb"]), events: sink)) { e in
            XCTAssertTrue("\(e)".contains("names no \"weights\""), "\(e)")
        }
    }

    func testPassesAndTileCounts() {
        XCTAssertEqual(AnimeModel.passes(nativeScale: 2, width: 100, targetWidth: 400), 2)
        XCTAssertEqual(AnimeModel.passes(nativeScale: 4, width: 100, targetWidth: 200), 1)
        XCTAssertEqual(AnimeModel.tileCount(family: "compact", netScale: 4, width: 700, height: 350), 6)
        XCTAssertEqual(AnimeModel.tileCount(family: "rrdb", netScale: 4, width: 250, height: 210), 4)
        XCTAssertEqual(AnimeModel.tileCount(family: "cugan", netScale: 2, width: 317, height: 283), 4)
    }
}
