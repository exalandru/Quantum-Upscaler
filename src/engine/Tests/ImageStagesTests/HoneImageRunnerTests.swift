import CoreGraphics
import Foundation
import Imaging
@testable import ImageStages
import MLX
import MLXTestSupport
import QUStages
import SeedVR2MLX
import XCTest

/// Hone still-image runner: request validation (no GPU), then the real realesr-general(-wdn)-x4v3 weights from the dev store
/// (skipped when not installed): output sizes at x1 / x2 / x4, finite values, progress, and x4 against `HoneStage` on the same picture.
final class HoneImageRunnerTests: MLXTestCase {
    private var dir: URL!
    private var inputPath = ""
    private var dummyGeneral = ""
    private var dummyWdn = ""

    override func setUpWithError() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QUHone-\(UUID().uuidString)", isDirectory: true)
        self.dir = dir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        inputPath = dir.appendingPathComponent("in.tiff").path
        dummyGeneral = dir.appendingPathComponent("general.safetensors").path
        dummyWdn = dir.appendingPathComponent("wdn.safetensors").path
        for p in [inputPath, dummyGeneral, dummyWdn] { try Data([1, 2, 3]).write(to: URL(fileURLWithPath: p)) }
    }

    private func json(_ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var obj: [String: Any] = [
            "model": "hone",
            "input": inputPath,
            "output": dir.appendingPathComponent("out.png").path,
            "format": "png",
            "scale": 4,
            "weights": ["model": dummyGeneral, "wdn": dummyWdn],
        ]
        mutate(&obj)
        return ModelTestSupport.chainData(obj)
    }

    private func expectCode(_ code: String, _ data: Data, _ contains: String? = nil,
                            file: StaticString = #filePath, line: UInt = #line) {
        do {
            _ = try EngineRequest.parse(data)
            XCTFail("expected \(code)", file: file, line: line)
        } catch let e as EngineRequestError {
            XCTAssertEqual(e.code, code, file: file, line: line)
            if let contains { XCTAssertTrue(e.message.contains(contains), "\(e.message)", file: file, line: line) }
        } catch {
            XCTFail("unexpected \(error)", file: file, line: line)
        }
    }

    // MARK: - request validation

    func testHoneRequestParsesWdnAndHoneObject() throws {
        let r = try ModelTestSupport.parseFlat(json {
            $0["scale"] = 2
            $0["hone"] = ["mode": "manual", "noise": 0.3, "details": 0.1, "sharpen": -0.2,
                          "grain": 0.05, "grainSize": 1.5, "recover": 0.4]
        })
        XCTAssertEqual(r.model, "hone")
        XCTAssertEqual(r.scale, 2)
        XCTAssertEqual(r.weights.model, dummyGeneral)
        XCTAssertEqual(r.weights.wdn, dummyWdn)
        XCTAssertNil(r.seed, "hone takes no seed")
        let h = try XCTUnwrap(r.hone)
        XCTAssertEqual(h, ModelRequest.Hone(mode: "manual", noise: 0.3, details: 0.1, sharpen: -0.2,
                                             grain: 0.05, grainSize: 1.5, recover: 0.4))
    }

    func testHoneObjectAbsentIsNil() throws {
        let r = try ModelTestSupport.parseFlat(json())
        XCTAssertNil(r.hone)
        XCTAssertEqual(r.scale, 4)
    }

    func testMissingWdnIsBadRequest() {
        expectCode("bad_request", json { $0["weights"] = ["model": dummyGeneral] }, "weights.wdn is required for hone")
    }

    func testMissingGeneralIsBadRequest() {
        expectCode("bad_request", json { $0["weights"] = ["wdn": dummyWdn] }, "weights.model is required for hone")
    }

    func testScale3IsRejected() {
        expectCode("bad_request", json { $0["scale"] = 3 }, "scale 3 is not supported by hone")
    }

    func testScale1AndTwoAreAccepted() throws {
        for s in [1, 2] { XCTAssertEqual(try ModelTestSupport.parseFlat(json { $0["scale"] = s }).scale, s) }
    }

    func testMissingWeightFileIsMissingWeights() {
        expectCode("missing_weights", json { $0["weights"] = ["model": dummyGeneral, "wdn": dir.appendingPathComponent("nope.safetensors").path] })
    }

    func testHoneParameterRangesAreChecked() {
        expectCode("bad_request", json { $0["hone"] = ["mode": "bogus"] }, "hone.mode")
        expectCode("bad_request", json { $0["hone"] = ["noise": 1.5] }, "hone.noise")
        expectCode("bad_request", json { $0["hone"] = ["grain": -0.1] }, "hone.grain")
        expectCode("bad_request", json { $0["hone"] = ["grainSize": -1] }, "hone.grainSize")
        expectCode("bad_request", json { $0["hone"] = ["recover": 2] }, "hone.recover")
    }

    func testHoneRejectsTileSizeAndOtherModelsRejectHoneObject() {
        expectCode("bad_request", json { $0["tile"] = ["size": 512] }, "tile.size is not used by hone")
        expectCode("bad_request", json { $0["model"] = "drct"; $0["weights"] = ["model": dummyGeneral]; $0["hone"] = ["noise": 0.1] },
                   "the hone object is only for model hone")
    }

    func testUnknownModelMessageListsHone() {
        expectCode("bad_request", json { $0["model"] = "esrgan" }, "anime, photo)")
    }

    // MARK: - real weights (dev store)

    private static let generalId = "realesr-general-x4v3", wdnId = "realesr-general-wdn-x4v3"

    private func installedWeights() throws -> (general: String, wdn: String) {
        guard let g = DevStore.file(modelId: Self.generalId, variant: "native", logicalPath: "model/model.safetensors"),
              let w = DevStore.file(modelId: Self.wdnId, variant: "native", logicalPath: "model/model.safetensors") else {
            throw XCTSkip("Hone weights not installed in the dev store \(DevStore.root.path): install \(Self.generalId) and \(Self.wdnId) (variant native)")
        }
        return (g.path, w.path)
    }

    /// A deterministic 64 x 48 picture (gradient, texture and a little noise), written as a 16-bit PNG.
    private func writePicture(width: Int = 64, height: Int = 48) throws -> [UInt16] {
        var px = [UInt16](repeating: 0, count: width * height * 3)
        var seed: UInt32 = 12345
        for y in 0 ..< height {
            for x in 0 ..< width {
                seed = seed &* 1664525 &+ 1013904223
                let noise = Int(seed >> 27) - 16
                let base = [x * 900 + y * 150, y * 1000 + (x * y) % 2048, 30000 + ((x / 4 + y / 4) % 2) * 9000]
                for c in 0 ..< 3 {
                    px[(y * width + x) * 3 + c] = UInt16(clamping: max(0, min(65535, base[c] + noise * 97)))
                }
            }
        }
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        try ImageFile.write(rgb48: data, width: width, height: height, colorSpace: CGColorSpaceCreateDeviceRGB(),
                            format: .tiff16, to: URL(fileURLWithPath: inputPath))
        return px
    }

    private func request(scale: Int, output: String, weights: (general: String, wdn: String),
                         hone: [String: Any]? = nil) throws -> ModelRequest {
        try ModelTestSupport.parseFlat(json {
            $0["scale"] = scale
            $0["output"] = output
            $0["weights"] = ["model": weights.general, "wdn": weights.wdn]
            if let hone { $0["hone"] = hone }
        })
    }

    func testOutputSizesAndFiniteValuesAtX1X2X4() throws {
        let w = try installedWeights()
        _ = try writePicture()
        let runner = HoneImageRunner()
        defer { runner.unload() }
        for scale in [1, 2, 4] {
            let out = dir.appendingPathComponent("out-x\(scale).png").path
            let r = try request(scale: scale, output: out, weights: w, hone: ["grain": 0.02, "recover": 0.2])
            let src = try TiledImageSupport.readSource(r)
            let f = try runner.enhance(r, src: src, cancel: CancelToken()) { _ in }
            XCTAssertEqual(f.shape, [48 * scale, 64 * scale, 3], "x\(scale) float shape")
            let lo = f.min().item(Float.self), hi = f.max().item(Float.self)
            XCTAssertTrue(lo.isFinite && hi.isFinite, "x\(scale) non-finite values")
            XCTAssertGreaterThanOrEqual(lo, 0); XCTAssertLessThanOrEqual(hi, 1)

            let result = try runner.run(r, cancel: CancelToken()) { _ in }
            XCTAssertEqual(result.width, 64 * scale); XCTAssertEqual(result.height, 48 * scale)
            let decoded = try ImageFile.read(URL(fileURLWithPath: out))
            XCTAssertEqual(decoded.width, 64 * scale); XCTAssertEqual(decoded.height, 48 * scale)
            print("[hone image] x\(scale): \(decoded.width)x\(decoded.height), float range \(lo)...\(hi), \(String(format: "%.2f", result.seconds)) s")
        }
    }

    /// The done estimates are the whole picture's, also for a region: a preview region renders as the same part of the full job.
    func testEstimatesComeFromTheWholePictureAlsoForARegion() throws {
        let w = try installedWeights()
        _ = try writePicture()
        let runner = HoneImageRunner()
        defer { runner.unload() }
        let full = try runner.run(try request(scale: 1, output: dir.appendingPathComponent("est-full.png").path, weights: w),
                                  cancel: CancelToken()) { _ in }
        var region = try request(scale: 1, output: dir.appendingPathComponent("est-region.png").path, weights: w)
        region.region = .init(x: 0, y: 0, w: 16, h: 16)
        let part = try runner.run(region, cancel: CancelToken()) { _ in }
        XCTAssertEqual(part.width, 16)
        XCTAssertNotNil(full.estimates)
        XCTAssertEqual(Set(full.estimates?.keys.map { $0 } ?? []), ["noise", "details", "sharpen"])
        XCTAssertEqual(part.estimates, full.estimates)
    }

    func testProgressCountsTheNetworkTiles() throws {
        let w = try installedWeights()
        _ = try writePicture()
        let runner = HoneImageRunner()
        defer { runner.unload() }
        let r = try request(scale: 2, output: dir.appendingPathComponent("prog.png").path, weights: w)
        let plan = try r.tilePlan(sourceWidth: 64, sourceHeight: 48)
        XCTAssertEqual(plan.count, 1, "a 64 x 48 picture is one 320 px network tile")
        let events = Locked<[RunProgress]>([])
        _ = try runner.run(r, cancel: CancelToken()) { p in events.mutate { $0.append(p) } }
        let seen = events.value
        XCTAssertEqual(seen.last?.fraction, 1.0)
        XCTAssertTrue(seen.allSatisfy { $0.phase == "model" && $0.tiles == 1 })
    }

    /// x4 of the runner against `HoneStage` on the same picture as a one-frame clip (same estimates, same grain seed, same recover):
    /// the rgb48 frame the stage hands to its encoder must equal the runner's output, sample for sample.
    func testX4EqualsHoneStageOnTheSamePicture() throws {
        let w = try installedWeights()
        let px = try writePicture()
        let recover = 0.2, grain = 0.02, grainSize = 1.0
        let r = try request(scale: 4, output: dir.appendingPathComponent("eq.png").path, weights: w,
                            hone: ["recover": recover, "grain": grain, "grainSize": grainSize])
        let runner = HoneImageRunner()
        defer { runner.unload() }
        let image = try runner.enhance(r, src: try TiledImageSupport.readSource(r), cancel: CancelToken()) { _ in }
        let runnerRGB48 = MediaIO.rgb48Data(image)

        let picture = px.withUnsafeBufferPointer { Data(buffer: $0) }
        let stage = HoneStage(events: EventSink.capturing { _ in })
        stage.source = OnePictureSource(info: MediaInfo(width: 64, height: 48, fps: "24/1", frames: 1), frame: picture)
        var frames: [Data] = []
        stage.frameTap = { frames.append($0) }
        let mov = dir.appendingPathComponent("stage-eq.mov").path
        try stage.run(StageSpec(stage: "hone", input: inputPath, output: mov, params: [
            "scale": "4x", "mode": "auto", "grain": grain, "grain_size": grainSize, "recover": recover,
            "weights": w.general, "weights_wdn": w.wdn,
        ]))
        XCTAssertEqual(frames.count, 1)
        let stageFrame = try XCTUnwrap(frames.first)
        XCTAssertEqual(stageFrame.count, runnerRGB48.count)
        let mismatches = zip(stageFrame, runnerRGB48).filter { $0 != $1 }.count
        let a = stageFrame.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        let b = runnerRGB48.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        let diffs = zip(a, b).map { abs(Int($0) - Int($1)) }
        let inputDiff = zip(px, try TiledImageSupport.readSource(r).rgb48.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }).map { abs(Int($0) - Int($1)) }.max() ?? -1
        print("[hone image] x4 vs HoneStage: \(mismatches) differing bytes of \(runnerRGB48.count); max |diff| \(diffs.max() ?? -1) (16-bit units), mean \(String(format: "%.3f", Double(diffs.reduce(0, +)) / Double(max(diffs.count, 1)))), bytes with |diff|>16: \(diffs.filter { $0 > 16 }.count); input TIFF round-trip max |diff| \(inputDiff)")
        XCTAssertEqual(mismatches, 0, "runner x4 differs from HoneStage on the same picture")
    }

    /// The refactored stage's stabiliser and grain paths on a small clip (the goldens' parity tests use 480p-4K clips and are not run here).
    func testHoneStageStabilisedClipWithGrainRuns() throws {
        let w = try installedWeights()
        let frames = (0 ..< 3).map { t -> Data in
            var px = [UInt16](repeating: 0, count: 64 * 48 * 3)
            for i in 0 ..< px.count { px[i] = UInt16(truncatingIfNeeded: (i * 37 + t * 1000) % 60000 + 2000) }
            return px.withUnsafeBufferPointer { Data(buffer: $0) }
        }
        let stage = HoneStage(events: EventSink.capturing { _ in })
        stage.source = ClipSource(info: MediaInfo(width: 64, height: 48, fps: "24/1", frames: 3), frames: frames)
        var out: [Data] = []
        stage.frameTap = { out.append($0) }
        try stage.run(StageSpec(stage: "hone", input: inputPath, output: dir.appendingPathComponent("clip.mov").path, params: [
            "scale": "2x", "mode": "auto", "grain": 0.02, "stabilise": true,
            "weights": w.general, "weights_wdn": w.wdn,
        ]))
        XCTAssertEqual(out.count, 3)
        XCTAssertTrue(out.allSatisfy { $0.count == 128 * 96 * 6 })
    }
}

/// A frame source over a fixed list of rgb48 frames.
private struct ClipSource: FrameSource {
    let info: MediaInfo
    let frames: [Data]
    func probe(_ path: String) throws -> MediaInfo { info }
    func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        for f in frames { try each(f) }
    }
}

/// A frame source that yields one picture (the stage asks for its frames from the source, not from a file).
private struct OnePictureSource: FrameSource {
    let info: MediaInfo
    let frame: Data
    func probe(_ path: String) throws -> MediaInfo { info }
    func readFrames(_ path: String, info: MediaInfo, start: Int, count: Int, each: (Data) throws -> Void) throws {
        try each(frame)
    }
}

/// A lock-protected value for the progress callback (called from the runner's thread).
private final class Locked<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var v: T
    init(_ v: T) { self.v = v }
    var value: T { lock.lock(); defer { lock.unlock() }; return v }
    func mutate(_ f: (inout T) -> Void) { lock.lock(); f(&v); lock.unlock() }
}
