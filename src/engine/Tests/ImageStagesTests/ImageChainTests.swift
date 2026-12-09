import CoreGraphics
import Foundation
import MLX
import MLXTestSupport
import QUStages
import XCTest
import Imaging
import ImageStages
import SeedVR2MLX

/// A fake stage runner: no weights, no GPU. Call k (0-based, across the whole chain) renders a constant picture of the value
/// `values[k]` (rgb48 units) at the right size (input, cropped to the region, x scale). Can fail or cancel at a given call.
final class FakeStageRunner: ImageRunning, @unchecked Sendable {
    struct Call: Equatable { var model: String; var scale: Int; var inWidth: Int; var inHeight: Int; var seed: UInt64?; var hasRegion: Bool }
    private let lock = NSLock()
    private var _calls: [Call] = []
    private var _loaded = false
    var values: [UInt16]
    var failAtCall: Int?
    var cancelAtCall: Int?
    var cancelToken: CancelToken?
    var estimates: [String: Double]?
    /// This call waits (up to 5 s) for a cancel.
    var slowCall: Int?

    init(values: [UInt16]) { self.values = values }

    var calls: [Call] { lock.lock(); defer { lock.unlock() }; return _calls }
    var isLoaded: Bool { lock.lock(); defer { lock.unlock() }; return _loaded }
    func componentsToLoad(for r: ModelRequest) -> [String] { isLoaded ? [] : ["model"] }
    func unload() { lock.lock(); _loaded = false; lock.unlock() }

    func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        lock.lock()
        let k = _calls.count
        _calls.append(Call(model: r.model, scale: r.scale, inWidth: input.width, inHeight: input.height, seed: r.seed, hasRegion: r.region != nil))
        _loaded = true
        lock.unlock()
        try progress(RunProgress(tile: 0, tiles: 2, phase: "model", fraction: 0))
        if failAtCall == k { throw EngineError("fake failure in call \(k)") }
        if cancelAtCall == k { cancelToken?.cancel() }
        if slowCall == k { for _ in 0 ..< 500 { try cancel.check(); Thread.sleep(forTimeInterval: 0.01) } }
        try cancel.check()
        try progress(RunProgress(tile: 1, tiles: 2, phase: "model", fraction: 1))
        let rect = try SeedVR2ImageRunner.clampedRegionRect(width: input.width, height: input.height, region: r.regionTile)
        let w = rect.w * r.scale, h = rect.h * r.scale
        let px = [UInt16](repeating: values[min(k, values.count - 1)], count: w * h * 3)
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        return StageRender(image: StageImage(width: w, height: h, rgb48: data), peakGB: 0.1 * Double(k + 1),
                           estimates: r.model == "hone" ? estimates : nil)
    }
}

/// The chain executor and the chain request, on fake runners and tiny synthetic pictures (no weights, no real model).
final class ImageChainTests: MLXTestCase {
    private var dir: URL!
    private var source: URL!

    override func setUpWithError() throws {
        dir = try ModelTestSupport.makeTempDir("chain", self)
        source = dir.appendingPathComponent("source.tif")
        try writeConstant(8000, width: 16, height: 16, to: source)
    }

    private func writeConstant(_ v: UInt16, width: Int, height: Int, to url: URL) throws {
        let px = [UInt16](repeating: v, count: width * height * 3)
        try ImageFile.write(rgb48: px.withUnsafeBufferPointer { Data(buffer: $0) }, width: width, height: height,
                            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, format: .tiff16, to: url)
    }

    private func stage(_ model: String, _ scale: Int, seed: UInt64? = nil, mix: Double? = nil) -> EngineRequest.Stage {
        EngineRequest.Stage(model: model, scale: scale, seed: seed, weights: .init(), mix: mix)
    }

    private func request(_ stages: [EngineRequest.Stage], region: EngineRequest.Region? = nil, keep: URL? = nil,
                         name: String = "out.tif") -> EngineRequest {
        EngineRequest(input: source.path, output: dir.appendingPathComponent(name).path, format: "tiff16",
                      region: region, keepStages: keep?.path, stages: stages)
    }

    @discardableResult
    private func run(_ r: EngineRequest, _ runner: ImageRunning, cancel: CancelToken = CancelToken()) throws -> ImageChain.Result {
        try ImageChain.run(r, prepared: try ImageChain.prepare(r), runner: runner, cancel: cancel,
                           onLoading: { _, _ in }, onProgress: { _, _ in })
    }

    private func pixels(_ url: URL) throws -> (w: Int, h: Int, bits: Int, px: [UInt16]) {
        let d = try ImageFile.read(url)
        return (d.width, d.height, d.bitsPerComponent, d.rgb48.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) })
    }

    private func assertAll(_ px: [UInt16], near v: Double, tolerance: Double = 2, _ message: String = "",
                           file: StaticString = #filePath, line: UInt = #line) {
        let worst = px.map { abs(Double($0) - v) }.max() ?? .infinity
        XCTAssertLessThanOrEqual(worst, tolerance, "\(message) expected \(v) +-\(tolerance), worst deviation \(worst)", file: file, line: line)
    }

    // MARK: - Parsing and validation

    private func parseJSON(stages: [[String: Any]], _ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var o: [String: Any] = ["input": source.path, "output": dir.appendingPathComponent("o.png").path, "format": "png", "stages": stages]
        mutate(&o)
        return try! JSONSerialization.data(withJSONObject: o)
    }

    private func drctStage(_ extra: [String: Any] = [:]) throws -> [String: Any] {
        var s: [String: Any] = ["model": "drct", "scale": 2, "weights": try ModelTestSupport.drctJSON(dir.appendingPathComponent("drct"))]
        for (k, v) in extra { s[k] = v }
        return s
    }

    private func expectBad(_ data: Data, contains: String? = nil, code: String = "bad_request",
                           file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try EngineRequest.parse(data), file: file, line: line) { err in
            guard let e = err as? EngineRequestError else { return XCTFail("\(err)", file: file, line: line) }
            XCTAssertEqual(e.code, code, e.message, file: file, line: line)
            if let contains { XCTAssertTrue(e.message.contains(contains), e.message, file: file, line: line) }
        }
    }

    func testParsesAChainWithMix() throws {
        let vosrW = try ModelTestSupport.vosrJSON(dir.appendingPathComponent("vosr"))
        let r = try EngineRequest.parse(parseJSON(stages: [
            ["model": "vosr", "scale": 4, "seed": 1, "colourFix": true, "tile": ["size": 0], "weights": vosrW],
            try drctStage(["mix": 0.6]),
        ]) { $0["keepStages"] = dir.appendingPathComponent("keep").path })
        XCTAssertEqual(r.stages.map(\.model), ["vosr", "drct"])
        XCTAssertEqual(r.stages.map(\.scale), [4, 2])
        XCTAssertEqual(r.stages[0].resolvedMix, 1)
        XCTAssertEqual(r.stages[1].resolvedMix, 0.6)
        XCTAssertEqual(r.stages[0].reportedSeed, 1)
        XCTAssertNil(r.stages[1].reportedSeed)
        XCTAssertEqual(r.keepStages, dir.appendingPathComponent("keep").path)
        // only stage 1 carries the region
        let withRegion = try EngineRequest.parse(parseJSON(stages: [try drctStage(), try drctStage()]) {
            $0["region"] = ["x": 1, "y": 2, "w": 8, "h": 8]
        })
        XCTAssertNotNil(withRegion.modelRequest(forStage: 0).region)
        XCTAssertNil(withRegion.modelRequest(forStage: 1).region)
    }

    func testStageCountMustBeOneToFour() throws {
        expectBad(parseJSON(stages: []), contains: "1 to 4")
        let s = try drctStage()
        expectBad(parseJSON(stages: [s, s, s, s, s]), contains: "1 to 4")
        for n in 1...4 { XCTAssertNoThrow(try EngineRequest.parse(parseJSON(stages: Array(repeating: s, count: n)))) }
        expectBad(try! JSONSerialization.data(withJSONObject: ["input": source.path, "output": "/tmp/o.png", "format": "png"]))   // no stages
    }

    func testMixRules() throws {
        // stage 1: absent or 1 only
        expectBad(parseJSON(stages: [try drctStage(["mix": 0.5])]), contains: "stages[1]")
        expectBad(parseJSON(stages: [try drctStage(["mix": 0])]), contains: "first stage")
        XCTAssertNoThrow(try EngineRequest.parse(parseJSON(stages: [try drctStage(["mix": 1])])))
        // range on a later stage
        expectBad(parseJSON(stages: [try drctStage(), try drctStage(["mix": 1.2])]), contains: "0...1")
        expectBad(parseJSON(stages: [try drctStage(), try drctStage(["mix": -0.1])]), contains: "stages[2]")
        for m in [0.0, 0.25, 1.0] { XCTAssertNoThrow(try EngineRequest.parse(parseJSON(stages: [try drctStage(), try drctStage(["mix": m])]))) }
    }

    func testPerStageValidationNamesTheStage() throws {
        expectBad(parseJSON(stages: [try drctStage(), try drctStage(["scale": 3])]), contains: "stages[2]: scale 3 is not supported by drct")
        expectBad(parseJSON(stages: [try drctStage(), try drctStage(["model": "esrgan"])]), contains: "stages[2]: unknown model")
        var gone = try drctStage(); gone["weights"] = ["model": dir.appendingPathComponent("nope").path]
        expectBad(parseJSON(stages: [try drctStage(), gone]), contains: "stages[2]", code: "missing_weights")
        expectBad(parseJSON(stages: [try drctStage()]) { $0["keepStages"] = "relative/dir" }, contains: "keepStages")
    }

    // MARK: - Plan and output size

    func testPlanSizesOfChains() throws {
        // x4 then x1
        var plan = try request([stage("vosr", 4, seed: 1), stage("seedvr2", 1, seed: 2)]).plan(sourceWidth: 16, sourceHeight: 16)
        XCTAssertEqual([plan.width, plan.height], [64, 64])
        XCTAssertEqual(plan.stages.map(\.width), [64, 64])
        XCTAssertEqual(plan.stages.map(\.tiles), [1, 1])
        // x2 then x2 on a non-square picture
        plan = try request([stage("vosr", 2, seed: 1), stage("vosr", 2, seed: 2)]).plan(sourceWidth: 30, sourceHeight: 20)
        XCTAssertEqual([plan.width, plan.height], [120, 80])
        XCTAssertEqual(plan.stages.map(\.inputWidth), [30, 60])
        // region applies to stage 1 only: 8 x 4 region, x2 then x2 -> 32 x 16
        plan = try request([stage("drct", 2), stage("drct", 2)], region: EngineRequest.Region(x: 4, y: 4, w: 8, h: 4)).plan(sourceWidth: 16, sourceHeight: 16)
        XCTAssertEqual([plan.width, plan.height], [32, 16])
        XCTAssertEqual(plan.stages.map(\.inputWidth), [8, 16])
        XCTAssertEqual(plan.totalTiles, plan.stages.map(\.tiles).reduce(0, +))
        // hone x4 then drct x2 (tile counts come from each model's own plan, in its own tile space)
        plan = try request([stage("hone", 4), stage("drct", 2)]).plan(sourceWidth: 16, sourceHeight: 16)
        XCTAssertEqual([plan.width, plan.height], [128, 128])
    }

    func testChainOutputFilesHaveTheExactSize() throws {
        let cases: [(name: String, stages: [EngineRequest.Stage], region: EngineRequest.Region?, w: Int, h: Int)] = [
            ("x4x1", [stage("vosr", 4, seed: 1), stage("seedvr2", 1, seed: 2)], nil, 64, 64),
            ("x2x2", [stage("vosr", 2, seed: 1), stage("vosr", 2, seed: 2)], nil, 64, 64),
            ("region", [stage("drct", 2), stage("drct", 2)], EngineRequest.Region(x: 4, y: 4, w: 8, h: 4), 32, 16),
            ("regionclamped", [stage("drct", 2), stage("drct", 4)], EngineRequest.Region(x: 12, y: 0, w: 20, h: 16), 32, 128),
        ]
        for c in cases {
            let runner = FakeStageRunner(values: [20000, 30000])
            let r = request(c.stages, region: c.region, name: "\(c.name).tif")
            let result = try run(r, runner)
            let out = try pixels(URL(fileURLWithPath: r.output))
            XCTAssertEqual([out.w, out.h], [c.w, c.h], c.name)
            XCTAssertEqual([result.width, result.height], [c.w, c.h], c.name)
            // the region is cropped by stage 1 only; the later stages read the whole previous output
            XCTAssertEqual(runner.calls.map(\.hasRegion), [c.region != nil] + Array(repeating: false, count: c.stages.count - 1), c.name)
        }
    }

    // MARK: - Mix arithmetic

    func testMixArithmetic() throws {
        let a: Double = 20000, b: Double = 50000
        for (scale2, label) in [(1, "same size"), (2, "resized")] {
            for (mix, expected) in [(1.0, b), (0.0, a), (0.6, 0.6 * b + 0.4 * a), (0.25, 0.25 * b + 0.75 * a)] {
                let runner = FakeStageRunner(values: [UInt16(a), UInt16(b)])
                let r = request([stage("vosr", 1, seed: 1), stage("vosr", scale2, seed: 2, mix: mix)], name: "mix-\(scale2)-\(mix).tif")
                try run(r, runner)
                let out = try pixels(URL(fileURLWithPath: r.output))
                XCTAssertEqual(out.w, 16 * scale2)
                assertAll(out.px, near: expected, "\(label) mix \(mix)")
            }
        }
    }

    func testMixedOutputFeedsTheNextStage() throws {
        // out_2 = 0.5 * 40000 + 0.5 * 10000 = 25000 feeds stage 3 (mix 0.5 with 50000) -> 37500
        let runner = FakeStageRunner(values: [10000, 40000, 50000])
        let r = request([stage("vosr", 1, seed: 1), stage("vosr", 1, seed: 2, mix: 0.5), stage("vosr", 1, seed: 3, mix: 0.5)])
        try run(r, runner)
        assertAll(try pixels(URL(fileURLWithPath: r.output)).px, near: 37500)
    }

    func testMixResizeIsTheHoneAntialiasedResize() throws {
        // a ramp, x1 stage 1 then a x2 stage 2 with mix 0: out = the previous picture resized by HoneFrame.resizeToTarget
        var ramp = [UInt16](repeating: 0, count: 16 * 16 * 3)
        for i in ramp.indices { ramp[i] = UInt16((i / 3 % 16) * 4000) }
        try ImageFile.write(rgb48: ramp.withUnsafeBufferPointer { Data(buffer: $0) }, width: 16, height: 16,
                            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, format: .tiff16, to: source)
        final class Passthrough: ImageRunning, @unchecked Sendable {
            var isLoaded: Bool { false }
            func componentsToLoad(for r: ModelRequest) -> [String] { [] }
            func unload() {}
            func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                        progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
                if r.scale == 1 { return StageRender(image: input, peakGB: 0) }      // x1: the picture as it is
                let w = input.width * r.scale, h = input.height * r.scale
                return StageRender(image: StageImage(width: w, height: h, rgb48: Data(count: w * h * 6)), peakGB: 0)
            }
        }
        let r = request([stage("vosr", 1, seed: 1), stage("vosr", 2, seed: 2, mix: 0)])
        try run(r, Passthrough())
        let out = try pixels(URL(fileURLWithPath: r.output))
        XCTAssertEqual(out.w, 32)
        let unit = MLXArray(ramp, [16, 16, 3]).asType(.float32) / 65535.0
        let expected = MediaIO.rgb48Data(HoneFrame.resizeToTarget(unit, width: 16, height: 16, tw: 32, th: 32))
            .withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        XCTAssertEqual(out.px.count, expected.count)
        let worst = zip(out.px, expected).map { abs(Int($0) - Int($1)) }.max() ?? .max
        XCTAssertLessThanOrEqual(worst, 1, "mix 0 = exactly the Hone stage's resize of the previous output")
        XCTAssertGreaterThan(Set(out.px).count, 8, "a real ramp, not a constant")
    }

    // MARK: - keepStages and cleanup

    func testKeepStagesWritesSixteenBitTiffsOfEveryIntermediate() throws {
        let keep = dir.appendingPathComponent("kept/deeper")
        let runner = FakeStageRunner(values: [10000, 40000, 30000])
        let r = request([stage("vosr", 2, seed: 1), stage("vosr", 1, seed: 2, mix: 0.5), stage("vosr", 2, seed: 3)], keep: keep)
        let result = try run(r, runner)
        XCTAssertEqual(result.stageOutputs, [keep.appendingPathComponent("stage-1.tif").path, keep.appendingPathComponent("stage-2.tif").path])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: keep.path).sorted(), ["stage-1.tif", "stage-2.tif"],
                       "stage-<k> for k = 1 ... n-1 only, no stage-3, no temp files")
        let s1 = try pixels(keep.appendingPathComponent("stage-1.tif"))
        let s2 = try pixels(keep.appendingPathComponent("stage-2.tif"))
        XCTAssertEqual([s1.bits, s2.bits], [16, 16])
        XCTAssertEqual([s1.w, s2.w], [32, 32])
        assertAll(s1.px, near: 10000)
        assertAll(s2.px, near: 25000, "stage 2 holds out_2 (the mix), not the raw stage output")
        assertAll(try pixels(URL(fileURLWithPath: r.output)).px, near: 30000)
        XCTAssertEqual(try pixels(URL(fileURLWithPath: r.output)).w, 64)
    }

    func testNoKeepStagesMeansNoIntermediateFiles() throws {
        let runner = FakeStageRunner(values: [10000, 40000])
        let r = request([stage("vosr", 2, seed: 1), stage("vosr", 1, seed: 2, mix: 0.5)])
        let result = try run(r, runner)
        XCTAssertTrue(result.stageOutputs.isEmpty)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted(), ["out.tif", "source.tif"],
                       "only the output next to the source; no .part, no temp picture")
    }

    func testCancelRemovesEverything() throws {
        let keep = dir.appendingPathComponent("kept")
        let token = CancelToken()
        let runner = FakeStageRunner(values: [10000, 40000, 30000])
        runner.cancelToken = token; runner.cancelAtCall = 2        // stage 3 is cancelled, stages 1 and 2 already wrote their files
        let r = request([stage("vosr", 2, seed: 1), stage("vosr", 1, seed: 2, mix: 0.5), stage("vosr", 2, seed: 3)], keep: keep)
        XCTAssertThrowsError(try run(r, runner, cancel: token)) { XCTAssertTrue(($0 as? EngineError)?.isCancelled == true, "\($0)") }
        XCTAssertEqual(runner.calls.count, 3)
        XCTAssertFalse(FileManager.default.fileExists(atPath: r.output))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: keep.path), [], "kept stage files of a cancelled run are removed")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted(), ["kept", "source.tif"])
    }

    func testErrorRemovesEverything() throws {
        let keep = dir.appendingPathComponent("kept")
        let runner = FakeStageRunner(values: [10000, 40000, 30000])
        runner.failAtCall = 2
        let r = request([stage("vosr", 2, seed: 1), stage("vosr", 1, seed: 2), stage("vosr", 2, seed: 3)], keep: keep)
        XCTAssertThrowsError(try run(r, runner)) { XCTAssertTrue("\($0)".contains("fake failure in call 2")) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: r.output))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: keep.path), [])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted(), ["kept", "source.tif"])
    }

    func testAStageWithTheWrongSizeIsAnInternalError() throws {
        final class Wrong: ImageRunning, @unchecked Sendable {
            var isLoaded: Bool { false }
            func componentsToLoad(for r: ModelRequest) -> [String] { [] }
            func unload() {}
            func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                        progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
                StageRender(image: StageImage(width: 3, height: 3, rgb48: Data(count: 54)), peakGB: 0)
            }
        }
        let r = request([stage("vosr", 2, seed: 1)])
        XCTAssertThrowsError(try run(r, Wrong())) { XCTAssertTrue("\($0)".contains("expected 32x32")) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: r.output))
    }

    // MARK: - Events through the server (the code `--run` and `--serve` share)

    private func serve(_ stages: [[String: Any]], router: ModelRouter, id: String = "j", keep: URL? = nil) throws -> (events: [[String: Any]], output: String) {
        let out = dir.appendingPathComponent("served.png").path
        var req: [String: Any] = ["input": source.path, "output": out, "format": "png", "stages": stages]
        if let keep { req["keepStages"] = keep.path }
        let input = ScriptedInput(), lines = LineCollector()
        let server = EngineServer(input: input, output: lines, runner: router,
                                  config: EngineServer.Config(idleExitSeconds: 900, parentGone: { false }, exitAfterFirstTerminal: true))
        server.logger = { _ in }
        let cmd = try JSONSerialization.data(withJSONObject: ["cmd": "run", "id": id, "request": req])
        input.push(String(decoding: cmd, as: UTF8.self))
        XCTAssertEqual(server.run(), 0)
        return (lines.events, out)
    }

    func testServerEventsOfAFourStageChain() throws {
        let w = dir.appendingPathComponent("w")
        let drct = try ModelTestSupport.drctJSON(w), vosr = try ModelTestSupport.vosrJSON(w)
        let hone = try ModelTestSupport.writeFiles(w, [("model", 8), ("wdn", 8)])
        let sv = try ModelTestSupport.writeFiles(w, [("dit", 8), ("vae", 8), ("textPos", 8)])
        let fakes = ["vosr": FakeStageRunner(values: [10000]), "seedvr2": FakeStageRunner(values: [20000]),
                     "drct": FakeStageRunner(values: [30000]), "hone": FakeStageRunner(values: [40000])]
        fakes["hone"]!.estimates = ["noise": 0.1, "details": 0.2, "sharpen": 0.3]
        let router = ModelRouter(runners: fakes)
        let keep = dir.appendingPathComponent("keep")
        let stages: [[String: Any]] = [
            ["model": "vosr", "scale": 2, "seed": 5, "weights": vosr],
            ["model": "seedvr2", "scale": 2, "seed": 6, "mix": 0.5,
             "weights": ["dit": sv["dit"]!, "vae": sv["vae"]!, "textPos": sv["textPos"]!, "bits": 8, "groupSize": 64]],
            ["model": "drct", "scale": 2, "seed": 7, "weights": drct],
            ["model": "hone", "scale": 1, "mix": 0.25, "weights": ["model": hone["model"]!, "wdn": hone["wdn"]!]],
        ]
        let (events, output) = try serve(stages, router: router, keep: keep)
        let names = events.compactMap { $0["event"] as? String }
        XCTAssertEqual(names.first, "ready")
        XCTAssertEqual(names[1], "started")
        XCTAssertEqual(names.last, "done")
        XCTAssertEqual(names.filter { ["done", "error", "cancelled"].contains($0) }.count, 1)

        let started = events[1]
        XCTAssertEqual(started["stages"] as? Int, 4)
        XCTAssertEqual([started["width"] as? Int, started["height"] as? Int], [128, 128], "16 x (2 x 2 x 2 x 1)")
        XCTAssertEqual((started["stageTiles"] as? [Int])?.count, 4)
        XCTAssertEqual(started["tiles"] as? Int, (started["stageTiles"] as? [Int])?.reduce(0, +))

        // `stage` is 1-based, never goes back, and a stage's `loading` precedes that stage's first progress
        let staged = events.filter { ["loading", "progress"].contains($0["event"] as? String ?? "") }
        let stageNumbers = staged.compactMap { $0["stage"] as? Int }
        XCTAssertEqual(stageNumbers.count, staged.count, "every loading / progress carries stage")
        XCTAssertEqual(stageNumbers, stageNumbers.sorted())
        XCTAssertEqual(Set(stageNumbers), [1, 2, 3, 4])
        for k in 1...4 {
            let ofStage = staged.filter { $0["stage"] as? Int == k }
            XCTAssertEqual(ofStage.first?["event"] as? String, "loading", "stage \(k): a cold runner reports loading first")
            let progress = ofStage.filter { $0["event"] as? String == "progress" }
            XCTAssertEqual(progress.compactMap { $0["tile"] as? Int }, [1, 2], "per-stage tile counters")
            XCTAssertEqual(progress.compactMap { $0["tiles"] as? Int }, [2, 2])
        }
        // one model resident: every stage switched the model
        XCTAssertEqual(router.switchLog, ["vosr->seedvr2", "seedvr2->drct", "drct->hone"])

        let done = try XCTUnwrap(events.last)
        XCTAssertEqual(done["output"] as? String, output)
        XCTAssertEqual(done["width"] as? Int, 128)
        let seeds = try XCTUnwrap(done["seeds"] as? [Any])
        XCTAssertEqual(seeds.count, 4)
        XCTAssertEqual(seeds[0] as? Int, 5)
        XCTAssertEqual(seeds[1] as? Int, 6)
        XCTAssertTrue(seeds[2] is NSNull, "drct has no seed")
        XCTAssertTrue(seeds[3] is NSNull, "hone has no seed")
        XCTAssertNil(done["seed"], "seeds replaces seed")
        XCTAssertEqual(done["stageOutputs"] as? [String], [1, 2, 3].map { keep.appendingPathComponent("stage-\($0).tif").path })
        XCTAssertEqual(done["estimates"] as? [String: Double], ["noise": 0.1, "details": 0.2, "sharpen": 0.3])
        let se = try XCTUnwrap(done["stageEstimates"] as? [Any])
        XCTAssertEqual(se.count, 4)
        XCTAssertTrue(se[0] is NSNull)
        XCTAssertNotNil(se[3] as? [String: Double])
        let outPx = try pixels(URL(fileURLWithPath: output))
        XCTAssertEqual([outPx.w, outPx.h], [128, 128])
    }

    func testServerCancelAndErrorEventsLeaveNothingBehind() throws {
        let w = dir.appendingPathComponent("w")
        let drct = try ModelTestSupport.drctJSON(w)
        for behaviour in ["cancel", "error"] {
            let fake = FakeStageRunner(values: [10000, 20000, 30000])
            if behaviour == "error" { fake.failAtCall = 1 }
            let keep = dir.appendingPathComponent("keep-\(behaviour)")
            let stage: [String: Any] = ["model": "drct", "scale": 2, "weights": drct]
            let stages: [[String: Any]] = [stage, stage, stage]
            let input = ScriptedInput(), lines = LineCollector()
            let router = ModelRouter(runners: ["drct": fake])
            let server = EngineServer(input: input, output: lines, runner: router,
                                      config: EngineServer.Config(idleExitSeconds: 900, parentGone: { false }, exitAfterFirstTerminal: true))
            server.logger = { _ in }
            let out = dir.appendingPathComponent("\(behaviour).png").path
            let req: [String: Any] = ["input": source.path, "output": out, "format": "png", "keepStages": keep.path, "stages": stages]
            input.push(String(decoding: try JSONSerialization.data(withJSONObject: ["cmd": "run", "id": "j", "request": req]), as: UTF8.self))
            if behaviour == "cancel" {
                // the cancel command of the protocol, as soon as stage 2 reports progress (stage 2 then waits for it)
                Thread {
                    _ = lines.waitFor({ $0.contains { ($0["event"] as? String) == "progress" && ($0["stage"] as? Int) == 2 } })
                    input.push(#"{"cmd":"cancel","id":"j"}"#)
                }.start()
                fake.slowCall = 1
            }
            XCTAssertEqual(server.run(), 0)
            let terminal = lines.events.last?["event"] as? String
            XCTAssertEqual(terminal, behaviour == "cancel" ? "cancelled" : "error", behaviour)
            XCTAssertFalse(FileManager.default.fileExists(atPath: out))
            XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part"))
            XCTAssertEqual((try? FileManager.default.contentsOfDirectory(atPath: keep.path)) ?? [], [], "\(behaviour): no stage file left")
            XCTAssertFalse(lines.events.contains { ($0["event"] as? String) == "done" })
        }
    }
}
