import Foundation
import ImageStages
import Imaging
import SeedVR2MLX
import MLXTestSupport
import XCTest

/// DRCT-L runner on the converted fp16 folder (`$QUANTUM_DEV_DATA/QIU/models/drct-l`, made by `qvu-engine convert drct`).
final class DRCTRunnerGPUTests: MLXTestCase {
    static let runner = DRCTImageRunner()
    var dir: URL!
    var input: URL!

    override class func tearDown() { runner.unload(); super.tearDown() }

    override func setUpWithError() throws {
        try XCTSkipUnless(ModelTestSupport.drctPresent,
                          "converted DRCT folder absent: \(ModelTestSupport.drctFolder.path) (qvu-engine convert drct …)")
        dir = try ModelTestSupport.makeTempDir("drct", self)
        input = dir.appendingPathComponent("in.png")
        try ModelTestSupport.writeCompassCrop(to: input, w: 96, h: 72)
    }

    private func run(_ r: EngineRequest, cancel: CancelToken = CancelToken(),
                     progress: @escaping @Sendable (RunProgress) throws -> Void = { _ in }) throws -> RunResult {
        try r.validate()
        return try Self.runner.run(r, cancel: cancel, progress: progress)
    }

    func testTiledEqualsUntiledAwayFromSeams() throws {
        let full = dir.appendingPathComponent("full.tiff"), tiled = dir.appendingPathComponent("tiled.tiff")
        let rf = ModelTestSupport.request(model: "drct", input: input, output: full, format: "tiff16", scale: 4, weights: ModelTestSupport.drctWeights)
        let rt = ModelTestSupport.request(model: "drct", input: input, output: tiled, format: "tiff16", scale: 4, tileSize: 128, weights: ModelTestSupport.drctWeights)
        let plan = try rt.tilePlan(sourceWidth: 96, sourceHeight: 72)
        XCTAssertGreaterThanOrEqual(plan.count, 4)
        XCTAssertEqual(try rf.tilePlan(sourceWidth: 96, sourceHeight: 72).count, 1)
        let a = try run(rf)
        let tileCounter = TileCounter()
        let b = try run(rt) { p in tileCounter.note(p) }
        XCTAssertEqual(a.width, 384); XCTAssertEqual(a.height, 288)
        XCTAssertEqual(b.width, 384); XCTAssertEqual(b.height, 288)
        XCTAssertEqual(tileCounter.tiles, plan.count)
        XCTAssertEqual(tileCounter.phases, ["model"])

        let pa = try ModelTestSupport.pixels(full), pb = try ModelTestSupport.pixels(tiled)
        XCTAssertEqual(pa.w, 384); XCTAssertEqual(pb.h, 288)
        // seam bands: within 16 output px of an interior tile edge
        let band = 16
        var xs = Set<Int>(), ys = Set<Int>()
        for t in plan {
            if t.x > 0 { xs.insert(t.x) }; if t.x + t.w < 384 { xs.insert(t.x + t.w) }
            if t.y > 0 { ys.insert(t.y) }; if t.y + t.h < 288 { ys.insert(t.y + t.h) }
        }
        func nearSeam(_ x: Int, _ y: Int) -> Bool {
            xs.contains { abs(x - $0) <= band } || ys.contains { abs(y - $0) <= band }
        }
        var maxAway: Float = 0, maxSeam: Float = 0, sumAway: Double = 0, nAway = 0, nSeam = 0
        for y in 0..<288 { for x in 0..<384 { for c in 0..<3 {
            let i = (y * 384 + x) * 3 + c
            let d = abs(Float(pa.px[i]) - Float(pb.px[i])) / 257.0     // units of 1/255
            if nearSeam(x, y) { maxSeam = max(maxSeam, d); nSeam += 1 } else { maxAway = max(maxAway, d); sumAway += Double(d); nAway += 1 }
        } } }
        print("DRCT tiled vs untiled: tiles \(plan.count) maxAbs away \(maxAway)/255 (n=\(nAway), mean \(sumAway / Double(max(nAway, 1)))), at seams \(maxSeam)/255 (n=\(nSeam))")
        XCTAssertGreaterThan(nAway, 0)
        XCTAssertLessThanOrEqual(maxAway, 2.0, "away from seams")
        XCTAssertLessThanOrEqual(maxSeam, 4.0, "at seams")
    }

    func testX2IsBoxDownscaleOfX4() throws {
        let o4 = dir.appendingPathComponent("x4.tiff"), o2 = dir.appendingPathComponent("x2.tiff")
        _ = try run(ModelTestSupport.request(model: "drct", input: input, output: o4, format: "tiff16", scale: 4, weights: ModelTestSupport.drctWeights))
        let r2 = try run(ModelTestSupport.request(model: "drct", input: input, output: o2, format: "tiff16", scale: 2, seed: 99, colourFix: false, weights: ModelTestSupport.drctWeights))
        XCTAssertEqual(r2.width, 192); XCTAssertEqual(r2.height, 144)
        let p4 = try ModelTestSupport.pixels(o4), p2 = try ModelTestSupport.pixels(o2)
        XCTAssertEqual(p2.w, 192); XCTAssertEqual(p2.h, 144)
        var maxDiff: Double = 0
        for y in 0..<144 { for x in 0..<192 { for c in 0..<3 {
            var s = 0.0
            for dy in 0..<2 { for dx in 0..<2 { s += Double(p4.px[((2 * y + dy) * 384 + 2 * x + dx) * 3 + c]) } }
            maxDiff = max(maxDiff, abs(s / 4 - Double(p2.px[(y * 192 + x) * 3 + c])))
        } } }
        print("DRCT x2 vs box(x4): max diff \(maxDiff) (16-bit units)")
        XCTAssertLessThanOrEqual(maxDiff, 1.0, "box average differs by more than one 16-bit quantisation step")
    }

    /// Region = origin-anchored 80x64 source window of the 96x72 input: output is region x4 = 320x256. The region's right/bottom
    /// edges cut the image (the network has no context beyond them, unlike the whole-image run), so only pixels farther than the
    /// 128 output px (32 source px) context margin from those edges are compared with the whole-image result.
    func testRegionCrop() throws {
        let full = dir.appendingPathComponent("full.tiff"), reg = dir.appendingPathComponent("region.tiff")
        _ = try run(ModelTestSupport.request(model: "drct", input: input, output: full, format: "tiff16", scale: 4, weights: ModelTestSupport.drctWeights))
        let region = EngineRequest.Region(x: 0, y: 0, w: 80, h: 64)
        let r = try run(ModelTestSupport.request(model: "drct", input: input, output: reg, format: "tiff16", scale: 4, region: region, weights: ModelTestSupport.drctWeights))
        XCTAssertEqual(r.width, 320); XCTAssertEqual(r.height, 256)
        let pf = try ModelTestSupport.pixels(full), pr = try ModelTestSupport.pixels(reg)
        XCTAssertEqual(pr.w, 320); XCTAssertEqual(pr.h, 256)
        var mx: Float = 0, sum = 0.0, n = 0
        for y in 0..<(256 - 128) { for x in 0..<(320 - 128) { for c in 0..<3 {
            let d = abs(Float(pr.px[(y * 320 + x) * 3 + c]) - Float(pf.px[(y * 384 + x) * 3 + c])) / 257
            mx = max(mx, d); sum += Double(d); n += 1
        } } }
        print("DRCT region vs whole-image result (interior \(320 - 128)x\(256 - 128)): max \(mx)/255, mean \(sum / Double(n))/255")
        XCTAssertLessThanOrEqual(mx, 2.0)
        // a region that does not intersect the image is an error; a region past the edge is clamped
        let clamped = try run(ModelTestSupport.request(model: "drct", input: input, output: dir.appendingPathComponent("c.png"), scale: 2,
                                                       region: .init(x: 64, y: 48, w: 100, h: 100), weights: ModelTestSupport.drctWeights))
        XCTAssertEqual(clamped.width, 64); XCTAssertEqual(clamped.height, 48)
        XCTAssertThrowsError(try run(ModelTestSupport.request(model: "drct", input: input, output: dir.appendingPathComponent("d.png"), scale: 2,
                                                              region: .init(x: 500, y: 0, w: 10, h: 10), weights: ModelTestSupport.drctWeights)))
    }

    func testOutputFormatsAndCancel() throws {
        // cancel at the first progress of a multi-tile run -> cancelled, nothing written
        let out = dir.appendingPathComponent("cancelled.png")
        let token = CancelToken()
        let r = ModelTestSupport.request(model: "drct", input: input, output: out, scale: 4, tileSize: 128, weights: ModelTestSupport.drctWeights)
        XCTAssertThrowsError(try run(r, cancel: token) { _ in token.cancel() }) { e in
            XCTAssertTrue((e as? EngineError)?.isCancelled == true, "\(e)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".part"))
        // a single-tile run cancelled mid-run also writes nothing
        let token2 = CancelToken()
        let r2 = ModelTestSupport.request(model: "drct", input: input, output: out, scale: 2, weights: ModelTestSupport.drctWeights)
        XCTAssertThrowsError(try run(r2, cancel: token2) { _ in token2.cancel() })
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".part"))
        // jpeg output is written at the right size
        let jpg = dir.appendingPathComponent("o.jpg")
        let rj = try run(ModelTestSupport.request(model: "drct", input: input, output: jpg, format: "jpeg", scale: 2, weights: ModelTestSupport.drctWeights))
        XCTAssertEqual(rj.width, 192)
        XCTAssertEqual(try ModelTestSupport.pixels(jpg).h, 144)
    }
}

final class TileCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var seen = Set<Int>(), ph = Set<String>(), total = 0
    func note(_ p: RunProgress) { lock.lock(); seen.insert(p.tile); ph.insert(p.phase); total = p.tiles; lock.unlock() }
    var tiles: Int { lock.lock(); defer { lock.unlock() }; return total }
    var phases: [String] { lock.lock(); defer { lock.unlock() }; return ph.sorted() }
    var distinctTiles: Int { lock.lock(); defer { lock.unlock() }; return seen.count }
}

final class ConverterTests: MLXTestCase {
    /// Two DRCT conversions of the official file are byte-identical; `qiu-model.json` sizes match the files.
    func testDRCTConversionDeterministicAndManifestSizes() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: ModelTestSupport.drctSource.path), "official DRCT weights absent")
        let dir = try ModelTestSupport.makeTempDir("convert", self)
        let outs = [dir.appendingPathComponent("a"), dir.appendingPathComponent("b")]
        for o in outs {
            let lines = LineCollector()
            let code = EngineConvert.run(arguments: ["drct", ModelTestSupport.drctSource.path, o.path], output: lines)
            XCTAssertEqual(code, 0)
            let ev = lines.events
            XCTAssertEqual(ev.first?["event"] as? String, "convert")
            XCTAssertEqual(ev.last?["event"] as? String, "converted")
            let fractions = ev.filter { ($0["event"] as? String) == "convert" }.compactMap { $0["fraction"] as? Double }
            XCTAssertEqual(fractions, fractions.sorted())
            XCTAssertEqual(fractions.last, 1.0)
            XCTAssertFalse(FileManager.default.fileExists(atPath: o.path + ".part"))
        }
        let names = try FileManager.default.contentsOfDirectory(atPath: outs[0].path).sorted()
        XCTAssertEqual(names, ["model.safetensors", "qiu-model.json"])
        for n in names {
            XCTAssertEqual(try Data(contentsOf: outs[0].appendingPathComponent(n)), try Data(contentsOf: outs[1].appendingPathComponent(n)), n)
        }
        let m = try JSONSerialization.jsonObject(with: Data(contentsOf: outs[0].appendingPathComponent("qiu-model.json"))) as! [String: Any]
        XCTAssertEqual(m["model"] as? String, "drct-l")
        let src = m["source"] as! [String: Any]
        XCTAssertEqual(src["repo"] as? String, "Phips/4xNomos2_hq_drct-l")
        XCTAssertEqual(src["revision"] as? String, "b2a537e13edc4c1108506df04ee0807ffc927d74")
        for f in m["files"] as! [[String: Any]] {
            let size = try FileManager.default.attributesOfItem(atPath: outs[0].appendingPathComponent(f["path"] as! String).path)[.size] as! Int
            XCTAssertEqual(f["bytes"] as? Int, size)
        }
        // an existing destination is an error event, exit 1
        let again = LineCollector()
        XCTAssertEqual(EngineConvert.run(arguments: ["drct", ModelTestSupport.drctSource.path, outs[0].path], output: again), 1)
        XCTAssertEqual(again.events.last?["event"] as? String, "error")
        XCTAssertEqual(EngineConvert.run(arguments: ["nope", "a", "b"], output: LineCollector()), 2)
    }
}

/// VOSR runner on the converted fp16 folder.
final class VOSRRunnerGPUTests: MLXTestCase {
    static let runner = VOSRImageRunner()
    var dir: URL!
    var input: URL!

    override class func tearDown() { runner.unload(); super.tearDown() }

    override func setUpWithError() throws {
        try XCTSkipUnless(ModelTestSupport.vosrPresent,
                          "converted VOSR folder absent: \(ModelTestSupport.vosrFolder.path)")
        dir = try ModelTestSupport.makeTempDir("vosr", self)
        input = dir.appendingPathComponent("in.png")
        try ModelTestSupport.writeCompassCrop(to: input, w: 96, h: 64)
    }

    private func run(_ r: EngineRequest, cancel: CancelToken = CancelToken(),
                     progress: @escaping @Sendable (RunProgress) throws -> Void = { _ in }) throws -> RunResult {
        try r.validate()
        return try Self.runner.run(r, cancel: cancel, progress: progress)
    }

    func testX2FiniteInRangeAndSeedDeterministic() throws {
        let o1 = dir.appendingPathComponent("a.tiff"), o2 = dir.appendingPathComponent("b.tiff")
        let seen = PhaseRecorder()
        let r = try run(ModelTestSupport.request(model: "vosr", input: input, output: o1, format: "tiff16", scale: 2, seed: 7, colourFix: true, weights: ModelTestSupport.vosrWeights)) { seen.note($0) }
        XCTAssertEqual(r.width, 192); XCTAssertEqual(r.height, 128)
        XCTAssertEqual(seen.phases, ["decode", "dino", "dit", "encode"])
        XCTAssertEqual(seen.maxTiles, 1)
        XCTAssertTrue(seen.fractionsMonotonic)
        let a = try ModelTestSupport.pixels(o1)
        XCTAssertEqual(a.w, 192); XCTAssertEqual(a.h, 128)
        // rgb48 values are 16-bit by construction (in [0,1] after the writer's clamp); check the image is real:
        // not constant, and its channel means are close to those of a plain 2x enlargement of the input
        let src = try ModelTestSupport.pixels(input)
        func mean(_ p: [UInt16], _ c: Int) -> Double { stride(from: c, to: p.count, by: 3).reduce(0.0) { $0 + Double(p[$1]) } / Double(p.count / 3) / 65535 }
        for c in 0..<3 {
            XCTAssertEqual(mean(a.px, c), mean(src.px, c), accuracy: 0.05, "channel \(c) mean")
        }
        XCTAssertGreaterThan(Set(a.px).count, 100)   // wavelet-fixed output is on the 8-bit grid
        let nonFinite = a.px.filter { $0 == 0 }.count
        XCTAssertLessThan(Double(nonFinite) / Double(a.px.count), 0.2, "suspiciously many zero values (NaN -> 0)")
        _ = try run(ModelTestSupport.request(model: "vosr", input: input, output: o2, format: "tiff16", scale: 2, seed: 7, colourFix: true, weights: ModelTestSupport.vosrWeights))
        XCTAssertEqual(try ModelTestSupport.pixels(o2).px, a.px, "same seed -> same output")
    }

    func testCancelAtFirstProgressWritesNothing() throws {
        let out = dir.appendingPathComponent("c.png")
        let token = CancelToken()
        let r = ModelTestSupport.request(model: "vosr", input: input, output: out, scale: 2, seed: 3, weights: ModelTestSupport.vosrWeights)
        XCTAssertThrowsError(try run(r, cancel: token) { _ in token.cancel() }) { e in
            XCTAssertTrue((e as? EngineError)?.isCancelled == true, "\(e)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path + ".part"))
    }

    func testScale1AndTiledPlan() throws {
        // scale 1 keeps the size; a forced 256 tile on a 192x128 output gives >1 output tiles that blend into one image
        let o = dir.appendingPathComponent("s1.png")
        let r1 = try run(ModelTestSupport.request(model: "vosr", input: input, output: o, scale: 1, seed: 1, weights: ModelTestSupport.vosrWeights))
        XCTAssertEqual(r1.width, 96); XCTAssertEqual(r1.height, 64)
        let ot = dir.appendingPathComponent("tiled.png")
        let rq = ModelTestSupport.request(model: "vosr", input: input, output: ot, scale: 2, seed: 1, tileSize: 192, weights: ModelTestSupport.vosrWeights)
        let n = try rq.tilePlan(sourceWidth: 96, sourceHeight: 64).count
        XCTAssertEqual(n, 1)   // 192x128 fits one 192 tile
        let rq2 = ModelTestSupport.request(model: "vosr", input: input, output: ot, scale: 2, seed: 1, tileSize: 160, weights: ModelTestSupport.vosrWeights)
        let n2 = try rq2.tilePlan(sourceWidth: 96, sourceHeight: 64).count
        XCTAssertGreaterThan(n2, 1)
        let rt = try run(rq2)
        XCTAssertEqual(rt.width, 192); XCTAssertEqual(rt.height, 128)
    }
}

final class PhaseRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var ph = Set<String>(), tiles = 0, last = -1.0, mono = true
    func note(_ p: RunProgress) {
        lock.lock(); ph.insert(p.phase); tiles = max(tiles, p.tiles)
        if p.fraction + 1e-9 < last { mono = false }; last = p.fraction; lock.unlock()
    }
    var phases: [String] { lock.lock(); defer { lock.unlock() }; return ph.sorted() }
    var maxTiles: Int { lock.lock(); defer { lock.unlock() }; return tiles }
    var fractionsMonotonic: Bool { lock.lock(); defer { lock.unlock() }; return mono }
}
