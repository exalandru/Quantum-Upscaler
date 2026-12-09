import Foundation
import ImageStages
import SeedVR2MLX
import MLXTestSupport
import XCTest

/// Request validation for drct/vosr (scales, seed, folder checks) and the router's one-resident-model rule. No GPU.
final class ModelValidationTests: MLXTestCase {
    private var dir: URL!
    private var input = ""
    private var drctW: [String: Any] = [:]
    private var vosrW: [String: Any] = [:]

    override func setUpWithError() throws {
        dir = try ModelTestSupport.makeTempDir("validation", self)
        input = dir.appendingPathComponent("in.png").path
        try ModelTestSupport.writeTinyPNG(URL(fileURLWithPath: input))
        drctW = try ModelTestSupport.drctJSON(dir.appendingPathComponent("drct-l"))
        vosrW = try ModelTestSupport.vosrJSON(dir.appendingPathComponent("vosr-2.0"))
    }

    private func json(_ model: String, weights: [String: Any], scale: Int, seed: Int? = 5, _ mutate: (inout [String: Any]) -> Void = { _ in }) -> Data {
        var o: [String: Any] = ["model": model, "input": input, "output": dir.appendingPathComponent("o.png").path,
                                "format": "png", "scale": scale, "weights": weights]
        if let seed { o["seed"] = seed }
        mutate(&o)
        return ModelTestSupport.chainData(o)
    }

    private func code(_ data: Data) -> String? {
        do { _ = try EngineRequest.parse(data); return nil } catch let e as EngineRequestError { return e.code } catch { return "other" }
    }

    func testDRCTScalesAndSeed() throws {
        XCTAssertNil(code(json("drct", weights: drctW, scale: 4, seed: nil)))   // drct ignores the seed
        XCTAssertNil(code(json("drct", weights: drctW, scale: 2, seed: 7)))
        XCTAssertEqual(code(json("drct", weights: drctW, scale: 1)), "bad_request")
        XCTAssertEqual(code(json("drct", weights: drctW, scale: 3)), "bad_request")
        let r = try ModelTestSupport.parseFlat(json("drct", weights: drctW, scale: 4, seed: nil))
        XCTAssertEqual(r.weights.model, drctW["model"] as? String)
        XCTAssertNil(r.weights.dit)
    }

    func testVOSRScalesAndSeed() {
        for s in [1, 2, 4] { XCTAssertNil(code(json("vosr", weights: vosrW, scale: s)), "scale \(s)") }
        XCTAssertEqual(code(json("vosr", weights: vosrW, scale: 3)), "bad_request")
        XCTAssertEqual(code(json("vosr", weights: vosrW, scale: 2, seed: nil)), "bad_request")   // seed required
    }

    func testSeedVR2StillNeedsSeedAndDitVaeTextPos() {
        let o = dir.appendingPathComponent("o.png").path
        let body: [String: Any] = ["model": "seedvr2", "input": input, "output": o, "format": "png", "scale": 2,
                                   "weights": drctW]
        XCTAssertEqual(code(ModelTestSupport.chainData(body)), "bad_request")
    }

    func testFileChecks() throws {
        // a missing field -> bad_request; a file that does not exist -> missing_weights; a relative path -> bad_request
        var gone = drctW; gone["model"] = dir.appendingPathComponent("nope").path
        XCTAssertEqual(code(json("drct", weights: gone, scale: 4)), "missing_weights")
        XCTAssertEqual(code(json("drct", weights: [:], scale: 4)), "bad_request")
        XCTAssertEqual(code(json("vosr", weights: drctW, scale: 2)), "bad_request")             // a drct request for vosr
        for field in ["dit", "ditArgs", "vae", "vaeConfig", "dino"] {
            var w = vosrW; w[field] = nil
            XCTAssertEqual(code(json("vosr", weights: w, scale: 2)), "bad_request", "no \(field)")
            var g = vosrW; g[field] = dir.appendingPathComponent("gone").path
            XCTAssertEqual(code(json("vosr", weights: g, scale: 2)), "missing_weights", "gone \(field)")
        }
        XCTAssertEqual(code(json("drct", weights: ["model": "rel/model"], scale: 4)), "bad_request")
    }

    /// Extension-less blob URLs (QuantumStore) are accepted as they are.
    func testExtensionlessFilesAccepted() {
        XCTAssertNil(code(json("drct", weights: drctW, scale: 4)))
        XCTAssertNil(code(json("vosr", weights: vosrW, scale: 2)))
    }

    func testSeedVR2NeedsQuantisation() throws {
        let f = try ModelTestSupport.writeFiles(dir.appendingPathComponent("sv"), [("dit", 8), ("vae", 8), ("textPos", 8)])
        var w: [String: Any] = ["dit": f["dit"]!, "vae": f["vae"]!, "textPos": f["textPos"]!]
        XCTAssertEqual(code(json("seedvr2", weights: w, scale: 2)), "bad_request")             // bits / groupSize come from the job
        w["bits"] = 8; w["groupSize"] = 64
        XCTAssertNil(code(json("seedvr2", weights: w, scale: 2)))
        w["bits"] = 5
        XCTAssertEqual(code(json("seedvr2", weights: w, scale: 2)), "bad_request")
    }

    func testTileSizeMustExceedOverlap() {
        XCTAssertEqual(code(json("drct", weights: drctW, scale: 4) { $0["tile"] = ["size": 64] }), "bad_request")
        XCTAssertNil(code(json("drct", weights: drctW, scale: 4) { $0["tile"] = ["size": 65] }))
        XCTAssertEqual(code(json("vosr", weights: vosrW, scale: 2) { $0["tile"] = ["size": 128] }), "bad_request")
        XCTAssertNil(code(json("vosr", weights: vosrW, scale: 2) { $0["tile"] = ["size": 256] }))
    }

    func testTilePlansPerModel() throws {
        // DRCT: tiles are planned in x4 space, also for a x2 request; 96x72 -> 384x288, default tile 512 -> 1 tile
        let r2 = try ModelTestSupport.parseFlat(json("drct", weights: drctW, scale: 2))
        XCTAssertEqual(try r2.tilePlan(sourceWidth: 96, sourceHeight: 72).count, 1)
        let (w, h) = try r2.outputSize(sourceWidth: 96, sourceHeight: 72)
        XCTAssertEqual(w, 192); XCTAssertEqual(h, 144)
        let rt = try ModelTestSupport.parseFlat(json("drct", weights: drctW, scale: 4) { $0["tile"] = ["size": 128] })
        XCTAssertGreaterThanOrEqual(try rt.tilePlan(sourceWidth: 96, sourceHeight: 72).count, 4)
        // 1024x1024 source x4 = 4096 -> 512 tiles overlap 64: ceil((4096-64)/448) = 9 per axis
        XCTAssertEqual(try r2.tilePlan(sourceWidth: 1024, sourceHeight: 1024).count, 81)
        // VOSR: output <= 2048x2048 -> 1 tile
        let rv = try ModelTestSupport.parseFlat(json("vosr", weights: vosrW, scale: 2))
        XCTAssertEqual(try rv.tilePlan(sourceWidth: 1024, sourceHeight: 1024).count, 1)
        XCTAssertGreaterThan(try rv.tilePlan(sourceWidth: 1500, sourceHeight: 1500).count, 1)
    }
}

/// The router keeps one resident model: a request for another model unloads the previous runner first.
final class ModelRouterTests: MLXTestCase {
    func testSwitchUnloadsPreviousRunner() throws {
        let dir = try ModelTestSupport.makeTempDir("router", self)
        let input = dir.appendingPathComponent("in.png"); try ModelTestSupport.writeTinyPNG(input)
        let drctW = try ModelTestSupport.drctJSON(dir.appendingPathComponent("drct-l"))
        let vosrW = try ModelTestSupport.vosrJSON(dir.appendingPathComponent("vosr-2.0"))
        let seed = StubRunner(), drct = StubRunner(), vosr = StubRunner()
        for s in [seed, drct, vosr] { s.tileSleep = 0.001; s.tilesPerRun = 2 }
        let router = ModelRouter(runners: ["seedvr2": seed, "drct": drct, "vosr": vosr])
        let h = ScriptedInput(), out = LineCollector()
        let server = EngineServer(input: h, output: out, runner: router,
                                  config: EngineServer.Config(idleExitSeconds: 900, parentGone: { false }))
        server.logger = { _ in }
        let exited = DispatchSemaphore(value: 0)
        Thread { _ = server.run(); exited.signal() }.start()

        func push(_ id: String, _ req: [String: Any]) {
            var r = req
            r["input"] = input.path; r["output"] = dir.appendingPathComponent("\(id).png").path; r["format"] = "png"
            let d = try! JSONSerialization.data(withJSONObject: ["cmd": "run", "id": id, "request": ModelTestSupport.chain(r)])
            h.push(String(decoding: d, as: UTF8.self))
        }
        func waitDone(_ id: String) {
            XCTAssertTrue(out.waitFor({ $0.contains { ($0["id"] as? String) == id && ($0["event"] as? String) == "done" } }, timeout: 15), id)
        }
        let seedFiles = ["dit", "vae", "textPos"].map { dir.appendingPathComponent("\($0).bin") }
        for u in seedFiles { try Data([1]).write(to: u) }
        push("a", ["model": "seedvr2", "scale": 2, "seed": 1,
                   "weights": ["dit": seedFiles[0].path, "vae": seedFiles[1].path, "textPos": seedFiles[2].path, "bits": 8, "groupSize": 64]])
        waitDone("a")
        XCTAssertTrue(seed.isLoaded); XCTAssertEqual(seed.unloadCount, 0)
        push("b", ["model": "drct", "scale": 4, "weights": drctW])
        waitDone("b")
        XCTAssertEqual(seed.unloadCount, 1, "seedvr2 unloaded when drct was requested")
        XCTAssertFalse(seed.isLoaded); XCTAssertTrue(drct.isLoaded)
        push("c", ["model": "vosr", "scale": 2, "seed": 3, "weights": vosrW])
        waitDone("c")
        XCTAssertEqual(drct.unloadCount, 1, "drct unloaded when vosr was requested")
        XCTAssertEqual(seed.unloadCount, 1)
        XCTAssertTrue(vosr.isLoaded); XCTAssertEqual(vosr.unloadCount, 0)
        // same model again: no unload
        push("d", ["model": "vosr", "scale": 2, "seed": 3, "weights": vosrW])
        waitDone("d")
        XCTAssertEqual(vosr.unloadCount, 0)
        XCTAssertEqual(router.switchLog, ["seedvr2->drct", "drct->vosr"])
        // loading events come per model: drct cold -> none from the stub when warm
        XCTAssertEqual(out.events(withId: "b", named: "loading").count, 2)   // stub reports vae+dit while cold
        h.push(#"{"cmd":"unload"}"#)
        XCTAssertTrue(out.waitFor({ $0.contains { ($0["event"] as? String) == "unloaded" } }))
        XCTAssertFalse(vosr.isLoaded)
        h.push(#"{"cmd":"quit"}"#)
        XCTAssertEqual(exited.wait(timeout: .now() + 15), .success)
    }
}
