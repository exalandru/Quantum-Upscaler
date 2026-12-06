import XCTest
@testable import QVUCore

/// Step C1: the multi-family stage contract (kandinsky / ltx kinds), with SeedVR2 / Hone untouched.
@MainActor
final class C1StageContractTests: XCTestCase {
    private func json(_ o: Any) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), as: UTF8.self)
    }

    // MARK: saved jobs

    func testCurrentFormatStageDecodesUnchanged() throws {
        // A stage as the app saved it before the new kinds existed: no kandinsky / ltx keys.
        let old = """
        {"id":"6F2C7B1E-0000-4000-8000-000000000001","kind":"seedvr2","enabled":true,
         "seedvr2":{"model":"7b","output":"x2","softness":0.25,"colour":"wavelet","seed":7,"seedAuto":false,"batch":"33","precision":"q6",
                    "stabilise":true,"stabiliseStrength":0.5,"stabiliseRadius":2,"stabiliseBand":"fine"},
         "hone":{"mode":"manual","scale":"2x","noise":0.1,"details":0.2,"sharpen":0.3,"grain":0.05,"grainSize":1.5,"recover":0.4,"stabilise":true}}
        """
        let st = try JSONDecoder().decode(Stage.self, from: Data(old.utf8))
        XCTAssertEqual(st.kind, .seedvr2)
        XCTAssertEqual(st.seedvr2, SeedVR2Params(model: .b7, output: .x2, softness: 0.25, colour: .wavelet, seed: 7, seedAuto: false,
                                                 batch: .custom(33), precision: .q6, stabilise: true, stabiliseStrength: 0.5, stabiliseRadius: 2, stabiliseBand: .fine))
        XCTAssertEqual(st.hone, HoneParams(mode: .manual, scale: .x2, noise: 0.1, details: 0.2, sharpen: 0.3, grain: 0.05, grainSize: 1.5, recover: 0.4, stabilise: true))
        XCTAssertEqual(st.kandinsky, KandinskyParams())
        XCTAssertEqual(st.ltx, LTXParams())
        // An even older stage with neither params block still gets defaults.
        let bare = try JSONDecoder().decode(Stage.self, from: Data(#"{"id":"6F2C7B1E-0000-4000-8000-000000000002","kind":"hone","enabled":false}"#.utf8))
        XCTAssertEqual(bare.seedvr2, SeedVR2Params()); XCTAssertEqual(bare.hone, HoneParams()); XCTAssertFalse(bare.enabled)
    }

    func testNewParamsDefaultsAndRoundTrip() throws {
        let k = try JSONDecoder().decode(KandinskyParams.self, from: Data("{}".utf8))
        XCTAssertEqual(k, KandinskyParams(scale: .x2, seed: 42, seedAuto: true, batch: .auto))
        let l = try JSONDecoder().decode(LTXParams.self, from: Data("{}".utf8))
        XCTAssertEqual(l, LTXParams(seed: 42, seedAuto: true, batch: .auto))
        for scale in KandinskyScale.allCases {
            let st = Stage(kind: .kandinsky, kandinsky: .init(scale: scale, seed: 9, seedAuto: false, batch: .custom(17)), ltx: .init(seed: 5, seedAuto: false, batch: .whole))
            XCTAssertEqual(try JSONDecoder().decode(Stage.self, from: JSONEncoder().encode(st)), st)
        }
        XCTAssertEqual(KandinskyScale.allCases.map(\.rawValue), ["x2", "x2.25", "x4"])
        XCTAssertEqual(try JSONDecoder().decode(Stage.self, from: JSONEncoder().encode(Stage(kind: .ltx))).kind, .ltx)
    }

    func testSavedSeedVR2AndHoneStagesKeepTheOldKeys() throws {
        // The persisted form of an existing stage gains no key: the new families' params are written only for their own stages.
        for st in [Stage.seedvr2(), Stage.hone()] {
            let o = try JSONSerialization.jsonObject(with: JSONEncoder().encode(st)) as! [String: Any]
            XCTAssertEqual(Set(o.keys), ["id", "kind", "enabled", "seedvr2", "hone"])
        }
        let k = try JSONSerialization.jsonObject(with: JSONEncoder().encode(Stage(kind: .kandinsky))) as! [String: Any]
        XCTAssertTrue(k.keys.contains("kandinsky"))
    }

    // MARK: stage job JSON (golden strings of the pre-C1 code path)

    func testSeedVR2StageJobJSONIsByteIdentical() throws {
        XCTAssertEqual(try json(Stage.seedvr2().engineParams(seed: 123)),
                       #"{"batch":"auto","color":"lab","model":"7b_sharp","output":"x4","precision":"q8","seed":123,"softness":0}"#)
        let p = SeedVR2Params(model: .b3, output: .x2, softness: 0.5, colour: .wavelet, seed: 9, seedAuto: false, batch: .custom(33), precision: .q6)
        XCTAssertEqual(try json(Stage.seedvr2(p).engineParams(batchOverride: 1)),
                       #"{"batch":"1","color":"wavelet","model":"3b","output":"x2","precision":"q6","seed":9,"softness":0.5}"#)
    }

    func testHoneStageJobJSONIsByteIdentical() throws {
        XCTAssertEqual(try json(Stage.hone().engineParams()),
                       #"{"details":0,"grain":0,"grain_size":1,"mode":"auto","noise":0,"recover":0.20000000000000001,"scale":"3840x2160","seed":42,"sharpen":0,"stab_band":"fine","stab_radius":4,"stabilise":false}"#)
    }

    // MARK: refusal before the run

    func testKandinskyAndLTXStagesAreRefusedWithAMessage() throws {
        let input = Size(854, 480)
        let k = try XCTUnwrap(RuntimeSelection.refusal(of: Stage(kind: .kandinsky), input: input))
        XCTAssertEqual(k, .familyNotAvailable(.kandinsky))
        XCTAssertTrue(k.localizedDescription.contains("Kandinsky 6.0 VSR 2.0 is not available in this build"), k.localizedDescription)
        let l = try XCTUnwrap(RuntimeSelection.refusal(of: Stage(kind: .ltx), input: input))
        XCTAssertEqual(l, .familyNotAvailable(.ltx))
        XCTAssertTrue(l.localizedDescription.contains("not available in this build"))
        XCTAssertNil(RuntimeSelection.refusal(of: .seedvr2(), input: input))
        XCTAssertNil(RuntimeSelection.refusal(of: .hone(), input: input))
        var off = Stage(kind: .kandinsky); off.enabled = false
        XCTAssertNil(RuntimeSelection.refusal(of: off, input: input))
    }

    func testLTXAbove1080LinesIsRefusedWithItsOwnMessage() throws {
        // x2 output: 540 lines in -> 1080 out is the limit.
        XCTAssertEqual(RuntimeSelection.refusal(of: Stage(kind: .ltx), input: Size(960, 540)), .familyNotAvailable(.ltx))
        let big = try XCTUnwrap(RuntimeSelection.refusal(of: Stage(kind: .ltx), input: Size(1280, 720)))
        XCTAssertEqual(big, .ltxOutputTooLarge(lines: 1440))
        XCTAssertTrue(big.localizedDescription.contains("1440 lines") && big.localizedDescription.contains("1080"), big.localizedDescription)
        XCTAssertNotEqual(big.localizedDescription, RuntimeSelection.Unavailable.familyNotAvailable(.ltx).localizedDescription)
        // The sizes follow the chain: Kandinsky x2 of 480p is 960 lines, so a later LTX stage is too large, but the first refusal is Kandinsky's.
        let chain: [Stage] = [.hone(.init(scale: .x1)), Stage(kind: .ltx)]
        XCTAssertEqual(RuntimeSelection.firstRefusal(in: chain, source: Size(1920, 1080))?.reason, .ltxOutputTooLarge(lines: 2160))
        XCTAssertEqual(RuntimeSelection.firstRefusal(in: [.seedvr2(), Stage(kind: .kandinsky)], source: Size(854, 480))?.index, 1)
        XCTAssertNil(RuntimeSelection.firstRefusal(in: [.seedvr2(), .hone()], source: Size(854, 480)))
    }

    func testStageOutputSizes() {
        XCTAssertEqual(Resolution.output(of: Stage(kind: .ltx), input: Size(960, 540)), Size(1920, 1080))
        XCTAssertEqual(Resolution.output(of: Stage(kind: .kandinsky, kandinsky: .init(scale: .x4)), input: Size(854, 480)), Size(3416, 1920))
        XCTAssertEqual(Resolution.output(of: Stage(kind: .kandinsky, kandinsky: .init(scale: .x225)), input: Size(960, 540)), Size(2160, 1215 / 2 * 2))
    }

    func testRefusedJobFailsBeforeAnyStepRuns() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-c1-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        paths.mlxEngine = URL(fileURLWithPath: "/usr/bin/true")
        let q = QueueController(paths: paths)
        try? makeHone(models: paths.models)
        q.freeMemoryGB = { 999 }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        let j = Job(id: "c1", shotPath: "/nonexistent.mov", info: info, pipeline: [.hone(.init(scale: .x1)), Stage(kind: .kandinsky)], order: 1)
        try q.store.save(j)
        q.loadFromDisk()
        q.start()
        await q.waitUntilIdle()
        XCTAssertEqual(q.jobs.map(\.state), [.failed])
        XCTAssertTrue(q.jobs[0].error?.contains("not available in this build") == true, q.jobs[0].error ?? "nil")
        XCTAssertTrue(q.jobs[0].records.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: q.store.dir("c1").appendingPathComponent("step-1.json").path), "no stage job may be written")
    }
}
