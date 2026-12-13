import XCTest
@testable import QUCore

/// Saved jobs and tabs written by another version: decoded one by one, the unreadable ones counted, reported in one line and never
/// touched. The JSON below is written by hand (not produced by this version's encoder).
@MainActor
final class UnreadableSavedTests: XCTestCase {
    func tmp() -> URL {
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("qu-unreadable-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    let info = #"{"width":854,"height":480,"fps":"24/1","frames":21,"duration":1,"codec":"prores","hasAudio":false}"#
    let seedStage = #"{"id":"6F2C7B1E-0000-4000-8000-000000000001","kind":"seedvr2","enabled":true}"#
    let futureStage = #"{"id":"6F2C7B1E-0000-4000-8000-000000000002","kind":"zz-future-stage","enabled":true}"#

    func job(_ id: String, stages: [String], extra: String = "") -> String {
        #"{"id":"\#(id)","shotPath":"/v/\#(id).mov","name":"\#(id)","info":\#(info),"pipeline":[\#(stages.joined(separator: ","))],"output":{},"state":"ready","order":0,"createdAt":0,"records":[]\#(extra)}"#
    }

    /// good-1, good-2 (an unknown field at the top and inside `info`), bad-kind (a stage this version does not know between two it
    /// does), bad-cut (a truncated file), plus a folder without a job.json (not a job).
    func writeJobs(_ root: URL) throws -> [String: Data] {
        var files: [String: Data] = [:]
        let texts: [String: String] = [
            "good-1": job("good-1", stages: [seedStage]),
            "good-2": job("good-2", stages: [seedStage], extra: #","futureField":{"a":[1,2]}"#).replacingOccurrences(of: #""hasAudio":false"#, with: #""hasAudio":false,"futureInfoField":7"#),
            "bad-kind": job("bad-kind", stages: [seedStage, futureStage, seedStage]),
            "bad-cut": String(job("bad-cut", stages: [seedStage]).prefix(120)),
        ]
        for (id, text) in texts {
            let dir = root.appendingPathComponent(id)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            files[id] = Data(text.utf8)
            try files[id]!.write(to: dir.appendingPathComponent("job.json"))
        }
        try FileManager.default.createDirectory(at: root.appendingPathComponent("not-a-job"), withIntermediateDirectories: true)
        return files
    }

    func testJobsAreDecodedOneByOneAndTheUnreadableOnesAreLeftUntouched() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let written = try writeJobs(root)
        let store = JobStore(root: root)
        let report = store.loadAllReport()
        XCTAssertEqual(Set(report.jobs.map(\.id)), ["good-1", "good-2"])
        XCTAssertEqual(report.jobs.first { $0.id == "good-1" }?.pipeline.count, 1)
        XCTAssertEqual(report.unreadable, ["bad-cut", "bad-kind"])
        XCTAssertEqual(store.loadAll().map(\.id).sorted(), ["good-1", "good-2"])
        // nothing was written, moved or deleted for the unreadable ones
        for id in ["bad-kind", "bad-cut"] { XCTAssertEqual(try Data(contentsOf: store.jobFile(id)), written[id], id) }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).sorted(), ["bad-cut", "bad-kind", "good-1", "good-2", "not-a-job"])
    }

    func testTheQueueCountsThemAndLeavesTheirFilesByteIdentical() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let paths = Paths.testing(home: root.appendingPathComponent("home", isDirectory: true))
        let env = try await TestStoreEnv.make(root: root.appendingPathComponent("store", isDirectory: true))
        let written = try writeJobs(paths.jobsDir)
        let q = QueueController(paths: paths, models: env.source)
        q.loadFromDisk()
        XCTAssertEqual(Set(q.jobs.map(\.id)), ["good-1", "good-2"])
        XCTAssertEqual(q.unreadableJobIDs.sorted(), ["bad-cut", "bad-kind"])
        XCTAssertEqual(UnreadableSaved.sentence(jobs: q.unreadableJobIDs.count, tabs: 0), "2 saved jobs could not be read by this version of Quantum Upscaler.")
        for id in ["bad-kind", "bad-cut"] { XCTAssertEqual(try Data(contentsOf: q.store.jobFile(id)), written[id], id) }
    }

    func testOneUnreadableTabDoesNotDropTheOthersAndSurvivesASave() throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        func tab(_ id: String, _ stages: [String], extra: String = "") -> String {
            #"{"id":"\#(id)","shotPath":"/v/\#(id).mov","name":"\#(id)","info":\#(info),"pipeline":[\#(stages.joined(separator: ","))],"output":{},"frame":0,"previewOn":false\#(extra)}"#
        }
        let a = "11111111-0000-4000-8000-000000000001", b = "11111111-0000-4000-8000-000000000002", c = "11111111-0000-4000-8000-000000000003"
        let file = root.appendingPathComponent("tabs.json")
        let text = #"{"version":1,"activeID":"\#(c)","tabs":[\#(tab(a, [seedStage])),\#(tab(b, [seedStage, futureStage])),\#(tab(c, [seedStage], extra: #","futureField":true"#))]}"#
        try Data(text.utf8).write(to: file)
        let tabs = TabsModel(file: file, probe: { _ in ShotInfo(width: 1, height: 1, fps: "24/1", frames: 1, duration: 1) })
        tabs.load(fileExists: { _ in true })
        XCTAssertEqual(tabs.tabs.map { $0.id.uuidString.lowercased() }, [a, c])
        XCTAssertEqual(tabs.unreadableCount, 1)
        XCTAssertEqual(tabs.activeID?.uuidString.lowercased(), c)
        tabs.save()                                         // an edit elsewhere rewrites the file: the unreadable tab is still in it
        let saved = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: Any]
        let entries = saved["tabs"] as! [[String: Any]]
        XCTAssertEqual(entries.count, 3)
        let original = (try JSONSerialization.jsonObject(with: Data(text.utf8)) as! [String: Any])["tabs"] as! [[String: Any]]
        XCTAssertTrue(entries.contains { NSDictionary(dictionary: $0).isEqual(to: original[1]) }, "the unreadable tab is kept as it was")
        // and a later version of this app still reads the two it can
        let again = TabsModel(file: file, probe: { _ in ShotInfo(width: 1, height: 1, fps: "24/1", frames: 1, duration: 1) })
        again.load(fileExists: { _ in true })
        XCTAssertEqual(again.tabs.count, 2); XCTAssertEqual(again.unreadableCount, 1)
    }

    func testTheSentence() {
        XCTAssertNil(UnreadableSaved.sentence(jobs: 0, tabs: 0))
        XCTAssertEqual(UnreadableSaved.sentence(jobs: 3, tabs: 0), "3 saved jobs could not be read by this version of Quantum Upscaler.")
        XCTAssertEqual(UnreadableSaved.sentence(jobs: 1, tabs: 0), "1 saved job could not be read by this version of Quantum Upscaler.")
        XCTAssertEqual(UnreadableSaved.sentence(jobs: 0, tabs: 2), "2 saved tabs could not be read by this version of Quantum Upscaler.")
        XCTAssertEqual(UnreadableSaved.sentence(jobs: 2, tabs: 1), "2 saved jobs and 1 saved tab could not be read by this version of Quantum Upscaler.")
    }
}
