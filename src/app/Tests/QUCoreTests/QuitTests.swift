import XCTest
@testable import QUCore

private final class CountingNotifier: JobNotifier {
    var titles: [String] = []
    func notify(title: String, body: String) { titles.append(title) }
}

/// App quit while a video step runs: the engine is signalled and the job is left as a crash would leave it.
@MainActor
final class QuitTests: XCTestCase {
    func testQuitSignalsTheRunningStepAndLeavesTheJobReady() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qu-quit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        // A stand-in engine that records its pid and then never finishes on its own.
        let pidFile = root.appendingPathComponent("engine.pid")
        let script = root.appendingPathComponent("fake-engine.sh")
        try "#!/bin/sh\necho $$ > '\(pidFile.path)'\nexec sleep 100000\n".write(to: script, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)

        var paths = Paths.testing(home: root)
        paths.mlxEngine = script
        let (q, env) = try await testQueue(paths: paths); defer { env.cleanUp() }
        let notifier = CountingNotifier(); q.notifier = notifier
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "q1", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        q.start()

        var pid: Int32 = 0
        for _ in 0..<600 {
            if let s = try? String(contentsOf: pidFile, encoding: .utf8), let p = Int32(s.trimmingCharacters(in: .whitespacesAndNewlines)) { pid = p; break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertGreaterThan(pid, 0, "the stand-in engine started")
        XCTAssertEqual(kill(pid, 0), 0)
        XCTAssertEqual(q.job("q1")?.state, .running)

        q.stopForQuit()
        // The stand-in never ends by itself: only the quit path's signal can make it disappear.
        var gone = false
        for _ in 0..<600 where !gone {
            if kill(pid, 0) != 0 { gone = true } else { try await Task.sleep(nanoseconds: 50_000_000) }
        }
        if !gone { kill(pid, SIGKILL) }               // let the queue drain so the test ends, then fail
        XCTAssertTrue(gone, "the quit path signalled the engine")
        await q.waitUntilIdle()                       // returns once the engine has been reaped

        XCTAssertNotEqual(kill(pid, 0), 0, "the engine process is gone after the quit path")
        XCTAssertTrue(notifier.titles.isEmpty, "no failure notification: \(notifier.titles)")
        XCTAssertNil(q.job("q1")?.error)
        XCTAssertNotEqual(q.job("q1")?.state, .cancelled)
        XCTAssertNotEqual(q.job("q1")?.state, .failed)
        let reloaded = JobStore(root: q.store.root).loadAll().first { $0.id == "q1" }
        XCTAssertEqual(reloaded?.state, .ready, "relaunch finds the job ready")
        XCTAssertNil(reloaded?.error)
    }
}
