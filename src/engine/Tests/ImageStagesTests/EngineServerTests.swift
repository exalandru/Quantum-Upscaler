import Foundation
import MLXTestSupport
import XCTest
import Imaging
import ImageStages
import SeedVR2MLX

// MARK: - Test doubles

/// Thread-safe collector of protocol lines (each written WITHOUT a trailing newline).
final class LineCollector: EngineOutput, @unchecked Sendable {
    private let lock = NSCondition()
    private var _lines: [String] = []
    var lines: [String] {
        lock.lock(); defer { lock.unlock() }
        return _lines
    }
    var events: [[String: Any]] {
        lines.compactMap { line in
            (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any]
        }
    }
    func write(_ line: String) {
        lock.lock(); _lines.append(line); lock.broadcast(); lock.unlock()
    }
    /// Blocks until `predicate` holds over the collected events, or the timeout passes.
    @discardableResult
    func waitFor(_ predicate: @escaping ([[String: Any]]) -> Bool,
                 timeout: TimeInterval = 10) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while true {
            lock.lock()
            let snapshot = _lines
            lock.unlock()
            let parsed = snapshot.compactMap { line in
                (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any]
            }
            if predicate(parsed) { return true }
            if Date() >= deadline { return false }
            Thread.sleep(forTimeInterval: 0.02)
        }
    }
    func events(withId id: String, named event: String) -> [[String: Any]] {
        events.filter { ($0["id"] as? String) == id && ($0["event"] as? String) == event }
    }
}

enum StubBehavior: Sendable { case ok, io, internalError, cancelled }

/// Stub `ImageRunning`: no GPU, no weights. Simulates per-tile work with sleep + token checks,
/// records execution order (via `seed`) and call counts, and can fail on demand. Renders a blank picture of the right size
/// (input, cropped to the region, x scale).
final class StubRunner: ImageRunning, @unchecked Sendable {
    private let lock = NSLock()
    private var _isLoaded = false
    private var _unloadCount = 0
    private var _runCalls = 0
    private var _executed: [UInt64] = []

    var tilesPerRun = 4
    var tileSleep: TimeInterval = 0.01

    var behavior: StubBehavior = .ok

    var isLoaded: Bool { lock.lock(); defer { lock.unlock() }; return _isLoaded }
    var unloadCount: Int { lock.lock(); defer { lock.unlock() }; return _unloadCount }
    var runCalls: Int { lock.lock(); defer { lock.unlock() }; return _runCalls }
    /// Seeds of runs in execution order (tests tag runs by seed).
    var executed: [UInt64] { lock.lock(); defer { lock.unlock() }; return _executed }

    func componentsToLoad(for r: ModelRequest) -> [String] {
        isLoaded ? [] : ["vae", "dit"]
    }

    func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        lock.lock()
        _runCalls += 1
        _executed.append(r.seed ?? 0)
        lock.unlock()
        for tile in 0..<tilesPerRun {
            if cancel.isCancelled { throw EngineError.cancelled }
            try progress(RunProgress(tile: tile, tiles: tilesPerRun, phase: "net",
                                     fraction: Double(tile) / Double(tilesPerRun)))
            Thread.sleep(forTimeInterval: tileSleep)
            if cancel.isCancelled { throw EngineError.cancelled }
        }
        lock.lock(); _isLoaded = true; lock.unlock()
        switch behavior {
        case .ok:
            let rect = try SeedVR2ImageRunner.clampedRegionRect(width: input.width, height: input.height, region: r.regionTile)
            let w = rect.w * r.scale, h = rect.h * r.scale
            return StageRender(image: StageImage(width: w, height: h, rgb48: Data(count: w * h * 6)), peakGB: 0.5)
        case .io: throw ImageFileError.unreadable("stub io failure")
        case .internalError: throw EngineError("stub internal failure")
        case .cancelled: throw EngineError.cancelled
        }
    }

    func unload() {
        lock.lock(); _unloadCount += 1; _isLoaded = false; lock.unlock()
    }
}

// MARK: - Harness

final class ServerHarness: @unchecked Sendable {
    let input = ScriptedInput()
    let collector = LineCollector()
    let runner = StubRunner()
    /// Real files on disk: `EngineRequest.parse` validates existence before anything runs.
    let dir: URL
    let inputPath: String
    let ditPath: String
    let vaePath: String
    let textPosPath: String
    var server: EngineServer!
    private var thread: Thread?
    private let exitLock = NSLock()
    private var _exitCode: Int32 = -1
    var exited: Bool { exitLock.lock(); defer { exitLock.unlock() }; return _exitCode != -1 }
    var exitCode: Int32 { exitLock.lock(); defer { exitLock.unlock() }; return _exitCode }

    init() {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QIUServer-\(UUID().uuidString)", isDirectory: true)
        try! FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        inputPath = dir.appendingPathComponent("in.png").path
        ditPath = dir.appendingPathComponent("dit.safetensors").path
        vaePath = dir.appendingPathComponent("vae.safetensors").path
        textPosPath = dir.appendingPathComponent("text_pos.safetensors").path
        try! ModelTestSupport.writeTinyPNG(URL(fileURLWithPath: inputPath))
        for p in [ditPath, vaePath, textPosPath] {
            try! Data([1, 2, 3]).write(to: URL(fileURLWithPath: p))
        }
    }

    deinit { try? FileManager.default.removeItem(at: dir) }

    func start(config: EngineServer.Config = EngineServer.Config(
            idleExitSeconds: 900, parentGone: { false })) {
        server = EngineServer(input: input, output: collector, runner: runner, config: config)
        server.logger = { _ in }   // quiet
        let t = Thread {
            [self]
            self.server.run()
            self.exitLock.lock()
            self._exitCode = 0
            self.exitLock.unlock()
        }
        thread = t
        t.start()
    }

    func run(_ id: String, seed: UInt64, extra: [String: Any] = [:]) {
        var request: [String: Any] = [
            "model": "seedvr2", "variant": "3b",
            "input": inputPath,
            "output": dir.appendingPathComponent("out-\(seed).png").path,
            "format": "png", "scale": 2, "seed": seed,
            "weights": ["dit": ditPath, "vae": vaePath, "textPos": textPosPath, "bits": 8, "groupSize": 64],
        ]
        for (k, v) in extra { request[k] = v }
        let cmd = try! JSONSerialization.data(withJSONObject: ["cmd": "run", "id": id, "request": ModelTestSupport.chain(request)])
        input.push(String(decoding: cmd, as: UTF8.self))
    }

    func cancel(_ id: String) {
        input.push(#"{"cmd":"cancel","id":""# + id + #""}"#)
    }
    func unload() { input.push(#"{"cmd":"unload"}"#) }
    func quit() { input.push(#"{"cmd":"quit"}"#) }

    /// Waits until the server's run() has returned, or fails after the timeout.
    func awaitExit(timeout: TimeInterval = 15, file: StaticString = #filePath, line: UInt = #line) {
        let deadline = Date().addingTimeInterval(timeout)
        while !exited && Date() < deadline { Thread.sleep(forTimeInterval: 0.02) }
        XCTAssertTrue(exited, "server did not exit within \(timeout)s", file: file, line: line)
    }
}

private let terminalEvents: Set<String> = ["done", "error", "cancelled"]

// MARK: - Tests

final class EngineServerTests: MLXTestCase {
    private func harness(_ configure: (ServerHarness) -> Void = { _ in }) -> ServerHarness {
        let h = ServerHarness()
        configure(h)
        return h
    }

    /// ready is the first event; it carries pid and the baked version.
    func testReadyFirst() {
        let h = harness()
        h.start()
        XCTAssertTrue(h.collector.waitFor { !$0.isEmpty }, "no events at all")
        let first = h.collector.events[0]
        XCTAssertEqual(first["event"] as? String, "ready")
        XCTAssertEqual(first["pid"] as? Int, Int(ProcessInfo.processInfo.processIdentifier))
        XCTAssertEqual(first["version"] as? String, "0.1.0")
        h.quit()
        h.awaitExit()
    }

    /// One terminal event per request; every emitted line is valid JSON carrying "event".
    func testOneTerminalEventPerRequestAndAllLinesValidJSON() {
        let h = harness()
        h.start()
        h.run("a", seed: 1)
        h.run("b", seed: 2)
        XCTAssertTrue(h.collector.waitFor({ $0.filter { terminalEvents.contains($0["event"] as? String ?? "") }.count >= 2 }, timeout: 15))
        h.quit()
        h.awaitExit()
        for id in ["a", "b"] {
            let terminals = h.collector.events.filter {
                $0["id"] as? String == id && terminalEvents.contains($0["event"] as? String ?? "")
            }
            XCTAssertEqual(terminals.count, 1, "id \(id) has \(terminals.count) terminal events")
        }
        for line in h.collector.lines {
            guard let obj = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any] else {
                return XCTFail("line is not valid JSON: \(line)")
            }
            XCTAssertNotNil(obj["event"], "line has no event: \(line)")
            XCTAssertFalse(line.contains("\n"), "line contains a newline")
        }
    }

    /// Two requests run in arrival order, one at a time.
    func testTwoRequestsRunInOrder() {
        let h = harness()
        h.start()
        h.run("a", seed: 11)
        h.run("b", seed: 22)
        XCTAssertTrue(h.collector.waitFor({ $0.filter { $0["event"] as? String == "done" }.count >= 2 }, timeout: 15))
        XCTAssertEqual(h.runner.executed, [11, 22], "runs did not execute in arrival order")
        let events = h.collector.events
        let startedA = events.firstIndex { $0["id"] as? String == "a" && $0["event"] as? String == "started" }
        let doneB = events.firstIndex { $0["id"] as? String == "b" && $0["event"] as? String == "done" }
        XCTAssertLessThan(startedA ?? -1, doneB ?? Int.max, "started(a) must precede done(b)")
        h.quit()
        h.awaitExit()
    }

    /// started carries the OUTPUT width/height and tile count; loading events appear while cold.
    func testStartedGeometryAndLoadingEvents() {
        let h = harness()
        h.start()
        h.run("a", seed: 1)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "started") }, timeout: 15))
        let started = h.collector.events.first { $0["event"] as? String == "started" }
        XCTAssertEqual(started?["width"] as? Int, 32)      // the 16 x 16 source at scale 2
        XCTAssertEqual(started?["height"] as? Int, 32)
        XCTAssertEqual(started?["tiles"] as? Int, 1)       // seedvr2: one tile inside the single-pass budget
        XCTAssertEqual(started?["stages"] as? Int, 1)
        XCTAssertEqual(started?["stageTiles"] as? [Int], [1])
        let loadings = h.collector.events.filter { $0["event"] as? String == "loading" }
        XCTAssertEqual(loadings.map { $0["what"] as? String }, ["vae", "dit"], "cold run must report loading")
        // progress tile is 1-based
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "done") }, timeout: 15))
        let progress = h.collector.events.filter { $0["event"] as? String == "progress" }
        XCTAssertFalse(progress.isEmpty)
        for p in progress {
            let tile = p["tile"] as? Int ?? -1
            XCTAssertGreaterThanOrEqual(tile, 1)
            XCTAssertLessThanOrEqual(tile, h.runner.tilesPerRun)
            XCTAssertEqual(p["stage"] as? Int, 1)
        }
        h.quit()
        h.awaitExit()
    }

    /// cancel of a QUEUED run is answered `cancelled` at once, while the first run is still going.
    func testCancelQueued() {
        let h = harness()
        h.runner.tilesPerRun = 200
        h.runner.tileSleep = 0.05   // run "a" takes ~10 s
        h.start()
        h.run("a", seed: 1)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "started", id: "a") }, timeout: 15))
        h.run("b", seed: 2)
        h.cancel("b")
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "cancelled", id: "b") }, timeout: 5),
                      "queued run b was not cancelled at once")
        XCTAssertFalse(h.collector.events.contains { $0["id"] as? String == "b" && $0["event"] as? String == "started" },
                       "cancelled run b must never start")
        XCTAssertEqual(h.runner.executed, [1], "b must never have run")
        h.quit()   // cancels running a
        h.awaitExit(timeout: 20)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "cancelled", id: "a") }, timeout: 5))
    }

    /// cancel of a RUNNING run stops it between tiles -> `cancelled`, no `done`.
    func testCancelRunningBetweenTiles() {
        let h = harness()
        h.runner.tilesPerRun = 500
        h.runner.tileSleep = 0.02
        h.start()
        h.run("a", seed: 7)
        XCTAssertTrue(h.collector.waitFor({ $0.filter { $0["event"] as? String == "progress" }.count >= 3 }, timeout: 15))
        h.cancel("a")
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "cancelled", id: "a") }, timeout: 10),
                      "running run was not cancelled")
        let progressCount = h.collector.events.filter { $0["event"] as? String == "progress" }.count
        XCTAssertLessThan(progressCount, 500, "runner kept going after cancel")
        XCTAssertFalse(h.collector.events.contains { $0["id"] as? String == "a" && $0["event"] as? String == "done" })
        h.quit()
        h.awaitExit()
    }

    /// unload -> runner.unload() then {"event":"unloaded"}, after the current request.
    func testUnload() {
        let h = harness()
        h.start()
        h.run("a", seed: 1)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "done", id: "a") }, timeout: 15))
        XCTAssertEqual(h.runner.unloadCount, 0)
        h.unload()
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "unloaded") }, timeout: 5))
        XCTAssertEqual(h.runner.unloadCount, 1)
        let events = h.collector.events
        let doneIdx = events.firstIndex { $0["event"] as? String == "done" }
        let unloadedIdx = events.firstIndex { $0["event"] as? String == "unloaded" }
        XCTAssertLessThan(doneIdx ?? -1, unloadedIdx ?? Int.max, "unloaded must come after the current request")
        h.quit()
        h.awaitExit()
    }

    /// quit while busy: the running request finishes its current tile, is answered `cancelled`,
    /// and the server exits 0.
    func testQuitWhileBusyEndsAfterCurrentTile() {
        let h = harness()
        h.runner.tilesPerRun = 1000
        h.runner.tileSleep = 0.02
        h.start()
        h.run("a", seed: 3)
        XCTAssertTrue(h.collector.waitFor({ $0.filter { $0["event"] as? String == "progress" }.count >= 2 }, timeout: 15))
        h.quit()
        h.awaitExit(timeout: 20)
        XCTAssertEqual(h.exitCode, 0)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "cancelled", id: "a") }, timeout: 5))
        XCTAssertFalse(h.collector.events.contains { $0["id"] as? String == "a" && $0["event"] as? String == "done" })
    }

    /// EOF on the input ends the server the same way quit does.
    func testEOFEnds() {
        let h = harness()
        h.input.close()   // EOF before anything else
        h.start()
        h.awaitExit(timeout: 10)
        XCTAssertEqual(h.exitCode, 0)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "ready") }, timeout: 5))
        XCTAssertEqual(h.collector.events[0]["event"] as? String, "ready")
    }

    /// Idle timeout fires with nothing queued or running (1 s in the test).
    func testIdleExitFires() {
        let h = harness()
        let start = Date()
        h.start(config: EngineServer.Config(idleExitSeconds: 1.0, parentGone: { false }))
        h.awaitExit(timeout: 10)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertEqual(h.exitCode, 0)
        XCTAssertGreaterThanOrEqual(elapsed, 0.9, "idle exit fired before the timeout (\(elapsed)s)")
    }

    /// Error codes: file I/O -> io, everything else -> internal, CancelToken -> cancelled event.
    func testErrorCodes() {
        let h = harness()
        h.start()
        h.runner.behavior = .io
        h.run("io", seed: 1)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "error") }, timeout: 15))
        XCTAssertEqual(h.collector.events(withId: "io", named: "error").first?["code"] as? String, "io")

        h.runner.behavior = .internalError
        h.run("internal", seed: 2)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "error", id: "internal") }, timeout: 15))
        XCTAssertEqual(h.collector.events(withId: "internal", named: "error").first?["code"] as? String, "internal")

        h.runner.behavior = .cancelled
        h.run("cancelme", seed: 3)
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "cancelled", id: "cancelme") }, timeout: 15))

        h.quit()
        h.awaitExit()
    }

    /// Validation happens before loading: an unsupported scale is rejected with the protocol code
    /// and the runner is never touched.
    func testValidationBeforeLoading() {
        let h = harness()
        h.start()
        let request: [String: Any] = [
            "model": "drct", "input": "/tmp/in.png", "output": "/tmp/out.png",
            "format": "png", "scale": 3, "seed": 9,
            "weights": ["model": "/tmp/drct"],
        ]
        let cmd = try! JSONSerialization.data(withJSONObject: ["cmd": "run", "id": "bad", "request": ModelTestSupport.chain(request)])
        h.input.push(String(decoding: cmd, as: UTF8.self))
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "error", id: "bad") }, timeout: 10))
        let err = h.collector.events(withId: "bad", named: "error").first
        XCTAssertEqual(err?["code"] as? String, "bad_request")
        XCTAssertTrue((err?["message"] as? String)?.contains("scale 3 is not supported by drct") == true)
        XCTAssertEqual(h.runner.runCalls, 0)
        h.quit()
        h.awaitExit()
    }

    /// `--run` mode: exitAfterFirstTerminal shuts the server down right after the terminal event.
    func testExitAfterFirstTerminal() {
        let h = ServerHarness()
        let box = TerminalBox()
        let server = EngineServer(input: h.input, output: h.collector, runner: h.runner,
                                  config: EngineServer.Config(parentGone: { false },
                                                              exitAfterFirstTerminal: true))
        server.logger = { _ in }
        server.onTerminal = { (_: String, event: String) in box.record(event) }
        h.run("a", seed: 1)
        let finished = DispatchSemaphore(value: 0)
        let t = Thread {
            _ = server.run()
            finished.signal()
        }
        t.start()
        XCTAssertTrue(h.collector.waitFor({ EngineServerTests.hasEvent($0, "done", id: "a") }, timeout: 15))
        // The server must shut down on its own within a couple of supervision ticks.
        let result = finished.wait(timeout: .now() + 5)
        XCTAssertEqual(result, .success, "server did not exit after the terminal event")
        XCTAssertEqual(box.last, "done")
    }

    static func hasEvent(_ events: [[String: Any]], _ event: String, id: String? = nil) -> Bool {
        events.contains {
            $0["event"] as? String == event && (id == nil || $0["id"] as? String == id)
        }
    }
}

private final class TerminalBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _last: String?
    var last: String? { lock.lock(); defer { lock.unlock() }; return _last }
    func record(_ event: String) { lock.lock(); _last = event; lock.unlock() }
}