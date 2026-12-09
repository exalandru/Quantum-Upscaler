import Foundation
import MLX
import Imaging
import SeedVR2MLX

/// Engine version, baked as a constant from the repo `VERSION` file (brief B1d §2).
public let imageEngineVersion = "0.1.0"

// MARK: - IO abstractions (injected; stdout in production, collectors in tests)

/// Blocking line source. `readLine()` returns the next line (without the newline), or nil at EOF.
/// `close()` must unblock a pending/subsequent `readLine()` so it returns nil.
public protocol EngineInput: Sendable {
    func readLine() throws -> String?
    func close()
}

/// Single-line JSON event sink. Each `write` receives one line WITHOUT a trailing newline;
/// the production writer appends the newline and flushes.
public protocol EngineOutput: Sendable {
    func write(_ line: String)
}

/// Production stdout writer: one line + "\n", flushed. Thread-safe.
public final class StdioOutput: EngineOutput, @unchecked Sendable {
    private let lock = NSLock()
    private let handle: FileHandle
    /// `handle` = the protocol channel. In `qu-engine`, fd 1 is redirected to stderr at start-up (`EventSink.standard()`), so
    /// the caller passes the saved original stdout (`events.channel`); writing to `FileHandle.standardOutput` would land in the log.
    public init(handle: FileHandle = .standardOutput) { self.handle = handle }
    public func write(_ line: String) {
        lock.lock(); defer { lock.unlock() }
        handle.write(Data((line + "\n").utf8))
    }
}

/// Production stdin line reader over fd 0.
///
/// Uses the raw `read(2)` syscall, NOT `FileHandle.readData(ofLength:)` / `read(upToCount:)`:
/// on this macOS the FileHandle read helpers block until the requested length is filled OR the
/// pipe reaches EOF, so an interactive parent that keeps its write end open (the normal case for
/// `--serve`) would never deliver a short read. Raw `read` returns as soon as any data arrives.
public final class StdinLineInput: EngineInput, @unchecked Sendable {
    private let lock = NSLock()
    private var buffer = Data()
    private var closed = false
    public init() {}

    public func readLine() throws -> String? {
        while true {
            lock.lock()
            if closed {
                let rest = buffer
                buffer = Data()
                lock.unlock()
                return rest.isEmpty ? nil : String(decoding: rest, as: UTF8.self)
            }
            if let nl = buffer.firstIndex(of: 0x0A) {
                let line = buffer.subdata(in: buffer.startIndex..<nl)
                buffer.removeSubrange(buffer.startIndex...nl)
                lock.unlock()
                return String(decoding: line, as: UTF8.self)
            }
            lock.unlock()
            var chunk = [UInt8](repeating: 0, count: 65536)
            let n = read(0, &chunk, 65536)     // blocks until data or EOF; short reads OK
            lock.lock()
            if n <= 0 {
                closed = true
                let rest = buffer
                buffer = Data()
                lock.unlock()
                return rest.isEmpty ? nil : String(decoding: rest, as: UTF8.self)
            }
            buffer.append(contentsOf: chunk[0..<n])
            lock.unlock()
        }
    }

    public func close() {
        lock.lock()
        closed = true
        buffer = Data()
        lock.unlock()
    }
}

/// Programmatically fed line source (tests, `--run`). Lines are pushed from any thread;
/// `readLine()` blocks until a line is available or `close()` is called (then returns nil once
/// drained). `close()` broadcasts so a pending wait wakes.
public final class ScriptedInput: EngineInput, @unchecked Sendable {
    private let lock = NSCondition()
    private var lines: [String] = []
    private var closed = false
    public init() {}
    public func push(_ line: String) {
        lock.lock(); lines.append(line); lock.signal(); lock.unlock()
    }
    public func readLine() throws -> String? {
        lock.lock()
        while lines.isEmpty && !closed { lock.wait() }
        if !lines.isEmpty {
            let line = lines.removeFirst()
            lock.unlock()
            return line
        }
        lock.unlock()
        return nil
    }
    public func close() {
        lock.lock(); closed = true; lock.broadcast(); lock.unlock()
    }
}

// MARK: - Runner abstraction

/// The image runner behind a protocol so tests use a stub (brief B1d §2). It renders ONE stage (a model on a picture in memory);
/// `ImageChain` chains the stages. The server confines every call to its worker thread; conformances must be thread-safe for
/// `isLoaded` or rely on that confinement (marked @unchecked Sendable).
public protocol ImageRunning: AnyObject, Sendable {
    var isLoaded: Bool { get }
    /// Protocol `loading` `what` values still to be loaded for this stage (empty when warm).
    func componentsToLoad(for r: ModelRequest) -> [String]
    /// The stage's output picture (width/height = input (cropped to `r.region`) x `r.scale`).
    func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender
    func unload()
}

// MARK: - Parent-process watcher

public final class ParentWatcher: @unchecked Sendable {
    private let lock = NSLock()
    private var start: pid_t = 0
    public func gone() -> Bool {
        lock.lock(); defer { lock.unlock() }
        if start == 0 { start = getppid() }
        return getppid() != start
    }
}

// MARK: - Server

/// The protocol serve loop (`src/engine/PROTOCOL.md`): a dispatcher thread reads command
/// lines, a worker thread runs requests in arrival order, and the calling thread supervises
/// (parent-gone poll every ~1 s, idle timeout) and returns the exit code.
public final class EngineServer: @unchecked Sendable {
    public struct Config: Sendable {
        /// Exit 0 after this many seconds with nothing queued or running (brief default 900).
        public var idleExitSeconds: Double
        /// Returns true when the parent process is gone (default: `getppid()` changed since the
        /// first check).
        public var parentGone: @Sendable () -> Bool
        /// After any terminal event (`done`/`error`/`cancelled`), shut down — used by `--run`.
        public var exitAfterFirstTerminal: Bool

        public init(idleExitSeconds: Double = 900,
                    parentGone: @Sendable @escaping () -> Bool = { sharedParentWatcher.gone() },
                    exitAfterFirstTerminal: Bool = false) {
            self.idleExitSeconds = idleExitSeconds
            self.parentGone = parentGone
            self.exitAfterFirstTerminal = exitAfterFirstTerminal
        }
    }

    public static let sharedParentWatcher = ParentWatcher()

    private struct QueuedRun {
        let id: String
        let request: EngineRequest
    }

    public let input: EngineInput
    public let output: EngineOutput
    public let runner: ImageRunning
    public let config: Config

    /// Called with (id, event) for every terminal event emitted for a run.
    public var onTerminal: (@Sendable (String, String) -> Void)?
    /// Log sink; default writes to stderr (stdout carries ONLY protocol lines).
    public var logger: @Sendable (String) -> Void = { msg in
        FileHandle.standardError.write(Data(("[qu-engine image] " + msg + "\n").utf8))
    }

    private let state = NSCondition()
    private var queue: [QueuedRun] = []
    private var runningID: String?
    private var runningToken: CancelToken?
    private var pendingUnload = false
    private var shutdown = false
    private var lastIdleStart: Date?

    private let workerDone = DispatchSemaphore(value: 0)
    private let dispatcherDone = DispatchSemaphore(value: 0)

    public init(input: EngineInput, output: EngineOutput, runner: ImageRunning, config: Config = Config()) {
        self.input = input
        self.output = output
        self.runner = runner
        self.config = config
        // Prime the parent watcher now, so "parent gone" means the parent that launched THIS
        // process disappeared, not one that died before the first poll.
        _ = Self.sharedParentWatcher.gone()
    }

    // MARK: Public entry point

    /// Runs the server until quit / EOF / parent gone / idle timeout / `exitAfterFirstTerminal`.
    /// Returns the process exit code (0 for every lifetime reason in the protocol).
    public func run() -> Int32 {
        emit(["event": "ready", "pid": ProcessInfo.processInfo.processIdentifier,
              "version": imageEngineVersion])

        let worker = Thread {
            [self]
            self.workerLoop()
            self.workerDone.signal()
        }
        let dispatcher = Thread {
            [self]
            self.dispatcherLoop()
            self.dispatcherDone.signal()
        }
        worker.start()
        dispatcher.start()

        var ticksSinceParentCheck = 0
        while true {
            Thread.sleep(forTimeInterval: 0.1)
            state.lock()
            let isShutdown = shutdown
            let idleNow = queue.isEmpty && runningID == nil && !pendingUnload
            if idleNow {
                if lastIdleStart == nil { lastIdleStart = Date() }
            } else {
                lastIdleStart = nil
            }
            let idleFired = !isShutdown && !config.exitAfterFirstTerminal && idleNow
                && (lastIdleStart.map { Date().timeIntervalSince($0) >= config.idleExitSeconds } ?? false)
            ticksSinceParentCheck += 1
            let parentFired = !isShutdown && ticksSinceParentCheck >= 10   // ~1 s at 100 ms ticks
            state.unlock()

            if parentFired && config.parentGone() {
                logger("parent process gone — shutting down")
                triggerShutdown()
                continue
            }
            if idleFired {
                logger("idle for \(config.idleExitSeconds)s — exiting")
                triggerShutdown()
                continue
            }
            if isShutdown { break }
        }

        // Let the dispatcher unblock, then wait for both threads (the worker must have finished
        // its current tile; the dispatcher may still be blocked reading stdin in production).
        input.close()
        _ = workerDone.wait(timeout: .now() + 120)
        _ = dispatcherDone.wait(timeout: .now() + 2)
        return 0
    }

    /// Requests shutdown from anywhere: cancels queued runs (each answered `cancelled`) and the
    /// running one (its token is cancelled; the runner stops between tiles and the worker emits
    /// its `cancelled`). Idempotent.
    public func triggerShutdown() {
        state.lock()
        let already = shutdown
        shutdown = true
        let stranded = already ? [QueuedRun]() : queue
        queue = []
        runningToken?.cancel()
        state.broadcast()
        state.unlock()
        guard !already else { return }
        logger("shutdown triggered")
        for job in stranded {
            emitTerminalEvent(job.id, "cancelled")   // one terminal event per stranded run
        }
    }

    // MARK: Dispatcher (input thread)

    private func dispatcherLoop() {
        while true {
            let line: String?
            do {
                line = try input.readLine()
            } catch {
                logger("input error: \(error)")
                triggerShutdown()
                return
            }
            guard let line else {
                logger("stdin EOF — same as quit")
                triggerShutdown()
                return
            }
            if shutdown { continue }   // draining; ignore further commands
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            dispatch(trimmed)
        }
    }

    private func dispatch(_ line: String) {
        guard let data = line.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = obj["cmd"] as? String else {
            logger("ignoring unparseable command line: \(line.prefix(120))")
            return
        }
        switch cmd {
        case "run":
            let id = (obj["id"] as? String) ?? ""
            guard let requestObj = obj["request"],
                  let requestData = try? JSONSerialization.data(withJSONObject: requestObj) else {
                emitTerminal(id, "error", message: "run command has no request object",
                             code: "bad_request")
                return
            }
            let request: EngineRequest
            do {
                request = try EngineRequest.parse(requestData)   // validation happens before loading
            } catch let e as EngineRequestError {
                emitTerminal(id, "error", message: e.message, code: e.code)
                return
            } catch {
                emitTerminal(id, "error", message: "\(error)", code: "bad_request")
                return
            }
            state.lock()
            if shutdown {
                state.unlock()
                emitTerminal(id, "cancelled")
                return
            }
            queue.append(QueuedRun(id: id, request: request))
            state.broadcast()
            state.unlock()
        case "cancel":
            guard let id = obj["id"] as? String else {
                logger("cancel without id — ignored")
                return
            }
            state.lock()
            if let idx = queue.firstIndex(where: { $0.id == id }) {
                queue.remove(at: idx)
                state.unlock()
                emitTerminal(id, "cancelled")   // queued -> answered at once
                return
            }
            let isRunning = runningID == id
            if isRunning { runningToken?.cancel() }
            state.unlock()
            if !isRunning { logger("cancel for unknown or finished id \(id) — ignored") }
        case "unload":
            state.lock()
            pendingUnload = true
            state.broadcast()
            state.unlock()
        case "quit":
            triggerShutdown()
        default:
            logger("unknown command '\(cmd)' — ignored")
        }
    }

    // MARK: Worker (request thread)

    private func workerLoop() {
        state.lock()
        while true {
            if shutdown {
                state.unlock()
                return
            }
            if pendingUnload {
                pendingUnload = false
                state.unlock()
                runner.unload()
                emit(["event": "unloaded"])
                state.lock()
                continue
            }
            if !queue.isEmpty {
                let job = queue.removeFirst()
                runningID = job.id
                let token = CancelToken()
                runningToken = token
                state.unlock()
                execute(job, token: token)
                state.lock()
                runningID = nil
                runningToken = nil
                continue
            }
            state.wait()
        }
    }

    private func execute(_ job: QueuedRun, token: CancelToken) {
        let id = job.id
        let r = job.request
        do {
            let prepared = try ImageChain.prepare(r)
            emit(["event": "started", "id": id, "stages": r.stages.count, "width": prepared.plan.width,
                  "height": prepared.plan.height, "tiles": prepared.plan.totalTiles,
                  "stageTiles": prepared.plan.stages.map { $0.tiles }])
            // `done.peakGB` is this request's peak, not the process's: restart MLX's counter before the runner
            // runs (runners keep the max of their own per-phase samples on top of this).
            Memory.peakMemory = 0
            let result = try ImageChain.run(r, prepared: prepared, runner: runner, cancel: token,
                                            onLoading: { stage, what in
                self.emit(["event": "loading", "id": id, "stage": stage, "what": what])
            }, onProgress: { stage, p in
                self.emit(["event": "progress", "id": id, "stage": stage, "tile": p.tile + 1, "tiles": p.tiles,
                           "phase": p.phase, "fraction": p.fraction])
            })
            var extra: [String: Any] = ["output": r.output, "width": result.width,
                                        "height": result.height, "seconds": result.seconds,
                                        "peakGB": result.peakGB,
                                        "seeds": result.seeds.map { $0.map { $0 as Any } ?? NSNull() }]
            if r.keepStages != nil { extra["stageOutputs"] = result.stageOutputs }
            if let est = result.estimates {
                extra["estimates"] = est
                extra["stageEstimates"] = result.stageEstimates.map { $0.map { $0 as Any } ?? NSNull() }
            }
            emitTerminal(id, "done", extra: extra)
        } catch {
            if token.isCancelled || (error as? EngineError)?.isCancelled == true {
                emitTerminal(id, "cancelled")
            } else {
                emitTerminal(id, "error", message: "\(error)",
                             code: EngineServer.isFileIO(error) ? "io" : "internal")
            }
        }
        if config.exitAfterFirstTerminal { triggerShutdown() }
    }

    // MARK: Errors / emission

    /// File I/O classification for the `error` event code (brief: file I/O -> `io`, else internal).
    static func isFileIO(_ error: Error) -> Bool {
        if error is ImageFileError { return true }
        if let e = error as? EngineError, e.message.contains("file not found") { return true }
        let e = error as NSError
        return e.domain == NSCocoaErrorDomain || e.domain == NSPOSIXErrorDomain
    }

    private func emitTerminal(_ id: String, _ event: String,
                              message: String? = nil, code: String? = nil,
                              extra: [String: Any] = [:]) {
        emitTerminalEvent(id, event, message: message, code: code, extra: extra)
        if config.exitAfterFirstTerminal { triggerShutdown() }
    }

    /// Emits one terminal event WITHOUT the exitAfterFirstTerminal side effect (used for runs
    /// stranded by a shutdown, which must not re-trigger it recursively).
    private func emitTerminalEvent(_ id: String, _ event: String,
                                   message: String? = nil, code: String? = nil,
                                   extra: [String: Any] = [:]) {
        var obj: [String: Any] = ["event": event, "id": id]
        for (k, v) in extra { obj[k] = v }
        if let message { obj["message"] = message }
        if let code { obj["code"] = code }
        emit(obj)
        onTerminal?(id, event)
    }

    private func emit(_ object: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(withJSONObject: object) else { return }
        output.write(String(decoding: data, as: UTF8.self))
    }
}