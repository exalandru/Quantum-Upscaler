// qu-engine: the native Upscaler stage engine (SeedVR2 on MLX, plus the Hone, stabilise and final stages on MLX / CPU),
// a separate process (a crash cannot take the UI down). The job's "stage" picks the runner:
// seedvr2 | hone | stabilise | final (kandinsky | ltx are answered with a "not available in this build" error until their engines land).
//
//   qu-engine <stage_job.json>            run one stage job (the app's stage_job.json contract), JSON-line events on stdout
//   qu-engine --serve [--idle-exit SEC]   persistent: one JSON request per stdin line, models stay loaded between requests
//        {"cmd":"run","id":"...","job":"<path to stage_job.json>"}   -> events tagged with "id", then done | error | cancelled
//        {"cmd":"cancel"}   cooperative, between slices / tiles / blocks (the models stay loaded)
//        {"cmd":"quit"}     exit; EOF on stdin or a vanished parent also ends the process (never an orphan)
//
//   qu-engine image --serve [--idle-exit SEC]   still-image jobs: the image request protocol (src/engine/IMAGE-PROTOCOL.md), one JSON
//        request per stdin line ({"cmd":"run","id":...,"request":{input, output, format, stages:[…1-4 stages with mix…]}})
//   qu-engine image --run <request.json>        one image request, exit 0 on done
//   qu-engine image --version
//   qu-engine convert drct <official.safetensors> <out folder> | convert vosr <official folder> <out folder>
//        publish-time converters (QuantumPublish); never called by the app
import Foundation
import SeedVR2MLX
import QUStages
import ImageStages

SeedVR2Engine.configureMLX()          // before any MLX call
signal(SIGPIPE, SIG_IGN)
setvbuf(stderr, nil, _IOLBF, 0)
let events = EventSink.standard()
let args = Array(CommandLine.arguments.dropFirst())

/// `--serve` request state, shared by the stdin reader, the idle watchdog and the worker loop.
final class ServeState: @unchecked Sendable {   // sound: every var below is read/written only while holding `cond`
    let cond = NSCondition()
    var queue: [(id: String, job: String)] = []
    var quit = false
    var busy = false
    var lastActivity = Date()
}

func message(_ error: Error) -> String { (error as? EngineError)?.message ?? "\(type(of: error)): \(error)" }

if args.first == "--serve" {
    let idleExit: Double = {
        if let i = args.firstIndex(of: "--idle-exit"), i + 1 < args.count, let v = Double(args[i + 1]) { return v }
        return 900.0
    }()
    let cancel = CancelToken()
    let engine = SeedVR2Engine(events: events, cancel: cancel)
    engine.keepModelsLoaded = true
    let st = ServeState()
    let lock = st.cond
    let parent = getppid()

    Thread.detachNewThread {
        while let line = readLine(strippingNewline: true) {
            guard let d = line.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let cmd = o["cmd"] as? String else { continue }
            lock.lock()
            switch cmd {
            case "run": st.queue.append((id: (o["id"] as? String) ?? "", job: (o["job"] as? String) ?? "")); st.lastActivity = Date()
            case "cancel":
                // requests that never started are answered as cancelled (the client waits for one reply per request)
                let dropped = st.queue; st.queue.removeAll()
                if st.busy { cancel.cancel() }
                lock.unlock()
                for r in dropped { events.emit(["event": "cancelled", "id": r.id]) }
                lock.lock()
            case "quit": st.quit = true
            default: break
            }
            lock.broadcast(); lock.unlock()
        }
        lock.lock(); st.quit = true; lock.broadcast(); lock.unlock()      // stdin closed: the app is gone
    }
    Thread.detachNewThread {
        while true {
            Thread.sleep(forTimeInterval: 1)
            lock.lock(); let idle = !st.busy && st.queue.isEmpty && Date().timeIntervalSince(st.lastActivity) > idleExit; lock.unlock()
            if getppid() != parent || idle { exit(0) }
        }
    }
    events.emit(["event": "ready", "pid": Int(getpid())])
    while true {
        lock.lock()
        while st.queue.isEmpty && !st.quit { lock.wait() }
        if st.quit { lock.unlock(); break }
        let req = st.queue.removeFirst()
        cancel.reset()          // a cancel that arrives after this point must not be lost, so the reset happens here, not in run()
        st.busy = true
        lock.unlock()
        events.tag = ["id": req.id]
        do {
            if let stage = NativeStages.stageName(ofJobAt: req.job), stage != "seedvr2" {
                try NativeStages.run(try StageSpec.load(req.job), events: events, cancel: cancel)
            } else {
                let job = try StageJob.load(req.job)
                try engine.run(job)
            }
        } catch let e as EngineError where e.isCancelled {
            try? FileManager.default.removeItem(atPath: ((try? StageJob.load(req.job))?.output ?? "") + ".part.mov")
            events.emit(["event": "cancelled"])
        } catch {
            events.error(message(error))
        }
        events.tag = [:]
        lock.lock(); st.busy = false; st.lastActivity = Date(); lock.unlock()
    }
    exit(0)
}

/// Thread-safe flag for the `image --run` terminal-event hook (a captured top-level `var` is not allowed in a @Sendable closure).
final class TerminalFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var _value = false
    var value: Bool { lock.lock(); defer { lock.unlock() }; return _value }
    func set(_ v: Bool) { lock.lock(); _value = _value || v; lock.unlock() }
}

func imageUsage() -> Never {
    FileHandle.standardError.write(Data("usage: qu-engine image --serve [--idle-exit SEC] | image --run <request.json> | image --version\n".utf8))
    exit(2)
}

if args.first == "image" {
    switch args.dropFirst().first {
    case "--version":
        print(imageEngineVersion)
        exit(0)
    case "--serve":
        var idleExit: Double = 900
        var rest = Array(args.dropFirst(2))
        while let flag = rest.first {
            guard flag == "--idle-exit", rest.count >= 2, let seconds = Double(rest[1]), seconds > 0 else { imageUsage() }
            idleExit = seconds
            rest.removeFirst(2)
        }
        let server = EngineServer(input: StdinLineInput(), output: StdioOutput(handle: events.channel), runner: ModelRouter(),
                                  config: EngineServer.Config(idleExitSeconds: idleExit))
        exit(server.run())
    case "--run":
        guard args.count == 3, let requestData = try? Data(contentsOf: URL(fileURLWithPath: args[2])) else { imageUsage() }
        // One request through the same server code, fed as a single run command; `exitAfterFirstTerminal` shuts the server down
        // after the terminal event (an immediate EOF would race the worker and cancel the queued run).
        let command = #"{"cmd":"run","id":"run","request":"# + String(decoding: requestData, as: UTF8.self) + "}"
        let input = ScriptedInput()
        input.push(command)
        let server = EngineServer(input: input, output: StdioOutput(handle: events.channel), runner: ModelRouter(),
                                  config: EngineServer.Config(exitAfterFirstTerminal: true))
        let doneFlag = TerminalFlag()
        server.onTerminal = { _, event in doneFlag.set(event == "done") }
        _ = server.run()
        exit(doneFlag.value ? 0 : 1)
    default:
        imageUsage()
    }
}

if args.first == "convert", args.count > 1, ["drct", "vosr"].contains(args[1]) {
    exit(EngineConvert.run(arguments: Array(args.dropFirst(1)), output: StdioOutput(handle: events.channel)))
}

if args.first == "convert" {
    // Model conversion (tools/publish-seedvr2-weights.sh, which builds the weight repositories the app installs from):
    // bf16 / fp16 DiT safetensors -> MLX affine q8 / q6 + qu-model.json.
    func flag(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    guard let model = flag("--model"), let bits = flag("--bits").flatMap(Int.init), let dit = flag("--dit"), let out = flag("--out") else {
        events.error("usage: qu-engine convert --model 3b|7b|7b_sharp --bits 8|6|4 --dit <bf16|fp16 safetensors> --out <dir> [--source-repo R --source-revision V --source-file F --source-sha256 S]")
        exit(2)
    }
    let started = Date()
    let monitor = FootprintMonitor(events: events)
    monitor.start()
    do {
        let source = SeedVR2Converter.Source(repo: flag("--source-repo") ?? "", revision: flag("--source-revision") ?? "",
                                             file: flag("--source-file") ?? (dit as NSString).lastPathComponent, sha256: flag("--source-sha256"))
        events.progress("convert", 0, 1)
        let r = try SeedVR2Converter.convertDiT(sourceURL: URL(fileURLWithPath: dit), model: model, bits: bits,
                                                out: URL(fileURLWithPath: out), source: source) { i, n in
            if i == n || i % max(1, n / 200) == 0 { events.progress("convert", i, n) }          // about 200 lines per conversion
        }
        let peak = monitor.finish()
        events.emit(["event": "done", "seconds": (Date().timeIntervalSince(started) * 10).rounded() / 10, "peak_gb": (peak * 10).rounded() / 10,
                     "bytes": r.bytes, "sha256": r.sha256, "quantized_tensors": r.quantised, "tensors": r.tensors, "out": r.directory.path])
        exit(0)
    } catch {
        _ = monitor.finish()
        events.error(message(error))
        exit(1)
    }
}

guard args.count == 1, !args[0].hasPrefix("-") else {
    events.error("usage: qu-engine <stage_job.json> | --serve | image ... | convert ...")
    exit(2)
}
// One-shot step (`<step.json>`: SeedVR2, Hone, final, stabilise): leave when the parent that started us is gone (the app died; its pipe
// breaks silently because SIGPIPE is ignored). A shell that stays alive keeps the process running; one that exits ends it.
let oneShotParent = getppid()
Thread.detachNewThread {
    while true {
        Thread.sleep(forTimeInterval: 1)
        if getppid() != oneShotParent { exit(1) }
    }
}
do {
    if let stage = NativeStages.stageName(ofJobAt: args[0]), stage != "seedvr2" {
        try NativeStages.run(try StageSpec.load(args[0]), events: events)
    } else {
        let job = try StageJob.load(args[0])
        let engine = SeedVR2Engine(events: events)
        try engine.run(job)
    }
    exit(0)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    events.error(message(error))
    exit(1)
}
