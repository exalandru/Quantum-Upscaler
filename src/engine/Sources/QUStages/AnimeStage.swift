import Foundation
import MLX
import SeedVR2MLX

/// The anime stage (`"stage": "anime"`): one of the dedicated anime / illustration upscalers (`AnimeModel`: families compact, rrdb, cugan)
/// run on every frame -> `AnimeModel.render` to the cover size of the target (the net's passes, then the stage's antialiased bicubic
/// resize) -> centred crop -> ProRes 4444 XQ stage file, like the Hone stage's file but without Hone's estimates, post filters, grain
/// or stabiliser. Params: `family`, `weights` (the model file), `scale` ("WxH" target, default 3840x2160), `act` (compact nets without PReLU
/// slopes), `tile_mode` (cugan). Events: progress `enhance` (frames) and `encode`, memory, done.
public final class AnimeStage {
    let events: EventSink
    let cancel: CancelToken?
    /// Test hook: every rgb48le frame handed to the encoder.
    public var frameTap: ((Data) -> Void)?
    public private(set) var peakGB = 0.0

    /// Where frames come from: AVFoundation in production; the tests inject golden frames.
    public var source: FrameSource = MediaIO.source

    public init(events: EventSink, cancel: CancelToken? = nil) { self.events = events; self.cancel = cancel }

    public func run(_ job: StageSpec) throws {
        let t0 = Date()
        let family = job.string("family", "")
        guard AnimeModel.families.contains(family) else { throw EngineError("anime stage: params.family must be one of \(AnimeModel.families.joined(separator: ", ")) (got '\(family)')") }
        guard let weights = job.params["weights"] as? String else { throw EngineError("anime stage: the job names no \"weights\" file") }
        let info = try source.probe(job.input)
        let start = job.rangeStart, count = job.rangeCount
        let total = count > 0 ? count : info.frames - start
        let w = info.width, h = info.height
        let (tw, th) = try HoneMath.targetSize(job.string("scale", "3840x2160"), inW: w, inH: h)

        let previousCacheLimit = Memory.cacheLimit
        defer { Memory.cacheLimit = previousCacheLimit; Memory.clearCache() }
        Memory.cacheLimit = Int((Double(ProcessInfo.processInfo.environment["QU_HONE_CACHE_GB"] ?? "") ?? 8.0) * 1e9)
        let net = try AnimeModel.load(family: family, file: URL(fileURLWithPath: weights), params: job.params)
        let monitor = FootprintMonitor(events: events)
        monitor.start()
        let enc = try ProResEncoder(path: job.output, width: tw, height: th, fps: info.fps, kind: .intermediate)
        var n = 0
        var pending: MLXArray? = nil
        func writePending() throws {
            guard let p = pending else { return }
            pending = nil
            let bytes = MediaGeometry.data(p)
            frameTap?(bytes)
            try enc.write(bytes)
        }
        do {
            events.progress("enhance", 0, total)
            try source.readFrames(job.input, info: info, start: start, count: count) { data in
                try cancel?.check()
                let rgb = MediaGeometry.floatFrame(rgb48: data, width: w, height: h)
                let out = try AnimeModel.render(net, rgb, width: w, height: h, tw: tw, th: th) { _, _, _ in try self.cancel?.check() }
                // frame n runs on the GPU while frame n - 1 goes to the encoder
                let q = MediaGeometry.quantise(clip(out, min: 0, max: 1))
                asyncEval(q)
                try writePending()
                pending = q
                n += 1
                events.progress("enhance", n, total)
                if n % 8 == 0 { Memory.clearCache() }
            }
            try writePending()
        } catch {
            enc.abort()
            _ = monitor.finish()
            throw error
        }
        if n != total { enc.abort(); _ = monitor.finish(); throw EngineError("decoded \(n) frames, expected \(total)") }
        events.progress("encode", 0, 1)
        try enc.close()
        events.progress("encode", 1, 1)
        peakGB = monitor.finish()
        events.done(frames: n, width: tw, height: th, seconds: Date().timeIntervalSince(t0), peakGB: peakGB, extra: ["family": family])
    }
}
