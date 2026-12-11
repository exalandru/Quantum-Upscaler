import Foundation
import Imaging
import MLX
import QUStages
import SeedVR2MLX

/// Still-image runner of the dedicated anime / illustration upscalers (`AnimeModel`: compact, rrdb, cugan). One picture is one frame of
/// `AnimeStage`: the net's passes (a x2 net asked for x4 runs twice), then the stage's antialiased resize to the target
/// (`HoneFrame.resizeToTarget`; x1 / x2 / x3 of a x4 net, and a scale the net's own factor does not hit, are resized). No post filters.
/// One model resident: the network is cached by its weight file and parameters.
public final class AnimeImageRunner: @unchecked Sendable {
    private var net: AnimeUpscaling?
    private var loadedKey: String?

    public init() {}

    public var isLoaded: Bool { net != nil }

    public func unload() {
        net = nil; loadedKey = nil
        Memory.clearCache()
    }

    /// Tile grid of the request's first network pass over a `srcW x srcH` source, as tiles in output pixels of that pass: the protocol's
    /// `tiles` count is its length. (Real-CUGAN's tiles are the official plan's, in source pixels times the net's scale.)
    static func tilePlan(request r: ModelRequest, srcW: Int, srcH: Int) -> [Tile] {
        guard let a = r.anime else { return [] }
        let n = AnimeModel.tileCount(family: a.family, netScale: a.netScale, width: srcW, height: srcH, tileMode: a.tileMode)
        return (0 ..< n).map { _ in Tile(x: 0, y: 0, w: srcW * a.netScale, h: srcH * a.netScale) }
    }

    public func run(_ r: ModelRequest, cancel: CancelToken,
                    progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> RunResult {
        let started = Date()
        let src = try TiledImageSupport.readSource(r)
        let out = try renderFloat(r, src: src, cancel: cancel, progress: progress)
        try TiledImageSupport.write(out.image, width: out.width, height: out.height, source: src, r: r)
        let peak = Memory.peakMemory
        Memory.clearCache()
        return RunResult(width: out.width, height: out.height, seconds: Date().timeIntervalSince(started), peakGB: Double(peak) / 1e9, estimates: nil)
    }

    /// One stage of a chain: the picture in memory in, the picture in memory out (`r.region` crops the input).
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try renderFloat(r, src: try TiledImageSupport.source(from: input, region: r.regionTile), cancel: cancel, progress: progress).stageRender()
    }

    func renderFloat(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                     progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> Rendered {
        guard r.model == "anime", let a = r.anime, let path = r.weights.model else { throw EngineError("not an anime request") }
        guard FileManager.default.fileExists(atPath: path) else { throw EngineError("model: file not found: \(path)") }
        let params: [String: Any] = ["act": a.act as Any, "tile_mode": a.tileMode.map { NSNumber(value: $0) } as Any]
        let key = TiledImageSupport.identityKey([URL(fileURLWithPath: path)]) + "|\(a.family)|\(a.act ?? "")|\(a.tileMode.map(String.init) ?? "")"
        if let k = loadedKey, k != key { unload() }
        if net == nil {
            net = try AnimeModel.load(family: a.family, file: URL(fileURLWithPath: path), params: params)
            loadedKey = key
        }
        let network = net!
        guard network.nativeScale == a.netScale else {
            throw EngineError("anime.netScale is \(a.netScale) but the weights are a x\(network.nativeScale) network")
        }
        let W = src.width, H = src.height, tw = W * r.scale, th = H * r.scale
        let rgb = MediaGeometry.floatFrame(rgb48: src.rgb48, width: W, height: H)
        try cancel.check()
        let passes = AnimeModel.passes(nativeScale: network.nativeScale, width: W, targetWidth: tw)
        let perPass = network.tileCount(width: W, height: H)
        let out = try AnimeModel.render(network, rgb, width: W, height: H, tw: tw, th: th) { pass, finished, n in
            try cancel.check()
            let done = pass * n + finished
            try progress(RunProgress(tile: done - 1, tiles: max(passes * perPass, done), phase: "model", fraction: Double(done) / Double(max(passes * perPass, done))))
        }
        let image = clip(out, min: 0, max: 1)
        try cancel.check()
        eval(image)
        let peak = Memory.peakMemory
        Memory.clearCache()
        return Rendered(image: image, width: tw, height: th, peakBytes: peak, estimates: nil)
    }
}
