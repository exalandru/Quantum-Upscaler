import Foundation
import Imaging
import MLX
import QUStages
import SeedVR2MLX

/// Hone 1.0 still-image runner. One picture is one frame of `HoneStage`'s pipeline, with the shared pieces in `HoneFrame`:
/// the auto values are estimated on the picture itself, the network is realesr-general-x4v3 blended with its wdn twin by the DNI
/// weight, the x4 result is tiled exactly as the stage tiles it (`HoneNet.srX4`), resized to the target (x4 as is, x2 / x1 with the
/// stage's antialiased resize), then details / sharpen / recover / grain (fixed seed). A picture has no stabiliser.
/// One model resident: the network is cached by both weight files and the DNI weight, because the blend is baked in at load.
public final class HoneImageRunner: @unchecked Sendable {
    /// The grain seed of a picture: the stage's default (frame 0 of the stage's seed sequence).
    static let grainSeed = HoneFrame.defaultSeed

    private var net: HoneNet?
    private var loadedKey: String?

    public init() {}

    public var isLoaded: Bool { net != nil }

    public func unload() {
        net = nil; loadedKey = nil
        Memory.clearCache()
    }

    /// The network's tile grid over a source of `srcW x srcH` (HoneNet's 320 px cores), as tiles in x4 output pixels: the protocol's
    /// `tiles` count is its length.
    static func tilePlan(srcW: Int, srcH: Int) -> [Tile] {
        let s = HoneNet.scale
        var out: [Tile] = []
        for (y0, y1) in HoneMath.tileRanges(srcH, core: HoneNet.tileCore) {
            for (x0, x1) in HoneMath.tileRanges(srcW, core: HoneNet.tileCore) {
                out.append(Tile(x: x0 * s, y: y0 * s, w: (x1 - x0) * s, h: (y1 - y0) * s))
            }
        }
        return out
    }

    /// The stage's `params` dictionary for `HoneMath.resolveValues` (NSNumber values, as the stage job carries them).
    static func params(_ h: EngineRequest.Hone) -> [String: Any] {
        ["noise": NSNumber(value: h.noise ?? 0), "details": NSNumber(value: h.details ?? 0), "sharpen": NSNumber(value: h.sharpen ?? 0)]
    }

    public func run(_ r: ModelRequest, cancel: CancelToken,
                    progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> RunResult {
        let started = Date()
        let src = try TiledImageSupport.readSource(r)
        let out = try renderFloat(r, src: src, cancel: cancel, progress: progress)
        try TiledImageSupport.write(out.image, width: out.width, height: out.height, source: src, r: r)
        let peak = Memory.peakMemory
        Memory.clearCache()
        return RunResult(width: out.width, height: out.height, seconds: Date().timeIntervalSince(started), peakGB: Double(peak) / 1e9,
                         estimates: out.estimates)
    }

    /// One stage of a chain: the picture in memory in, the picture in memory out (`r.region` crops the input).
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try renderFloat(r, src: try TiledImageSupport.source(from: input, region: r.regionTile), cancel: cancel, progress: progress)
            .stageRender()
    }

    func renderFloat(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                     progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> Rendered {
        guard r.model == "hone", let generalPath = r.weights.model, let wdnPath = r.weights.wdn else {
            throw EngineError("not a hone request")
        }
        guard [1, 2, 4].contains(r.scale) else { throw EngineError("hone supports scale 1, 2 or 4 (got \(r.scale))") }
        for (name, path) in [("model", generalPath), ("wdn", wdnPath)] {
            guard FileManager.default.fileExists(atPath: path) else { throw EngineError("\(name): file not found: \(path)") }
        }

        let auto = Self.autoValues(src)
        let image = try enhance(r, src: src, cancel: cancel, progress: progress)
        try cancel.check()
        eval(image)
        let tw = src.width * r.scale, th = src.height * r.scale
        let peak = Memory.peakMemory
        Memory.clearCache()
        return Rendered(image: image, width: tw, height: th, peakBytes: peak,
                        estimates: ["noise": auto.noise, "details": auto.details, "sharpen": auto.sharpen])
    }

    /// The auto values of the WHOLE picture, also for a preview region: a region must render as the same part of the full job.
    static func autoValues(_ src: TiledImageSupport.Source) -> HoneMath.Values {
        HoneMath.estimate(frames: [HoneFrame.unitSamples(rgb48: src.fullRGB48)], width: src.fullWidth, height: src.fullHeight).auto
    }

    /// The picture's restored result, [th, tw, 3] float32 in 0...1 (what `run` writes). Loads or reuses the resident network.
    func enhance(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                 progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> MLXArray {
        let hone = r.hone ?? EngineRequest.Hone()
        let W = src.width, H = src.height, tw = W * r.scale, th = H * r.scale

        // the auto values come from the whole picture (one frame, as HoneStage estimates on its sampled frames)
        let values = try HoneMath.resolveValues(mode: hone.mode ?? "auto", params: Self.params(hone), auto: Self.autoValues(src))

        try cancel.check()
        let dni = HoneMath.dniWeight(noise: values.noise)
        let key = TiledImageSupport.identityKey([URL(fileURLWithPath: r.weights.model ?? ""), URL(fileURLWithPath: r.weights.wdn ?? "")])
            + "|dni=\(dni)"
        if let k = loadedKey, k != key { unload() }
        if net == nil {
            net = try HoneNet(dniWeight: dni, general: URL(fileURLWithPath: r.weights.model ?? ""),
                              wdn: URL(fileURLWithPath: r.weights.wdn ?? ""))
            loadedKey = key
        }
        let network = net!

        let rgb = MediaGeometry.floatFrame(rgb48: src.rgb48, width: W, height: H)
        let lanczos = HoneFrame.lanczosReference(rgb, width: W, height: H, tw: tw, th: th)
        let n = Self.tilePlan(srcW: W, srcH: H).count
        let x4 = try network.srX4(rgb) { finished in
            try cancel.check()
            try progress(RunProgress(tile: finished - 1, tiles: n, phase: "model", fraction: Double(finished) / Double(n)))
        }
        // x4 is the target as is; x2 and x1 take the stage's antialiased resize
        let sr = r.scale == 4 ? x4 : HoneFrame.resizeToTarget(x4, width: W, height: H, tw: tw, th: th)

        let grain = hone.grain ?? 0
        let normals: MLXArray? = grain > 0
            ? MLXArray(HoneFrame.grainNormals(seed: Self.grainSeed, index: 0, count: tw * th), [th, tw]) : nil
        try cancel.check()
        return HoneMath.postprocess(sr: sr, lanczos: lanczos, values: values, recover: hone.recover ?? 0.2,
                                    grain: grain, grainSize: hone.grainSize ?? 1, normals: normals)
    }
}
