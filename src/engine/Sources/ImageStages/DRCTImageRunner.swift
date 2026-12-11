import DRCTMLX
import Foundation
import MLX
import Imaging
import SeedVR2MLX

/// DRCT-L (4xNomos2_hq_drct-l) still-image runner: fp16 compute, output-space tiles of the x4 result
/// (default 512 output px = 128 source px, overlap 64 output px) blended with `TileBlender`; a x2
/// request runs the x4 network and then area-averages the x4 result 2x2 (exact box filter).
/// One model resident; a different model folder unloads first.
public final class DRCTImageRunner: @unchecked Sendable {
    static let tileOverlap = 64
    static let defaultTileSize = 512
    static let netScale = 4
    public static let modelFile = "model.safetensors"

    private var model: DRCT?
    private var loadedKey: String?

    public init() {}

    public var isLoaded: Bool { model != nil }

    public func unload() {
        model = nil; loadedKey = nil
        Memory.clearCache()
    }

    /// Tiles in x4-network output pixels. `tileSize == 0` -> 512; otherwise must exceed the overlap.
    public static func tilePlan(outW: Int, outH: Int, tileSize: Int) throws -> [Tile] {
        if tileSize != 0 && tileSize <= tileOverlap {
            throw EngineError("tileSize must be 0 or greater than the tile overlap (\(tileOverlap)); got \(tileSize)")
        }
        return TilePlan.make(width: outW, height: outH,
                             tile: tileSize == 0 ? defaultTileSize : tileSize, overlap: tileOverlap)
    }

    /// Network window size: the source crop of a tile is aligned to this grid.
    static let windowGrid = 16
    /// Extra source context around each tile's rect (source px, 2 windows). Measured on a 96x72 crop of the compass photo
    /// (tile 128 output px, 20 tiles) against the untiled x4 result, max abs diff in 8-bit levels:
    /// plain `sourceRect` 91, window-aligned only 27, +16 px 6, +32 px 1, +48 px 1.
    static let contextMargin = 32

    /// The brief's source rect, widened to the window grid (crops start/end on multiples of 16 or at the image edge, so the
    /// crop's attention windows coincide with those of the whole image) plus `contextMargin` px, clamped to the image.
    static func contextRect(_ r: (x0: Int, y0: Int, x1: Int, y1: Int), width: Int, height: Int) -> (Int, Int, Int, Int) {
        let g = windowGrid, m = contextMargin
        let x0 = max(0, (r.x0 / g) * g - m), y0 = max(0, (r.y0 / g) * g - m)
        let x1 = min(width, ((r.x1 + g - 1) / g) * g + m), y1 = min(height, ((r.y1 + g - 1) / g) * g + m)
        return (x0, y0, x1, y1)
    }

    public func run(_ r: ModelRequest, cancel: CancelToken,
                    progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> RunResult {
        let started = Date()
        let src = try TiledImageSupport.readSource(r)
        let out = try renderFloat(r, src: src, cancel: cancel, progress: progress)
        try TiledImageSupport.write(out.image, width: out.width, height: out.height, source: src, r: r)
        return RunResult(width: out.width, height: out.height, seconds: Date().timeIntervalSince(started),
                         peakGB: Double(out.peakBytes) / 1e9)
    }

    /// One stage of a chain: the picture in memory in, the picture in memory out (`r.region` crops the input).
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try renderFloat(r, src: try TiledImageSupport.source(from: input, region: r.regionTile), cancel: cancel, progress: progress)
            .stageRender()
    }

    /// The x4 network result of `src`, [4H, 4W, 3] float32 clamped to 0...1: output-space tiles (`tilePlan`, 64 px overlap) of the
    /// network run on a window-aligned source crop with context, blended with `TileBlender`. Shared by the DRCT runner and Hone's `drct` net.
    /// `samplePeak` is called after each tile so the caller can keep its peak-memory maximum.
    static func upscaleX4(_ net: DRCT, src: TiledImageSupport.Source, tileSize: Int, cancel: CancelToken,
                          progress: @escaping @Sendable (RunProgress) throws -> Void, samplePeak: () -> Void) throws -> MLXArray {
        let W = src.width, H = src.height
        let netW = W * netScale, netH = H * netScale
        let tiles = try tilePlan(outW: netW, outH: netH, tileSize: tileSize)
        let n = tiles.count
        let blender = TileBlender(width: netW, height: netH, overlap: tileOverlap)
        for (i, t) in tiles.enumerated() {
            try cancel.check()
            try progress(RunProgress(tile: i, tiles: n, phase: "model", fraction: Double(i) / Double(n)))
            let r0 = SeedVR2ImageRunner.sourceRect(for: t, scale: netScale, width: W, height: H)
            let (x0, y0, x1, y1) = contextRect(r0, width: W, height: H)
            let sw = x1 - x0, sh = y1 - y0
            let x = TiledImageSupport.unitImage(rgb48: src.rgb48, width: W, x: x0, y: y0, w: sw, h: sh)
                .expandedDimensions(axis: 0)
            let y = clip(net.upscale4x(x), min: 0, max: 1)[0]                      // [4sh, 4sw, 3] float32
            let ox = t.x - x0 * netScale, oy = t.y - y0 * netScale
            blender.add(y[oy ..< (oy + t.h), ox ..< (ox + t.w), 0...], at: t)
            samplePeak()
            Memory.clearCache()
            try progress(RunProgress(tile: i, tiles: n, phase: "model", fraction: Double(i + 1) / Double(n)))
        }
        try cancel.check()
        return blender.result()
    }

    func renderFloat(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                     progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> Rendered {
        guard r.model == "drct", let modelPath = r.weights.model else { throw EngineError("not a drct request") }
        guard r.scale == 2 || r.scale == 4 else { throw EngineError("drct supports scale 2 or 4 (got \(r.scale))") }
        let file = URL(fileURLWithPath: modelPath)
        guard FileManager.default.fileExists(atPath: file.path) else {
            throw EngineError("model: file not found: \(file.path)")
        }

        let W = src.width, H = src.height
        let netW = W * Self.netScale, netH = H * Self.netScale
        _ = try Self.tilePlan(outW: netW, outH: netH, tileSize: r.tileSize)    // a bad tile size fails before the weights load

        let key = TiledImageSupport.identityKey([file])
        if let k = loadedKey, k != key { unload() }
        Memory.peakMemory = 0
        var peakBytes = 0
        func samplePeak() { peakBytes = max(peakBytes, Memory.peakMemory) }

        try cancel.check()
        if model == nil {
            model = try DRCT(safetensors: file, dtype: .float16)
            loadedKey = key
        }
        let net = model!
        samplePeak()

        var result = try Self.upscaleX4(net, src: src, tileSize: r.tileSize, cancel: cancel, progress: progress, samplePeak: samplePeak)
        var outW = netW, outH = netH
        if r.scale == 2 {
            // exact 2x2 box (area average) of the x4 result
            outW = W * 2; outH = H * 2
            result = result.reshaped(outH, 2, outW, 2, 3).mean(axes: [1, 3])
        }
        samplePeak()
        return Rendered(image: result, width: outW, height: outH, peakBytes: peakBytes)
    }
}
