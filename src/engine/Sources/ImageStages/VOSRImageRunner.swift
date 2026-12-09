import Foundation
import MLX
import Imaging
import SeedVR2MLX
import VOSRMLX

/// VOSR 2.0 still-image runner (fp16 production path). Output-space tiles via `TilePlan`
/// (2048 output px, overlap 128; one tile when the output fits 2048x2048); each tile is one
/// `VOSRPipeline.upscale` on its source crop with the request seed and the wavelet colour fix.
/// The pipeline's own latent DiT tiling stays inside. Scales 1, 2, 4.
public final class VOSRImageRunner: @unchecked Sendable {
    static let tileOverlap = 128
    static let defaultTileSize = 2048

    private var pipeline: VOSRPipeline?
    private var loadedKey: String?

    public init() {}

    public var isLoaded: Bool { pipeline != nil }

    public func unload() {
        pipeline = nil; loadedKey = nil
        Memory.clearCache()
    }

    public static func tilePlan(outW: Int, outH: Int, tileSize: Int) throws -> [Tile] {
        if tileSize != 0 && tileSize <= tileOverlap {
            throw EngineError("tileSize must be 0 or greater than the tile overlap (\(tileOverlap)); got \(tileSize)")
        }
        return TilePlan.make(width: outW, height: outH,
                             tile: tileSize == 0 ? defaultTileSize : tileSize, overlap: tileOverlap)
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

    func renderFloat(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                     progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> Rendered {
        guard r.model == "vosr", let w = Optional(r.weights), let dit = w.dit, let ditArgs = w.ditArgs, let vae = w.vae,
              let vaeConfig = w.vaeConfig, let dino = w.dino else { throw EngineError("not a vosr request") }
        guard [1, 2, 4].contains(r.scale) else { throw EngineError("vosr supports scale 1, 2 or 4 (got \(r.scale))") }
        guard let seed = r.seed else { throw EngineError("vosr requires a seed") }
        let files = [dit, ditArgs, vae, vaeConfig, dino].map { URL(fileURLWithPath: $0) }

        let W = src.width, H = src.height
        let outW = W * r.scale, outH = H * r.scale
        let tiles = try Self.tilePlan(outW: outW, outH: outH, tileSize: r.tileSize)
        let n = tiles.count
        let blender = TileBlender(width: outW, height: outH, overlap: Self.tileOverlap)

        let key = TiledImageSupport.identityKey(files)
        if let k = loadedKey, k != key { unload() }
        Memory.peakMemory = 0
        var peakBytes = 0
        func samplePeak() { peakBytes = max(peakBytes, Memory.peakMemory) }

        try cancel.check()
        if pipeline == nil {
            pipeline = try VOSRPipeline(dit: files[0], ditArgs: files[1], vae: files[2], vaeConfig: files[3], dino: files[4], dtype: .float16)
            loadedKey = key
        }
        let pipe = pipeline!
        samplePeak()

        for (i, t) in tiles.enumerated() {
            try cancel.check()
            let (x0, y0, x1, y1) = SeedVR2ImageRunner.sourceRect(for: t, scale: r.scale, width: W, height: H)
            let sw = x1 - x0, sh = y1 - y0
            let lq = TiledImageSupport.unitImage(rgb48: src.rgb48, width: W, x: x0, y: y0, w: sw, h: sh)
                .expandedDimensions(axis: 0)
            let tileIndex = i
            func report(_ phase: String, _ sub: Double) throws {
                try cancel.check()
                samplePeak()
                let fraction: Double = min(1.0, (Double(tileIndex) + sub) / Double(n))
                try progress(RunProgress(tile: tileIndex, tiles: n, phase: phase, fraction: fraction))
            }
            try report("encode", 0.0)
            let out = try pipe.upscale(lq: lq, scale: r.scale, seed: seed, colourFix: r.resolvedColourFix,
                                    onProgress: { k, m, phase in
                switch phase {
                case .encode: break                               // already reported above
                case .denoise:
                    // DINOv2 features are computed per DiT tile just before it (inside the pipeline).
                    let sub: Double = 0.1 + 0.75 * Double(k) / Double(max(m, 1))
                    try report("dino", sub)
                    try report("dit", sub + 0.01)
                case .decode: try report("decode", 0.9)
                }
            })
            let unit: MLXArray = out[0]                           // [sh*scale, sw*scale, 3] in [0,1]
            let ox: Int = t.x - x0 * r.scale
            let oy: Int = t.y - y0 * r.scale
            let rows: Range<Int> = oy ..< (oy + t.h)
            let cols: Range<Int> = ox ..< (ox + t.w)
            blender.add(unit[rows, cols, 0...], at: t)
            samplePeak()
            Memory.clearCache()
            try progress(RunProgress(tile: i, tiles: n, phase: "decode", fraction: Double(i + 1) / Double(n)))
        }

        try cancel.check()
        let result = blender.result()
        samplePeak()
        return Rendered(image: result, width: outW, height: outH, peakBytes: peakBytes)
    }
}
