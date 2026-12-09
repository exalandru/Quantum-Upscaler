import Foundation
import MLX
import Imaging
import SeedVR2MLX

/// One still-image upscaling request (brief B1c-runner.md §1).
public struct SeedVR2ImageRequest: Sendable {
    public var model: String            // "3b" | "7b" | "7b_sharp" (DiTConfig.forModel keys)
    public var input: URL, output: URL
    public var format: ImageFormat
    public var scale: Int               // 1...4
    public var seed: UInt64
    public var colourFix: Bool          // true -> ColourCorrection .lab, false -> .none
    public var region: Tile?            // SOURCE pixels, clamped to the image
    public var tileSize: Int            // 0 = default 2048 (output px)
    public var dit: URL, vae: URL, textPos: URL
    public var bits: Int, groupSize: Int   // the DiT quantisation (from the request, as the video job carries it)

    public init(model: String, input: URL, output: URL, format: ImageFormat, scale: Int,
                seed: UInt64, colourFix: Bool, region: Tile?, tileSize: Int,
                dit: URL, vae: URL, textPos: URL, bits: Int, groupSize: Int) {
        self.model = model; self.input = input; self.output = output; self.format = format
        self.scale = scale; self.seed = seed; self.colourFix = colourFix
        self.region = region; self.tileSize = tileSize
        self.dit = dit; self.vae = vae; self.textPos = textPos; self.bits = bits; self.groupSize = groupSize
    }
}

/// Progress of one `SeedVR2ImageRunner.run`: `tile` is the 0-based output tile being processed,
/// `tiles` the total, `phase` one of "encode" / "dit" / "decode", and `fraction` the overall run
/// progress in [0, 1] (tiles in order; within a tile the three phases share it in order).
public struct RunProgress: Sendable {
    public var tile: Int
    public var tiles: Int
    public var phase: String
    public var fraction: Double

    public init(tile: Int, tiles: Int, phase: String, fraction: Double) {
        self.tile = tile; self.tiles = tiles; self.phase = phase; self.fraction = fraction
    }
}

public struct RunResult: Sendable {
    public var width: Int
    public var height: Int
    public var seconds: Double
    public var peakGB: Double
    /// Hone: the auto values estimated on the whole picture (noise, details, sharpen), shown by the app's Auto sliders.
    public var estimates: [String: Double]?

    public init(width: Int, height: Int, seconds: Double, peakGB: Double, estimates: [String: Double]? = nil) {
        self.width = width; self.height = height; self.seconds = seconds; self.peakGB = peakGB; self.estimates = estimates
    }
}

/// SeedVR2 still-image upscaler: per output tile, VAE encode -> one DiT step -> VAE decode, the
/// tiles blended with `TileBlender(overlap: 128)`, optional LAB colour correction against the
/// model frame (as QU's `finalise` does). The models stay loaded between calls; a different
/// weight set (model name or file identity) unloads first.
///
/// `progress` must be `@escaping` because the VAE/DiT progress hooks report through it (the brief's
/// signature omits the attribute; it is mechanically required — a non-escaping parameter cannot be
/// captured by the stored hooks).
public final class SeedVR2ImageRunner {
    /// Single-pass threshold (brief): output pixels <= 8_294_400 run as one tile.
    static let singlePassPixelBudget = 8_294_400
    static let tileOverlap = 128
    static let defaultTileSize = 2048

    private var loadedKey: String?
    private var vae: SeedVR2VAE?
    private var dit: SeedVR2DiT?
    private var txt: MLXArray?

    public init() {
        // Same guard as SeedVR2Engine.init: Winograd conv3d silently reserves 40-75 GB.
        SeedVR2Engine.configureMLX()
    }

    public var isLoaded: Bool { vae != nil || dit != nil }
    /// Component-level residency, for the serve layer's `loading` events (protocol `what` values).
    public var isVAELoaded: Bool { vae != nil }
    public var isDiTLoaded: Bool { dit != nil }

    public func unload() {
        vae = nil; dit = nil; txt = nil; loadedKey = nil
        Memory.clearCache()
    }

    /// The source pixels an output tile reads, per the brief:
    /// x0 = floor(t.x/scale), y0 = floor(t.y/scale),
    /// x1 = min(width, ceil((t.x+t.w)/scale)), y1 = min(height, ceil((t.y+t.h)/scale)).
    /// `scale` must be >= 1; the rect is always inside the image and its scaled extent covers the tile.
    public static func sourceRect(for t: Tile, scale: Int, width: Int, height: Int) -> (x0: Int, y0: Int, x1: Int, y1: Int) {
        precondition(scale >= 1, "scale >= 1")
        let x0 = t.x / scale                                   // floor (tiles are non-negative)
        let y0 = t.y / scale
        let x1 = min(width, (t.x + t.w + scale - 1) / scale)   // ceil((t.x+t.w)/scale), clamped
        let y1 = min(height, (t.y + t.h + scale - 1) / scale)
        return (x0, y0, x1, y1)
    }

    /// Sub-rect of an rgb48 (native-endian UInt16, [height, width, 3] interleaved) as fresh Data.
    static func cropRGB48(_ data: Data, width: Int, x: Int, y: Int, w: Int, h: Int) -> Data {
        precondition(x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= width, "crop out of bounds")
        var out = Data(count: w * h * 6)
        data.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                let src = srcRaw.bindMemory(to: UInt16.self)
                let dst = dstRaw.bindMemory(to: UInt16.self)
                for row in 0..<h {
                    let s = ((y + row) * width + x) * 3
                    let d = row * w * 3
                    for c in 0..<(w * 3) { dst[d + c] = src[s + c] }
                }
            }
        }
        return out
    }

    /// Tiling rule (brief B1d §1): a single pass ONLY when `tileSize == 0` and the output is within
    /// the pixel budget; otherwise `TilePlan.make(width:height:tile:overlap:)` with the engine
    /// default tile (2048) when `tileSize == 0`, else the requested tile. Throws for a non-zero
    /// `tileSize` that is not greater than the overlap (TilePlan's precondition).
    public static func tilePlan(outW: Int, outH: Int, tileSize: Int) throws -> [Tile] {
        if tileSize != 0 {
            guard tileSize > tileOverlap else {
                throw EngineError("tileSize must be 0 or greater than the tile overlap (\(tileOverlap)); got \(tileSize)")
            }
        }
        if tileSize == 0 && outW * outH <= singlePassPixelBudget {
            return [Tile(x: 0, y: 0, w: outW, h: outH)]
        }
        return TilePlan.make(width: outW, height: outH,
                             tile: tileSize == 0 ? defaultTileSize : tileSize,
                             overlap: tileOverlap)
    }

    /// Region clamped to the image (origin >= 0, far edges <= W/H); throws when the region is
    /// empty after clamping. A nil region is the whole image. Output size = rect × scale.
    public static func clampedRegionRect(width: Int, height: Int, region: Tile?) throws -> (x0: Int, y0: Int, w: Int, h: Int) {
        guard let reg = region else { return (0, 0, width, height) }
        let x0 = max(0, reg.x), y0 = max(0, reg.y)
        let x1 = min(width, reg.x + reg.w), y1 = min(height, reg.y + reg.h)
        guard x1 > x0 && y1 > y0 else {
            throw EngineError("region \(reg.x),\(reg.y) \(reg.w)x\(reg.h) is empty after clamping to \(width)x\(height)")
        }
        return (x0, y0, x1 - x0, y1 - y0)
    }

    public func run(
        _ r: SeedVR2ImageRequest,
        cancel: CancelToken,
        progress: @escaping (RunProgress) throws -> Void
    ) throws -> RunResult {
        let started = Date()
        guard (1...4).contains(r.scale) else { throw EngineError("scale must be 1...4 (got \(r.scale))") }

        // read the input, crop to the region (clamped; empty -> error), render, write
        let decoded = try ImageFile.read(r.input)
        let out = try renderFloat(r, input: StageImage(width: decoded.width, height: decoded.height, rgb48: decoded.rgb48),
                                  cancel: cancel, progress: progress)
        // write: [outH, outW, 3] in [0,1] -> rgb48 (x65535, +0.5, clamp) -> file.
        // On cancel/error nothing is written (this is the last step; ImageFile cleans .part).
        let scaled = clip(out.image, min: 0, max: 1) * 65535.0 + 0.5
        let u16 = scaled.asType(.uint16)
        eval(u16)
        let rgb48Out = u16.asArray(UInt16.self).withUnsafeBufferPointer { Data(buffer: $0) }
        try ImageFile.write(rgb48: rgb48Out, width: out.width, height: out.height,
                            colorSpace: decoded.colorSpace, format: r.format, to: r.output)
        return RunResult(width: out.width, height: out.height,
                         seconds: Date().timeIntervalSince(started),
                         peakGB: Double(out.peakBytes) / 1e9)
    }

    /// One stage of a chain: the picture in memory in (cropped to `r.region`), the picture in memory out (16-bit).
    public func render(_ r: SeedVR2ImageRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping (RunProgress) throws -> Void) throws -> StageRender {
        try renderFloat(r, input: input, cancel: cancel, progress: progress).stageRender()
    }

    func renderFloat(_ r: SeedVR2ImageRequest, input: StageImage, cancel: CancelToken,
                     progress: @escaping (RunProgress) throws -> Void) throws -> Rendered {
        guard (1...4).contains(r.scale) else { throw EngineError("scale must be 1...4 (got \(r.scale))") }
        var W = input.width, H = input.height
        var rgb48 = input.rgb48
        if r.region != nil {
            let rect = try Self.clampedRegionRect(width: W, height: H, region: r.region)
            rgb48 = Self.cropRGB48(rgb48, width: W, x: rect.x0, y: rect.y0, w: rect.w, h: rect.h)
            W = rect.w; H = rect.h
        }

        // 2. tile plan in output pixels (brief B1d §1: single pass ONLY when tileSize == 0 and
        // the output is within the pixel budget; otherwise TilePlan with default 2048 or tileSize)
        let outW = W * r.scale, outH = H * r.scale
        let tiles = try Self.tilePlan(outW: outW, outH: outH, tileSize: r.tileSize)
        let blender = TileBlender(width: outW, height: outH, overlap: Self.tileOverlap)
        let n = tiles.count

        // 3. weights: a missing file throws before anything is loaded
        for (name, u) in [("dit", r.dit), ("vae", r.vae), ("textPos", r.textPos)] {
            guard FileManager.default.fileExists(atPath: u.path) else {
                throw EngineError("\(name): file not found: \(u.path)")
            }
        }
        let key = r.model + "|q\(r.bits)g\(r.groupSize)|" + TiledImageSupport.identityKey([r.dit, r.vae, r.textPos])
        if let k = loadedKey, k != key { unload() }

        // peakGB = Memory.peakMemory max over the run; the pipeline resets the counter per phase and
        // records the per-phase peaks in `stats`, so both the direct samples and the stats feed it.
        var peakBytes = Memory.peakMemory
        func samplePeak(_ extraGB: [Double] = []) {
            var p = max(peakBytes, Memory.peakMemory)
            for g in extraGB { p = max(p, Int(g * 1e9)) }
            peakBytes = p
        }

        if vae == nil {
            vae = try SeedVR2VAE.load(from: r.vae, dtype: .float16)
            loadedKey = key
        }
        if dit == nil {
            let loaded = try SeedVR2DiT.load(from: r.dit, config: DiTConfig.forModel(r.model), dtype: .bfloat16)
            try loaded.checkQuantisation(bits: r.bits, groupSize: r.groupSize)
            dit = loaded
            let arrays = try loadSafetensors(r.textPos)
            guard var e = arrays["emb"] else { throw EngineError("text_pos.safetensors has no \"emb\" tensor") }
            if e.ndim == 3 { e = e[0] }   // drop a leading batch dim, as QU's SeedVR2Engine.run
            txt = e
            loadedKey = key
        }
        samplePeak()

        // 4. progress + cancellation hooks (vae.onTile and dit.onBlock), per the brief
        var currentTile = 0
        let vaeModel = vae!, ditModel = dit!, txtArr = txt!
        defer {
            vaeModel.onTile = nil; vaeModel.onSlice = nil
            ditModel.onBlock = nil
        }
        vaeModel.onTile = { stage in
            try cancel.check()
            samplePeak()
            let sub: Double = stage == "encode" ? 0.25 : 0.75
            try progress(RunProgress(tile: currentTile, tiles: n, phase: stage,
                                     fraction: min(1.0, (Double(currentTile) + sub) / Double(n))))
        }
        ditModel.onBlock = { i, nb in
            try cancel.check()
            samplePeak()
            let sub = 0.34 + 0.32 * Double(i) / Double(max(nb, 1))
            try progress(RunProgress(tile: currentTile, tiles: n, phase: "dit",
                                     fraction: min(1.0, (Double(currentTile) + sub) / Double(n))))
        }

        // 5. one pipeline pass per output tile
        for (i, t) in tiles.enumerated() {
            try cancel.check()
            currentTile = i
            try progress(RunProgress(tile: i, tiles: n, phase: "encode", fraction: Double(i) / Double(n)))

            let (x0, y0, x1, y1) = Self.sourceRect(for: t, scale: r.scale, width: W, height: H)
            let sw = x1 - x0, sh = y1 - y0
            let resizedW = sw * r.scale, resizedH = sh * r.scale
            let crop = Self.cropRGB48(rgb48, width: W, x: x0, y: y0, w: sw, h: sh)

            // model input [pad16(resizedH), pad16(resizedW), 3] in [-1,1] -> [1, 1, H', W', 3]
            let frame = ImageOps.modelFrame(rgb48: crop, width: sw, height: sh,
                                            resized: (w: resizedW, h: resizedH), dtype: .float16)
            let input = frame.expandedDimensions(axis: 0).expandedDimensions(axis: 0)

            // pipeline `tile` stays at its default VAE tiling
            let pipeline = SeedVR2Pipeline(vae: vaeModel, dit: ditModel)
            let y = try pipeline.run(video: input, txt: txtArr, seed: r.seed)   // [1,1,H',W',3] in [-1,1]
            samplePeak([pipeline.stats.encodePeakGB, pipeline.stats.ditPeakGB, pipeline.stats.decodePeakGB])

            // frame 0, cropped to the resized size
            let out = y[0, 0][0 ..< resizedH, 0 ..< resizedW, 0...]
            let style = frame[0 ..< resizedH, 0 ..< resizedW, 0...].expandedDimensions(axis: 0)
            let method: ColourCorrection.Method = r.colourFix ? .lab : .none
            let corrected = ColourCorrection.apply(method, content: out.expandedDimensions(axis: 0),
                                                   style: method == .none ? nil : style)   // float32 [1,h,w,3] in [-1,1]
            let unit = (corrected * 0.5 + 0.5)[0]                                         // [h, w, 3] float32 in [0,1]

            // the part of the tile result, cut at (t.x - x0*scale, t.y - y0*scale), size t.w x t.h
            let ox = t.x - x0 * r.scale, oy = t.y - y0 * r.scale
            blender.add(unit[oy ..< (oy + t.h), ox ..< (ox + t.w), 0...], at: t)
            try progress(RunProgress(tile: i, tiles: n, phase: "decode", fraction: (Double(i) + 1.0) / Double(n)))
            Memory.clearCache()
            samplePeak()
        }

        let result = blender.result()
        samplePeak()
        return Rendered(image: clip(result, min: 0, max: 1), width: outW, height: outH, peakBytes: peakBytes)
    }
}
