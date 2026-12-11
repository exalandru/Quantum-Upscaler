import DRCTMLX
import Foundation
import Imaging
import MLX
import SeedVR2MLX

/// Still-image runner of the photo transformer upscalers (`model: "photo"`; families dat, hat, swinir). One x4 network, fp16 compute, tiled as the
/// family's reference implementation tiles (`OfficialTiling`: DAT `use_chop`, HAT `tile_process` with the reference's example tile 256 / pad 32),
/// SwinIR `main_test_swinir.py`: mirrored padding, whole picture or 256 px tiles with 32 px averaged overlaps), the result clamped to 0...1; a x2 request is the exact 2 x 2
/// area average of the x4 result (as the DRCT runner). One model resident: cached by weight file identity and family.
public final class PhotoImageRunner: @unchecked Sendable {
    public static let families = ["dat", "hat", "swinir"]
    static let netScale = 4
    /// HAT's `tile_process` settings (source pixels): the reference's tile example (options/test/HAT_tile_example.yml).
    public static let hatTile = (size: 256, pad: 32)
    /// SwinIR's tiles: a padded picture larger than `swinIRTileLimit` on a side is tiled with `--tile_overlap` 32 (see `OfficialTiling.swinIRTile`).
    public static let swinIRTileLimit = 256
    static let swinIROverlap = 32

    private enum Net {
        case dat(DAT), hat(HAT), swinir(SwinIR)
        func upscale4x(_ x: MLXArray) -> MLXArray {
            switch self {
            case .dat(let n): return n.upscale4x(x)
            case .hat(let n): return n.upscale4x(x)
            case .swinir(let n): return n.upscale4x(x)
            }
        }
    }

    private let hatTiling: (size: Int, pad: Int)
    private let swinIRLimit: Int

    /// `hatTiling` overrides HAT's tile size / pad (multiples of the window 16) and `swinIRTileLimit` SwinIR's tile limit (a multiple of the
    /// window 8); production uses the defaults.
    public init(hatTiling: (size: Int, pad: Int) = PhotoImageRunner.hatTile, swinIRTileLimit: Int = PhotoImageRunner.swinIRTileLimit) {
        self.hatTiling = hatTiling; swinIRLimit = swinIRTileLimit
    }

    /// SwinIR's `--tile` for a source of `srcW x srcH` (nil = the whole padded picture).
    static func swinIRTile(srcW: Int, srcH: Int, limit: Int) -> Int? {
        let p = OfficialTiling.swinIRPaddedSize(height: srcH, width: srcW, window: 8)
        return OfficialTiling.swinIRTile(paddedHeight: p.height, paddedWidth: p.width, limit: limit, overlap: swinIROverlap, window: 8)
    }

    private var net: Net?
    private var loadedKey: String?

    public var isLoaded: Bool { net != nil }

    public func unload() {
        net = nil; loadedKey = nil
        Memory.clearCache()
    }

    /// Number of reference tiles of a `srcW x srcH` source: the protocol's `tiles` count.
    static func tileCount(family: String, srcW: Int, srcH: Int) -> Int {
        switch family {
        case "dat": return OfficialTiling.chopCount(height: srcH, width: srcW)
        case "hat": return OfficialTiling.tileProcessCount(height: srcH, width: srcW, window: 16, size: hatTile.size)
        case "swinir":
            let p = OfficialTiling.swinIRPaddedSize(height: srcH, width: srcW, window: 8)
            return OfficialTiling.swinIRTileCount(paddedHeight: p.height, paddedWidth: p.width,
                                                  tile: swinIRTile(srcW: srcW, srcH: srcH, limit: swinIRTileLimit), overlap: swinIROverlap)
        default: return 1
        }
    }

    /// The protocol's tile list: one entry per reference tile (the geometry of a tile is the reference's own, not reported; each entry
    /// carries the whole output size).
    static func tilePlan(request r: ModelRequest, srcW: Int, srcH: Int) -> [Tile] {
        guard let p = r.photo else { return [] }
        return (0 ..< tileCount(family: p.family, srcW: srcW, srcH: srcH)).map { _ in Tile(x: 0, y: 0, w: srcW * netScale, h: srcH * netScale) }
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
        try renderFloat(r, src: try TiledImageSupport.source(from: input, region: r.regionTile), cancel: cancel, progress: progress).stageRender()
    }

    func renderFloat(_ r: ModelRequest, src: TiledImageSupport.Source, cancel: CancelToken,
                     progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> Rendered {
        guard r.model == "photo", let p = r.photo, let path = r.weights.model else { throw EngineError("not a photo request") }
        guard r.scale == 2 || r.scale == 4 else { throw EngineError("photo supports scale 2 or 4 (got \(r.scale))") }
        guard Self.families.contains(p.family) else { throw EngineError("photo.family '\(p.family)' is not \(Self.families.joined(separator: ", "))") }
        let file = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: file.path) else { throw EngineError("model: file not found: \(file.path)") }

        let W = src.width, H = src.height
        let key = TiledImageSupport.identityKey([file]) + "|\(p.family)"
        if let k = loadedKey, k != key { unload() }
        Memory.peakMemory = 0
        var peakBytes = 0
        func samplePeak() { peakBytes = max(peakBytes, Memory.peakMemory) }

        try cancel.check()
        if net == nil {
            switch p.family {
            case "dat": net = .dat(try DAT(safetensors: file, dtype: .float16))
            case "hat": net = .hat(try HAT(safetensors: file, dtype: .float16))
            case "swinir": net = .swinir(try SwinIR(safetensors: file, dtype: .float16))
            default: throw EngineError("photo.family '\(p.family)' has no loader")
            }
            loadedKey = key
        }
        let network = net!
        samplePeak()

        let x = TiledImageSupport.unitImage(rgb48: src.rgb48, width: W, x: 0, y: 0, w: W, h: H).expandedDimensions(axis: 0)
        let report: (Int, Int) throws -> Void = { done, total in
            samplePeak()
            Memory.clearCache()
            try cancel.check()
            try progress(RunProgress(tile: done - 1, tiles: total, phase: "model", fraction: Double(done) / Double(total)))
        }
        let y: MLXArray
        switch p.family {
        case "dat": y = try OfficialTiling.chop(x, net: { network.upscale4x($0) }, onTile: report)
        case "swinir":
            y = try OfficialTiling.swinIR(x, window: 8, tile: Self.swinIRTile(srcW: W, srcH: H, limit: swinIRLimit), overlap: Self.swinIROverlap,
                                          net: { network.upscale4x($0) }, onTile: report)
        case "hat": y = try OfficialTiling.tileProcess(x, window: 16, size: hatTiling.size, pad: hatTiling.pad, net: { network.upscale4x($0) }, onTile: report)
        default: throw EngineError("photo.family '\(p.family)' has no tiling")
        }
        try cancel.check()
        var result = clip(y, min: 0, max: 1)[0]                                    // [4H, 4W, 3] float32
        var outW = W * Self.netScale, outH = H * Self.netScale
        if r.scale == 2 {
            outW = W * 2; outH = H * 2
            result = result.reshaped(outH, 2, outW, 2, 3).mean(axes: [1, 3])
        }
        eval(result)
        samplePeak()
        return Rendered(image: result, width: outW, height: outH, peakBytes: peakBytes, estimates: nil)
    }
}
