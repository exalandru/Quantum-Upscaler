import Foundation
import MLX
import SeedVR2MLX

/// A loaded dedicated anime / illustration upscaler behind one interface (image runner and video stage both use it): a picture in
/// 0...1 goes in, `nativeScale` times larger comes out.
public protocol AnimeUpscaling: AnyObject {
    /// The factor of one network pass (the checkpoint's own scale).
    var nativeScale: Int { get }
    /// Number of tiles one pass over a `width x height` picture runs (progress).
    func tileCount(width: Int, height: Int) -> Int
    /// float32 [H, W, 3] in 0...1 -> float32 [nativeScale H, nativeScale W, 3] clamped to 0...1. `onTiles` gets the finished tile count
    /// of this pass (after each evaluated batch); it may throw to stop the run.
    func upscale(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)?) throws -> MLXArray
}

/// The model families a job names (`family`): `compact` (SRVGGNetCompact: realesr-animevideov3, 2xHFA2kCompact, AnimeJaNai ...),
/// `rrdb` (RRDBNet: RealESRGAN_x4plus(_anime_6B), 4xHFA2k, AnimeSharp ...), `cugan` (Real-CUGAN UpCunet2x / 3x / 4x).
public enum AnimeModel {
    public static let families = ["compact", "rrdb", "cugan"]

    /// Tile geometry of the engine's tiling of the two convolutional families, in source pixels: the tile core and the halo that covers
    /// the receptive field of the compact nets (<= 18 px) and is the RRDB halo of the golden tile_process runs (24 px).
    static let compactTile = (core: 320, pad: 32), rrdbTile = (core: 192, pad: 24)
    /// Real-CUGAN's long-side target per tile (see `RealCUGANNet.autoTileMode`).
    static let cuganTile = 288

    /// Loads the weight file (engine format, fp16 at rest) as the production fp16 network. `params`: `act` (compact nets whose weights
    /// carry no PReLU slopes: relu or leakyrelu), `tile_mode` (cugan: the official tile_mode, absent = automatic).
    public static func load(family: String, file: URL, params: [String: Any] = [:]) throws -> AnimeUpscaling {
        switch family {
        case "compact": return CompactUpscaler(net: try CompactNet(file: file, act: params["act"] as? String, dtype: .float16))
        case "rrdb": return RRDBUpscaler(net: try RRDBNet(file: file, dtype: .float16))
        case "cugan": return CuganUpscaler(net: try RealCUGANNet(file: file, dtype: .float16), tileMode: (params["tile_mode"] as? NSNumber)?.intValue)
        default: throw EngineError("unknown anime family '\(family)' (\(families.joined(separator: ", ")))")
        }
    }

    /// Tile count of a `width x height` source pass before any weight is read: from the family and the checkpoint's native scale
    /// (`netScale`), which the job states and the loaded weights are checked against.
    public static func tileCount(family: String, netScale: Int, width: Int, height: Int, tileMode: Int? = nil) -> Int {
        switch family {
        case "compact": return TiledSuperResolution.tileCount(height: height, width: width, core: compactTile.core)
        case "rrdb": return TiledSuperResolution.tileCount(height: height, width: width, core: rrdbTile.core)
        default:
            let mode = tileMode ?? RealCUGANNet.autoTileMode(height: height, width: width, target: cuganTile)
            return RealCUGANNet.tileCount(scale: netScale, height: height, width: width, tileMode: mode)
        }
    }

    /// Number of network passes to reach a picture at least `target` pixels wide from `width` (a x2 net asked for x4 runs twice).
    public static func passes(nativeScale: Int, width: Int, targetWidth: Int) -> Int {
        var n = 1, w = width * nativeScale
        while w < targetWidth && n < 3 { n += 1; w *= nativeScale }
        return n
    }

    /// One picture to the target size: the net's passes, then the stage's antialiased bicubic resize to the cover size and the centred
    /// crop (`HoneFrame.resizeToTarget`; the identity when the size already matches). float32 [H, W, 3] -> float32 [th, tw, 3].
    /// `onTiles(pass, finished, tilesPerPass)` reports progress.
    public static func render(_ net: AnimeUpscaling, _ rgb: MLXArray, width w: Int, height h: Int, tw: Int, th: Int,
                              onTiles: ((Int, Int, Int) throws -> Void)? = nil) throws -> MLXArray {
        let g = MediaGeometry.coverGeometry(w: w, h: h, tw: tw, th: th)
        let passes = passes(nativeScale: net.nativeScale, width: w, targetWidth: g.rw)
        var x = rgb
        var cw = w, ch = h
        for p in 0 ..< passes {
            let n = net.tileCount(width: cw, height: ch)
            x = try net.upscale(x) { finished in try onTiles?(p, finished, n) }
            cw *= net.nativeScale; ch *= net.nativeScale
        }
        if (cw, ch) == (tw, th) { return x }
        return HoneFrame.resizeToTarget(x, width: w, height: h, tw: tw, th: th)
    }
}

/// SRVGGNetCompact nets: tiles of 320 px with a 32 px halo clipped at the picture border (the official tile_process windows), fp16.
final class CompactUpscaler: AnimeUpscaling {
    let net: CompactNet
    init(net: CompactNet) { self.net = net }
    var nativeScale: Int { net.config.scale }
    func tileCount(width: Int, height: Int) -> Int { AnimeModel.tileCount(family: "compact", netScale: nativeScale, width: width, height: height) }
    func upscale(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)?) throws -> MLXArray {
        try net.srTiled(rgb, core: AnimeModel.compactTile.core, pad: AnimeModel.compactTile.pad, edge: .clip, dtype: .float16, onTiles: onTiles)
    }
}

/// RRDBNet nets: tiles of 192 px with a 24 px halo clipped at the picture border (the golden's tile_process numbers), fp16.
final class RRDBUpscaler: AnimeUpscaling {
    let net: RRDBNet
    init(net: RRDBNet) { self.net = net }
    var nativeScale: Int { net.config.scale }
    func tileCount(width: Int, height: Int) -> Int { AnimeModel.tileCount(family: "rrdb", netScale: nativeScale, width: width, height: height) }
    func upscale(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)?) throws -> MLXArray {
        try net.srTiled(rgb, core: AnimeModel.rrdbTile.core, pad: AnimeModel.rrdbTile.pad, edge: .clip, dtype: .float16, onTiles: onTiles)
    }
}

/// Real-CUGAN: the official tiled mode (SE means over the tiles), fp16.
final class CuganUpscaler: AnimeUpscaling {
    let net: RealCUGANNet
    let tileMode: Int?
    init(net: RealCUGANNet, tileMode: Int?) { self.net = net; self.tileMode = tileMode }
    var nativeScale: Int { net.scale }
    func mode(_ w: Int, _ h: Int) -> Int { tileMode ?? RealCUGANNet.autoTileMode(height: h, width: w, target: AnimeModel.cuganTile) }
    func tileCount(width: Int, height: Int) -> Int { net.tileCount(height: height, width: width, tileMode: mode(width, height)) }
    func upscale(_ rgb: MLXArray, onTiles: ((Int) throws -> Void)?) throws -> MLXArray {
        try net.upscale(rgb, tileMode: mode(rgb.dim(1), rgb.dim(0)), dtype: .float16, onTiles: onTiles)
    }
}
