import Foundation
import MLX
import SeedVR2MLX

/// The tiled run shared by the fully convolutional x-scale networks (Hone and the anime nets): tiles of `core` source pixels with a
/// `pad` pixel halo, tiles whose windows have the same size run as one batch, each tile's core is clamped to 0...1.
public enum TiledSuperResolution {
    /// How a tile's halo is made at the picture's border.
    public enum Edge {
        /// The picture is replicate-padded by the halo first (Hone's reference, hone.sr_x4): border tiles see replicated pixels.
        case replicate
        /// The tile window is clipped to the picture, so the network's own zero padding acts at the border exactly as it does on
        /// the whole picture (the official RealESRGANer.tile_process windows); the tiled result equals the whole-picture result
        /// wherever the halo covers the receptive field.
        case clip
    }

    /// One tile: the window it is computed from (rows / columns of the possibly padded picture) and the part of the result it owns.
    struct TileJob { let y0: Int, y1: Int, x0: Int, x1: Int; let cropY: Int, cropX: Int, cropH: Int, cropW: Int; let rowKey: Int, colKey: Int }

    /// The tile windows of an `H x W` picture.
    static func jobs(height H: Int, width W: Int, scale s: Int, core: Int, pad p: Int, edge: Edge) -> [TileJob] {
        var jobs: [TileJob] = []
        for (y0, y1) in HoneMath.tileRanges(H, core: core) { for (x0, x1) in HoneMath.tileRanges(W, core: core) {
            switch edge {
            case .replicate:
                jobs.append(TileJob(y0: y0, y1: y1 + 2 * p, x0: x0, x1: x1 + 2 * p, cropY: p * s, cropX: p * s, cropH: (y1 - y0) * s, cropW: (x1 - x0) * s, rowKey: y0, colKey: x0))
            case .clip:
                let wy0 = max(y0 - p, 0), wy1 = min(y1 + p, H), wx0 = max(x0 - p, 0), wx1 = min(x1 + p, W)
                jobs.append(TileJob(y0: wy0, y1: wy1, x0: wx0, x1: wx1, cropY: (y0 - wy0) * s, cropX: (x0 - wx0) * s, cropH: (y1 - y0) * s, cropW: (x1 - x0) * s, rowKey: y0, colKey: x0))
            }
        } }
        return jobs
    }

    /// Number of tiles of an `H x W` picture.
    public static func tileCount(height: Int, width: Int, core: Int) -> Int {
        HoneMath.tileRanges(height, core: core).count * HoneMath.tileRanges(width, core: core).count
    }

    /// float32 [H, W, 3] in 0...1 -> float32 [scale H, scale W, 3]. `forward` maps a batch [N, h, w, 3] of `dtype` to [N, scale h, scale w, 3].
    /// `onTiles` is called with the number of tiles finished after each batch has been evaluated; it may throw to stop the run.
    public static func run(_ rgb: MLXArray, scale s: Int, core: Int, pad p: Int, edge: Edge, dtype: DType,
                           forward: (MLXArray) -> MLXArray, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        let H = rgb.dim(0), W = rgb.dim(1)
        let ys = HoneMath.tileRanges(H, core: core), xs = HoneMath.tileRanges(W, core: core)
        let xp: MLXArray
        switch edge {
        case .replicate:
            let rows = MLXArray((-p ..< H + p).map { Int32(min(max($0, 0), H - 1)) })
            let cols = MLXArray((-p ..< W + p).map { Int32(min(max($0, 0), W - 1)) })
            xp = rgb.take(rows, axis: 0).take(cols, axis: 1).asType(dtype)
        case .clip:
            xp = rgb.asType(dtype)
        }
        // tiles whose windows have the same size run as one batch (identical per-tile results: convolution has no cross-batch terms)
        var groups: [String: [TileJob]] = [:]
        var order: [String] = []
        for j in jobs(height: H, width: W, scale: s, core: core, pad: p, edge: edge) {
            let key = "\(j.y1 - j.y0)x\(j.x1 - j.x0)"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(j)
        }
        var rowsOut: [Int: [Int: MLXArray]] = [:]
        var finished = 0
        for key in order {
            let tiles = groups[key]!
            let batch = stacked(tiles.map { xp[$0.y0 ..< $0.y1, $0.x0 ..< $0.x1] }, axis: 0)
            let res = forward(batch)
            if onTiles != nil { eval(res) }
            finished += tiles.count
            try onTiles?(finished)
            for (i, j) in tiles.enumerated() {
                let part = res[i, j.cropY ..< j.cropY + j.cropH, j.cropX ..< j.cropX + j.cropW]
                rowsOut[j.rowKey, default: [:]][j.colKey] = clip(part, min: 0, max: 1)
            }
        }
        let band = ys.map { (y0, _) in concatenated(xs.map { (x0, _) in rowsOut[y0]![x0]! }, axis: 1) }
        return concatenated(band, axis: 0).asType(.float32)
    }
}
