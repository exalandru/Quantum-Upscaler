// The tiling of the reference implementations, reproduced for the photo models whose runner follows the reference:
//  - `tileProcess`: DRCT / HAT `*_model.py` `tile_process` (window padding, tiles of `size` with a `pad` halo, centres copied, no blending);
//  - `chop`: DAT `dat_model.py` `test` with `use_chop` (partitions of about 200 px with a 16 px shave, no blending);
//  - `swinIR`: SwinIR `main_test_swinir.py` (mirrored padding by a whole window, then the whole picture or `--tile` / `--tile_overlap`
//    tiles whose overlaps are averaged).
import Foundation
import MLX

public enum OfficialTiling {
    // MARK: tile_process (DRCT, HAT)

    /// Number of tiles `tileProcess` runs for an h x w picture (the window padding does not change the count of a multiple-of-window size).
    public static func tileProcessCount(height: Int, width: Int, window: Int, size: Int) -> Int {
        let hp = (height + window - 1) / window * window, wp = (width + window - 1) / window * window
        return ((hp + size - 1) / size) * ((wp + size - 1) / size)
    }

    /// x: [1,H,W,3] in 0...1. The picture is padded bottom / right to a multiple of `window` (`DRCTGeometry.padBottomRight`), cut into tiles
    /// of `size` (a multiple of `window`) with `pad` pixels of halo from the neighbours, each tile runs through `net` (x4) and the tile's own
    /// area is copied into the output; the padding is cropped off. `onTile(done, total)` reports progress and may throw to stop.
    public static func tileProcess(_ x: MLXArray, window: Int, size: Int, pad: Int, scale: Int = 4, net: (MLXArray) -> MLXArray,
                                   onTile: (Int, Int) throws -> Void = { _, _ in }) throws -> MLXArray {
        precondition(size > 0 && size % window == 0 && pad % window == 0, "tile size and pad must be multiples of the window size")
        let h0 = x.dim(1), w0 = x.dim(2)
        let img = DRCTGeometry.padBottomRight(x, multiple: window)
        let (height, width) = (img.dim(1), img.dim(2))
        let tilesY = (height + size - 1) / size, tilesX = (width + size - 1) / size
        var rows: [MLXArray] = []
        for ty in 0 ..< tilesY {
            var cols: [MLXArray] = []
            for tx in 0 ..< tilesX {
                let sx = tx * size, ex = min(sx + size, width), sy = ty * size, ey = min(sy + size, height)
                let px0 = max(sx - pad, 0), px1 = min(ex + pad, width), py0 = max(sy - pad, 0), py1 = min(ey + pad, height)
                let o = net(img[0..., py0 ..< py1, px0 ..< px1, 0...])
                let ox = (sx - px0) * scale, oy = (sy - py0) * scale
                let tile = o[0..., oy ..< (oy + (ey - sy) * scale), ox ..< (ox + (ex - sx) * scale), 0...]
                eval(tile)
                cols.append(tile)
                try onTile(ty * tilesX + tx + 1, tilesY * tilesX)
            }
            rows.append(concatenated(cols, axis: 2))
        }
        return concatenated(rows, axis: 1)[0..., 0 ..< (h0 * scale), 0 ..< (w0 * scale), 0...]
    }

    // MARK: use_chop (DAT)

    /// The partition grid of the reference for an h x w picture: partitions per axis (`h // 200 + 1`).
    public static func chopGrid(height: Int, width: Int) -> (rows: Int, cols: Int) { (height / 200 + 1, width / 200 + 1) }

    public static func chopCount(height: Int, width: Int) -> Int {
        let g = chopGrid(height: height, width: width)
        return g.rows * g.cols
    }

    static func flipped(_ a: MLXArray, axis: Int) -> MLXArray {
        a.take(MLXArray((0 ..< a.dim(axis)).reversed().map { Int32($0) }), axis: axis)
    }

    /// x: [1,H,W,3]. The reference pads to a multiple of the partition count by mirroring (picture, then its flip, cut to size), splits into
    /// `h // 200 + 1` by `w // 200 + 1` equal partitions each extended by a 16 px shave on the sides that have a neighbour, runs `net` (x4)
    /// on each and keeps each partition's own area; the mirrored padding is cropped off.
    public static func chop(_ x: MLXArray, scale: Int = 4, shave: Int = 16, net: (MLXArray) -> MLXArray,
                            onTile: (Int, Int) throws -> Void = { _, _ in }) throws -> MLXArray {
        let h = x.dim(1), w = x.dim(2)
        let (ral, row) = chopGrid(height: h, width: w)
        let padH = h % ral != 0 ? ral - h % ral : 0, padW = w % row != 0 ? row - w % row : 0
        var img = x
        if padH > 0 { img = concatenated([img, flipped(img, axis: 1)], axis: 1)[0..., 0 ..< (h + padH)] }
        if padW > 0 { img = concatenated([img, flipped(img, axis: 2)], axis: 2)[0..., 0..., 0 ..< (w + padW)] }
        let (H, W) = (img.dim(1), img.dim(2))
        let splitH = H / ral, splitW = W / row
        func range(_ i: Int, _ count: Int, _ split: Int) -> Range<Int> {
            if count == 1 { return 0 ..< split }
            if i == 0 { return 0 ..< (split + shave) }
            if i == count - 1 { return (i * split - shave) ..< ((i + 1) * split) }
            return (i * split - shave) ..< ((i + 1) * split + shave)
        }
        var rows: [MLXArray] = []
        for i in 0 ..< ral {
            var cols: [MLXArray] = []
            for j in 0 ..< row {
                let top = range(i, ral, splitH), left = range(j, row, splitW)
                let o = net(img[0..., top, left])
                let t0 = i == 0 ? 0 : shave * scale, l0 = j == 0 ? 0 : shave * scale
                let tile = o[0..., t0 ..< (t0 + splitH * scale), l0 ..< (l0 + splitW * scale), 0...]
                eval(tile)
                cols.append(tile)
                try onTile(i * row + j + 1, ral * row)
            }
            rows.append(concatenated(cols, axis: 2))
        }
        return concatenated(rows, axis: 1)[0..., 0 ..< ((H - padH) * scale), 0 ..< ((W - padW) * scale), 0...]
    }

    // MARK: main_test_swinir.py (SwinIR)

    /// The tile origins `test()` uses along one axis of length `n` for tiles of `tile` and overlap `overlap`:
    /// `list(range(0, n - tile, tile - overlap)) + [n - tile]`.
    static func swinIROrigins(_ n: Int, tile: Int, overlap: Int) -> [Int] {
        let stride = tile - overlap
        precondition(stride > 0, "the tile must exceed the overlap")
        return Array(Swift.stride(from: 0, to: n - tile, by: stride)) + [n - tile]
    }

    /// The size `main()` pads an h x w picture to: up to the next multiple of the window, always at least one pixel (a size that already is a
    /// multiple gets a whole window more).
    public static func swinIRPaddedSize(height: Int, width: Int, window: Int) -> (height: Int, width: Int) {
        ((height / window + 1) * window, (width / window + 1) * window)
    }

    /// Whether a picture of the padded size is tiled for a given tile limit: the reference tiles only when asked; the engine asks when the padded
    /// picture exceeds `limit` on a side and both sides exceed the overlap plus a window (the reference's `min(tile, h, w)` tile degenerates
    /// otherwise).
    public static func swinIRTile(paddedHeight: Int, paddedWidth: Int, limit: Int, overlap: Int, window: Int) -> Int? {
        guard max(paddedHeight, paddedWidth) > limit, min(paddedHeight, paddedWidth) > overlap + window else { return nil }
        return min(limit, paddedHeight, paddedWidth)
    }

    public static func swinIRTileCount(paddedHeight: Int, paddedWidth: Int, tile: Int?, overlap: Int) -> Int {
        guard let t = tile else { return 1 }
        return swinIROrigins(paddedHeight, tile: t, overlap: overlap).count * swinIROrigins(paddedWidth, tile: t, overlap: overlap).count
    }

    /// x: [1,H,W,3]. `main_test_swinir.py`: pads bottom / right with the mirrored picture (`cat([x, flip(x)])` cut to the padded size), runs
    /// `net` (x4) on the whole padded picture (`tile` nil) or on `tile` x `tile` windows whose overlaps are averaged (`E / W`), and crops the
    /// output to 4H x 4W.
    public static func swinIR(_ x: MLXArray, window: Int, tile: Int?, overlap: Int = 32, scale: Int = 4, net: (MLXArray) -> MLXArray,
                              onTile: (Int, Int) throws -> Void = { _, _ in }) throws -> MLXArray {
        let h0 = x.dim(1), w0 = x.dim(2)
        let (hp, wp) = swinIRPaddedSize(height: h0, width: w0, window: window)
        var img = concatenated([x, flipped(x, axis: 1)], axis: 1)[0..., 0 ..< hp]
        img = concatenated([img, flipped(img, axis: 2)], axis: 2)[0..., 0..., 0 ..< wp]
        let out: MLXArray
        if let t = tile {
            precondition(t % window == 0 && t <= min(hp, wp), "tile size should be a multiple of the window size and fit the picture")
            let hs = swinIROrigins(hp, tile: t, overlap: overlap), ws = swinIROrigins(wp, tile: t, overlap: overlap)
            var e = MLXArray.zeros([1, hp * scale, wp * scale, 3])
            var cover = MLXArray.zeros([1, hp * scale, wp * scale, 1])
            let total = hs.count * ws.count
            var done = 0
            for hi in hs {
                for wi in ws {
                    let o = net(img[0..., hi ..< (hi + t), wi ..< (wi + t)])
                    let (y0, y1, x0, x1) = (hi * scale, (hi + t) * scale, wi * scale, (wi + t) * scale)
                    e[0..., y0 ..< y1, x0 ..< x1, 0...] = e[0..., y0 ..< y1, x0 ..< x1, 0...] + o
                    cover[0..., y0 ..< y1, x0 ..< x1, 0...] = cover[0..., y0 ..< y1, x0 ..< x1, 0...] + 1
                    eval(e, cover)
                    done += 1
                    try onTile(done, total)
                }
            }
            out = e / cover
        } else {
            out = net(img)
            try onTile(1, 1)
        }
        return out[0..., 0 ..< (h0 * scale), 0 ..< (w0 * scale), 0...]
    }
}
