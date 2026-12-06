/// One tile in output pixel coordinates.
public struct Tile: Sendable, Equatable {
    public let x: Int, y: Int, w: Int, h: Int

    public init(x: Int, y: Int, w: Int, h: Int) {
        self.x = x
        self.y = y
        self.w = w
        self.h = h
    }
}

public enum TilePlan {
    /// Tiles in output pixels. Both sides <= tile -> one tile = whole image.
    /// Otherwise per axis: n = ceil((L - overlap) / (tile - overlap)) tiles of length min(tile, L); starts at
    /// k*(tile-overlap), the last start clamped to L - tile so the last tile ends exactly at L.
    /// Grid = product of axes.
    /// Precondition: `tile > overlap >= 0`.
    public static func make(width: Int, height: Int, tile: Int, overlap: Int) -> [Tile] {
        precondition(tile > overlap && overlap >= 0, "tile > overlap >= 0 required")
        if width <= tile && height <= tile {
            return [Tile(x: 0, y: 0, w: width, h: height)]
        }
        let tileW = min(tile, width)
        let tileH = min(tile, height)
        let xs = axisStarts(length: width, tile: tile, overlap: overlap)
        let ys = axisStarts(length: height, tile: tile, overlap: overlap)
        var tiles: [Tile] = []
        tiles.reserveCapacity(xs.count * ys.count)
        for y in ys {
            for x in xs {
                tiles.append(Tile(x: x, y: y, w: tileW, h: tileH))
            }
        }
        return tiles
    }

    /// Start positions along one axis. An axis with L <= tile has one tile starting at 0.
    private static func axisStarts(length L: Int, tile: Int, overlap: Int) -> [Int] {
        if L <= tile { return [0] }
        let step = tile - overlap
        let n = (L - overlap + step - 1) / step   // ceil((L - overlap) / step), n >= 1 since L > tile
        var starts: [Int] = []
        starts.reserveCapacity(n)
        for k in 0..<n {
            var start = k * step
            if k == n - 1 {
                start = min(start, L - tile)      // last tile ends exactly at L
            }
            starts.append(start)
        }
        return starts
    }
}