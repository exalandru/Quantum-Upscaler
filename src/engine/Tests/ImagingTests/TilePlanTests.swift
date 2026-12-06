import MLXTestSupport
import XCTest
@testable import Imaging

final class TilePlanTests: MLXTestCase {
    func testBothSidesFitSingleTile() {
        let tiles = TilePlan.make(width: 512, height: 512, tile: 1024, overlap: 128)
        XCTAssertEqual(tiles, [Tile(x: 0, y: 0, w: 512, h: 512)])
    }

    func testTwoTilesLastStartClamped() {
        let tiles = TilePlan.make(width: 1025, height: 512, tile: 1024, overlap: 128)
        XCTAssertEqual(tiles.count, 2)
        XCTAssertEqual(tiles[0], Tile(x: 0, y: 0, w: 1024, h: 512))
        XCTAssertEqual(tiles[1], Tile(x: 1, y: 0, w: 1024, h: 512))
    }

    func testGrid3000x2000() {
        let width = 3000, height = 2000, tile = 1024, overlap = 128
        let tiles = TilePlan.make(width: width, height: height, tile: tile, overlap: overlap)

        // 4x3 grid.
        let xs = Array(Set(tiles.map(\.x))).sorted()
        let ys = Array(Set(tiles.map(\.y))).sorted()
        XCTAssertEqual(xs.count, 4)
        XCTAssertEqual(ys.count, 3)
        XCTAssertEqual(tiles.count, 12)

        // All tiles inside the image, full tile size.
        for t in tiles {
            XCTAssertEqual(t.w, tile)
            XCTAssertEqual(t.h, tile)
            XCTAssertGreaterThanOrEqual(t.x, 0)
            XCTAssertGreaterThanOrEqual(t.y, 0)
            XCTAssertLessThanOrEqual(t.x + t.w, width)
            XCTAssertLessThanOrEqual(t.y + t.h, height)
        }

        // The union covers every pixel.
        var covered = [Bool](repeating: false, count: width * height)
        for t in tiles {
            for y in t.y..<(t.y + t.h) {
                for x in t.x..<(t.x + t.w) {
                    covered[y * width + x] = true
                }
            }
        }
        XCTAssertEqual(covered.firstIndex(where: { !$0 }), nil, "every pixel must be covered")

        // Last tiles end exactly at the border.
        XCTAssertEqual(tiles.map { $0.x + $0.w }.max(), width)
        XCTAssertEqual(tiles.map { $0.y + $0.h }.max(), height)

        // Overlap between consecutive tiles (per axis) >= overlap.
        for i in 0..<(xs.count - 1) {
            XCTAssertGreaterThanOrEqual(xs[i] + tile - xs[i + 1], overlap, "x axis overlap")
        }
        for i in 0..<(ys.count - 1) {
            XCTAssertGreaterThanOrEqual(ys[i] + tile - ys[i + 1], overlap, "y axis overlap")
        }
    }
}