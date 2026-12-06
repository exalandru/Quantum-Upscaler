import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import Imaging

final class TileBlenderTests: MLXTestCase {
    private func array(_ values: [Float], shape: [Int]) -> MLXArray {
        values.withUnsafeBufferPointer { MLXArray($0, shape) }
    }

    func testSingleTileEqualsInputExactly() {
        let w = 64, h = 48
        var rng = SplitMix64(seed: 0xB1B_0010)
        var data = [Float](repeating: 0, count: w * h * 3)
        for i in data.indices { data[i] = Float.random(in: 0...1, using: &rng) }
        let input = array(data, shape: [h, w, 3])

        let blender = TileBlender(width: w, height: h, overlap: 128)
        blender.add(input, at: Tile(x: 0, y: 0, w: w, h: h))
        let result = blender.result()

        XCTAssertEqual(result.shape, [h, w, 3])
        XCTAssertEqual(result.asArray(Float.self), data, "single tile must reproduce the input bit-exactly")
    }

    func testTwoTileBlendMonotoneAcrossOverlap() {
        let w = 1800, h = 100, tile = 1024, overlap = 128
        let tiles = TilePlan.make(width: w, height: h, tile: tile, overlap: overlap)
        XCTAssertEqual(tiles.count, 2)

        let blender = TileBlender(width: w, height: h, overlap: overlap)
        let left = [Float](repeating: 0.2, count: tiles[0].w * tiles[0].h * 3)
        let right = [Float](repeating: 0.8, count: tiles[1].w * tiles[1].h * 3)
        blender.add(array(left, shape: [tiles[0].h, tiles[0].w, 3]), at: tiles[0])
        blender.add(array(right, shape: [tiles[1].h, tiles[1].w, 3]), at: tiles[1])
        let out = blender.result().asArray(Float.self)

        let overlapStart = tiles[1].x
        let overlapEnd = tiles[0].x + tiles[0].w
        XCTAssertGreaterThan(overlapEnd, overlapStart)

        func value(x: Int, channel: Int) -> Float {
            out[((h / 2) * w + x) * 3 + channel]
        }
        // Left of the overlap: 0.2 everywhere; right of it: 0.8 everywhere.
        for x in 0..<overlapStart {
            for c in 0..<3 { XCTAssertEqual(value(x: x, channel: c), 0.2, accuracy: 1e-6) }
        }
        for x in overlapEnd..<w {
            for c in 0..<3 { XCTAssertEqual(value(x: x, channel: c), 0.8, accuracy: 1e-6) }
        }
        // Monotone non-decreasing across the overlap (green channel; same for all channels).
        var previous = -Float.infinity
        for x in overlapStart..<overlapEnd {
            let v = value(x: x, channel: 1)
            XCTAssertGreaterThanOrEqual(v, previous - 1e-6, "non-decreasing at x=\(x)")
            previous = v
        }
    }

    func testGridRoundTripWithin1eMinus5() {
        let width = 3000, height = 2000, tile = 1024, overlap = 128
        var rng = SplitMix64(seed: 0xB1B_0011)
        var data = [Float](repeating: 0, count: width * height * 3)
        for i in data.indices { data[i] = Float.random(in: 0...1, using: &rng) }
        let input = array(data, shape: [height, width, 3])
        let flat = input.asArray(Float.self)

        let tiles = TilePlan.make(width: width, height: height, tile: tile, overlap: overlap)
        XCTAssertEqual(tiles.count, 12)

        let blender = TileBlender(width: width, height: height, overlap: overlap)
        for t in tiles {
            // Exact crop of the image.
            var crop = [Float](repeating: 0, count: t.w * t.h * 3)
            for ty in 0..<t.h {
                for tx in 0..<t.w {
                    let s = ((t.y + ty) * width + (t.x + tx)) * 3
                    let d = (ty * t.w + tx) * 3
                    crop[d] = flat[s]
                    crop[d + 1] = flat[s + 1]
                    crop[d + 2] = flat[s + 2]
                }
            }
            blender.add(array(crop, shape: [t.h, t.w, 3]), at: t)
        }
        let out = blender.result().asArray(Float.self)

        var maxError: Float = 0
        for i in out.indices {
            maxError = max(maxError, abs(out[i] - data[i]))
        }
        XCTAssertLessThan(maxError, 1e-5, "max error \(maxError) must be < 1e-5")
    }
}