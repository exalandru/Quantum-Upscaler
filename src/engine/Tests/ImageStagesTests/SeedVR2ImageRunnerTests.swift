import CoreGraphics
import Foundation
import MLXTestSupport
import XCTest
import Imaging
import ImageStages
import SeedVR2MLX

/// §2 pure tests: `SeedVR2ImageRunner.sourceRect` — no GPU, no weights.
final class SeedVR2ImageRunnerSourceRectTests: MLXTestCase {
    /// Cases for scale 1...4, tiles touching borders and plan-generated tiles: the rect is always
    /// inside the image and its scaled extent covers the tile.
    func testSourceRectInsideImageAndCoversTile() {
        for scale in 1...4 {
            for (W, H) in [(7, 5), (16, 16), (33, 11), (64, 48), (200, 150), (300, 7)] {
                let outW = W * scale, outH = H * scale
                var tiles = [Tile(x: 0, y: 0, w: outW, h: outH)]                      // the single-pass plan
                tiles += TilePlan.make(width: outW, height: outH, tile: 256, overlap: 128)
                tiles += TilePlan.make(width: outW, height: outH, tile: 512, overlap: 128)
                // hand-picked border tiles (clamped when the image is smaller than the tile)
                let tw = min(64, outW), th = min(64, outH)
                tiles += [
                    Tile(x: 0, y: 0, w: tw, h: th),
                    Tile(x: max(0, outW - tw), y: 0, w: tw, h: th),
                    Tile(x: 0, y: max(0, outH - th), w: tw, h: th),
                    Tile(x: max(0, outW - tw), y: max(0, outH - th), w: tw, h: th),
                ]
                for t in tiles {
                    let (x0, y0, x1, y1) = SeedVR2ImageRunner.sourceRect(for: t, scale: scale, width: W, height: H)
                    // inside the image, non-empty
                    XCTAssertGreaterThanOrEqual(x0, 0, "scale \(scale) tile \(t)")
                    XCTAssertGreaterThanOrEqual(y0, 0, "scale \(scale) tile \(t)")
                    XCTAssertLessThan(x0, x1, "scale \(scale) tile \(t)")
                    XCTAssertLessThan(y0, y1, "scale \(scale) tile \(t)")
                    XCTAssertLessThanOrEqual(x1, W, "scale \(scale) tile \(t)")
                    XCTAssertLessThanOrEqual(y1, H, "scale \(scale) tile \(t)")
                    // the scaled rect covers the tile
                    XCTAssertLessThanOrEqual(x0 * scale, t.x, "scale \(scale) tile \(t)")
                    XCTAssertGreaterThanOrEqual(x1 * scale, t.x + t.w, "scale \(scale) tile \(t)")
                    XCTAssertLessThanOrEqual(y0 * scale, t.y, "scale \(scale) tile \(t)")
                    XCTAssertGreaterThanOrEqual(y1 * scale, t.y + t.h, "scale \(scale) tile \(t)")
                }
            }
        }
    }

    /// Exact values: floor at the origin, ceil/clamp at the far border, scale 1 is the identity.
    func testSourceRectKnownValues() {
        // scale 1: the rect is the tile itself
        let s1 = SeedVR2ImageRunner.sourceRect(for: Tile(x: 2, y: 1, w: 3, h: 2), scale: 1, width: 10, height: 10)
        XCTAssertEqual([s1.x0, s1.y0, s1.x1, s1.y1], [2, 1, 5, 3])
        // scale 2, interior tile: x0 = floor(3/2) = 1, x1 = min(5, ceil(5/2)) = 3
        let s2 = SeedVR2ImageRunner.sourceRect(for: Tile(x: 3, y: 2, w: 2, h: 1), scale: 2, width: 5, height: 3)
        XCTAssertEqual([s2.x0, s2.y0, s2.x1, s2.y1], [1, 1, 3, 2])
        // scale 2, tile at the origin: covers [0,2)x[0,2) of the output -> source [0,1)x[0,1)
        let s3 = SeedVR2ImageRunner.sourceRect(for: Tile(x: 0, y: 0, w: 2, h: 2), scale: 2, width: 5, height: 3)
        XCTAssertEqual([s3.x0, s3.y0, s3.x1, s3.y1], [0, 0, 1, 1])
        // scale 2, tile ending exactly at the border: x1 = min(5, ceil(10/2)) = 5, y1 = min(3, ceil(6/2)) = 3
        let s4 = SeedVR2ImageRunner.sourceRect(for: Tile(x: 8, y: 4, w: 2, h: 2), scale: 2, width: 5, height: 3)
        XCTAssertEqual([s4.x0, s4.y0, s4.x1, s4.y1], [4, 2, 5, 3])
        // scale 3, non-multiple sizes: x0 = floor(4/3) = 1, x1 = min(7, ceil(10/3)) = 4
        let s5 = SeedVR2ImageRunner.sourceRect(for: Tile(x: 4, y: 1, w: 6, h: 5), scale: 3, width: 7, height: 6)
        XCTAssertEqual([s5.x0, s5.y0, s5.x1, s5.y1], [1, 0, 4, 2])
    }
}

/// §2 GPU tests: the runner on the installed SeedVR2 **3B** (q8) weights from the dev store, read-only.
/// Skips with a printed reason when the weights are missing. Never loads a 7B.
final class SeedVR2ImageRunnerGPUTests: MLXTestCase {
    /// The store-installed 3B q8 DiT and its VAE (every seedvr2 variant ships its fp16 VAE in the same manifest).
    static let ditURL = DevStore.file(modelId: "seedvr2-3b", variant: "q8", logicalPath: "dit/dit.safetensors")
    static let vaeURL = DevStore.file(modelId: "seedvr2-3b", variant: "q8", logicalPath: "vae/vae.safetensors")
    static let textPosURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().appendingPathComponent("Fixtures/text_pos.safetensors")

    /// Each GPU test gets its own runner and unloads it afterwards: the models must not stay
    /// resident while other test bundles (which load their own copies) run under the 16 GB ceiling.
    private func newRunner() -> SeedVR2ImageRunner { SeedVR2ImageRunner() }

    func requireWeights() throws {
        var missing = [String]()
        for (name, u) in [("dit", Self.ditURL), ("vae", Self.vaeURL), ("textPos", Self.textPosURL)]
            where u == nil || !FileManager.default.fileExists(atPath: u!.path) {
            missing.append("\(name): \(u?.path ?? "not installed")")
        }
        try XCTSkipUnless(missing.isEmpty, "SeedVR2 3B q8 not installed in the dev store \(DevStore.root.path) — missing " + missing.joined(separator: ", "))
    }

    /// 256x192 smooth synthetic PNG (same generator as the QIUImaging lossy-round-trip tests).
    private func writeSmoothInput(to url: URL) throws -> Data {
        let (w, h) = (256, 192)
        var rgb48 = Data(count: w * h * 6)
        rgb48.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt16.self)
            for y in 0..<h {
                for x in 0..<w {
                    let i = (y * w + x) * 3
                    let u = Float(x) / Float(w - 1)
                    let v = Float(y) / Float(h - 1)
                    out[i] = UInt16((0.5 + 0.5 * sin(2 * .pi * u)) * 65535)
                    out[i + 1] = UInt16((0.5 + 0.5 * cos(2 * .pi * v)) * 65535)
                    out[i + 2] = UInt16((0.25 + 0.5 * u * v) * 65535)
                }
            }
        }
        try ImageFile.write(rgb48: rgb48, width: w, height: h,
                            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, format: .png, to: url)
        return rgb48
    }

    /// Per-channel mean of an rgb48 image, normalised to [0, 1].
    private func channelMeans(_ rgb48: Data) -> [Double] {
        let px = rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        let n = px.count / 3
        var sums = [0.0, 0.0, 0.0]
        for i in 0..<n {
            sums[0] += Double(px[i * 3]); sums[1] += Double(px[i * 3 + 1]); sums[2] += Double(px[i * 3 + 2])
        }
        return sums.map { $0 / Double(n) / 65535.0 }
    }

    private func makeTempDir(_ name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QIURunner-\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func request(input: URL, output: URL, tileSize: Int) -> SeedVR2ImageRequest {
        // requireWeights() has skipped when either store file is missing, so the unwraps are safe.
        SeedVR2ImageRequest(model: "3b", input: input, output: output, format: .png, scale: 2,
                            seed: 42, colourFix: true, region: nil, tileSize: tileSize,
                            dit: Self.ditURL!, vae: Self.vaeURL!, textPos: Self.textPosURL, bits: 8, groupSize: 64)
    }

    /// (a) single pass: 256x192 -> 512x384, finite, mean colour within 0.05 of the input.
    func testSinglePassUpscale() throws {
        try requireWeights()
        let dir = try makeTempDir("single")
        let input = dir.appendingPathComponent("in.png")
        let inputRGB48 = try writeSmoothInput(to: input)
        let output = dir.appendingPathComponent("out.png")

        var callbacks = 0
        let runner = newRunner()
        defer { runner.unload() }
        let result = try runner.run(request(input: input, output: output, tileSize: 0),
                                    cancel: CancelToken()) { p in
            callbacks += 1
            XCTAssertGreaterThanOrEqual(p.fraction, 0)
            XCTAssertLessThanOrEqual(p.fraction, 1)
            XCTAssertGreaterThanOrEqual(p.tile, 0)
            XCTAssertLessThan(p.tile, p.tiles)
            XCTAssertEqual(p.tiles, 1, "256x192 at scale 2 is a single pass")
            XCTAssertTrue(["encode", "dit", "decode"].contains(p.phase))
        }
        XCTAssertGreaterThan(callbacks, 0, "no progress callback was delivered")
        XCTAssertEqual(result.width, 512)
        XCTAssertEqual(result.height, 384)
        XCTAssertGreaterThan(result.seconds, 0)
        XCTAssertGreaterThanOrEqual(result.peakGB, 0)

        let decoded = try ImageFile.read(output)
        XCTAssertEqual(decoded.width, 512)
        XCTAssertEqual(decoded.height, 384)
        // "finite": the file decodes to a full 16-bit image whose per-channel means sit within
        // 0.05 of the input's — NaN/garbage output would shift the means far beyond that.
        let inMeans = channelMeans(inputRGB48)
        let outMeans = channelMeans(decoded.rgb48)
        for c in 0..<3 {
            XCTAssertLessThanOrEqual(abs(outMeans[c] - inMeans[c]), 0.05, "channel \(c) mean drifted")
        }
    }

    /// (b) the same image with `tileSize: 256` (brief B1d §1). Output 512x384; TilePlan
    /// (512,384,tile 256,overlap 128) is 3x2 = 6 tiles, and since `tileSize != 0` the runner must
    /// NOT single-pass. Asserts: progress reports tiles == 6, output 512x384, finite, mean within
    /// 0.05, and no visible seam: the mean absolute adjacent-column difference across each internal
    /// tile boundary (within the 128-px overlap around it) is <= 3x the image's average
    /// adjacent-column difference.
    func testTiledUpscaleWithTileSize256() throws {
        try requireWeights()
        let dir = try makeTempDir("tiled")
        let input = dir.appendingPathComponent("in.png")
        let inputRGB48 = try writeSmoothInput(to: input)
        let output = dir.appendingPathComponent("out.png")

        var callbacks = 0
        let runner = newRunner()
        defer { runner.unload() }
        let result = try runner.run(request(input: input, output: output, tileSize: 256),
                                    cancel: CancelToken()) { p in
            callbacks += 1
            XCTAssertGreaterThanOrEqual(p.fraction, 0)
            XCTAssertLessThanOrEqual(p.fraction, 1)
            XCTAssertEqual(p.tiles, 6, "512x384 with tile 256 is a 3x2 grid")
        }
        XCTAssertGreaterThan(callbacks, 0, "no progress callback was delivered")
        XCTAssertEqual(result.width, 512)
        XCTAssertEqual(result.height, 384)

        let decoded = try ImageFile.read(output)
        XCTAssertEqual(decoded.width, 512)
        XCTAssertEqual(decoded.height, 384)
        let inMeans = channelMeans(inputRGB48)
        let outMeans = channelMeans(decoded.rgb48)
        for c in 0..<3 {
            XCTAssertLessThanOrEqual(abs(outMeans[c] - inMeans[c]), 0.05, "channel \(c) mean drifted")
        }

        // No visible seam. Columns are UInt16 triples, row-major [height, width, 3].
        let px = decoded.rgb48.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        let w = decoded.width, h = decoded.height
        func colDiff(_ x: Int, _ y: Int) -> Double {  // |col(x+1)-col(x)| per channel, summed over channels
            var s = 0.0
            for c in 0..<3 {
                s += abs(Double(px[(y * w + x + 1) * 3 + c]) - Double(px[(y * w + x) * 3 + c]))
            }
            return s
        }
        // Image average adjacent-column difference (per pair, channels summed).
        var total = 0.0, count = 0
        for y in 0..<h {
            for x in 0..<(w - 1) { total += colDiff(x, y); count += 1 }
        }
        let average = total / Double(count)
        XCTAssertGreaterThan(average, 0, "degenerate flat image cannot test seams")
        // Internal tile boundaries: the 3x2 grid's x starts are 0, 128, 256 (tiles of width 256,
        // overlap 128), so blend transitions happen around x = 128, 256 and 384 (tile 1 ends).
        // Around each boundary b, average the adjacent-column pairs within the overlap (b-64 ..< b+64).
        let overlap = 128
        for b in [128, 256, 384] {
            var boundaryTotal = 0.0, boundaryCount = 0
            for y in 0..<h {
                for x in max(0, b - overlap / 2)..<(min(w - 1, b + overlap / 2)) {
                    boundaryTotal += colDiff(x, y); boundaryCount += 1
                }
            }
            let boundaryMean = boundaryTotal / Double(boundaryCount)
            XCTAssertLessThanOrEqual(boundaryMean, 3 * average,
                                     "visible seam at tile boundary x=\(b): \(boundaryMean) vs 3x average \(3 * average)")
        }
    }

    /// (c) cancel from the first progress callback: throws cancellation, no output file, no .part.
    func testCancelFromFirstProgressCallback() throws {
        try requireWeights()
        let dir = try makeTempDir("cancel")
        let input = dir.appendingPathComponent("in.png")
        _ = try writeSmoothInput(to: input)
        let output = dir.appendingPathComponent("out.png")

        let cancel = CancelToken()
        var firstDelivered = false
        let runner = newRunner()
        defer { runner.unload() }
        XCTAssertThrowsError(try runner.run(request(input: input, output: output, tileSize: 0),
                                            cancel: cancel) { _ in
            if !firstDelivered {
                firstDelivered = true
                cancel.cancel()
            }
        }) { err in
            guard let e = err as? EngineError else {
                return XCTFail("expected EngineError.cancelled, got \(err)")
            }
            XCTAssertTrue(e.isCancelled, "expected cancellation, got \(e)")
        }
        XCTAssertTrue(firstDelivered, "the run never reported progress")
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path), "a cancelled run must not write output")
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path + ".part"), "no .part may remain")
    }
}