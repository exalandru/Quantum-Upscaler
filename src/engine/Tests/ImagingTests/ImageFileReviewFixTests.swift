import CoreGraphics
import Foundation
import ImageIO
import MLXTestSupport
import XCTest
@testable import Imaging

/// B1c review fixes (brief B1c-runner.md §0): non-RGB colour spaces, alpha-over-black doc +
/// pixel behaviour, and orientation applied to pixels (not just sizes).
final class ImageFileReviewFixTests: MLXTestCase {
    private func makeTempDir(_ name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QIUReviewFix-\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func sRGB() -> CGColorSpace { CGColorSpace(name: CGColorSpace.sRGB)! }

    /// §0a — 8-bit and 16-bit gray PNGs read as RGB with R=G=B at every pixel, colour space sRGB,
    /// bitsPerComponent equal to the source's.
    private func assertGrayPNGReadsAsRGB(bitsPerComponent: Int, name: String) throws {
        let w = 5, h = 3
        let gray = CGColorSpaceCreateDeviceGray()
        let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: bitsPerComponent,
            bytesPerRow: w * bitsPerComponent / 8, space: gray,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        )!
        if bitsPerComponent == 8 {
            let p = ctx.data!.assumingMemoryBound(to: UInt8.self)
            for i in 0..<(w * h) { p[i] = UInt8((i * 53 + 7) % 251) }
        } else {
            let p = ctx.data!.assumingMemoryBound(to: UInt16.self)
            for i in 0..<(w * h) { p[i] = UInt16((i * 13651 + 7919) % 65536) }
        }
        let img = ctx.makeImage()!
        let url = try makeTempDir("gray\(bitsPerComponent)-\(name)").appendingPathComponent("gray.png")
        let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, img, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.bitsPerComponent, bitsPerComponent, "bitsPerComponent must be the source's")
        XCTAssertEqual(decoded.colorSpace.name as String?, sRGB().name as String?, "non-RGB source must report sRGB")
        XCTAssertFalse(decoded.hadAlpha)

        let out = decoded.rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        for i in 0..<(w * h) {
            let r = out[i * 3], g = out[i * 3 + 1], b = out[i * 3 + 2]
            XCTAssertEqual(r, g, "pixel \(i): R != G")
            XCTAssertEqual(g, b, "pixel \(i): G != B")
        }
    }

    func testGray8BitPNGReadsAsRGB() throws {
        try assertGrayPNGReadsAsRGB(bitsPerComponent: 8, name: "8bit")
    }

    func testGray16BitPNGReadsAsRGB() throws {
        try assertGrayPNGReadsAsRGB(bitsPerComponent: 16, name: "16bit")
    }

    /// §0a — an indexed (palette) PNG reads: built with CGImageDestination from an indexed
    /// CGColorSpace (sips is not reliable), pixels come back as the palette colours (exact ×257).
    func testIndexedPNGReads() throws {
        let w = 4, h = 4
        let table: [UInt8] = [255, 0, 0,  0, 255, 0,  17, 34, 56]   // 3 palette entries
        let indexed = CGColorSpace(indexedBaseSpace: sRGB(), last: 2, colorTable: table)!
        let indices: [UInt8] = [0, 1, 2, 0,  1, 2, 0, 1,  2, 0, 1, 2,  0, 1, 2, 0]
        var data = Data(count: w * h)
        data.withUnsafeMutableBytes { raw in
            let b = raw.bindMemory(to: UInt8.self)
            for i in 0..<(w * h) { b[i] = indices[i] }
        }
        let provider = CGDataProvider(data: data as CFData)!
        let img = CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
            space: indexed, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )!
        let url = try makeTempDir("indexed").appendingPathComponent("idx.png")
        let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, img, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.bitsPerComponent, 8)
        XCTAssertEqual(decoded.colorSpace.name as String?, sRGB().name as String?)
        let out = decoded.rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        for i in 0..<(w * h) {
            let lo = Int(indices[i]) * 3
            XCTAssertEqual(out[i * 3], UInt16(table[lo]) * 257, "pixel \(i) R")
            XCTAssertEqual(out[i * 3 + 1], UInt16(table[lo + 1]) * 257, "pixel \(i) G")
            XCTAssertEqual(out[i * 3 + 2], UInt16(table[lo + 2]) * 257, "pixel \(i) B")
        }
    }

    /// §0b — a PNG pixel (r=1, g=1, b=1, a=0.5) reads as ~0.5 grey (±1/255): the premultiplied
    /// draw composites over black, transparency is not kept (v1 decision, documented).
    func testSemiTransparentWhitePixelReadsAsHalfGrey() throws {
        let url = try makeTempDir("alpha").appendingPathComponent("half.png")
        // White at a ≈ 0.5. CGContext cannot be created with straight alpha (`CGImageAlphaInfo.last`),
        // so build it premultiplied: white·0.5 = (128,128,128) at a=128. The PNG stores it as
        // straight alpha (255,255,255,128); ImageFile.read then composites it over black.
        let ctx = CGContext(
            data: nil, width: 2, height: 2, bitsPerComponent: 8, bytesPerRow: 8,
            space: sRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        let px = ctx.data!.assumingMemoryBound(to: UInt8.self)
        for i in 0..<(2 * 2) {
            px[i * 4] = 128; px[i * 4 + 1] = 128; px[i * 4 + 2] = 128; px[i * 4 + 3] = 128
        }
        let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        let decoded = try ImageFile.read(url)
        XCTAssertTrue(decoded.hadAlpha)
        let out = decoded.rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        let half = 0.5 * 65535.0
        let tolerance = 65535.0 / 255.0   // ±1/255 of the range
        for i in 0..<(2 * 2) {
            for c in 0..<3 {
                let v = Double(out[i * 3 + c])
                XCTAssertLessThanOrEqual(abs(v - half), tolerance, "pixel \(i) channel \(c): \(v) not within 1/255 of 0.5 grey")
            }
        }
    }

    /// §0c — all 8 EXIF orientations on an asymmetric 7×4 image whose every pixel is distinct:
    /// ImageFile.read must equal the thumbnail oracle (CGImageSourceCreateThumbnailAtIndex with
    /// transform) drawn the same way, pixel for pixel.
    func testAllEightOrientationsMatchOracleOnPixels() throws {
        let w = 7, h = 4
        // Every pixel distinct: r steps by 29 (coprime with 256), g by 67, b by 13.
        let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: sRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        let px = ctx.data!.assumingMemoryBound(to: UInt8.self)
        for i in 0..<(w * h) {
            px[i * 4] = UInt8((i * 29 + 3) % 256)
            px[i * 4 + 1] = UInt8((i * 67 + 11) % 256)
            px[i * 4 + 2] = UInt8((i * 13 + 5) % 256)
            px[i * 4 + 3] = 255
        }
        let source = ctx.makeImage()!
        // Sanity: every pixel's RGB triple is distinct.
        var seen = Set<[UInt8]>()
        for i in 0..<(w * h) {
            seen.insert([px[i * 4], px[i * 4 + 1], px[i * 4 + 2]])
        }
        XCTAssertEqual(seen.count, w * h, "test image pixels must all be distinct")

        /// Draws `image` into a 16-bit sRGB RGBA context exactly like ImageFile.read and
        /// extracts the rgb48 bytes (no orientation transform — used for the pre-transformed oracle).
        func drawAndExtract(_ image: CGImage) -> Data {
            let c = CGContext(
                data: nil, width: image.width, height: image.height, bitsPerComponent: 16,
                bytesPerRow: image.width * 8, space: sRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )!
            c.interpolationQuality = .none
            c.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            let pw = image.width, ph = image.height
            var out = Data(count: pw * ph * 6)
            out.withUnsafeMutableBytes { dstRaw in
                let dst = dstRaw.bindMemory(to: UInt16.self)
                let src = c.data!.assumingMemoryBound(to: UInt16.self)
                for y in 0..<ph {
                    for x in 0..<pw {
                        let s = (y * pw + x) * 4, d = (y * pw + x) * 3
                        dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2]
                    }
                }
            }
            return out
        }

        let dir = try makeTempDir("orientation")
        for o in 1...8 {
            let url = dir.appendingPathComponent("o\(o).png")
            let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, source, [kCGImagePropertyOrientation: UInt32(o)] as CFDictionary)
            XCTAssertTrue(CGImageDestinationFinalize(dest), "orientation \(o): finalize failed")

            // The file really carries the orientation tag (PNG keeps it as an eXIf/property).
            let src = CGImageSourceCreateWithURL(url as CFURL, nil)!
            let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
            XCTAssertEqual(props?[kCGImagePropertyOrientation] as? Int, o, "orientation \(o): tag not kept")

            let decoded = try ImageFile.read(url)

            // Oracle: the orientation-transformed thumbnail, drawn the same way.
            let oracle = CGImageSourceCreateThumbnailAtIndex(src, 0, [
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: 7,
            ] as CFDictionary)!
            let rotated = o >= 5
            XCTAssertEqual(decoded.width, rotated ? h : w, "orientation \(o): width")
            XCTAssertEqual(decoded.height, rotated ? w : h, "orientation \(o): height")
            XCTAssertEqual(oracle.width, decoded.width, "orientation \(o): oracle width")
            XCTAssertEqual(oracle.height, decoded.height, "orientation \(o): oracle height")

            XCTAssertEqual(decoded.rgb48, drawAndExtract(oracle), "orientation \(o): pixels differ from the oracle")
        }
    }
}