import CoreGraphics
import Foundation
import ImageIO
import MLXTestSupport
import XCTest
@testable import Imaging

final class ImageFileTests: MLXTestCase {
    private func makeTempDir(_ name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("QUImagingTests-\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func sRGB() -> CGColorSpace { CGColorSpace(name: CGColorSpace.sRGB)! }

    /// Random 16-bit RGB data of shape [w*h*3] (native-endian UInt16, interleaved).
    private func randomRGB48(width: Int, height: Int, seed: UInt64, quantizedTo8Bit: Bool) -> Data {
        var rng = SplitMix64(seed: seed)
        var data = Data(count: width * height * 6)
        data.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt16.self)
            for i in 0..<(width * height * 3) {
                if quantizedTo8Bit {
                    out[i] = UInt16(UInt8.random(in: 0...255, using: &rng)) * 257
                } else {
                    out[i] = UInt16.random(in: 0...UInt16.max, using: &rng)
                }
            }
        }
        return data
    }

    // MARK: - round trips

    func testPNG8BitRoundTrip() throws {
        let w = 37, h = 23
        let rgb48 = randomRGB48(width: w, height: h, seed: 0xB1B_0001, quantizedTo8Bit: true)
        let url = try makeTempDir("png8").appendingPathComponent("rt.png")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: sRGB(), format: .png, to: url)

        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.bitsPerComponent, 8)
        XCTAssertEqual(decoded.rgb48, rgb48)
    }

    func testTIFF16RoundTrip() throws {
        let w = 37, h = 23
        let rgb48 = randomRGB48(width: w, height: h, seed: 0xB1B_0002, quantizedTo8Bit: false)
        let url = try makeTempDir("tiff16").appendingPathComponent("rt.tiff")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: sRGB(), format: .tiff16, to: url)

        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.bitsPerComponent, 16)
        XCTAssertEqual(decoded.rgb48, rgb48)
    }

    /// A 16-bit TIFF must hold the values it was given for EVERY reader, not only for `ImageFile.read`: the stage pictures of a stacked
    /// preview are shown by the app through ImageIO. Decoded here with an independent context whose byte order is explicit (host order,
    /// little-endian), the 16-bit samples have to be the written ones (a byte-swapped file turns a smooth picture into uniform noise).
    func testTIFF16HoldsTheWrittenValuesForAnIndependentDecoder() throws {
        let w = 16, h = 8
        var rgb48 = Data(count: w * h * 6)
        rgb48.withUnsafeMutableBytes { raw in
            let o = raw.bindMemory(to: UInt16.self)
            for i in 0..<(w * h * 3) { o[i] = UInt16(truncatingIfNeeded: 0x1234 &+ i &* 0x0101) }   // distinct high and low bytes
        }
        let url = try makeTempDir("tiff16-order").appendingPathComponent("o.tiff")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: sRGB(), format: .tiff16, to: url)

        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let cg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let ctx = try XCTUnwrap(CGContext(data: nil, width: w, height: h, bitsPerComponent: 16, bytesPerRow: w * 8, space: sRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue))
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        let px = ctx.data!.assumingMemoryBound(to: UInt16.self)
        var got = Data(count: w * h * 6)
        got.withUnsafeMutableBytes { raw in
            let d = raw.bindMemory(to: UInt16.self)
            for i in 0..<(w * h) { d[i * 3] = px[i * 4]; d[i * 3 + 1] = px[i * 4 + 1]; d[i * 3 + 2] = px[i * 4 + 2] }
        }
        XCTAssertEqual(got, rgb48, "the TIFF's 16-bit samples are not the written values (byte order)")
    }

    /// The read side: 16-bit samples written by an independent encoder (explicit host order) arrive in `rgb48` unchanged.
    func testReadKeepsThe16BitSamplesOfAnIndependentEncoder() throws {
        let w = 8, h = 4
        let ctx = try XCTUnwrap(CGContext(data: nil, width: w, height: h, bitsPerComponent: 16, bytesPerRow: w * 8, space: sRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue))
        let px = ctx.data!.assumingMemoryBound(to: UInt16.self)
        for i in 0..<(w * h) { px[i * 4] = 0x1234; px[i * 4 + 1] = UInt16(0x0102 + i * 0x0101); px[i * 4 + 2] = 0xFE01; px[i * 4 + 3] = 0xFFFF }
        let url = try makeTempDir("tiff16-read").appendingPathComponent("r.tiff")
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.tiff" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        let decoded = try ImageFile.read(url)
        decoded.rgb48.withUnsafeBytes { raw in
            let d = raw.bindMemory(to: UInt16.self)
            XCTAssertEqual(d[0], 0x1234); XCTAssertEqual(d[1], 0x0102); XCTAssertEqual(d[2], 0xFE01)
            XCTAssertEqual(d[3 * 5 + 1], UInt16(0x0102 + 5 * 0x0101))
        }
    }

    func testICCColorSpaceKept() throws {
        let p3 = CGColorSpace(name: CGColorSpace.displayP3)!
        let w = 8, h = 8
        let rgb48 = randomRGB48(width: w, height: h, seed: 0xB1B_0003, quantizedTo8Bit: false)
        let url = try makeTempDir("icc").appendingPathComponent("p3.tiff")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: p3, format: .tiff16, to: url)

        let decoded = try ImageFile.read(url)
        // Platform fact: the built-in Display P3 space's `name` is "kCGColorSpaceDisplayP3"
        // (not the human string "Display P3"), so "kept as Display P3" is asserted as:
        // equal to the built-in P3 space, and not sRGB.
        XCTAssertEqual(decoded.colorSpace.name as String?, p3.name as String?)
        XCTAssertNotEqual(decoded.colorSpace.name as String?, sRGB().name as String?)
    }

    /// Smooth low-frequency image: keeps lossy-codec error far below the 3%-of-range budget.
    private func smoothRGB48(width: Int, height: Int) -> Data {
        var data = Data(count: width * height * 6)
        data.withUnsafeMutableBytes { raw in
            let out = raw.bindMemory(to: UInt16.self)
            for y in 0..<height {
                for x in 0..<width {
                    let i = (y * width + x) * 3
                    let u = Float(x) / Float(max(width - 1, 1))
                    let v = Float(y) / Float(max(height - 1, 1))
                    out[i] = UInt16((0.5 + 0.5 * sin(2 * .pi * u)) * 65535)
                    out[i + 1] = UInt16((0.5 + 0.5 * cos(2 * .pi * v)) * 65535)
                    out[i + 2] = UInt16((0.25 + 0.5 * u * v) * 65535)
                }
            }
        }
        return data
    }

    private func assertLossyRoundTrip(format: ImageFormat, name: String) throws {
        let w = 64, h = 48
        let rgb48 = smoothRGB48(width: w, height: h)
        let ext: String
        switch format {
        case .jpeg: ext = "jpg"
        case .heic: ext = "heic"
        case .jpeg2000: ext = "jp2"
        default: ext = "bin"
        }
        let url = try makeTempDir("lossy-\(name)").appendingPathComponent("q09.\(ext)")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: sRGB(), format: format, to: url)

        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.rgb48.count, rgb48.count)

        let out = decoded.rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        let inp = rgb48.withUnsafeBytes { $0.bindMemory(to: UInt16.self) }
        var sum = Double(0)
        for i in 0..<out.count {
            sum += Double(abs(Int(out[i]) - Int(inp[i])))
        }
        let mae = sum / Double(out.count)
        let limit = 0.03 * 65536.0
        XCTAssertLessThan(mae, limit, "\(name): MAE \(mae) not below \(limit) (3% of range)")
    }

    func testJPEGQuality09() throws {
        try assertLossyRoundTrip(format: .jpeg(quality: 0.9), name: "jpeg")
    }

    func testHEICQuality09() throws {
        try assertLossyRoundTrip(format: .heic(quality: 0.9), name: "heic")
    }

    func testJPEG2000Quality09() throws {
        try assertLossyRoundTrip(format: .jpeg2000(quality: 0.9), name: "jp2")
    }

    func testJPEG2000QualityOneIsLossless8Bit() throws {
        let w = 37, h = 23
        let rgb48 = randomRGB48(width: w, height: h, seed: 0xB1B_0007, quantizedTo8Bit: true)
        let url = try makeTempDir("jp2-lossless").appendingPathComponent("rt.jp2")
        try ImageFile.write(rgb48: rgb48, width: w, height: h, colorSpace: sRGB(), format: .jpeg2000(quality: 1.0), to: url)
        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(decoded.bitsPerComponent, 8)
        XCTAssertEqual(decoded.rgb48, rgb48)
    }

    // MARK: - .part handling

    func testPartFileHandling() throws {
        let dir = try makeTempDir("part")
        let rgb48 = randomRGB48(width: 4, height: 4, seed: 0xB1B_0004, quantizedTo8Bit: true)

        // Read-only directory: the write must throw .writeFailed and leave no file behind.
        let ro = dir.appendingPathComponent("readonly", isDirectory: true)
        try FileManager.default.createDirectory(at: ro, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: ro.path)
        let target = ro.appendingPathComponent("x.png")
        XCTAssertThrowsError(
            try ImageFile.write(rgb48: rgb48, width: 4, height: 4, colorSpace: sRGB(), format: .png, to: target)
        ) { error in
            guard case ImageFileError.writeFailed = error else {
                return XCTFail("expected .writeFailed, got \(error)")
            }
        }
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: ro.path)
        XCTAssertEqual(leftovers, [], "read-only dir must not contain leftovers, got \(leftovers)")
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: ro.path)

        // Successful write: the file exists, no .part remains.
        let ok = dir.appendingPathComponent("ok.png")
        try ImageFile.write(rgb48: rgb48, width: 4, height: 4, colorSpace: sRGB(), format: .png, to: ok)
        XCTAssertTrue(FileManager.default.fileExists(atPath: ok.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ok.path + ".part"))
    }

    // MARK: - EXIF orientation

    private func opaqueCGImage(width: Int, height: Int) -> CGImage {
        let ctx = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: sRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        let ptr = ctx.data!.assumingMemoryBound(to: UInt8.self)
        for i in 0..<(width * height) {
            ptr[i * 4] = UInt8(i % 251)
            ptr[i * 4 + 1] = UInt8((i * 7) % 251)
            ptr[i * 4 + 2] = UInt8((i * 13) % 251)
            ptr[i * 4 + 3] = 255
        }
        return ctx.makeImage()!
    }

    func testEXIFOrientation6IsApplied() throws {
        // 40x20 source tagged with orientation 6 must read back as 20x40.
        let url = try makeTempDir("exif").appendingPathComponent("o6.jpg")
        let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil)!
        CGImageDestinationAddImage(
            dest, opaqueCGImage(width: 40, height: 20),
            [kCGImagePropertyOrientation: 6] as CFDictionary
        )
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        // The file really carries orientation 6 ...
        let src = CGImageSourceCreateWithURL(url as CFURL, nil)!
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        XCTAssertEqual(props?[kCGImagePropertyOrientation] as? Int, 6)

        // ... and reading through ImageFile gives the displayed size.
        let decoded = try ImageFile.read(url)
        XCTAssertEqual(decoded.width, 20)
        XCTAssertEqual(decoded.height, 40)
    }

    // MARK: - hadAlpha

    func testHadAlpha() throws {
        let dir = try makeTempDir("alpha")

        // RGB PNG written by ImageFile: no alpha.
        let rgbURL = dir.appendingPathComponent("rgb.png")
        let rgb48 = randomRGB48(width: 6, height: 6, seed: 0xB1B_0005, quantizedTo8Bit: true)
        try ImageFile.write(rgb48: rgb48, width: 6, height: 6, colorSpace: sRGB(), format: .png, to: rgbURL)
        XCTAssertFalse(try ImageFile.read(rgbURL).hadAlpha)

        // PNG with an alpha channel: hadAlpha == true.
        let alphaURL = dir.appendingPathComponent("alpha.png")
        let ctx = CGContext(
            data: nil, width: 6, height: 6, bitsPerComponent: 8, bytesPerRow: 6 * 4,
            space: sRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        let ptr = ctx.data!.assumingMemoryBound(to: UInt8.self)
        for i in 0..<(6 * 6) {
            ptr[i * 4] = 200; ptr[i * 4 + 1] = 100; ptr[i * 4 + 2] = 50
            ptr[i * 4 + 3] = 128   // semi-transparent everywhere
        }
        let dest = CGImageDestinationCreateWithURL(alphaURL as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        XCTAssertTrue(try ImageFile.read(alphaURL).hadAlpha)
    }
}