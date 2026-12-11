import CoreGraphics
import Foundation
import ImageIO

/// A decoded image: RGB, 16-bit per channel, interleaved, native-endian `UInt16`.
///
/// Alpha is **discarded** on read. The source is drawn into a 16-bit premultiplied-last RGBA
/// context that starts transparent-black, and source-over compositing onto it is equivalent to
/// compositing over **BLACK**: a pixel (r, g, b, a) comes back as its premultiplied colour
/// (r·a, g·a, b·a), so semi-transparent pixels read darker (white at a=0.5 reads as ~0.5 grey,
/// not white). Transparency is therefore **not kept** — a deliberate v1 decision; the app warns
/// on `hadAlpha` instead of preserving alpha. `hadAlpha` records whether the source carried an
/// alpha channel.
///
/// Non-RGB sources (grayscale, indexed/palette, CMYK) cannot be drawn into a 16-bit RGBA
/// context in their own colour space, so they are drawn in **sRGB** and `colorSpace` reports
/// sRGB (the RGB values are the sRGB-converted palette/grey values, kept exact).
public struct DecodedImage: Sendable {
    public let width: Int, height: Int
    public let bitsPerComponent: Int        // 8 or 16 (source depth)
    public let colorSpace: CGColorSpace     // source ICC when RGB; sRGB when the file had none or was non-RGB
    public let hadAlpha: Bool
    public let rgb48: Data                  // RGB, 16-bit per channel, interleaved, native-endian UInt16; 8-bit sources ×257
}

public enum ImageFormat: Sendable, Equatable {
    case png
    case tiff16
    case jpeg(quality: Double)
    case heic(quality: Double)
    /// JPEG 2000, 8 bits per component (ImageIO's JPEG 2000 encoder writes 8-bit only, measured).
    case jpeg2000(quality: Double)
}

extension ImageFormat {
    /// Written with 16 bits per component (the others are written as 8-bit RGB).
    public var is16Bit: Bool {
        switch self { case .tiff16: return true; default: return false }
    }
}

public enum ImageFileError: Error {
    case unreadable(String)
    case unsupported(String)
    case writeFailed(String)
}

public enum ImageFile {
    // Every 16-bit RGBA context below is `byteOrder16Little` (host order): the default order of a 16-bit CGContext is BIG-endian, so with it
    // native UInt16 samples are read swapped from 16-bit sources and written swapped into TIFF16 files (a smooth picture becomes uniform
    // noise for any other reader; 8-bit-derived values 0xABAB are unaffected, which hid it).
    /// File type identifiers we accept on read.
    private static let supportedTypes: Set<String> = [
        "public.png",
        "public.jpeg",
        "public.heic", "public.heif",
        "public.tiff",
        "public.jpeg-2000",
        "org.webmproject.webp", "public.webp",
    ]

    public static func read(_ url: URL) throws -> DecodedImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            throw ImageFileError.unreadable("CGImageSourceCreateWithURL failed for \(url.path)")
        }
        guard let typeID = CGImageSourceGetType(source) as String?, supportedTypes.contains(typeID) else {
            throw ImageFileError.unsupported("file type of \(url.path) is not supported")
        }
        guard let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ImageFileError.unreadable("no decodable image at index 0 of \(url.path)")
        }

        // Apply EXIF orientation so width/height are as displayed.
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)
            .flatMap { CGImagePropertyOrientation(rawValue: $0.uint32Value) } ?? .up

        // A 16-bit RGBA context can only be created in an RGB colour space: gray, indexed and
        // CMYK sources are drawn in sRGB instead (and report sRGB). RGB sources keep their own
        // space (ICC included).
        let sourceSpace = cg.colorSpace
        let colorSpace: CGColorSpace
        if sourceSpace?.model == .rgb {
            colorSpace = sourceSpace!
        } else {
            colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        }
        let (drawW, drawH, transform) = orientationTransform(width: cg.width, height: cg.height, orientation: orientation)

        guard let ctx = CGContext(
            data: nil,
            width: drawW,
            height: drawH,
            bitsPerComponent: 16,
            bytesPerRow: drawW * 8,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        ) else {
            throw ImageFileError.unreadable("could not create a 16-bit RGBA context for \(url.path)")
        }
        ctx.interpolationQuality = .none
        ctx.concatenate(transform)
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: cg.width, height: cg.height))

        // Extract RGB. The draw above composited the source over BLACK (the context starts
        // transparent-black and source-over compositing onto it is compositing onto black), so
        // alpha is not kept — see DecodedImage docs.
        let hadAlpha = cg.alphaInfo != .none && cg.alphaInfo != .noneSkipFirst && cg.alphaInfo != .noneSkipLast
        let pixelCount = drawW * drawH
        var rgb48 = Data(count: pixelCount * 6)
        rgb48.withUnsafeMutableBytes { dstRaw in
            let dst = dstRaw.bindMemory(to: UInt16.self)
            let src = ctx.data!.assumingMemoryBound(to: UInt16.self)
            for y in 0..<drawH {
                for x in 0..<drawW {
                    let s = (y * drawW + x) * 4
                    let d = (y * drawW + x) * 3
                    dst[d] = src[s]
                    dst[d + 1] = src[s + 1]
                    dst[d + 2] = src[s + 2]
                }
            }
        }

        return DecodedImage(
            width: drawW,
            height: drawH,
            bitsPerComponent: cg.bitsPerComponent,
            colorSpace: colorSpace,
            hadAlpha: hadAlpha,
            rgb48: rgb48
        )
    }

    public static func write(
        rgb48: Data,
        width: Int,
        height: Int,
        colorSpace: CGColorSpace,
        format: ImageFormat,
        to url: URL
    ) throws {
        let expected = width * height * 6
        guard rgb48.count == expected else {
            throw ImageFileError.writeFailed("rgb48 has \(rgb48.count) bytes, expected \(expected) for \(width)x\(height)")
        }
        let partURL = URL(fileURLWithPath: url.path + ".part")
        do {
            try writeViaPart(rgb48: rgb48, width: width, height: height, colorSpace: colorSpace, format: format, partURL: partURL, to: url)
        } catch {
            try? FileManager.default.removeItem(at: partURL)
            if let e = error as? ImageFileError { throw e }
            throw ImageFileError.writeFailed("\(error)")
        }
    }

    // MARK: - write internals

    private static func writeViaPart(
        rgb48: Data, width: Int, height: Int, colorSpace: CGColorSpace,
        format: ImageFormat, partURL: URL, to url: URL
    ) throws {
        let cg = try makeCGImage(rgb48: rgb48, width: width, height: height, colorSpace: colorSpace, format: format)

        let typeID: String
        switch format {
        case .png: typeID = "public.png"
        case .tiff16: typeID = "public.tiff"
        case .jpeg: typeID = "public.jpeg"
        case .heic: typeID = "public.heic"
        case .jpeg2000: typeID = "public.jpeg-2000"
        }
        guard let dest = CGImageDestinationCreateWithURL(partURL as CFURL, typeID as CFString, 1, nil) else {
            throw ImageFileError.writeFailed("CGImageDestinationCreateWithURL failed for \(partURL.path)")
        }
        var options: [CFString: Any] = [:]
        switch format {
        case .jpeg(let quality): options[kCGImageDestinationLossyCompressionQuality] = quality
        case .heic(let quality): options[kCGImageDestinationLossyCompressionQuality] = quality
        case .jpeg2000(let quality): options[kCGImageDestinationLossyCompressionQuality] = quality
        default: break
        }
        CGImageDestinationAddImage(dest, cg, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            throw ImageFileError.writeFailed("CGImageDestinationFinalize failed for \(partURL.path)")
        }

        let fm = FileManager.default
        if fm.fileExists(atPath: url.path) {
            _ = try fm.replaceItemAt(url, withItemAt: partURL)
        } else {
            try fm.moveItem(at: partURL, to: url)
        }
    }

    /// 8-bit formats (PNG/JPEG/HEIC) are written as 8-bit RGB (no alpha channel) with rounded
    /// `(v + 128) / 257` (JPEG 2000 too); TIFF16 keeps the 16-bit values. The colour space is attached either way.
    private static func makeCGImage(rgb48: Data, width: Int, height: Int, colorSpace: CGColorSpace, format: ImageFormat) throws -> CGImage {
        if !format.is16Bit {
            // 8-bit RGB, no alpha: build the raw 24-bit buffer and wrap it directly, so the
            // encoder does not emit an alpha channel.
            var rgb24 = Data(count: width * height * 3)
            rgb48.withUnsafeBytes { srcRaw in
                let src = srcRaw.bindMemory(to: UInt16.self)
                rgb24.withUnsafeMutableBytes { dstRaw in
                    let dst = dstRaw.bindMemory(to: UInt8.self)
                    for i in 0..<(width * height) {
                        dst[i * 3] = UInt8((Int(src[i * 3]) + 128) / 257)
                        dst[i * 3 + 1] = UInt8((Int(src[i * 3 + 1]) + 128) / 257)
                        dst[i * 3 + 2] = UInt8((Int(src[i * 3 + 2]) + 128) / 257)
                    }
                }
            }
            guard let provider = CGDataProvider(data: rgb24 as CFData) else {
                throw ImageFileError.writeFailed("CGDataProvider creation failed")
            }
            guard let cg = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            ) else {
                throw ImageFileError.writeFailed("8-bit RGB CGImage creation failed")
            }
            return cg
        }

        // TIFF16: 16-bit values kept; drawn through an opaque 16-bit RGBA context.
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 16,
            bytesPerRow: width * 8,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        ) else {
            throw ImageFileError.writeFailed("could not create a 16-bit RGBA context")
        }
        rgb48.withUnsafeBytes { srcRaw in
            let dst = ctx.data!.assumingMemoryBound(to: UInt16.self)
            let src = srcRaw.bindMemory(to: UInt16.self)
            for i in 0..<(width * height) {
                dst[i * 4] = src[i * 3]
                dst[i * 4 + 1] = src[i * 3 + 1]
                dst[i * 4 + 2] = src[i * 3 + 2]
                dst[i * 4 + 3] = 0xFFFF   // opaque
            }
        }
        guard let cg = ctx.makeImage() else {
            throw ImageFileError.writeFailed("ctx.makeImage() failed")
        }
        return cg
    }

    // MARK: - orientation

    /// Transform that draws a stored `width`×`height` image into a context of the displayed
    /// size, applying `orientation` (EXIF 1...8). Context space is y-up, as CGContext is.
    private static func orientationTransform(width: Int, height: Int, orientation: CGImagePropertyOrientation) -> (Int, Int, CGAffineTransform) {
        switch orientation {
        case .up:            return (width, height, .identity)
        case .upMirrored:    return (width, height, CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: CGFloat(width), ty: 0))
        case .down:          return (width, height, CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: CGFloat(width), ty: CGFloat(height)))
        case .downMirrored:  return (width, height, CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(height)))
        case .left:          return (height, width, CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: CGFloat(height), ty: 0))
        case .right:         return (height, width, CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: CGFloat(width)))
        case .leftMirrored:  return (height, width, CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: CGFloat(height), ty: CGFloat(width)))
        case .rightMirrored: return (height, width, CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0))
        @unknown default:    return (width, height, .identity)
        }
    }
}