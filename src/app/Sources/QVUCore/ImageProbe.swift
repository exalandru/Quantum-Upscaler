import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Image facts from ImageIO properties only (no pixel decode): size, format, colour profile. Moved from QIU's QIUCore.
public struct ImageProbe: Codable, Equatable, Sendable {
    public var width: Int
    public var height: Int
    /// "PNG", "JPEG", "TIFF", "HEIC" or the type's extension.
    public var formatName: String
    public var bitsPerComponent: Int
    /// ICC profile name when present (e.g. "sRGB IEC61966-2.1"), else the colour model ("RGB", "Gray").
    public var colourSpaceName: String
    public var hasAlpha: Bool
    public var fileBytes: Int64
    /// EXIF orientation (1–8; 1 when absent). `width`/`height` are the DISPLAYED size: orientations 5–8 swap them (the engine applies it).
    public var orientation: Int

    public init(width: Int, height: Int, formatName: String = "PNG", bitsPerComponent: Int = 8, colourSpaceName: String = "sRGB IEC61966-2.1",
                hasAlpha: Bool = false, fileBytes: Int64 = 0, orientation: Int = 1) {
        self.width = width; self.height = height; self.formatName = formatName; self.bitsPerComponent = bitsPerComponent
        self.colourSpaceName = colourSpaceName; self.hasAlpha = hasAlpha; self.fileBytes = fileBytes; self.orientation = orientation
    }

    /// File extensions the app accepts as still images (open / drop routing sends these to image jobs, everything else to the video path).
    public static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "tif", "tiff", "heic", "heif", "jp2", "j2k", "j2c", "jpf"]
    public static func isImageFile(_ url: URL) -> Bool { imageExtensions.contains(url.pathExtension.lowercased()) }

    public struct ProbeError: Error, LocalizedError { public var errorDescription: String? }

    public static func probe(_ url: URL) throws -> ImageProbe {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
              CGImageSourceGetCount(src) > 0,
              let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let rawW = (p[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let rawH = (p[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue
        else { throw ProbeError(errorDescription: "Not a readable image: \(url.lastPathComponent)") }
        let orientation = (p[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let swap = (5...8).contains(orientation)
        let uti = CGImageSourceGetType(src) as String?
        let name: String
        switch uti {
        case UTType.png.identifier: name = "PNG"
        case UTType.jpeg.identifier: name = "JPEG"
        case UTType.tiff.identifier: name = "TIFF"
        case UTType.heic.identifier: name = "HEIC"
        case "public.jpeg-2000": name = "JPEG 2000"
        case let u?: name = UTType(u)?.preferredFilenameExtension?.uppercased() ?? u
        case nil: name = "Unknown"
        }
        let size = ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber)?.int64Value ?? 0
        return ImageProbe(width: swap ? rawH : rawW, height: swap ? rawW : rawH, formatName: name,
                          bitsPerComponent: (p[kCGImagePropertyDepth] as? NSNumber)?.intValue ?? 8,
                          colourSpaceName: (p[kCGImagePropertyProfileName] as? String) ?? (p[kCGImagePropertyColorModel] as? String) ?? "Unknown",
                          hasAlpha: (p[kCGImagePropertyHasAlpha] as? NSNumber)?.boolValue ?? false, fileBytes: size, orientation: orientation)
    }

    /// A JPEG thumbnail (long side `maxPixel`) of the image, for the queue card. Orientation is applied.
    public static func writeThumbnail(of url: URL, maxPixel: Int = 320, to dest: URL) throws {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                                                    kCGImageSourceCreateThumbnailWithTransform: true,
                                                                    kCGImageSourceThumbnailMaxPixelSize: maxPixel] as CFDictionary)
        else { throw ProbeError(errorDescription: "Cannot make a thumbnail of \(url.lastPathComponent)") }
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let out = CGImageDestinationCreateWithURL(dest as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw ProbeError(errorDescription: "Cannot write \(dest.lastPathComponent)")
        }
        CGImageDestinationAddImage(out, cg, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        guard CGImageDestinationFinalize(out) else { throw ProbeError(errorDescription: "Cannot write \(dest.lastPathComponent)") }
    }
}
