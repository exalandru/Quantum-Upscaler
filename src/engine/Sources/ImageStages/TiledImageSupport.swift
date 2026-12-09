import CoreGraphics
import Foundation
import MLX
import Imaging
import SeedVR2MLX

/// A picture as the stages pass it on: RGB, 16 bits per channel, interleaved, native-endian UInt16 (the `ImageFile` rgb48 layout).
/// The in-memory form of "kept at full precision between stages".
public struct StageImage: Sendable, Equatable {
    public var width: Int
    public var height: Int
    public var rgb48: Data
    public init(width: Int, height: Int, rgb48: Data) { self.width = width; self.height = height; self.rgb48 = rgb48 }
}

/// What a runner's `render` returns: the stage's picture (16-bit, already quantised by the one 0...1 -> rgb48 quantiser), the stage's
/// peak GPU memory and, for Hone, the auto values of its whole input picture.
public struct StageRender: Sendable {
    public var image: StageImage
    public var peakGB: Double
    public var estimates: [String: Double]?
    public init(image: StageImage, peakGB: Double, estimates: [String: Double]? = nil) {
        self.image = image; self.peakGB = peakGB; self.estimates = estimates
    }
}

/// A rendered stage before quantisation: `[height, width, 3]` float32 in 0...1.
struct Rendered {
    var image: MLXArray
    var width: Int
    var height: Int
    var peakBytes: Int
    var estimates: [String: Double]?

    func stageRender() -> StageRender {
        StageRender(image: StageImage(width: width, height: height, rgb48: MediaIO.rgb48Data(image)),
                    peakGB: Double(peakBytes) / 1e9, estimates: estimates)
    }
}

/// Shared still-image plumbing of the runners (read + region crop, write).
enum TiledImageSupport {
    /// Resident-model cache key of a set of weight files: path + inode / size / modification time of each, so a model removed and
    /// installed again at the same path never runs on the weights still in memory.
    static func identityKey(_ files: [URL]) -> String {
        files.map { u -> String in
            let a = try? FileManager.default.attributesOfItem(atPath: u.path)
            let mtime = (a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            return "\(u.path)#\((a?[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0)/\((a?[.size] as? NSNumber)?.int64Value ?? 0)/\(mtime)"
        }.joined(separator: "|")
    }

    /// The picture a stage reads: `width x height` / `rgb48` is the (region-cropped) part it renders; `full*` is the whole input
    /// (Hone's auto values come from the whole picture, also for a preview region). `colorSpace` is the file's, nil for an in-memory input.
    struct Source {
        var width: Int, height: Int
        var rgb48: Data
        var fullWidth: Int, fullHeight: Int
        var fullRGB48: Data
        var colorSpace: CGColorSpace?
    }

    static func readSource(_ r: ModelRequest) throws -> Source {
        let decoded = try ImageFile.read(URL(fileURLWithPath: r.input))
        var s = try source(from: StageImage(width: decoded.width, height: decoded.height, rgb48: decoded.rgb48), region: r.regionTile)
        s.colorSpace = decoded.colorSpace
        return s
    }

    /// A stage input in memory, cropped to `region` (SOURCE pixels, clamped) when given.
    static func source(from image: StageImage, region: Tile?) throws -> Source {
        var W = image.width, H = image.height
        var rgb48 = image.rgb48
        if region != nil {
            let rect = try SeedVR2ImageRunner.clampedRegionRect(width: W, height: H, region: region)
            rgb48 = SeedVR2ImageRunner.cropRGB48(rgb48, width: W, x: rect.x0, y: rect.y0, w: rect.w, h: rect.h)
            W = rect.w; H = rect.h
        }
        return Source(width: W, height: H, rgb48: rgb48, fullWidth: image.width, fullHeight: image.height,
                      fullRGB48: image.rgb48, colorSpace: nil)
    }

    /// `[h, w, 3]` float32 in [0,1] from a rgb48 crop.
    static func unitImage(rgb48: Data, width: Int, x: Int, y: Int, w: Int, h: Int) -> MLXArray {
        let crop = SeedVR2ImageRunner.cropRGB48(rgb48, width: width, x: x, y: y, w: w, h: h)
        let a = crop.withUnsafeBytes { raw -> MLXArray in
            MLXArray(raw.bindMemory(to: UInt16.self), [h, w, 3])
        }
        return a.asType(.float32) / 65535.0
    }

    /// `[h, w, 3]` in [0,1] -> file (x65535 + 0.5, truncated; the last step of a run, so a cancelled run writes nothing).
    static func write(_ image: MLXArray, width: Int, height: Int, source: Source, r: ModelRequest) throws {
        let data = MediaIO.rgb48Data(image)          // the one 0...1 float -> rgb48 quantiser (clip, x65535 + 0.5, truncated)
        try ImageFile.write(rgb48: data, width: width, height: height,
                            colorSpace: source.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!,
                            format: r.imageFormat, to: URL(fileURLWithPath: r.output))
    }
}
