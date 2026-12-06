import Foundation
import MLX
import Imaging
import SeedVR2MLX

/// Shared still-image plumbing of the DRCT and VOSR runners (read + region crop, write).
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

    struct Source {
        var decoded: DecodedImage
        var width: Int, height: Int
        var rgb48: Data
    }

    static func readSource(_ r: EngineRequest) throws -> Source {
        let decoded = try ImageFile.read(URL(fileURLWithPath: r.input))
        var W = decoded.width, H = decoded.height
        var rgb48 = decoded.rgb48
        if r.region != nil {
            let rect = try SeedVR2ImageRunner.clampedRegionRect(width: W, height: H, region: r.regionTile)
            rgb48 = SeedVR2ImageRunner.cropRGB48(rgb48, width: W, x: rect.x0, y: rect.y0, w: rect.w, h: rect.h)
            W = rect.w; H = rect.h
        }
        return Source(decoded: decoded, width: W, height: H, rgb48: rgb48)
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
    static func write(_ image: MLXArray, width: Int, height: Int, source: DecodedImage, r: EngineRequest) throws {
        let data = MediaIO.rgb48Data(image)          // the one 0...1 float -> rgb48 quantiser (clip, x65535 + 0.5, truncated)
        try ImageFile.write(rgb48: data, width: width, height: height, colorSpace: source.colorSpace,
                            format: r.imageFormat, to: URL(fileURLWithPath: r.output))
    }
}
