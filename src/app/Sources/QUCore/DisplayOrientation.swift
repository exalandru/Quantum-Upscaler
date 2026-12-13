import CoreGraphics
import Foundation

/// How a video track is turned upright for display, decided from the track's coded size and its `preferredTransform`.
///
/// Quantum Upscaler APPLIES the rotation: the frames handed to the model are already in display orientation, the output has the
/// display size (a 1920x1080 track with a 90 degree transform becomes 1080x1920) and carries an identity transform.
///
/// This type exists twice, identical in behaviour: here (app) and in `SeedVR2MLX/DisplayOrientation.swift` (engine). The two packages
/// share no code, so both have the SAME table test (`DisplayOrientationTests` in each test target, identical cases and expected
/// values). Change one, change the other and both tables.
///
/// The probe reports `displayWidth` x `displayHeight`: the size the engine will write.
///
/// Convention: `preferredTransform` maps a coded pixel (x, y) to the display as x' = a x + c y (+ tx), y' = b x + d y (+ ty), y down,
/// tx / ty only keep the result inside the frame. A 90 degree transform is (a, b, c, d) = (0, 1, -1, 0): clockwise, the coded
/// top-left pixel lands at the display's top-right (what an iPhone portrait clip carries).
public struct DisplayOrientation: Equatable, Sendable {
    public enum Kind: String, CaseIterable, Sendable {
        case identity, rotate90, rotate180, rotate270, mirrorHorizontal, mirrorVertical, transpose, antiTranspose
    }

    public let kind: Kind
    public let displayWidth: Int
    public let displayHeight: Int
    let a: Int, b: Int, c: Int, d: Int
    let codedWidth: Int, codedHeight: Int

    public var isIdentity: Bool { kind == .identity }

    /// (a, b, c, d) of each orientation.
    static func matrix(_ k: Kind) -> (a: Int, b: Int, c: Int, d: Int) {
        switch k {
        case .identity: return (1, 0, 0, 1)
        case .rotate90: return (0, 1, -1, 0)
        case .rotate180: return (-1, 0, 0, -1)
        case .rotate270: return (0, -1, 1, 0)
        case .mirrorHorizontal: return (-1, 0, 0, 1)
        case .mirrorVertical: return (1, 0, 0, -1)
        case .transpose: return (0, 1, 1, 0)
        case .antiTranspose: return (0, -1, -1, 0)
        }
    }

    /// The orientation of a track, or nil when the transform is not one of the eight axis-aligned ones (a skew or an arbitrary angle)
    /// or a size is not positive. Entries within 0.001 of -1, 0 or 1 count as exact.
    public static func resolve(codedWidth: Int, codedHeight: Int, a: Double, b: Double, c: Double, d: Double) -> DisplayOrientation? {
        guard codedWidth > 0, codedHeight > 0 else { return nil }
        func snap(_ v: Double) -> Int? {
            for s in [-1, 0, 1] where abs(v - Double(s)) < 0.001 { return s }
            return nil
        }
        guard let ia = snap(a), let ib = snap(b), let ic = snap(c), let id = snap(d) else { return nil }
        guard let kind = Kind.allCases.first(where: { let m = matrix($0); return (m.a, m.b, m.c, m.d) == (ia, ib, ic, id) }) else { return nil }
        let swaps = ia == 0
        return DisplayOrientation(kind: kind, displayWidth: swaps ? codedHeight : codedWidth, displayHeight: swaps ? codedWidth : codedHeight,
                                  a: ia, b: ib, c: ic, d: id, codedWidth: codedWidth, codedHeight: codedHeight)
    }

    public static func resolve(codedWidth: Int, codedHeight: Int, transform t: CGAffineTransform) -> DisplayOrientation? {
        resolve(codedWidth: codedWidth, codedHeight: codedHeight, a: Double(t.a), b: Double(t.b), c: Double(t.c), d: Double(t.d))
    }

    /// Where the coded pixel (x, y) lands in the upright frame.
    public func displayPosition(x: Int, y: Int) -> (x: Int, y: Int) {
        (a * x + c * y + (a < 0 ? codedWidth - 1 : 0) + (c < 0 ? codedHeight - 1 : 0),
         b * x + d * y + (b < 0 ? codedWidth - 1 : 0) + (d < 0 ? codedHeight - 1 : 0))
    }

    /// An rgb48le frame (6 bytes per pixel, `codedWidth` x `codedHeight`) turned upright (`displayWidth` x `displayHeight`).
    public func apply(toRGB48 frame: Data) -> Data {
        if isIdentity { return frame }
        precondition(frame.count == codedWidth * codedHeight * 6, "frame size does not match the coded size")
        var out = Data(count: frame.count)
        let dw = displayWidth
        frame.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            out.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                for y in 0 ..< codedHeight {
                    for x in 0 ..< codedWidth {
                        let p = displayPosition(x: x, y: y)
                        let s = (y * codedWidth + x) * 6, t = (p.y * dw + p.x) * 6
                        for k in 0 ..< 6 { dst[t + k] = src[s + k] }
                    }
                }
            }
        }
        return out
    }
}
