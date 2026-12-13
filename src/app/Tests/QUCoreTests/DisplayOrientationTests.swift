import CoreGraphics
import XCTest
@testable import QUCore

/// The orientation table. The SAME table (same cases, same expected values) is in the engine package's
/// `DisplayOrientationTests` (QUStagesTests); the engine and the app share no code, so the two copies are kept honest by this test.
struct OrientationCase {
    let kind: String
    let a: Double, b: Double, c: Double, d: Double
    let displayWidth: Int, displayHeight: Int
    /// where the coded top-left pixel (0, 0) and the coded top-right pixel (63, 0) of a 64 x 32 track land
    let topLeft: [Int], topRight: [Int]
}

let orientationTable: [OrientationCase] = [
    OrientationCase(kind: "identity", a: 1, b: 0, c: 0, d: 1, displayWidth: 64, displayHeight: 32, topLeft: [0, 0], topRight: [63, 0]),
    OrientationCase(kind: "rotate90", a: 0, b: 1, c: -1, d: 0, displayWidth: 32, displayHeight: 64, topLeft: [31, 0], topRight: [31, 63]),
    OrientationCase(kind: "rotate180", a: -1, b: 0, c: 0, d: -1, displayWidth: 64, displayHeight: 32, topLeft: [63, 31], topRight: [0, 31]),
    OrientationCase(kind: "rotate270", a: 0, b: -1, c: 1, d: 0, displayWidth: 32, displayHeight: 64, topLeft: [0, 63], topRight: [0, 0]),
    OrientationCase(kind: "mirrorHorizontal", a: -1, b: 0, c: 0, d: 1, displayWidth: 64, displayHeight: 32, topLeft: [63, 0], topRight: [0, 0]),
    OrientationCase(kind: "mirrorVertical", a: 1, b: 0, c: 0, d: -1, displayWidth: 64, displayHeight: 32, topLeft: [0, 31], topRight: [63, 31]),
    OrientationCase(kind: "transpose", a: 0, b: 1, c: 1, d: 0, displayWidth: 32, displayHeight: 64, topLeft: [0, 0], topRight: [0, 63]),
    OrientationCase(kind: "antiTranspose", a: 0, b: -1, c: -1, d: 0, displayWidth: 32, displayHeight: 64, topLeft: [31, 63], topRight: [31, 0]),
]

final class DisplayOrientationTests: XCTestCase {
    func testTableOfTheEightOrientationsOnANonSquareTrack() throws {
        XCTAssertEqual(Set(orientationTable.map(\.kind)), Set(DisplayOrientation.Kind.allCases.map(\.rawValue)))
        for c in orientationTable {
            let o = try XCTUnwrap(DisplayOrientation.resolve(codedWidth: 64, codedHeight: 32, a: c.a, b: c.b, c: c.c, d: c.d), c.kind)
            XCTAssertEqual(o.kind.rawValue, c.kind)
            XCTAssertEqual([o.displayWidth, o.displayHeight], [c.displayWidth, c.displayHeight], c.kind)
            let tl = o.displayPosition(x: 0, y: 0), tr = o.displayPosition(x: 63, y: 0)
            XCTAssertEqual([tl.x, tl.y], c.topLeft, c.kind)
            XCTAssertEqual([tr.x, tr.y], c.topRight, c.kind)
            XCTAssertEqual(o.isIdentity, c.kind == "identity")
        }
    }

    func testNotQuarterTurnsAreRefused() {
        let s = 0.7071
        XCTAssertNil(DisplayOrientation.resolve(codedWidth: 64, codedHeight: 32, a: s, b: s, c: -s, d: s))
        XCTAssertNil(DisplayOrientation.resolve(codedWidth: 64, codedHeight: 32, a: 1, b: 0, c: 0.5, d: 1))
        XCTAssertNil(DisplayOrientation.resolve(codedWidth: 0, codedHeight: 32, a: 1, b: 0, c: 0, d: 1))
    }

    func testApplyMovesPixelsToTheirDisplayPosition() throws {
        // 4 x 2 frame, pixel i carries the value i + 1 in its red channel
        let w = 4, h = 2
        var frame = Data()
        for i in 0 ..< w * h { for v in [UInt16(i + 1), 0, 0] { withUnsafeBytes(of: v.littleEndian) { frame.append(contentsOf: $0) } } }
        for c in orientationTable {
            let o = try XCTUnwrap(DisplayOrientation.resolve(codedWidth: w, codedHeight: h, a: c.a, b: c.b, c: c.c, d: c.d))
            let out = o.apply(toRGB48: frame)
            XCTAssertEqual(out.count, frame.count)
            for y in 0 ..< h { for x in 0 ..< w {
                let p = o.displayPosition(x: x, y: y), at = (p.y * o.displayWidth + p.x) * 6
                let red = UInt16(out[at]) | UInt16(out[at + 1]) << 8
                XCTAssertEqual(red, UInt16(y * w + x + 1), "\(c.kind) (\(x),\(y))")
            } }
        }
    }
}

/// Decoded frames of real files written with each transform, against `AVAssetImageGenerator(appliesPreferredTrackTransform: true)`
/// on the same file as the independent oracle: which corner holds the red block, and the frame size.
