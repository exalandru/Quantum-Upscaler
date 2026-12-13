import AVFoundation
import CoreGraphics
import CoreVideo
import MLXTestSupport
import XCTest
@testable import SeedVR2MLX

/// The orientation table. The SAME table (same cases, same expected values) is in the app package's
/// `DisplayOrientationTests` (QUCoreTests); the engine and the app share no code, so the two copies are kept honest by this test.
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
final class VideoOrientationReaderTests: MLXTestCase {
    let width = 64, height = 32

    func fixture(_ c: OrientationCase) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("qu-orient-\(UUID().uuidString).mov")
        let w = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.proRes422, AVVideoWidthKey: width, AVVideoHeightKey: height])
        let tx = (c.a < 0 ? Double(width) : 0) + (c.c < 0 ? Double(height) : 0), ty = (c.b < 0 ? Double(width) : 0) + (c.d < 0 ? Double(height) : 0)
        input.transform = CGAffineTransform(a: c.a, b: c.b, c: c.c, d: c.d, tx: tx, ty: ty)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        w.add(input)
        XCTAssertTrue(w.startWriting()); w.startSession(atSourceTime: .zero)
        for f in 0 ..< 3 {
            var pb: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self), stride = CVPixelBufferGetBytesPerRow(buf)
            for y in 0 ..< height { for x in 0 ..< width {
                let red = x < 16 && y < 16            // the coded top-left corner
                let p = base + y * stride + x * 4
                (p[0], p[1], p[2], p[3]) = red ? (0, 0, 255, 255) : (110, 120, 120, 255)      // B, G, R, A
            } }
            CVPixelBufferUnlockBaseAddress(buf, [])
            while !input.isReadyForMoreMediaData { usleep(1000) }
            XCTAssertTrue(adaptor.append(buf, withPresentationTime: CMTime(value: CMTimeValue(f), timescale: 24)))
        }
        input.markAsFinished()
        let sem = DispatchSemaphore(value: 0)
        w.finishWriting { sem.signal() }
        sem.wait()
        XCTAssertEqual(w.status, .completed, "\(w.error?.localizedDescription ?? "")")
        return url
    }

    /// Which display corner (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right) is the reddest, from `redness(x, y)`.
    func redCorner(width w: Int, height h: Int, redness: (Int, Int) -> Double) -> Int {
        let pts = [(4, 4), (w - 5, 4), (4, h - 5), (w - 5, h - 5)]
        let s = pts.map { redness($0.0, $0.1) }
        let best = s.indices.max { s[$0] < s[$1] }!
        XCTAssertGreaterThan(s[best], 100, "no clearly red corner: \(s)")
        for i in s.indices where i != best { XCTAssertLessThan(s[i], 40, "second red corner: \(s)") }
        return best
    }

    func testDecodedFramesAreUprightLikeTheSystemRenderer() throws {
        for c in orientationTable {
            let url = try fixture(c); defer { try? FileManager.default.removeItem(at: url) }

            // the file carries the transform that was written
            let t = try MediaIO.blocking { try await AVURLAsset(url: url).loadTracks(withMediaType: .video).first!.load(.preferredTransform) }
            XCTAssertEqual([t.a, t.b, t.c, t.d], [c.a, c.b, c.c, c.d].map { CGFloat($0) }, c.kind)

            // oracle: the system renderer with the transform applied
            let cg = try MediaIO.blocking { () async throws -> CGImage in
                let g = AVAssetImageGenerator(asset: AVURLAsset(url: url))
                g.appliesPreferredTrackTransform = true
                g.requestedTimeToleranceBefore = .zero; g.requestedTimeToleranceAfter = .zero
                return try await g.image(at: .zero).image
            }
            XCTAssertEqual([cg.width, cg.height], [c.displayWidth, c.displayHeight], "oracle size \(c.kind)")
            var rgba = [UInt8](repeating: 0, count: cg.width * cg.height * 4)
            let ctx = try XCTUnwrap(CGContext(data: &rgba, width: cg.width, height: cg.height, bitsPerComponent: 8, bytesPerRow: cg.width * 4,
                                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: cg.width, height: cg.height))
            let oracle = redCorner(width: cg.width, height: cg.height) { x, y in
                let p = (y * cg.width + x) * 4; return Double(rgba[p]) - (Double(rgba[p + 1]) + Double(rgba[p + 2])) / 2
            }

            // the probe and the decoder under test
            let info = try MediaIO.probe(url.path)
            XCTAssertEqual([info.width, info.height], [c.displayWidth, c.displayHeight], "probe size \(c.kind)")
            var frames = 0, ours = -1
            try MediaIO.readFrames(url.path, info: info, start: 0, count: 0) { data in
                XCTAssertEqual(data.count, c.displayWidth * c.displayHeight * 6, "frame bytes \(c.kind)")
                guard frames == 0 else { frames += 1; return }
                frames += 1
                func v(_ x: Int, _ y: Int, _ ch: Int) -> Double {
                    let o = ((y * c.displayWidth + x) * 3 + ch) * 2; return Double(UInt16(data[o]) | UInt16(data[o + 1]) << 8) / 257
                }
                ours = redCorner(width: c.displayWidth, height: c.displayHeight) { x, y in v(x, y, 0) - (v(x, y, 1) + v(x, y, 2)) / 2 }
            }
            XCTAssertEqual(frames, 3, c.kind)

            // the table's own prediction for the coded top-left block
            let expected = (c.topLeft[0] < c.displayWidth / 2 ? 0 : 1) + (c.topLeft[1] < c.displayHeight / 2 ? 0 : 2)
            XCTAssertEqual(oracle, expected, "table vs system renderer \(c.kind)")
            XCTAssertEqual(ours, oracle, "decoder vs system renderer \(c.kind)")
        }
    }
}
