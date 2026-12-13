import AVFoundation
import XCTest
@testable import QUCore

/// AVFoundation probing: the stored-job vocabulary of `ShotInfo`, frame counts, thumbnails and the refusal of unsupported files.
final class MediaProbeTests: XCTestCase {
    func tmp() -> URL {
        let u = FileManager.default.temporaryDirectory.appendingPathComponent("qu-probe-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    func testProbeReportsStreamsInTheJobVocabulary() throws {
        let dir = tmp(); defer { try? FileManager.default.removeItem(at: dir) }
        let clip = dir.appendingPathComponent("clip.mov")
        try TestClips.write(clip.path, width: 128, height: 72, frames: 13, audioSeconds: 0.5)
        let info = try MediaProbe.probe(clip)
        XCTAssertEqual([info.width, info.height, info.frames], [128, 72, 13])
        XCTAssertEqual(info.fps, "24/1")
        XCTAssertEqual(info.codec, "prores")
        XCTAssertEqual(info.colorSpace, "smpte170m"); XCTAssertEqual(info.colorPrimaries, "smpte170m"); XCTAssertEqual(info.colorTransfer, "bt709")
        XCTAssertEqual(info.colorRange, "tv")
        XCTAssertTrue(info.isSDMatrix)
        XCTAssertTrue(info.hasAudio); XCTAssertEqual(info.audioDescription, "pcm_s16le 2 ch")
        XCTAssertEqual(info.duration, 13.0 / 24, accuracy: 1e-9)
        XCTAssertEqual(try MediaProbe.countFrames(clip), 13)
    }

    func testSourceWithoutAudio() throws {
        let dir = tmp(); defer { try? FileManager.default.removeItem(at: dir) }
        let clip = dir.appendingPathComponent("silent.mov")
        try TestClips.write(clip.path, width: 64, height: 36, frames: 5)
        let info = try MediaProbe.probe(clip)
        XCTAssertFalse(info.hasAudio); XCTAssertNil(info.audioDescription)
    }

    func testThumbnailIsA640PixelJPEG() throws {
        let dir = tmp(); defer { try? FileManager.default.removeItem(at: dir) }
        let clip = dir.appendingPathComponent("wide.mov")
        try TestClips.write(clip.path, width: 1280, height: 720, frames: 6)
        let info = try MediaProbe.probe(clip)
        let jpg = dir.appendingPathComponent("sub/thumb.jpg")
        try MediaProbe.thumbnail(of: clip, info: info, to: jpg)
        let data = try Data(contentsOf: jpg)
        XCTAssertEqual(Array(data.prefix(3)), [0xFF, 0xD8, 0xFF])
        let img = try XCTUnwrap(NSImage(data: data)?.representations.first)
        XCTAssertEqual([img.pixelsWide, img.pixelsHigh], [640, 360])
    }

    func testProbeReportsTheDisplaySizeOfRotatedClips() throws {
        let dir = tmp(); defer { try? FileManager.default.removeItem(at: dir) }
        // 128 x 72 coded; the transforms of a portrait phone clip (90, 270) swap the size, 180 does not
        for (name, t, expected) in [("r90", CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 72, ty: 0), [72, 128]),
                                    ("r270", CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: 128), [72, 128]),
                                    ("r180", CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: 128, ty: 72), [128, 72])] {
            let clip = dir.appendingPathComponent("\(name).mov")
            try TestClips.write(clip.path, width: 128, height: 72, frames: 3, transform: t)
            let info = try MediaProbe.probe(clip)
            XCTAssertEqual([info.width, info.height], expected, name)
            let jpg = dir.appendingPathComponent("\(name).jpg")
            try MediaProbe.thumbnail(of: clip, info: info, to: jpg)
            let img = try XCTUnwrap(NSImage(data: try Data(contentsOf: jpg))?.representations.first)
            XCTAssertEqual(img.pixelsWide > img.pixelsHigh, expected[0] > expected[1], "thumbnail orientation \(name)")
        }
    }

    func testUnsupportedAndMissingFilesAreRefusedByName() throws {
        let dir = tmp(); defer { try? FileManager.default.removeItem(at: dir) }
        let bad = dir.appendingPathComponent("rushes.mkv")
        try Data("not media".utf8).write(to: bad)
        XCTAssertThrowsError(try MediaProbe.probe(bad)) {
            let m = $0.localizedDescription
            XCTAssertTrue(m.contains("rushes.mkv") && m.contains("AVFoundation") && m.contains("Convert"), m)
        }
        XCTAssertThrowsError(try MediaProbe.countFrames(bad))
        XCTAssertThrowsError(try MediaProbe.probe(dir.appendingPathComponent("gone.mov"))) { XCTAssertTrue($0.localizedDescription.contains("gone.mov")) }
    }

    func testFPSStrings() {
        XCTAssertEqual(MediaProbe.fpsString(minFrameDuration: CMTime(value: 1001, timescale: 30000), nominal: 0), "30000/1001")
        XCTAssertEqual(MediaProbe.fpsString(minFrameDuration: CMTime(value: 20, timescale: 600), nominal: 0), "30/1")
        XCTAssertEqual(MediaProbe.fpsString(minFrameDuration: .invalid, nominal: 23.976), "24000/1001")
    }
}
