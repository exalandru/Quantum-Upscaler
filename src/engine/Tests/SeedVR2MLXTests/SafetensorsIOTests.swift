import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import SeedVR2MLX

/// The store hands the engine blob paths with no file extension (`blobs/sha256/<2>/<64>`). `loadSafetensors` must read them
/// by content; no engine source may call the extension-bound `loadArrays` (it throws `unknownExtension` for those paths).
/// Both tests are CPU only: a tiny file, no model, no GPU.
final class SafetensorsIOTests: MLXTestCase {
    func testLoadsAnExtensionlessBlobWithTheSameValues() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-safetensors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try Device.withDefaultDevice(.cpu) {
            let f32 = MLXArray([Float(1), 2, 3, 4, 5, 6], [2, 3])
            let i32 = MLXArray([Int32(-7), 9], [2])
            let src = dir.appendingPathComponent("x.safetensors")
            try save(arrays: ["w.f32": f32, "w.i32": i32], url: src, stream: .cpu)

            // Same bytes under a store-style name: no extension, sharded directory like BlobStore.
            let blob = dir.appendingPathComponent("blobs/sha256/ab/" + String(repeating: "c", count: 64))
            try FileManager.default.createDirectory(at: blob.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: src, to: blob)
            XCTAssertEqual(blob.pathExtension, "")

            // The reason this loader exists: the MLX loader refuses the path.
            XCTAssertThrowsError(try loadArrays(url: blob))

            let loaded = try loadSafetensors(blob)
            XCTAssertEqual(Set(loaded.keys), ["w.f32", "w.i32"])
            let g32 = try XCTUnwrap(loaded["w.f32"]), gi32 = try XCTUnwrap(loaded["w.i32"])
            XCTAssertEqual(g32.dtype, .float32); XCTAssertEqual(g32.shape, [2, 3])
            XCTAssertEqual(g32.asArray(Float.self), f32.asArray(Float.self))
            XCTAssertEqual(gi32.dtype, .int32); XCTAssertEqual(gi32.shape, [2])
            XCTAssertEqual(gi32.asArray(Int32.self), [-7, 9])
        }
    }

    func testNoEngineSourceUsesTheExtensionBoundLoader() throws {
        // Tests/SeedVR2MLXTests/<file> -> Sources/
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources")
        let walker = FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil)
        var offenders: [String] = []
        var scanned = 0
        var targets = Set<String>()
        while let item = walker?.nextObject() as? URL {
            guard item.pathExtension == "swift", item.lastPathComponent != "SafetensorsIO.swift" else { continue }
            scanned += 1
            targets.insert(item.deletingLastPathComponent().lastPathComponent)
            let text = try String(contentsOf: item, encoding: .utf8)
            for (n, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated()
            where line.contains("loadArrays(") || line.contains("loadArraysAndMetadata(") {
                offenders.append("\(item.lastPathComponent):\(n + 1): \(line.trimmingCharacters(in: .whitespaces))")
            }
        }
        // the walk must cover the image targets too (DRCT / VOSR / Imaging / ImageStages), not only SeedVR2MLX
        XCTAssertTrue(targets.isSuperset(of: ["SeedVR2MLX", "DRCTMLX", "VOSRMLX", "Imaging", "ImageStages", "QVUStages", "QVUEngine"]),
                      "scanned targets: \(targets.sorted())")
        XCTAssertGreaterThan(scanned, 10, "the source walk found no files under \(sources.path)")
        XCTAssertEqual(offenders, [], "extension-bound loaders in engine sources")
    }
}
