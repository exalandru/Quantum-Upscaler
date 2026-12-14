import CryptoKit
import Foundation
import ImageStages
import MLXTestSupport
import SeedVR2MLX
import XCTest

/// The DRCT image runner and the Hone image runner (compact net) must not change when the photo models are added: the SHA-256 of the 16-bit
/// bytes each returns for a fixed synthetic picture (an integer generator, no file) is pinned. The pinned values were taken from the
/// engine BEFORE the photo models (HEAD e84d0c0's runners) with the Nomos2 DRCT checkpoint and the published realesr-general store blobs.
enum IdentityPicture {
    static func make(width: Int, height: Int) -> StageImage {
        var s: UInt32 = 987_654_321
        var px = [UInt16](repeating: 0, count: width * height * 3)
        for i in 0 ..< px.count {
            s = s &* 1_664_525 &+ 1_013_904_223
            let noise = Int(s >> 24)
            let ramp = ((i / 3) % width) * 40_000 / width + ((i / 3) / width) * 12_000 / height
            px[i] = UInt16(min(max(ramp + noise * 80 + (i % 3) * 3_000, 0), 65_535))
        }
        return StageImage(width: width, height: height, rgb48: px.withUnsafeBufferPointer { Data(buffer: $0) })
    }

    static func sha(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }
}

final class RunnerIdentityTests: MLXTestCase {
    /// scale 4 and 2, tile size 128 output px (several tiles with context) and the default tile size (one tile).
    static let drctPinned: [String: String] = [
        "x4-tile128": "ed9454c03701911fe09163723e874d49b5f36e661a9f39f81b1f0bd572bb9bb6",
        "x2-tile128": "77376f3c8ec377704c92fba7c5274125314bc3bc384955dc48d6931e42b982b5",
        "x4-default": "5f99b6e56d36ff63e6461dc38127cf94c546d7bad0c56cdfed6108083733d599",
    ]
    /// The `hone` net absent and explicit `compact`, scale 4 and 2.
    static let honePinned: [String: String] = [
        "x4": "e65584ead786b7e3b4e0687a81014eafe51bdc945a47937d643ef3664b2baf18",
        "x2": "484055ee4f04c5aed1e790fd5d46608064d74415a262f41adafdb4ed71ebc62c",
    ]

    private func run(_ runner: some ImageRunning, _ r: ModelRequest, _ pic: StageImage) throws -> String {
        let out = try runner.render(r, input: pic, cancel: CancelToken()) { _ in }
        return IdentityPicture.sha(out.image.rgb48)
    }

    func testDRCTRunnerBytesAreUnchanged() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: ModelTestSupport.drctSource.path), "DRCT Nomos2 checkpoint absent: \(ModelTestSupport.drctSource.path)")
        let runner = DRCTServerRunner()
        defer { runner.unload() }
        let pic = IdentityPicture.make(width: 70, height: 90)
        var got: [String: String] = [:]
        for (name, scale, tile) in [("x4-tile128", 4, 128), ("x2-tile128", 2, 128), ("x4-default", 4, 0)] {
            let r = ModelTestSupport.request(model: "drct", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: scale,
                                             tileSize: tile, weights: .init(model: ModelTestSupport.drctSource.path))
            got[name] = try run(runner, r, pic)
            print("[identity drct] \(name) \(got[name]!)")
        }
        XCTAssertEqual(got, Self.drctPinned)
    }

    func testHoneCompactRunnerBytesAreUnchanged() throws {
        guard let g = DevStore.file(modelId: "realesr-general-x4v3", variant: "native", logicalPath: "model/model.safetensors"),
              let w = DevStore.file(modelId: "realesr-general-wdn-x4v3", variant: "native", logicalPath: "model/model.safetensors") else {
            throw XCTSkip("Hone weights not installed in the dev store \(DevStore.root.path)")
        }
        let runner = HoneServerRunner()
        defer { runner.unload() }
        let pic = IdentityPicture.make(width: 70, height: 50)
        var got: [String: String] = [:]
        for net in [nil, "compact"] as [String?] {
          for (name, scale) in [("x4", 4), ("x2", 2)] {
            var r = ModelTestSupport.request(model: "hone", input: URL(fileURLWithPath: "/dev/null"), output: URL(fileURLWithPath: "/dev/null"), scale: scale,
                                             weights: .init(model: g.path, wdn: w.path))
            r.hone = .init(mode: "manual", noise: 0.3, details: 0.1, sharpen: 0.2, grain: 0.02, grainSize: 1, recover: 0.2, net: net)
            got[name] = try run(runner, r, pic)
            print("[identity hone] net \(net ?? "absent") \(name) \(got[name]!)")
            XCTAssertEqual(got[name], Self.honePinned[name], "net \(net ?? "absent") \(name)")
          }
        }
    }
}
