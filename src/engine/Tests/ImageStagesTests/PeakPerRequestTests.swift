import Foundation
import MLX
import ImageStages
import Imaging
import SeedVR2MLX
import MLXTestSupport
import XCTest

/// Runner that allocates `allocMB` of MLX memory per request and reports MLX's peak counter as `peakGB`
/// (it never resets the counter itself — the server must).
private final class AllocRunner: ImageRunning, @unchecked Sendable {
    var allocMB = 0
    var isLoaded: Bool { true }
    func componentsToLoad(for r: ModelRequest) -> [String] { [] }
    func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        if allocMB > 0 {
            let a = MLXArray.zeros([allocMB * 262_144], dtype: .float32) + 1   // allocMB MiB
            eval(a)
        }
        return StageRender(image: StageImage(width: input.width * r.scale, height: input.height * r.scale,
                                              rgb48: Data(count: input.width * r.scale * input.height * r.scale * 6)),
                           peakGB: Double(Memory.peakMemory) / 1e9)
    }
    func unload() {}
}

final class PeakPerRequestTests: MLXTestCase {
    private func peaks(runner: ImageRunning, requests: [(id: String, extra: [String: Any])],
                       base: (String) -> [String: Any]) throws -> [String: Double] {
        let input = ScriptedInput(), out = LineCollector()
        let server = EngineServer(input: input, output: out, runner: runner,
                                  config: EngineServer.Config(idleExitSeconds: 900, parentGone: { false }))
        server.logger = { _ in }
        let t = Thread { _ = server.run() }
        t.start()
        defer { input.push(#"{"cmd":"quit"}"#) }
        var result: [String: Double] = [:]
        for (id, extra) in requests {
            var req = base(id); for (k, v) in extra { req[k] = v }
            let cmd = try JSONSerialization.data(withJSONObject: ["cmd": "run", "id": id, "request": ModelTestSupport.chain(req)])
            input.push(String(decoding: cmd, as: UTF8.self))
            XCTAssertTrue(out.waitFor({ $0.contains { ($0["id"] as? String) == id && ($0["event"] as? String) == "done" } }, timeout: 120),
                          "no done for \(id)")
            result[id] = out.events(withId: id, named: "done").first?["peakGB"] as? Double
        }
        return result
    }

    /// Stub runner: a big request followed by a request that allocates nothing must report a much lower peak.
    func testServerResetsPeakPerRequest() throws {
        let h = ServerHarness()
        let runner = AllocRunner()
        let input = ScriptedInput(), out = LineCollector()
        let server = EngineServer(input: input, output: out, runner: runner,
                                  config: EngineServer.Config(idleExitSeconds: 900, parentGone: { false }))
        server.logger = { _ in }
        Thread { _ = server.run() }.start()
        defer { input.push(#"{"cmd":"quit"}"#) }
        func go(_ id: String, mb: Int) throws -> Double {
            runner.allocMB = mb
            let req: [String: Any] = ["model": "seedvr2", "variant": "3b", "input": h.inputPath,
                "output": h.dir.appendingPathComponent("\(id).png").path, "format": "png", "scale": 2, "seed": 1,
                "weights": ["dit": h.ditPath, "vae": h.vaePath, "textPos": h.textPosPath, "bits": 8, "groupSize": 64]]
            input.push(String(decoding: try JSONSerialization.data(withJSONObject: ["cmd": "run", "id": id, "request": ModelTestSupport.chain(req)]), as: UTF8.self))
            XCTAssertTrue(out.waitFor({ $0.contains { ($0["id"] as? String) == id && ($0["event"] as? String) == "done" } }, timeout: 60))
            return try XCTUnwrap(out.events(withId: id, named: "done").first?["peakGB"] as? Double)
        }
        let big = try go("big", mb: 512)
        let small = try go("small", mb: 0)
        print("peakGB per request (stub): big \(big), small \(small)")
        XCTAssertGreaterThan(big, 0.5)
        XCTAssertLessThan(small, big / 4)
    }

    /// Real DRCT through one server: 256×256 ×4, then 32×32 ×4 — the second peak is lower.
    func testDRCTSecondSmallerRequestReportsSmallerPeak() throws {
        try XCTSkipUnless(ModelTestSupport.drctPresent,
                          "converted DRCT folder absent")
        let dir = try ModelTestSupport.makeTempDir("peak", self)
        let big = dir.appendingPathComponent("big.png"), small = dir.appendingPathComponent("small.png")
        try ModelTestSupport.writeCompassCrop(to: big, w: 256, h: 256)
        try ModelTestSupport.writeCompassCrop(to: small, w: 32, h: 32)
        let runner = DRCTServerRunner()
        defer { runner.unload() }
        let p = try peaks(runner: runner,
                          requests: [("a", ["input": big.path, "output": dir.appendingPathComponent("a.png").path]),
                                     ("b", ["input": small.path, "output": dir.appendingPathComponent("b.png").path])],
                          base: { _ in ["model": "drct", "format": "png", "scale": 4,
                                        "weights": ["model": ModelTestSupport.drctFolder.appendingPathComponent("model.safetensors").path]] })
        let a = try XCTUnwrap(p["a"]), b = try XCTUnwrap(p["b"])
        print("peakGB per request (DRCT): 256x256x4 \(a), 32x32x4 \(b)")
        XCTAssertGreaterThan(a, 0)
        XCTAssertLessThan(b, a)
    }
}
