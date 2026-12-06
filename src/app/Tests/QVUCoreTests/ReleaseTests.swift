import XCTest
import QuantumStore
@testable import QVUCore

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qvu-rel-\(UUID().uuidString)") }

final class PortablePathsTests: XCTestCase {
    func testDataLivesInApplicationSupportOrQVUHome() {
        let home = Paths.defaultHome(env: [:])
        XCTAssertTrue(home.path.hasSuffix("Library/Application Support/com.exalandru.qvu"), home.path)
        XCTAssertEqual(Paths.defaultHome(env: ["QVU_HOME": "/tmp/qvu-x"]).path, "/tmp/qvu-x")
        let p = Paths(home: URL(fileURLWithPath: "/tmp/h"))
        for u in [p.jobsDir, p.previewsDir, p.thumbsDir, p.tmpDir, p.presetsDir, p.calibrationFile, p.tabsFile, p.timingsFile, p.settingsFile] {
            XCTAssertTrue(u.path.hasPrefix("/tmp/h/"), u.path)
        }
        XCTAssertEqual(Paths.bundleIdentifier, "com.exalandru.qvu")
    }

    func testBundledResourcesExist() throws {
        for (n, e) in [("text_pos", "safetensors"), ("quantum-requirements", "json"), ("THIRD-PARTY-NOTICES", "md")] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: BundledResources.url(n, e).path), n)
        }
        let notice = try String(contentsOf: BundledResources.thirdPartyNotices, encoding: .utf8)
        for s in ["Apache License", "BSD 3-Clause", "seedvr2-7b-sharp", "ByteDance-Seed/SeedVR2-7B", "realesr-general-wdn-x4v3", "ByteDance",
                  "AVFoundation", "MLX Swift", "Apache License 2.0 (full text", "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION"] {
            XCTAssertTrue(notice.contains(s), s)
        }
        XCTAssertFalse(notice.lowercased().contains("ff" + "mpeg"), "no third-party media tool is bundled any more")
        XCTAssertFalse(FileManager.default.fileExists(atPath: BundledResources.url("text_neg", "safetensors").path), "text_neg is read by nothing: not bundled")
    }

    @MainActor
    func testRendersDefaultToMoviesQVUAndAJobFolderWins() throws {
        XCTAssertEqual(Paths.standard().rendersDir.path, FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Movies/QVU").path)
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        // a Paths around another home never renders outside it (tests must not write to ~/Movies)
        XCTAssertEqual(Paths(home: root).rendersDir.path, root.appendingPathComponent("renders").path)
        var paths = Paths.testing(home: root)
        let q = QueueController(paths: paths, models: offlineSource(root))
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        var j = Job(shotPath: "/Volumes/Card/clip.mov", info: info, pipeline: [.hone()])
        XCTAssertEqual(q.outputFolder(for: j).path, paths.rendersDir.path, "not next to the source any more")
        q.settings.outputFolder = "/tmp/renders"
        XCTAssertEqual(q.outputFolder(for: j).path, "/tmp/renders")
        XCTAssertEqual(AppSettings.load(from: paths.settingsFile).outputFolder, "/tmp/renders", "saved on change")
        j.output.folder = "/tmp/this-job"
        XCTAssertEqual(q.outputFolder(for: j).path, "/tmp/this-job")
        XCTAssertEqual(QueueController(paths: paths, models: offlineSource(root)).settings.outputFolder, "/tmp/renders", "read back by a new queue")
    }
}

final class RecommendationTests: XCTestCase {
    func testRecommendationFollowsTheRAM() {
        let r96 = InstallRecommendation.evaluate(model: .b7sharp, ramGB: 96)
        XCTAssertEqual(r96.recommended, .q8); XCTAssertTrue(r96.options.allSatisfy(\.fits)); XCTAssertNil(r96.minimumMacGB)
        XCTAssertEqual(r96.options.map(\.precision), [.q8, .q6, .q4])
        // 24 GB: 7B q8's DiT phase (16.4 GB) + 8 GB headroom does not fit, q6's (13.8 GB) does; the 3B q8 (11.3 GB) does
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b7, ramGB: 24).recommended, .q6)
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b3, ramGB: 24).recommended, .q8)
        XCTAssertEqual(InstallRecommendation.evaluate(model: .b3, ramGB: 18).recommended, .q6)
        // 16 GB: 7B q6 (13.8 + 8) does not fit, q4 (11.2 + 8 = 19.2) does not either: the smallest is recommended, 24 GB is the Mac it needs
        let r16 = InstallRecommendation.evaluate(model: .b7sharp, ramGB: 16)
        XCTAssertFalse(r16.fits); XCTAssertEqual(r16.recommended, .q4); XCTAssertEqual(r16.minimumMacGB, 24)
        XCTAssertEqual(r16.options.filter(\.recommended).map(\.precision), [.q4])
        // fewer bits are lighter in the DiT phase for both architectures and never estimated heavier overall
        for m in SeedModel.allCases {
            XCTAssertLessThan(ModelCatalogue.ditPhasePeakGB(m, .q6), ModelCatalogue.ditPhasePeakGB(m, .q8))
            XCTAssertLessThan(ModelCatalogue.ditPhasePeakGB(m, .q4), ModelCatalogue.ditPhasePeakGB(m, .q6))
        }
        let o = r96.options
        XCTAssertLessThanOrEqual(o[1].jobPeakGB, o[0].jobPeakGB + 0.5)
        XCTAssertLessThanOrEqual(o[2].jobPeakGB, o[1].jobPeakGB + 0.5)
    }

    func testOptionSizesComeFromTheCatalogueSizes() {
        let sizes = InstalledModels(catalogueBytes: [ModelKey("seedvr2-3b", .q8): 4_162_022_428, ModelKey("seedvr2-3b", .q4): 2_496_752_012])
        let r = InstallRecommendation.evaluate(model: .b3, ramGB: 96, sizes: sizes)
        XCTAssertEqual(r.options.map(\.diskBytes), [4_162_022_428, 0, 2_496_752_012])      // q6 unknown here: 0, the sheet says so
    }

    func testProgressFractionRunsFromZeroToOne() {
        var p = QVUCore.InstallProgress(target: .seedvr2(.b3, .q6), phase: .downloading)
        p.downloadTotalBytes = 100; p.downloadedBytes = 50
        let a = p.overallFraction
        p.downloadedBytes = 100
        let b = p.overallFraction
        p.phase = .completed
        XCTAssertLessThan(a, b); XCTAssertEqual(b, 1); XCTAssertEqual(p.overallFraction, 1)
        p.phase = .failed; XCTAssertEqual(p.overallFraction, 0)
    }

    func testInstallTargetsMapToStoreModels() {
        XCTAssertEqual(InstallTarget.seedvr2(.b7sharp, .q4).keys, [ModelKey("seedvr2-7b-sharp", .q4)])
        XCTAssertEqual(InstallTarget.seedvr2(.b3, .q8).keys, [ModelKey("seedvr2-3b", .q8)])
        XCTAssertEqual(InstallTarget.hone.keys, [ModelKey("realesr-general-x4v3", .native), ModelKey("realesr-general-wdn-x4v3", .native)])
        XCTAssertEqual(InstallTarget.seedvr2(.b3, .q6).id, "seedvr2-3b-q6")
    }
}

@MainActor
final class HoneAutoInstallTests: XCTestCase {
    /// The first Hone step installs Hone through the store (catalogue + in-memory transport) before the engine runs; the engine job names
    /// the two resolved weight files.
    func testFirstHoneStepInstallsTheWeights() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        var paths = Paths.testing(home: root)
        let seen = root.appendingPathComponent("spec-seen.json")
        let script = """
        #!/bin/sh
        cp "$1" '\(seen.path)'
        echo '{"event":"error","message":"stop after the check"}'; exit 1
        """
        let eng = root.appendingPathComponent("eng.sh")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try script.write(to: eng, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: eng.path)
        paths.mlxEngine = eng
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        _ = try await env.source.refreshCatalogue()
        let q = QueueController(paths: paths, models: env.source)
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        let before = await env.source.reload()
        XCTAssertFalse(before.honeInstalled)
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "h1", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk()
        q.start(); await q.waitUntilIdle()
        let after = await env.source.reload()
        XCTAssertTrue(after.honeInstalled, "installed by the first Hone step")
        XCTAssertEqual(q.job("h1")?.error, "stop after the check", "the engine ran")
        let spec = try JSONSerialization.jsonObject(with: Data(contentsOf: seen)) as! [String: Any]
        let params = spec["params"] as! [String: Any]
        let lease = try await env.source.acquire([.hone]); defer { Task { await lease.release() } }
        let files = try lease.hone()
        XCTAssertEqual(params["weights"] as? String, files.weights.path)
        XCTAssertEqual(params["weights_wdn"] as? String, files.wdn.path)
    }
}

/// A `ModelSource` that never touches the network or the user's store: a temp root and an empty transport.
func offlineSource(_ root: URL) -> ModelSource {
    ModelSource(store: ModelStore(layout: StoreLayout(root: root.appendingPathComponent("store")), bundleId: "test.qvu.offline"), transport: FakeTransport())
}
