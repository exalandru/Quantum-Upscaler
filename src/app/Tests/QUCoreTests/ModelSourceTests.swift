import XCTest
import QuantumModels
import QuantumStore
@testable import QUCore

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qu-ms-\(UUID().uuidString)") }

/// `ModelSource` (QU's door to the store, on `AppModels`) against an in-memory transport and a temp store root (no network,
/// never the user's store).
@MainActor
final class ModelSourceTests: XCTestCase {
    private let bundle = "com.exalandru.qu"

    func testRequirementsFileListsTheModels() throws {
        let r = ModelSource.bundledRequirements()
        XCTAssertEqual(r.schema, "quantum-requirements/1")
        let byId = Dictionary(uniqueKeysWithValues: r.models.map { ($0.modelId, $0) })
        XCTAssertEqual(Set(byId.keys), Set(["realesr-general-x4v3", "realesr-general-wdn-x4v3", "seedvr2-3b", "seedvr2-7b", "seedvr2-7b-sharp", "vosr-2.0", "drct-l-4x-nomos2"])
                       .union(NetCatalogue.modelIds), "the old seven plus one row per catalogue id of the converted nets")
        for id in ["vosr-2.0", "drct-l-4x-nomos2"] {
            XCTAssertEqual(byId[id]?.defaultVariant, .native, id); XCTAssertEqual(byId[id]?.optional, true, id)
            XCTAssertEqual(byId[id]?.section, "Image models", id); XCTAssertNil(byId[id]?.group, id)
        }
        for id in ["realesr-general-x4v3", "realesr-general-wdn-x4v3"] {
            XCTAssertEqual(byId[id]?.defaultVariant, .native); XCTAssertEqual(byId[id]?.optional, false, id)
            XCTAssertEqual(byId[id]?.group, "Hone 1.0", "one Models row for x4v3 + denoise"); XCTAssertEqual(byId[id]?.section, "Needed by every job")
        }
        for id in ["seedvr2-3b", "seedvr2-7b", "seedvr2-7b-sharp"] {
            XCTAssertEqual(byId[id]?.defaultVariant, .q8); XCTAssertEqual(byId[id]?.optional, true, id)
            XCTAssertNil(byId[id]?.group, id)
        }
        XCTAssertEqual(byId["seedvr2-3b"]?.section, "SeedVR2"); XCTAssertEqual(byId["seedvr2-3b"]?.sectionHint, "install the ones your presets use")
        XCTAssertEqual(byId["seedvr2-3b"]?.role, "Balanced presets"); XCTAssertEqual(byId["seedvr2-7b"]?.role, "no sharpening fine-tune")
        XCTAssertEqual(byId["seedvr2-7b-sharp"]?.role, "Detail presets")
        XCTAssertTrue(r.models.filter { !NetCatalogue.modelIds.contains($0.modelId) }.allSatisfy { $0.minRelease == 2 }, "minRelease = the catalogue release (2 at sequence 13); the converted nets are release 1 repos")
        XCTAssertTrue(r.models.filter { NetCatalogue.modelIds.contains($0.modelId) }.allSatisfy { $0.minRelease == 1 })
        XCTAssertEqual(SuiteApp.qu.bundleId, bundle, "the requirement key is the bundle id (store spec §5), not \"qu\"")
    }

    func testRowsAreTheRequirementsGroupedBySection() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let models = env.source.models
        XCTAssertEqual(models.requirementKey, bundle)
        XCTAssertEqual(models.sections.map(\.title), ["Needed by every job", "SeedVR2", "Image models", "Anime models", "Anime · community"])
        XCTAssertEqual(models.sections[1].hint, "install the ones your presets use")
        XCTAssertEqual(Array(models.rows.map(\.id).prefix(6)), ["Hone 1.0", "seedvr2-3b", "seedvr2-7b", "seedvr2-7b-sharp", "vosr-2.0", "drct-l-4x-nomos2"])
        XCTAssertEqual(Set(models.rows.map(\.id).dropFirst(6)), Set(NetCatalogue.modelIds), "one row per catalogue id, no per-file rows")
        XCTAssertEqual(models.rows.count, 6 + 14)
        XCTAssertEqual(models.row("real-cugan")?.modelIds, ["real-cugan"])
        XCTAssertTrue(models.rows.dropFirst(6).allSatisfy { !$0.inCatalogue && !$0.isRequired }, "the fake catalogue has none of them: listed, not downloadable, never required")
        let hone = try XCTUnwrap(models.row("Hone 1.0"))
        XCTAssertEqual(hone.modelIds, ["realesr-general-x4v3", "realesr-general-wdn-x4v3"])
        XCTAssertTrue(hone.isRequired); XCTAssertFalse(hone.canRemove, "a required row has no remove action")
        XCTAssertTrue(hone.isFixed); XCTAssertEqual(hone.variants, [.native])
        XCTAssertEqual(models.row("seedvr2-3b")?.variants, [.q8, .q6, .q4])
        XCTAssertEqual(models.row("seedvr2-3b")?.role, "Balanced presets")
    }

    func testInstallThenResolveUnderALease() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        var fractions: [Double] = []
        await env.source.refreshCatalogue()
        XCTAssertFalse(env.source.installed.ditInstalled(.b7sharp, .q8))
        try await env.source.install(.seedvr2(.b7sharp, .q8)) { fractions.append($0) }
        let state = env.source.installed
        XCTAssertTrue(state.ditInstalled(.b7sharp, .q8)); XCTAssertEqual(state.precisions(for: .b7sharp), [.q8])
        XCTAssertFalse(state.honeInstalled)
        XCTAssertGreaterThan(state.bytes(.b7sharp, .q8) ?? 0, 0, "catalogue size known")

        // the requirement is recorded under the bundle id with minRelease = the bundled one
        let installs = try await env.store.installs()
        XCTAssertEqual(installs.requirements, [InstallRequirement(app: bundle, modelId: "seedvr2-7b-sharp", variant: .q8, minRelease: 2)])
        XCTAssertEqual(fractions, fractions.sorted(), "progress only moves forward")
        XCTAssertEqual(fractions.last, 1)

        // resolve: logical path -> blob file with the published bytes, under a lease until released
        let held0 = await env.store.currentLease(); XCTAssertNil(held0)
        let lease = try await env.source.acquire([.seedvr2(.b7sharp, .q8)])
        let files = try lease.seedvr2(.b7sharp, .q8)
        XCTAssertEqual(try Data(contentsOf: files.dit), TestStoreEnv.data("dit-7b_sharp-q8"))
        XCTAssertEqual(try Data(contentsOf: files.vae), TestStoreEnv.data("vae-shared"))
        let held1 = await env.store.currentLease(); XCTAssertEqual(held1?.manifests.count, 1)
        XCTAssertTrue(files.dit.path.hasPrefix(env.root.path), "the file is in the store")
        await lease.release()
        let held2 = await env.store.currentLease(); XCTAssertNil(held2, "no lease left")
        await lease.release()      // releasing twice is harmless
        let held3 = await env.store.currentLease(); XCTAssertNil(held3)
    }

    func testReinstallingAnInstalledModelIsANoOpOnTheNetwork() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install([.hone])
        let n = env.transport.calls.count
        try await env.source.install(.hone)
        XCTAssertEqual(env.transport.calls.count, n, "nothing is fetched again")
    }

    func testSeedVR2VariantsShareTheVAEBlob() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        // one app may hold two precisions of a model only through the store itself (the sheet switches, it does not stack)
        let cached = try await env.source.models.catalogueClient.cached(store: env.store)
        let entry = try XCTUnwrap(cached?.models.first { $0.modelId == "seedvr2-3b" })
        for v in [Variant.q8, .q6] {
            _ = try await env.store.install(entry: entry, variant: v, app: bundle, minRelease: 2, transport: env.transport, acceptLicense: { _ in true })
        }
        let lease = try await env.source.acquire([.seedvr2(.b3, .q8), .seedvr2(.b3, .q6)])
        XCTAssertEqual(try lease.seedvr2(.b3, .q8).vae, try lease.seedvr2(.b3, .q6).vae)
        XCTAssertNotEqual(try lease.seedvr2(.b3, .q8).dit, try lease.seedvr2(.b3, .q6).dit)
        await lease.release()
    }

    func testHoneNeedsBothStoreModels() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        // only the general model: the denoise twin is missing, so Hone is not installed and cannot be acquired
        let cached = try await env.source.models.catalogueClient.cached(store: env.store)
        let entry = try XCTUnwrap(cached?.models.first { $0.modelId == "realesr-general-x4v3" })
        _ = try await env.store.install(entry: entry, variant: .native, app: bundle, minRelease: 2, transport: env.transport, acceptLicense: { _ in true })
        var s = await env.source.reload()
        XCTAssertFalse(s.honeInstalled)
        do { _ = try await env.source.acquire([.hone]); XCTFail("must throw") } catch {
            XCTAssertEqual(error as? ModelSourceError, .notInstalled("Hone 1.0 (Real-ESRGAN)"))
        }
        let held = await env.store.currentLease(); XCTAssertNil(held, "a failed acquire leaves no lease")
        try await env.source.install(.hone)
        s = env.source.installed
        XCTAssertTrue(s.honeInstalled)
        let lease = try await env.source.acquire([.hone])
        let files = try lease.hone()
        XCTAssertEqual(try Data(contentsOf: files.weights), TestStoreEnv.data("hone-general"))
        XCTAssertEqual(try Data(contentsOf: files.wdn), TestStoreEnv.data("hone-wdn"))
        await lease.release()
    }

    func testAnotherAppsRequirementDoesNotCountAsInstalledForQU() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let cached = try await env.source.models.catalogueClient.cached(store: env.store)
        let entry = try XCTUnwrap(cached?.models.first { $0.modelId == "seedvr2-3b" })
        _ = try await env.store.install(entry: entry, variant: .q8, app: "other.app", minRelease: 2, transport: env.transport, acceptLicense: { _ in true })
        let s = await env.source.reload()
        XCTAssertFalse(s.ditInstalled(.b3, .q8), "the store has it, but not on QU's requirements")
        do { _ = try await env.source.acquire([.seedvr2(.b3, .q8)]); XCTFail("must throw") } catch { XCTAssertTrue(error is ModelSourceError) }
        // installing for Upscaler adds QU's requirement without fetching a blob again
        let before = env.transport.calls.count
        try await env.source.install(.seedvr2(.b3, .q8))
        XCTAssertTrue(env.source.installed.ditInstalled(.b3, .q8))
        XCTAssertEqual(env.transport.calls.count, before + 1, "only the manifest is fetched again (blobs are in the store)")
    }

    func testRemoveDropsTheRequirementAndFreesTheBlobsNothingElseNeeds() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install([.seedvr2(.b3, .q8)])
        let lease = try await env.source.acquire([.seedvr2(.b3, .q8)])
        let q8 = try lease.seedvr2(.b3, .q8)
        // removal while a job holds the lease: the requirement goes, the leased files stay readable
        let row = try XCTUnwrap(env.source.row(for: .seedvr2(.b3, .q8)))
        env.source.models.requestRemoval(row.id)
        let result = try await env.source.models.confirmRemoval()
        XCTAssertEqual(result?.stillUsedBy, [])
        XCTAssertFalse(env.source.installed.ditInstalled(.b3, .q8))
        XCTAssertEqual(try Data(contentsOf: q8.dit), TestStoreEnv.data("dit-3b-q8"), "a leased model survives removal until the job ends")
        await lease.release()
        let freed = try await env.store.collectGarbage()
        XCTAssertEqual(freed.removedBlobCount, 2, "the q8 DiT and the VAE: nothing else uses them")
        XCTAssertFalse(FileManager.default.fileExists(atPath: q8.dit.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: q8.vae.path))
        do { _ = try await env.source.acquire([.seedvr2(.b3, .q8)]); XCTFail("must throw") } catch { XCTAssertTrue(error is ModelSourceError) }
        let installs = try await env.store.installs()
        XCTAssertEqual(installs.requirements, []); XCTAssertEqual(installs.installed, [])
    }

    func testCancelledInstallLeavesNoRequirement() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let ditURL = TestStoreEnv.remote("seedvr2-7b/q8/dit/dit.safetensors")
        env.transport.pauseOnce(ditURL, afterBytes: 1000)
        let source = env.source
        let task = Task { try await source.install(.seedvr2(.b7, .q8)) }
        // wait until the DiT transfer is under way
        for _ in 0..<200 where !env.transport.calls.contains(ditURL) { try await Task.sleep(nanoseconds: 20_000_000) }
        XCTAssertTrue(env.transport.calls.contains(ditURL))
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(env.source.models.isInstalling)
        env.source.models.cancel()
        do { try await task.value; XCTFail("must throw") } catch { }
        let installs = try await env.store.installs()
        XCTAssertEqual(installs.requirements, [], "an unfinished install records no requirement")
        XCTAssertEqual(installs.installed, [])
        XCTAssertFalse(env.source.installed.ditInstalled(.b7, .q8)); XCTAssertFalse(env.source.isInstalling, "another install can start")
        let held = await env.store.currentLease(); XCTAssertNil(held, "the install lease is gone")
        // and the install can be done afterwards
        try await env.source.install(.seedvr2(.b7, .q8))
        XCTAssertTrue(env.source.installed.ditInstalled(.b7, .q8))
    }

    func testCancellingTheCallerCancelsTheInstall() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let url = TestStoreEnv.remote("realesr-general-x4v3/native/model/model.safetensors")
        env.transport.pauseOnce(url, afterBytes: 500)
        let source = env.source
        let task = Task { try await source.install(.hone) }
        for _ in 0..<200 where !env.transport.calls.contains(url) { try await Task.sleep(nanoseconds: 20_000_000) }
        try await Task.sleep(nanoseconds: 100_000_000)
        task.cancel()
        do { try await task.value; XCTFail("must throw") } catch { }
        XCTAssertFalse(env.source.installed.honeInstalled)
        XCTAssertFalse(env.source.isInstalling)
    }

    func testFailedInstallReportsAndLeavesNothing() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        env.transport.failAlways(TestStoreEnv.remote("seedvr2-3b/q6/vae/vae.safetensors"))
        do { try await env.source.install(.seedvr2(.b3, .q6)); XCTFail("must throw") } catch {
            guard let e = error as? ModelSourceError, case .failed = e else { return XCTFail("\(error)") }
        }
        let installs = try await env.store.installs()
        XCTAssertEqual(installs.requirements, [])
        XCTAssertFalse(env.source.isInstalling)
    }

    func testNotEnoughDiskSpaceRefusesBeforeAnyDownload() async throws {
        let env = try await TestStoreEnv.make(freeBytes: 10); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let before = env.transport.calls.count
        do { try await env.source.install(.hone); XCTFail("must throw") } catch {
            guard let e = error as? ModelSourceError, case .refused(_, let why) = e else { return XCTFail("\(error)") }
            XCTAssertTrue(why.contains("not enough space"), why)
        }
        XCTAssertEqual(env.transport.calls.count, before, "nothing was fetched")
    }

    func testOneInstallAtATime() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let url = TestStoreEnv.remote("realesr-general-x4v3/native/model/model.safetensors")
        env.transport.pauseOnce(url, afterBytes: 100)
        let source = env.source
        let first = Task { try await source.install(.hone) }
        for _ in 0..<200 where !env.source.isInstalling { try await Task.sleep(nanoseconds: 20_000_000) }
        // a second install waits for the first: it starts nothing while Hone is transferring
        let second = Task { try await source.install(.seedvr2(.b3, .q8)) }
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertTrue(env.source.isInstalling)
        XCTAssertFalse(env.transport.calls.contains(TestStoreEnv.remote("seedvr2-3b/q8/dit/dit.safetensors")))
        second.cancel(); _ = try? await second.value
        first.cancel(); _ = try? await first.value
    }

    func testCatalogueRollbackIsRefusedByTheStore() async throws {
        let env = try await TestStoreEnv.make(sequence: 5); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        XCTAssertEqual(env.source.models.catalogue?.sequence, 5)
        let older = Catalogue(sequence: 4, generatedAt: "2026-12-01T00:00:00Z", models: [])
        env.transport.register(env.catalogueURL, try older.canonicalData)
        await env.source.refreshCatalogue()
        XCTAssertEqual(env.source.models.reachability, .offline, "refused: the cached catalogue stays, Get is disabled")
        XCTAssertTrue(env.source.models.catalogueError?.contains("older") == true, env.source.models.catalogueError ?? "-")
    }
}

// MARK: - Leases follow the job

@MainActor
final class JobLeaseQueueTests: XCTestCase {
    /// Engine stand-in: logs the stage and how many lease files exist while it runs, then behaves as `tail`.
    func engine(_ root: URL, leases: URL, log: URL, tail: String) throws -> URL {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let u = root.appendingPathComponent("fake-engine.sh")
        let body = """
        #!/bin/sh
        stage=$(/usr/bin/plutil -extract stage raw -o - "$1")
        n=$(ls '\(leases.path)' 2>/dev/null | wc -l | tr -d ' ')
        echo "$stage $n" >> '\(log.path)'
        \(tail)
        """
        try body.write(to: u, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: u.path)
        return u
    }
    func leaseFiles(_ env: TestStoreEnv) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: env.root.appendingPathComponent("leases").path)) ?? []).filter { $0.hasSuffix(".json") }
    }
    func lines(_ u: URL) -> [String] { ((try? String(contentsOf: u, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init) }

    func setup(_ root: URL, tail: String, seedvr2: Bool = false) async throws -> (QueueController, TestStoreEnv, URL) {
        var paths = Paths.testing(home: root)
        let log = root.appendingPathComponent("calls.txt")
        let env = try await TestStoreEnv.make(root: root.appendingPathComponent("store", isDirectory: true))
        try await env.install([.hone] + (seedvr2 ? [.seedvr2(.b7sharp, .q8)] : []))
        paths.mlxEngine = try engine(root, leases: env.root.appendingPathComponent("leases"), log: log, tail: tail)
        let q = QueueController(paths: paths, models: env.source)
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        return (q, env, log)
    }
    let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)

    func testLeaseHeldWhileTheStepRunsAndReleasedAfterSuccess() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let template = root.appendingPathComponent("template.mov")
        try TestClips.write(template.path, width: 64, height: 36, frames: 21)
        let (q, env, log) = try await setup(root, tail: """
        out=$(/usr/bin/plutil -extract output raw -o - "$1")
        cp '\(template.path)' "$out" || exit 4
        echo '{"event":"done","frames":21,"width":64,"height":36,"seconds":0.1,"peak_gb":0.0}'
        """)
        var j = Job(id: "l1", shotPath: root.appendingPathComponent("x.mov").path, info: info, pipeline: [.hone()], order: 1)
        j.output.copyAudio = false
        try q.store.save(j)
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(lines(log), ["hone 1", "final 0"], "leased during the Hone step, none for the final step; job error: \(q.job("l1")?.error ?? "-")")
        XCTAssertEqual(leaseFiles(env), [], "released at the end of the job")
    }

    func testLeaseReleasedAfterAFailedStep() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (q, env, log) = try await setup(root, tail: "exit 3")
        try q.store.save(Job(id: "l2", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(lines(log), ["hone 1"])
        XCTAssertEqual(q.job("l2")?.state, .failed)
        XCTAssertEqual(leaseFiles(env), [], "released after the failure")
    }

    func testLeaseReleasedAfterCancel() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (q, env, log) = try await setup(root, tail: "sleep 30")
        try q.store.save(Job(id: "l3", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 1))
        q.loadFromDisk(); q.start()
        for _ in 0..<200 where lines(log).isEmpty { try await Task.sleep(nanoseconds: 20_000_000) }
        XCTAssertEqual(lines(log), ["hone 1"])
        XCTAssertEqual(leaseFiles(env).count, 1, "held while the engine runs")
        q.cancelCurrent(); await q.waitUntilIdle()
        XCTAssertEqual(q.job("l3")?.state, .cancelled)
        XCTAssertEqual(leaseFiles(env), [], "released after the cancel")
    }

    func testSeedVR2StepLeasesTheDiTAndVAEAndReleases() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (q, env, log) = try await setup(root, tail: "exit 3", seedvr2: true)
        try q.store.save(Job(id: "l4", shotPath: "/x.mov", info: info, pipeline: [.seedvr2()], order: 1))
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(lines(log), ["seedvr2 1"])
        XCTAssertEqual(leaseFiles(env), [])
    }

    func testAStepForAModelThatIsNotInstalledFailsClearlyWithoutALease() async throws {
        let root = tmp(); defer { try? FileManager.default.removeItem(at: root) }
        let (q, env, log) = try await setup(root, tail: "exit 3", seedvr2: false)
        try q.store.save(Job(id: "l5", shotPath: "/x.mov", info: info, pipeline: [.seedvr2()], order: 1))
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(lines(log), [], "the engine never ran")
        XCTAssertTrue(q.job("l5")?.error?.contains("is not installed") == true, q.job("l5")?.error ?? "-")
        XCTAssertEqual(leaseFiles(env), [])
    }
}

// MARK: - Golden engine job JSON (I5)

/// The step job JSON the app writes for one SeedVR2 job and one Hone job, paths normalised, against goldens. The pre-migration
/// goldens (`pre-m1-*.json`, captured from commit 940459e before this change) prove the only differences are the weight paths.
@MainActor
final class GoldenJobJSONTests: XCTestCase {
    static let goldenDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Goldens")

    /// Replaces every machine-specific path by a token, so the JSON is comparable across runs and machines.
    static func normalised(_ data: Data, root: URL, tokens: [String: String]) throws -> String {
        var text = String(decoding: data, as: UTF8.self)
        // longest paths first: the store blobs and the job folder, then the bundle
        for (path, token) in tokens.sorted(by: { $0.key.count > $1.key.count }) { text = text.replacingOccurrences(of: path.replacingOccurrences(of: "/", with: "\\/"), with: token) }
        text = text.replacingOccurrences(of: root.path.replacingOccurrences(of: "/", with: "\\/"), with: "<ROOT>")
        return text
    }

    func goldenCheck(_ name: String, _ text: String, file: StaticString = #filePath, line: UInt = #line) throws {
        let url = Self.goldenDir.appendingPathComponent(name)
        if ProcessInfo.processInfo.environment["QU_RECORD_GOLDENS"] != nil {
            try FileManager.default.createDirectory(at: Self.goldenDir, withIntermediateDirectories: true)
            try text.write(to: url, atomically: true, encoding: .utf8)
        }
        let want = try String(contentsOf: url, encoding: .utf8)
        XCTAssertEqual(text, want, name, file: file, line: line)
    }

    /// Runs one job through the queue with an engine that copies its step JSON away, and returns that JSON normalised.
    func captureSpecs() async throws -> (seedvr2: String, hone: String, rawSeed: [String: Any], rawHone: [String: Any]) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qu-golden-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let out = root.appendingPathComponent("specs"); try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let engine = root.appendingPathComponent("fake.sh")
        try "#!/bin/sh\nstage=$(/usr/bin/plutil -extract stage raw -o - \"$1\")\ncp \"$1\" '\(out.path)'/spec-$stage.json\nexit 3\n".write(to: engine, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)
        var paths = Paths.testing(home: root); paths.mlxEngine = engine
        let (q, env) = try await testQueue(paths: paths, seedvr2: [(.b7sharp, [.q8])])
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }; q.seedGenerator = { 7 }
        let info = ShotInfo(width: 854, height: 480, fps: "24/1", frames: 21, duration: 1)
        try q.store.save(Job(id: "g1", shotPath: "/x.mov", info: info, pipeline: [.seedvr2()], order: 1))
        try q.store.save(Job(id: "g2", shotPath: "/x.mov", info: info, pipeline: [.hone()], order: 2))
        q.loadFromDisk(); q.start(); await q.waitUntilIdle()

        let lease = try await env.source.acquire([.seedvr2(.b7sharp, .q8), .hone])
        defer { Task { await lease.release() } }
        let s = try lease.seedvr2(.b7sharp, .q8), h = try lease.hone()
        let tokens = [s.dit.path: "<STORE:dit/dit.safetensors>", s.vae.path: "<STORE:vae/vae.safetensors>",
                      h.weights.path: "<STORE:realesr-general-x4v3:model/model.safetensors>",
                      h.wdn.path: "<STORE:realesr-general-wdn-x4v3:model/model.safetensors>",
                      paths.textPos.path: "<BUNDLE>/text_pos.safetensors"]
        let seedData = try Data(contentsOf: out.appendingPathComponent("spec-seedvr2.json"))
        let honeData = try Data(contentsOf: out.appendingPathComponent("spec-hone.json"))
        return (try Self.normalised(seedData, root: root, tokens: tokens), try Self.normalised(honeData, root: root, tokens: tokens),
                try JSONSerialization.jsonObject(with: seedData) as! [String: Any], try JSONSerialization.jsonObject(with: honeData) as! [String: Any])
    }

    func testGoldenSeedVR2AndHoneJobJSON() async throws {
        let c = try await captureSpecs()
        try goldenCheck("job-seedvr2.json", c.seedvr2)
        try goldenCheck("job-hone.json", c.hone)
    }

    /// I5: the engine job JSON is the same as before the migration, except the weight paths.
    func testOnlyTheWeightPathsDifferFromBeforeTheMigration() async throws {
        let c = try await captureSpecs()
        func load(_ n: String) throws -> [String: Any] {
            var text = try String(contentsOf: Self.goldenDir.appendingPathComponent(n), encoding: .utf8)
            text = text.replacingOccurrences(of: "<ROOT>", with: "/ROOT")
            return try JSONSerialization.jsonObject(with: Data(text.utf8)) as! [String: Any]
        }
        func strip(_ o: [String: Any], _ drop: Set<String>) -> NSDictionary {
            var d = o; var p = (d["params"] as? [String: Any]) ?? [:]
            for k in drop { p[k] = nil }
            d["params"] = p
            // the output path sits under the (normalised) job folder: compare its tail only
            d["output"] = ((d["output"] as? String) ?? "").components(separatedBy: "/").suffix(3).joined(separator: "/")
            return d as NSDictionary
        }
        let preSeed = try load("pre-m1-seedvr2.json"), preHone = try load("pre-m1-hone.json")
        XCTAssertEqual(strip(c.rawSeed, ["dit", "vae", "text_pos", "bits", "group_size"]), strip(preSeed, ["dit", "vae", "text_pos"]))
        XCTAssertEqual(strip(c.rawHone, ["weights", "weights_wdn"]), strip(preHone, ["weights", "weights_wdn"]))
        // the Hone job's folder became two files; the SeedVR2 job names the same keys plus the DiT quantisation (bits, group_size)
        XCTAssertEqual(Set((c.rawSeed["params"] as! [String: Any]).keys), Set((preSeed["params"] as! [String: Any]).keys).union(["bits", "group_size"]))
        XCTAssertNotNil((preHone["params"] as! [String: Any])["weights"]); XCTAssertNil((preHone["params"] as! [String: Any])["weights_wdn"])
        let hp = c.rawHone["params"] as! [String: Any]
        XCTAssertNotNil(hp["weights"]); XCTAssertNotNil(hp["weights_wdn"]); XCTAssertNotEqual(hp["weights"] as? String, hp["weights_wdn"] as? String)
    }
}

// MARK: - I1 grep gate

final class NoPerAppModelCodeTests: XCTestCase {
    /// src/app/Sources, found from this file: no HF URL, no `models/` folder construction, no reads of the old Application Support
    /// models folder remain (the store is the only way to a model file).
    func testNoHuggingFaceURLOrModelsFolderInTheApp() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources")
        XCTAssertTrue(FileManager.default.fileExists(atPath: sources.appendingPathComponent("QUCore").path), sources.path)
        let forbidden: [(String, String)] = [
            ("huggingface\\.co", "a Hugging Face URL"),
            ("appendingPathComponent\\(\"models\"", "a models folder built from a path"),
            ("\"models/", "a models/ path"), ("/models\"", "a /models path"),
            ("Application Support[^\\n]*models", "the old Application Support models folder"),
            ("QU_HONE_MODELS", "the Hone models fallback"),
            ("qu-model\\.json", "the per-app model manifest"),
            ("HFDownloader|ModelInstaller|WeightVerifier|weights-verified", "the removed per-app installer"),
        ]
        var hits: [String] = []
        let e = FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil)!
        for case let u as URL in e where ["swift", "md", "json", "plist"].contains(u.pathExtension) {
            let text = try String(contentsOf: u, encoding: .utf8)
            // The licence notices must cite the weights' source pages (CC-BY-4.0 attribution): legal text, not a download path.
            let isNotices = u.lastPathComponent == "THIRD-PARTY-NOTICES.md"
            for (pattern, why) in forbidden where !(isNotices && why == "a Hugging Face URL") && text.range(of: pattern, options: .regularExpression) != nil {
                hits.append("\(u.lastPathComponent): \(why)")
            }
        }
        XCTAssertEqual(hits, [])
    }

    /// The app's store root is `StoreLocation`'s answer for the same environment and home (variable set, variable absent).
    @MainActor
    func testStoreRootFollowsStoreLocation() {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("qu-home-\(UUID().uuidString)", isDirectory: true)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qu-scratch-\(UUID().uuidString)", isDirectory: true).path
        let set = [StoreLocation.environmentKey: scratch]
        let withVariable = ModelSource.standard(env: set, home: home).storeRoot
        let withoutVariable = ModelSource.standard(env: [:], home: home).storeRoot
        XCTAssertEqual(withVariable, StoreLocation.resolve(environment: set, home: home))
        XCTAssertEqual(withVariable.path, scratch)
        XCTAssertEqual(withoutVariable, StoreLocation.resolve(environment: [:], home: home))
        XCTAssertEqual(withoutVariable.path, home.appendingPathComponent(StoreLocation.defaultRelativePath).path)
    }
}
