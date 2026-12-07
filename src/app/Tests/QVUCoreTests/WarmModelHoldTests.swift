import XCTest
import QuantumModels
import QuantumStore
@testable import QVUCore

/// The warm preview server and the store lease of the weights it holds: lease lifetime = loaded lifetime. A real `MLXServer` on
/// the fake engine of `MLXServerTests`, a real `ModelSource` on a temp store (no GPU, no network).
@MainActor
final class WarmModelHoldTests: XCTestCase {
    var dir: URL!
    var env: TestStoreEnv!
    var engine: URL!
    var renderer: PreviewRenderer!
    var server: MLXServer!

    override func setUp() async throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("qvu-warm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        engine = try makeFakeEngine(in: dir)
        env = try await TestStoreEnv.make()
        await env.source.refreshCatalogue()
        try await env.source.install(.seedvr2(.b3, .q8))
        try await env.source.install(.seedvr2(.b7sharp, .q8))
        makeServer()
    }
    override func tearDown() async throws {
        server?.stop()
        env?.cleanUp()
        try? FileManager.default.removeItem(at: dir)
    }

    private func makeServer(idle: Double = 300) {
        var c = MLXServer.Config(executable: engine, logURL: dir.appendingPathComponent("server.log"))
        c.idleSeconds = idle; c.checkInterval = 0.1
        server = MLXServer(config: c)
        renderer = PreviewRenderer(paths: Paths(home: dir), server: server, models: env.source)
    }

    /// What `PreviewRenderer.render` does for one SeedVR2 preview step on the server: lease, run, hand the lease over.
    @discardableResult
    private func warmRun(_ m: SeedModel) async throws -> Bool {
        let epoch = renderer.warm.epoch
        let lease = try await env.source.acquire([.seedvr2(m, .q8)])
        _ = try await server.run(jobJSON: dir.appendingPathComponent("job.json")) { _ in }
        return await renderer.warm.adopt(lease, modelIds: ModelNeed.seedvr2(m, .q8).modelIds, epoch: epoch)
    }
    private func leaseCount() async -> Int { await env.store.currentLease()?.manifests.count ?? 0 }
    private func waitLeaseCount(_ n: Int, _ timeout: Double = 5) async -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end { if await leaseCount() == n { return true }; try? await Task.sleep(for: .milliseconds(20)) }
        return await leaseCount() == n
    }

    func testLeaseStaysHeldWhileTheServerIsWarmAndEndsOnStop() async throws {
        let kept = try await warmRun(.b3)
        XCTAssertTrue(kept)
        let held = await leaseCount(); XCTAssertEqual(held, 1, "the render is over, the server still holds the weights: the lease stays")
        XCTAssertTrue(server.isRunning); XCTAssertTrue(renderer.warm.isHolding)
        server.stop()
        let released = await waitLeaseCount(0); XCTAssertTrue(released, "requested stop releases the lease")
        XCTAssertFalse(renderer.warm.isHolding)
    }

    func testIdleStopReleasesTheLease() async throws {
        server.stop(); makeServer(idle: 0.4)
        try await warmRun(.b3)
        let held = await leaseCount(); XCTAssertEqual(held, 1)
        let released = await waitLeaseCount(0); XCTAssertTrue(released, "idle stop releases the lease")
    }

    func testDiedServerReleasesTheLease() async throws {
        try await warmRun(.b3)
        kill(try XCTUnwrap(server.processID), SIGKILL)
        let released = await waitLeaseCount(0); XCTAssertTrue(released, "a killed engine releases the lease")
    }

    func testSwitchingModelReleasesTheOldLeaseAfterTheSwitch() async throws {
        try await warmRun(.b3)
        let first = await env.store.currentLease()?.manifests
        try await warmRun(.b7sharp)
        let second = await env.store.currentLease()?.manifests
        XCTAssertEqual(second?.count, 1, "only the new model is held")
        XCTAssertNotEqual(first, second)
        XCTAssertTrue(renderer.warm.holds(anyOf: [StoreModels.seedvr2(.b7sharp)]))
        XCTAssertFalse(renderer.warm.holds(anyOf: [StoreModels.seedvr2(.b3)]))
        XCTAssertEqual(server.starts, 1)
    }

    func testALeaseFromBeforeAStopIsNotKept() async throws {
        try await warmRun(.b3)
        let stale = renderer.warm.epoch
        let lease = try await env.source.acquire([.seedvr2(.b7sharp, .q8)])
        server.stop()                                                   // the server went away while the render was in flight
        let kept = await renderer.warm.adopt(lease, modelIds: [StoreModels.seedvr2(.b7sharp)], epoch: stale)
        XCTAssertFalse(kept)
        let released = await waitLeaseCount(0); XCTAssertTrue(released, "nothing outlives the server")
    }

    func testRemovingTheHeldModelStopsTheServerBeforeGC() async throws {
        try await warmRun(.b3)
        let pid = try XCTUnwrap(server.processID)
        // another model: nothing happens
        await renderer.releaseWarm(ifHolding: [StoreModels.seedvr2(.b7sharp)])
        XCTAssertTrue(server.isRunning); XCTAssertEqual(server.processID, pid)
        let still = await leaseCount(); XCTAssertEqual(still, 1)
        // the held model: the server stops and the lease is gone when the call returns
        await renderer.releaseWarm(ifHolding: [StoreModels.seedvr2(.b3)])
        XCTAssertFalse(server.isRunning)
        let gone = await leaseCount(); XCTAssertEqual(gone, 0, "released before the garbage collection that follows")
    }

    func testModelsSheetRemovalReachesTheServerThroughWillRelease() async throws {
        let models = env.source.models
        models.willRelease = { [renderer] ids in await renderer!.releaseWarm(ifHolding: ids) }
        try await warmRun(.b3)
        // Removing another model keeps the server; removing the held one stops it and then lets GC delete the blobs.
        models.requestRemoval("seedvr2-7b-sharp"); try await models.confirmRemoval()
        XCTAssertTrue(server.isRunning)
        var held = await leaseCount(); XCTAssertEqual(held, 1)
        models.requestRemoval("seedvr2-3b")
        let prompt = try XCTUnwrap(models.removalPrompt); XCTAssertEqual(prompt.rowId, "seedvr2-3b")
        try await models.confirmRemoval()
        XCTAssertFalse(server.isRunning)
        held = await leaseCount(); XCTAssertEqual(held, 0)
        XCTAssertNil(models.row("seedvr2-3b")?.installedVariant)
        let left = try await env.store.installs().installed.filter { $0.modelId == "seedvr2-3b" }
        XCTAssertTrue(left.isEmpty, "GC ran after the release and deleted the model")
    }
}
