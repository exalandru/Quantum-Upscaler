import Foundation
import QuantumStore

// MARK: - Disk check, progress, errors

public struct InstallDiskCheck: Equatable, Sendable {
    public var volumeName: String
    public var freeBytes: Int64
    /// Still to download (what the target needs and the store does not hold yet).
    public var downloadBytes: Int64
    /// What the target occupies once installed.
    public var resultBytes: Int64
    public var neededBytes: Int64 { downloadBytes }
    public var hasEnoughSpace: Bool { freeBytes >= neededBytes }
    public var shortfallBytes: Int64 { max(0, neededBytes - freeBytes) }

    /// `root` is a folder of the volume the store writes to (the store root).
    public static func evaluate(_ target: InstallTarget, models: InstalledModels, root: URL, freeBytes: Int64? = nil) -> InstallDiskCheck {
        let missing = target.keys.filter { !models.installed.contains($0) }
        let download = missing.reduce(Int64(0)) { $0 + (models.catalogueBytes[$1] ?? 0) }
        let result = target.keys.reduce(Int64(0)) { $0 + (models.catalogueBytes[$1] ?? 0) }
        return InstallDiskCheck(volumeName: volumeName(root), freeBytes: freeBytes ?? Self.freeBytes(root), downloadBytes: download, resultBytes: result)
    }

    static func existing(_ u: URL) -> URL {
        var c = u
        while !FileManager.default.fileExists(atPath: c.path), c.pathComponents.count > 1 { c.deleteLastPathComponent() }
        return c
    }
    public static func freeBytes(_ u: URL) -> Int64 {
        (try? existing(u).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage) ?? 0
    }
    public static func volumeName(_ u: URL) -> String {
        (try? existing(u).resourceValues(forKeys: [.volumeNameKey]).volumeName) ?? "disk"
    }
}

public enum InstallPhase: String, Equatable, Sendable {
    case checkingDisk, downloading, verifying, cleaningUp, completed, cancelled, failed
}

public struct InstallProgress: Equatable, Sendable {
    public var target: InstallTarget
    public var phase: InstallPhase
    public var downloadedBytes: Int64 = 0
    public var downloadTotalBytes: Int64 = 0
    public var currentFile: String = ""
    public var bytesPerSecond: Double = 0
    public var verifyFraction: Double = 0

    public init(target: InstallTarget, phase: InstallPhase) { self.target = target; self.phase = phase }

    /// 0...1 for one bar. The store checks every file's SHA-256 while it downloads, so there is no separate verify share.
    public var overallFraction: Double {
        let dl = downloadTotalBytes > 0 ? min(1, Double(downloadedBytes) / Double(downloadTotalBytes)) : 1
        switch phase {
        case .checkingDisk: return 0
        case .downloading: return dl
        case .verifying: return 1
        case .cleaningUp, .completed: return 1
        case .cancelled, .failed: return 0
        }
    }
}

public enum InstallError: Error, LocalizedError, Equatable {
    case alreadyInstalling(String)
    case insufficientDiskSpace(needed: Int64, free: Int64, volume: String)
    case notInCatalogue(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .alreadyInstalling(let t): return "\(t) is being installed; one install runs at a time"
        case .insufficientDiskSpace(let n, let f, let v):
            return String(format: "Not enough space on %@: %.1f GB needed, %.1f GB free", v, Double(n) / 1e9, Double(f) / 1e9)
        case .notInCatalogue(let m): return "\(m) is not in the model catalogue (refresh the catalogue and try again)"
        case .cancelled: return "Installation cancelled (the download resumes next time)"
        }
    }
}

/// Why a model cannot be handed to a job.
public enum ModelSourceError: Error, LocalizedError, Equatable {
    case notInstalled(String)
    /// The manifest of an installed model records other DiT bits than the precision the job asks for.
    case quantisationMismatch(String, jobBits: Int, manifestBits: Int?)
    public var errorDescription: String? {
        switch self {
        case .notInstalled(let t): return "\(t) is not installed. Install it from Models… in the toolbar."
        case .quantisationMismatch(let t, let job, let manifest):
            return "\(t) is recorded as \(manifest.map { "\($0)-bit" } ?? "unquantised") in the store, not \(job)-bit. Reinstall it from Models…"
        }
    }
}

// MARK: - What a job needs

/// The models one engine step reads.
public enum ModelNeed: Hashable, Sendable {
    case seedvr2(SeedModel, SeedPrecision)
    case hone

    var title: String { InstallTarget(self).title }
    var keys: [ModelKey] { InstallTarget(self).keys }
}

extension InstallTarget {
    init(_ n: ModelNeed) { switch n { case .seedvr2(let m, let p): self = .seedvr2(m, p); case .hone: self = .hone } }
}

/// Resolved model files of one job step, under store leases that hold until `release()`. A lease keeps the store's garbage
/// collection (and another app's removal of the model) from deleting the blobs while the engine reads them.
public final class JobLease: @unchecked Sendable {
    private let store: ModelStore
    private let lock = NSLock()
    private var held: [ModelKey: ResolvedModel] = [:]
    private var released = false

    init(store: ModelStore) { self.store = store }

    /// Number of models still under lease.
    public var heldCount: Int { lock.withLock { held.count } }

    func add(_ key: ModelKey, _ r: ResolvedModel) { lock.withLock { held[key] = r } }

    private func resolved(_ key: ModelKey) throws -> ResolvedModel {
        guard let r = lock.withLock({ held[key] }) else { throw ModelSourceError.notInstalled(key.modelId) }
        return r
    }

    private func url(_ key: ModelKey, _ path: String) throws -> URL { try resolved(key).url(for: path) }

    /// DiT and VAE files of a SeedVR2 model at a precision, and the DiT quantisation a job must name: `bits` from the precision
    /// (the store variant), `groupSize` from the published manifest, which must record the same bits.
    public func seedvr2(_ m: SeedModel, _ p: SeedPrecision) throws -> (dit: URL, vae: URL, bits: Int, groupSize: Int) {
        let key = ModelKey(StoreModels.seedvr2(m), p.variant)
        let r = try resolved(key)
        guard let q = r.manifest.quantization, q.bits == p.bits else {
            throw ModelSourceError.quantisationMismatch(m.label, jobBits: p.bits, manifestBits: r.manifest.quantization?.bits)
        }
        return (try r.url(for: StoreModels.ditPath), try r.url(for: StoreModels.vaePath), p.bits, q.groupSize)
    }

    /// The two Hone weight files: `general` (x4v3) and `denoise` (wdn x4v3).
    public func hone() throws -> (weights: URL, wdn: URL) {
        (try url(ModelKey(StoreModels.honeGeneral, .native), StoreModels.honePath),
         try url(ModelKey(StoreModels.honeDenoise, .native), StoreModels.honePath))
    }

    /// Releases every lease taken for this job. Safe to call twice.
    public func release() async {
        let items: [ResolvedModel] = lock.withLock {
            if released { return [] }
            released = true
            let all = Array(held.values); held = [:]; return all
        }
        for r in items { try? await store.release(r) }
    }
}

// MARK: - ModelSource

/// QVU's single door to model files: the shared QuantumStore. Catalogue refresh, installed state, install with progress and
/// cancel, removal, and per-job resolution under leases. Nothing else in the app opens a model file.
public final class ModelSource: @unchecked Sendable {
    /// The id QVU has in the Portal's apps catalogue (`apps.json`): requirements and leases are recorded under it.
    public static let appId = "qvu"

    public let store: ModelStore
    public let transport: any BlobTransport
    public let catalogueClient: CatalogueClient
    public let requirements: AppRequirements
    private let acceptLicense: @Sendable (LicensePrompt) async -> Bool

    private let lock = NSLock()
    private var state = InstalledModels()
    private var activeTarget: InstallTarget?
    private var installTask: Task<Void, Error>?

    public init(store: ModelStore, transport: any BlobTransport, catalogueClient: CatalogueClient = CatalogueClient(),
                requirements: AppRequirements = ModelSource.bundledRequirements(),
                acceptLicense: @escaping @Sendable (LicensePrompt) async -> Bool = { _ in false }) {
        self.store = store; self.transport = transport; self.catalogueClient = catalogueClient
        self.requirements = requirements; self.acceptLicense = acceptLicense
    }

    /// The development store (plan D5): `QP_STORE_ROOT`, else `$QUANTUM_DEV_DATA/QuantumStore`, the same root the Portal uses.
    public static func standard(env: [String: String] = ProcessInfo.processInfo.environment) -> ModelSource {
        let root = URL(fileURLWithPath: env["QP_STORE_ROOT"].flatMap { $0.isEmpty ? nil : $0 } ?? "$QUANTUM_DEV_DATA/QuantumStore", isDirectory: true)
        return ModelSource(store: ModelStore(layout: StoreLayout(root: root)), transport: URLSessionTransport())
    }

    /// `quantum-requirements.json` embedded in the app (store spec §3.3).
    public static func bundledRequirements() -> AppRequirements {
        let url = BundledResources.url("quantum-requirements", "json")
        guard let d = try? Data(contentsOf: url), let r = try? AppRequirements.decode(from: d) else {
            preconditionFailure("quantum-requirements.json is missing or invalid in the app bundle")
        }
        return r
    }

    public var storeRoot: URL { store.layout.root }

    /// What the store holds for QVU as of the last `reload()`.
    public var installed: InstalledModels { lock.withLock { state } }
    public var installing: InstallTarget? { lock.withLock { activeTarget } }

    func requirement(_ modelId: String) -> AppRequirement? { requirements.models.first { $0.modelId == modelId } }

    // MARK: state

    /// Re-reads `installs.json` and the cached catalogue.
    @discardableResult
    public func reload() async -> InstalledModels {
        let installs = (try? await store.installs()) ?? Installs(requirements: [], installed: [])
        let catalogue = try? await catalogueClient.cached(store: store)
        var keys = Set<ModelKey>()
        for req in installs.requirements where req.app == Self.appId {
            if installs.installed.contains(where: { $0.modelId == req.modelId && $0.variant == req.variant && $0.release >= req.minRelease }) {
                keys.insert(ModelKey(req.modelId, req.variant))
            }
        }
        var bytes: [ModelKey: Int64] = [:]
        for e in catalogue?.models ?? [] {
            for (v, cv) in e.variants {
                if let variant = Variant(rawValue: v), let b = cv.totalBytes ?? cv.estimatedBytes { bytes[ModelKey(e.modelId, variant)] = b }
            }
        }
        let s = InstalledModels(installed: keys, catalogueBytes: bytes)
        lock.withLock { state = s }
        return s
    }

    /// Fetches the catalogue (rollback-protected by the store) and reloads the state.
    @discardableResult
    public func refreshCatalogue() async throws -> Catalogue {
        let c = try await catalogueClient.refresh(store: store, transport: transport)
        await reload()
        return c
    }

    private func catalogue(containing ids: [String]) async throws -> Catalogue {
        if let c = try await catalogueClient.cached(store: store), ids.allSatisfy({ id in c.models.contains { $0.modelId == id } }) { return c }
        return try await refreshCatalogue()
    }

    // MARK: install

    /// Installs `target` (a SeedVR2 model at a precision, or both Hone models). One install at a time. Progress is bytes over
    /// the catalogue sizes of the models still missing. Cancel stops the transfer (`cancelInstall()` or cancelling the caller);
    /// the store keeps the partial blob for the resume and records no requirement for an unfinished model.
    public func install(_ target: InstallTarget, freeBytes: Int64? = nil, onProgress: (@Sendable (InstallProgress) -> Void)? = nil) async throws {
        try lock.withLock {
            if let a = activeTarget { throw InstallError.alreadyInstalling(a.title) }
            activeTarget = target
        }
        let task = Task { try await self.performInstall(target, freeBytes: freeBytes, onProgress: onProgress) }
        lock.withLock { installTask = task }
        defer { lock.withLock { activeTarget = nil; installTask = nil } }
        try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }

    public func cancelInstall() { lock.withLock { installTask }?.cancel() }

    /// Installs Hone when it is missing (the first Hone step does this; 5 MB). Waits for another install to finish first.
    public func ensureHone(onProgress: (@Sendable (InstallProgress) -> Void)? = nil) async throws {
        while installing != nil && !installed.honeInstalled { try await Task.sleep(nanoseconds: 200_000_000) }
        if !installed.honeInstalled { try await install(.hone, onProgress: onProgress) }
    }

    private func performInstall(_ target: InstallTarget, freeBytes: Int64?, onProgress: (@Sendable (InstallProgress) -> Void)?) async throws {
        var prog = InstallProgress(target: target, phase: .checkingDisk)
        func report(_ p: InstallPhase) { prog.phase = p; onProgress?(prog) }
        report(.checkingDisk)
        do {
            var models = await reload()
            if target.isInstalled(models) { report(.completed); return }
            let cat = try await catalogue(containing: target.keys.map(\.modelId))
            models = await reload()
            let missing = target.keys.filter { !models.installed.contains($0) }
            let check = InstallDiskCheck.evaluate(target, models: models, root: storeRoot, freeBytes: freeBytes)
            guard check.hasEnoughSpace else {
                throw InstallError.insufficientDiskSpace(needed: check.neededBytes, free: check.freeBytes, volume: check.volumeName)
            }
            let total = missing.reduce(Int64(0)) { $0 + (models.catalogueBytes[$1] ?? 0) }
            prog.downloadTotalBytes = total
            report(.downloading)
            let started = Date()
            var finished: Int64 = 0
            for key in missing {
                try Task.checkCancellation()
                guard let entry = cat.models.first(where: { $0.modelId == key.modelId }), entry.variants[key.variant.rawValue] != nil else {
                    throw InstallError.notInCatalogue("\(key.modelId) \(key.variant.rawValue)")
                }
                let minRelease = requirement(key.modelId)?.minRelease ?? 1
                let base = finished, shared = prog
                _ = try await store.install(entry: entry, variant: key.variant, app: Self.appId, minRelease: minRelease,
                                            transport: transport, acceptLicense: acceptLicense) { p in
                    var q = shared
                    q.downloadedBytes = min(total, base + p.bytesDone)
                    q.currentFile = p.path
                    let dt = Date().timeIntervalSince(started)
                    q.bytesPerSecond = dt > 0.2 ? Double(q.downloadedBytes) / dt : 0
                    onProgress?(q)
                }
                finished += models.catalogueBytes[key] ?? 0
                prog.downloadedBytes = min(total, finished)
            }
            await reload()
            prog.downloadedBytes = total
            report(.completed)
        } catch {
            let cancelled = error is CancellationError || (error as? InstallError) == .cancelled || Task.isCancelled
            await reload()
            report(cancelled ? .cancelled : .failed)
            if cancelled { throw InstallError.cancelled }
            throw error
        }
    }

    // MARK: remove

    /// Removes QVU's requirement of every model of `target`, then collects garbage: the blobs nothing else (another app, a live
    /// lease) needs are deleted. Returns the bytes the collection freed.
    @discardableResult
    public func remove(_ target: InstallTarget) async throws -> Int64 {
        for k in target.keys { try await store.removeRequirement(app: Self.appId, modelId: k.modelId, variant: k.variant) }
        let report = try await store.collectGarbage()
        await reload()
        return report.removedBlobBytes
    }

    // MARK: acquire

    /// Resolves every model of `needs` under a store lease, all or nothing. The caller keeps the returned lease for the whole
    /// step and calls `release()` when the step ends, is cancelled or fails.
    public func acquire(_ needs: [ModelNeed]) async throws -> JobLease {
        let lease = JobLease(store: store)
        do {
            for need in needs {
                for key in need.keys {
                    do {
                        lease.add(key, try await store.resolve(modelId: key.modelId, variant: key.variant, app: Self.appId))
                    } catch let e as StoreError {
                        switch e {
                        case .notRequired, .notInstalled: throw ModelSourceError.notInstalled(need.title)
                        default: throw e
                        }
                    }
                }
            }
        } catch {
            await lease.release()
            throw error
        }
        return lease
    }
}
