import Foundation
import QuantumModels
import QuantumStore

// MARK: - What a step needs

/// The models one engine step reads: a SeedVR2 model at a precision (one store model), or Hone (two store models).
public enum ModelNeed: Hashable, Sendable {
    case seedvr2(SeedModel, SeedPrecision)
    case hone
    /// Still-image models (`qu-engine image`): VOSR 2.0 and DRCT-L Nomos2, one native store model each.
    case vosr, drct
    /// A converted upscaler net (anime, photo, DRCT-L RealWebPhoto): the key of one `NetCatalogue` entry; its store model holds the file.
    case net(String)

    /// The store models, in the order the engine reads them.
    public var modelIds: [String] {
        switch self {
        case .seedvr2(let m, _): [StoreModels.seedvr2(m)]
        case .hone: [StoreModels.honeGeneral, StoreModels.honeDenoise]
        case .vosr: [StoreModels.vosr]
        case .drct: [StoreModels.drct]
        case .net(let id): [NetCatalogue.spec(id)?.modelId ?? id]
        }
    }
    public var variant: Variant {
        switch self {
        case .seedvr2(_, let p): p.variant
        case .hone, .vosr, .drct, .net: .native
        }
    }
    public var keys: [ModelKey] { modelIds.map { ModelKey(modelId: $0, variant: variant) } }
    public var title: String {
        switch self {
        case .seedvr2(let m, let p): "SeedVR2 \(m.label) \(p.label)"
        case .hone: "Hone 1.0 (Real-ESRGAN)"
        case .vosr: "VOSR 2.0"
        case .drct: "DRCT-L (Nomos2)"
        case .net(let id): NetCatalogue.spec(id)?.title ?? id
        }
    }
    public func isInstalled(in m: InstalledModels) -> Bool { keys.allSatisfy { m.installed.contains($0) } }

    /// The models a stage reads, or nil for a stage with no store model (LTX: not installable yet).
    public static func of(_ stage: Stage) -> ModelNeed? {
        switch stage.kind {
        case .seedvr2: .seedvr2(stage.seedvr2.model, stage.seedvr2.precision)
        case .hone: .hone
        case .anime: .net(stage.anime.netID(input: nil))
        default: nil
        }
    }
}

public enum ModelSourceError: Error, LocalizedError, Equatable {
    case notInstalled(String)
    /// The manifest of an installed model records other DiT bits than the precision the job asks for.
    case quantisationMismatch(String, jobBits: Int, manifestBits: Int?)
    case notInCatalogue(String)
    /// The store asks for the license to be accepted first: Models… shows the step.
    case licenseNotAccepted(String)
    /// The store refused the install before it started (space, catalogue offline).
    case refused(String, String)
    case failed(String, String)

    public var errorDescription: String? {
        switch self {
        case .notInstalled(let t): return "\(t) is not installed. Install it from Models… in the toolbar."
        case .quantisationMismatch(let t, let job, let manifest):
            return "\(t) is recorded as \(manifest.map { "\($0)-bit" } ?? "unquantised") in the store, not \(job)-bit. Reinstall it from Models…"
        case .notInCatalogue(let t): return "\(t) is not in the model catalogue (refresh the catalogue and try again)"
        case .licenseNotAccepted(let t): return "\(t) needs its license accepted: open Models… and Get it there."
        case .refused(let t, let why): return "\(t) was not installed: \(why)"
        case .failed(let t, let why): return "\(t) could not be installed: \(why)"
        }
    }
}

// MARK: - Job leases

/// Resolved model files of one job step, under store leases that hold until `release()`. A lease keeps the store's garbage
/// collection (and another app's removal of the model) from deleting the blobs while the engine reads them.
public final class JobLease: @unchecked Sendable {
    private let leases: [ModelLease]

    init(_ leases: [ModelLease]) { self.leases = leases }

    /// Number of models still under lease.
    public var heldCount: Int { leases.reduce(0) { $0 + $1.heldCount } }

    private func resolved(_ modelId: String, _ variant: Variant, _ title: String) throws -> ResolvedModel {
        for l in leases { if let r = try? l.resolved(modelId, variant) { return r } }
        throw ModelSourceError.notInstalled(title)
    }

    /// DiT and VAE files of a SeedVR2 model at a precision, and the DiT quantisation a job must name: `bits` from the precision
    /// (the store variant), `groupSize` from the published manifest, which must record the same bits.
    public func seedvr2(_ m: SeedModel, _ p: SeedPrecision) throws -> (dit: URL, vae: URL, bits: Int, groupSize: Int) {
        let r = try resolved(StoreModels.seedvr2(m), p.variant, "SeedVR2 \(m.label) \(p.label)")
        guard let q = r.manifest.quantization, q.bits == p.bits else {
            throw ModelSourceError.quantisationMismatch(m.label, jobBits: p.bits, manifestBits: r.manifest.quantization?.bits)
        }
        return (try r.url(for: StoreModels.ditPath), try r.url(for: StoreModels.vaePath), p.bits, q.groupSize)
    }

    /// The two Hone weight files: `general` (x4v3) and `denoise` (wdn x4v3).
    public func hone() throws -> (weights: URL, wdn: URL) {
        (try resolved(StoreModels.honeGeneral, .native, "Hone 1.0 (Real-ESRGAN)").url(for: StoreModels.honePath),
         try resolved(StoreModels.honeDenoise, .native, "Hone 1.0 (Real-ESRGAN)").url(for: StoreModels.honePath))
    }

    /// The five VOSR 2.0 files, by the image engine's `weights` fields.
    public func vosr() throws -> (dit: URL, ditArgs: URL, vae: URL, vaeConfig: URL, dino: URL) {
        let r = try resolved(StoreModels.vosr, .native, "VOSR 2.0")
        return (try r.url(for: StoreModels.ditPath), try r.url(for: StoreModels.vosrDitArgsPath), try r.url(for: StoreModels.vaePath),
                try r.url(for: StoreModels.vosrVaeConfigPath), try r.url(for: StoreModels.vosrDinoPath))
    }

    /// The DRCT-L Nomos2 weights file.
    public func drct() throws -> URL { try resolved(StoreModels.drct, .native, "DRCT-L (Nomos2)").url(for: StoreModels.drctPath) }

    /// The weights file of a converted net: its file inside the installed store model.
    public func net(_ id: String) throws -> URL {
        guard let spec = NetCatalogue.spec(id) else { throw ModelSourceError.notInstalled(id) }
        return try resolved(spec.modelId, .native, spec.title).url(for: spec.path)
    }

    /// Releases every lease taken for this job. Safe to call twice.
    public func release() async {
        for l in leases { await l.release() }
    }
}

// MARK: - ModelSource

/// QU's door to the shared model store: the app's `AppModels` (the Models sheet, installs, removal, licences) and the
/// per-job resolution under leases. Nothing else in the app opens a model file.
@MainActor
public final class ModelSource {
    /// QU's Models controller: the sheet's model, the requirement key `com.exalandru.qu`, the store.
    public let models: AppModels
    private let queuedJobs: QueuedJobCounter

    /// Queued jobs that read the given store models (the remove dialog says how many will ask again). Set by the queue.
    public func setQueuedJobCounter(_ count: @escaping @MainActor ([String]) -> Int) { queuedJobs.count = count }

    public init(store: ModelStore, transport: any BlobTransport, requirements: AppRequirements = ModelSource.bundledRequirements(),
                freeSpace: @escaping @Sendable (URL) -> Int64 = { VolumeInfo.read(at: AppModels.existingAncestor($0)).freeBytes ?? 0 }) {
        let counter = QueuedJobCounter()
        self.queuedJobs = counter
        self.models = AppModels(app: .qu, requirements: requirements, store: store, transport: transport,
                                recommend: { ModelSource.recommendedVariant($0) },
                                freeSpace: freeSpace,
                                jobsUsing: { ids in counter.count(ids) })
    }

    /// The shared model store: `QP_STORE_ROOT`, else the per-user location decided by QuantumKit (`StoreLocation`). `home` is injectable so tests never read the real Library.
    public static func standard(env: [String: String] = ProcessInfo.processInfo.environment,
                                home: URL = FileManager.default.homeDirectoryForCurrentUser) -> ModelSource {
        let root = StoreLocation.resolve(environment: env, home: home)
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

    /// The precision this Mac should use for a SeedVR2 catalogue entry (`InstallRecommendation`); nil for other models.
    nonisolated static func recommendedVariant(_ e: CatalogueEntry) -> Variant? {
        guard let m = SeedModel.allCases.first(where: { StoreModels.seedvr2($0) == e.modelId }) else { return nil }
        return InstallRecommendation.evaluate(model: m, ramGB: MemoryModel.physicalMemoryGB).recommended.variant
    }

    public var storeRoot: URL { models.store.layout.root }
    public var isInstalling: Bool { models.isInstalling }

    /// What the store holds for Upscaler: the rows of the Models controller that are installed for Upscaler, with the catalogue sizes.
    public var installed: InstalledModels {
        var keys = Set<ModelKey>()
        for row in models.rows {
            guard let v = row.installedVariant else { continue }
            for id in row.modelIds { keys.insert(ModelKey(modelId: id, variant: v)) }
        }
        var bytes: [ModelKey: Int64] = [:]
        for e in models.catalogue?.models ?? [] {
            for (raw, cv) in e.variants {
                guard let v = Variant(rawValue: raw), let b = cv.totalBytes ?? cv.estimatedBytes else { continue }
                bytes[ModelKey(modelId: e.modelId, variant: v)] = b
            }
        }
        return InstalledModels(installed: keys, catalogueBytes: bytes)
    }

    public func start() async { await models.start() }
    public func refreshCatalogue() async { await models.refreshCatalogue() }
    @discardableResult public func reload() async -> InstalledModels { await models.reload(); return installed }

    /// The Models row of a need (the group row for Hone, the model's own row for SeedVR2).
    public func row(for need: ModelNeed) -> ModelRow? { models.rows.first { $0.modelIds.contains(need.modelIds[0]) } }

    // MARK: install

    /// Installs `need` at its variant through the shared store and returns when it is installed; it waits for another install
    /// to end first. `onProgress` gets the fraction (0...1) of this install about five times a second. Cancelling the caller
    /// cancels the transfer; the store keeps the partial download and the next install resumes there.
    public func install(_ need: ModelNeed, onProgress: (@MainActor (Double) -> Void)? = nil) async throws {
        while models.isInstalling { try await Task.sleep(nanoseconds: 200_000_000) }
        if need.isInstalled(in: installed) { onProgress?(1); return }
        guard var target = self.row(for: need) else { throw ModelSourceError.notInCatalogue(need.title) }
        if !target.inCatalogue { await models.refreshCatalogue(); target = self.row(for: need) ?? target }
        let rowId = target.id
        // Another app (the Portal, Image Studio) is downloading it: wait for that instead of starting a second download.
        while models.externalDownloads[rowId] != nil { try await Task.sleep(nanoseconds: 300_000_000) }
        if need.isInstalled(in: installed) { onProgress?(1); return }
        models.select(rowId, need.variant)
        models.get(rowId)
        // `get` either starts the transfer, or records why it did not (space, catalogue, licence). A licence step appears after
        // the license text is read, so wait for whichever comes first.
        var spins = 0
        while spins < 100, !(models.isInstalling || models.licenseRequest != nil || models.activities[rowId] != nil || need.isInstalled(in: installed)) {
            try await Task.sleep(nanoseconds: 20_000_000); spins += 1
        }
        do {
            while models.isInstalling {
                if case .downloading(let d)? = models.activities[rowId] { onProgress?(d.fraction) }
                try await Task.sleep(nanoseconds: 200_000_000)
            }
        } catch {
            models.cancel(); await models.waitForInstall()
            throw error
        }
        if need.isInstalled(in: installed) { onProgress?(1); return }
        if models.licenseRequest != nil { throw ModelSourceError.licenseNotAccepted(need.title) }
        switch models.activities[rowId] {
        case .issue(.notEnoughSpace(let needed, let free, let volume))?:
            throw ModelSourceError.refused(need.title, "not enough space on \(volume): \(ModelsFormat.bytes(needed)) needed, \(ModelsFormat.bytes(free)) free")
        case .issue(.notInCatalogue)?: throw ModelSourceError.notInCatalogue(need.title)
        case .issue(.failed(let m))?: throw ModelSourceError.failed(need.title, m)
        default: throw ModelSourceError.refused(need.title, models.canDownload ? "the install stopped" : "the model catalogue is offline")
        }
    }

    /// Installs Hone when it is missing (the first Hone step does this; 5 MB).
    public func ensureHone(onProgress: (@MainActor (Double) -> Void)? = nil) async throws {
        try await install(.hone, onProgress: onProgress)
    }

    // MARK: acquire

    /// Resolves every model of `needs` under a store lease, all or nothing. The caller keeps the returned lease for the whole
    /// step and calls `release()` when the step ends, is cancelled or fails.
    public func acquire(_ needs: [ModelNeed]) async throws -> JobLease {
        var leases: [ModelLease] = []
        do {
            for need in needs {
                do {
                    leases.append(try await models.acquire(modelIds: need.modelIds, variant: need.variant))
                } catch is ModelAcquireError {
                    throw ModelSourceError.notInstalled(need.title)
                }
            }
        } catch {
            for l in leases { await l.release() }
            throw error
        }
        return JobLease(leases)
    }
}

/// Holds the queue's job counter so the Models controller (created before the queue) can ask it.
@MainActor
final class QueuedJobCounter {
    var count: @MainActor ([String]) -> Int = { _ in 0 }
}
