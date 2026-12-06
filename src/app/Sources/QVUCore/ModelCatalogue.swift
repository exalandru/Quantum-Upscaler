import Foundation
import QuantumStore

/// Weight precision of the SeedVR2 DiT: MLX affine quantisation of the block Linear weights, group size 64. Each case is a
/// variant of the store's `seedvr2-*` models (the VAE is always fp16 and ships in the same manifest).
public enum SeedPrecision: String, Codable, Sendable, CaseIterable {
    case q8, q6, q4
    public var bits: Int { switch self { case .q8: 8; case .q6: 6; case .q4: 4 } }
    public var label: String { rawValue }
    public init?(bits: Int) { switch bits { case 8: self = .q8; case 6: self = .q6; case 4: self = .q4; default: return nil } }
    /// The store variant of this precision.
    public var variant: Variant { Variant(rawValue: rawValue)! }
}

// MARK: - Store identity

/// One installable unit of the store: a model at a variant.
public struct ModelKey: Hashable, Sendable, Comparable {
    public var modelId: String
    public var variant: Variant
    public init(_ modelId: String, _ variant: Variant) { self.modelId = modelId; self.variant = variant }
    public static func < (a: ModelKey, b: ModelKey) -> Bool { (a.modelId, a.variant.rawValue) < (b.modelId, b.variant.rawValue) }
}

/// The catalogue ids QVU uses and the logical paths of their published layout (store spec §2.1).
public enum StoreModels {
    public static func seedvr2(_ m: SeedModel) -> String { "seedvr2-" + m.rawValue.replacingOccurrences(of: "_", with: "-") }
    public static let honeGeneral = "realesr-general-x4v3"
    public static let honeDenoise = "realesr-general-wdn-x4v3"
    public static let ditPath = "dit/dit.safetensors"
    public static let vaePath = "vae/vae.safetensors"
    public static let honePath = "model/model.safetensors"
}

public enum ModelCatalogue {
    /// Peak footprint of the DiT phase (engine `dit_peak_gb`) of the reference job, SeedVR2 ×2 of face closeup 480p, 21 frames
    /// (1708x960), measured with the converted files. 7B is the 7B sharp measurement (same architecture and file sizes).
    /// q4 is UNMEASURED: extrapolated linearly from q8 and q6 (the DiT weights shrink by the same step).
    public static func ditPhasePeakGB(_ m: SeedModel, _ p: SeedPrecision) -> Double {
        switch (m, p) {
        case (.b3, .q8): 11.3
        case (.b3, .q6): 9.7
        case (.b3, .q4): 8.1
        case (_, .q8): 16.4
        case (_, .q6): 13.8
        case (_, .q4): 11.2
        }
    }
}

// MARK: - What can be installed

/// What can be installed: a SeedVR2 model at one precision, or Hone (two store models).
public enum InstallTarget: Equatable, Hashable, Sendable {
    case seedvr2(SeedModel, SeedPrecision)
    case hone

    public var id: String {
        switch self { case .seedvr2(let m, let p): "\(StoreModels.seedvr2(m))-\(p.rawValue)"; case .hone: "hone" }
    }
    public var title: String {
        switch self { case .seedvr2(let m, let p): "SeedVR2 \(m.label) \(p.label)"; case .hone: "Hone 1.0 (Real-ESRGAN)" }
    }
    /// The store models this target consists of.
    public var keys: [ModelKey] {
        switch self {
        case .seedvr2(let m, let p): [ModelKey(StoreModels.seedvr2(m), p.variant)]
        case .hone: [ModelKey(StoreModels.honeGeneral, .native), ModelKey(StoreModels.honeDenoise, .native)]
        }
    }
    public func isInstalled(_ models: InstalledModels) -> Bool { keys.allSatisfy { models.installed.contains($0) } }
}

/// A snapshot of what the store holds for QVU: the (model, variant) pairs QVU requires AND that are installed at the required
/// release, with their catalogue sizes. Built by `ModelSource.reload()`; synchronous readers (views, runtime selection) use it.
public struct InstalledModels: Equatable, Sendable {
    public var installed: Set<ModelKey>
    /// Download size of each (model, variant) as the catalogue states it (`totalBytes`).
    public var catalogueBytes: [ModelKey: Int64]

    public init(installed: Set<ModelKey> = [], catalogueBytes: [ModelKey: Int64] = [:]) {
        self.installed = installed; self.catalogueBytes = catalogueBytes
    }

    public func ditInstalled(_ m: SeedModel, _ p: SeedPrecision) -> Bool { installed.contains(ModelKey(StoreModels.seedvr2(m), p.variant)) }
    /// A SeedVR2 variant carries its VAE: installed means runnable.
    public var vaeInstalled: Bool { installed.contains { $0.modelId.hasPrefix("seedvr2-") } }
    public var honeInstalled: Bool { InstallTarget.hone.isInstalled(self) }

    /// Precisions that can run.
    public func precisions(for m: SeedModel) -> [SeedPrecision] { SeedPrecision.allCases.filter { ditInstalled(m, $0) } }

    /// Models that can run, in the order of `SeedModel.allCases`.
    public var available: [(model: SeedModel, precisions: [SeedPrecision])] {
        SeedModel.allCases.compactMap { let p = precisions(for: $0); return p.isEmpty ? nil : ($0, p) }
    }

    public func bytes(_ m: SeedModel, _ p: SeedPrecision) -> Int64? { catalogueBytes[ModelKey(StoreModels.seedvr2(m), p.variant)] }
    public func bytes(of t: InstallTarget) -> Int64? {
        let all = t.keys.map { catalogueBytes[$0] }
        return all.contains(where: { $0 == nil }) ? nil : all.reduce(0) { $0 + $1! }
    }
    /// Catalogue size of everything installed (a VAE shared by several SeedVR2 variants is counted once per variant).
    public var totalBytes: Int64 { installed.reduce(0) { $0 + (catalogueBytes[$1] ?? 0) } }
}

// MARK: - What a SeedVR2 stage runs on

/// What a SeedVR2 stage will really run on, after looking at the installed weights. SeedVR2 always runs on the MLX engine.
public struct EffectiveRuntime: Equatable, Sendable {
    public var precision: SeedPrecision
    /// Shown on the Precision control when the request could not be honoured.
    public var note: String?

    /// Key of the memory-calibration family: "mlx-q8", "mlx-q6" or "mlx-q4".
    public var family: String { "mlx-\(precision.rawValue)" }
    public var label: String { "MLX \(precision.label)" }
}

public enum RuntimeSelection {
    /// An LTX stage outputs at most this many lines (decision D10).
    public static let ltxMaxOutputLines = 1080

    /// Why a SeedVR2 stage cannot run. There is no fallback engine: the step fails with this message.
    public enum Unavailable: Error, Equatable, LocalizedError {
        case notInstalled(model: String)
        case noEngine
        /// A Kandinsky / LTX stage: the engines and models are not part of this build yet.
        case familyNotAvailable(StageKind)
        /// An LTX stage whose x2 output would exceed `ltxMaxOutputLines` (decision D10).
        case ltxOutputTooLarge(lines: Int)
        public var errorDescription: String? {
            switch self {
            case .familyNotAvailable(let k): return "\(k.title) is not available in this build yet: its models are not installable and the engine cannot run it. Remove the stage or use SeedVR2 / Hone."
            case .ltxOutputTooLarge(let l): return "LTX only upscales ×2 up to \(RuntimeSelection.ltxMaxOutputLines) lines, and this stage would output \(l) lines. Use a smaller input (up to \(RuntimeSelection.ltxMaxOutputLines / 2) lines), or chain Hone, SeedVR2 or Kandinsky for larger sizes."
            case .notInstalled(let m): return "SeedVR2 \(m) is not installed. Install it from Models… in the toolbar (it installs the weights from the shared model store)."
            case .noEngine: return "MLX engine (qvu-engine) not found"
            }
        }
    }

    /// Resolve the requested precision against the installed weights. A precision that is not installed falls back to the other
    /// one (the note says so); a model with no weights at all, or a missing engine, throws.
    public static func resolve(_ p: SeedVR2Params, models: InstalledModels, engineAvailable: Bool = true) throws -> EffectiveRuntime {
        let have = models.precisions(for: p.model)
        if have.isEmpty { throw Unavailable.notInstalled(model: p.model.label) }
        if !engineAvailable { throw Unavailable.noEngine }
        if have.contains(p.precision) { return EffectiveRuntime(precision: p.precision, note: nil) }
        let other = have[0]
        return EffectiveRuntime(precision: other, note: "\(p.precision.label) is not installed: using \(other.label)")
    }

    /// Why `stage` (fed with a picture of `input` size) is refused before any run, or nil. Only the Kandinsky / LTX families can be
    /// refused here; SeedVR2 and Hone keep their own checks (`resolve`, the Hone install).
    public static func refusal(of stage: Stage, input: Size) -> Unavailable? {
        guard stage.enabled else { return nil }
        switch stage.kind {
        case .seedvr2, .hone: return nil
        case .kandinsky: return .familyNotAvailable(.kandinsky)
        case .ltx:
            let lines = Resolution.output(of: stage, input: input).h
            return lines > ltxMaxOutputLines ? .ltxOutputTooLarge(lines: lines) : .familyNotAvailable(.ltx)
        }
    }

    /// First stage of a chain that is refused, with its position, following the sizes through the chain (a refusal is final before step 1 runs).
    public static func firstRefusal(in stages: [Stage], source: Size) -> (index: Int, reason: Unavailable)? {
        var size = source
        for (i, st) in stages.enumerated() where st.enabled {
            if let r = refusal(of: st, input: size) { return (i, r) }
            size = Resolution.output(of: st, input: size)
        }
        return nil
    }
}

// MARK: - Precision recommendation from the Mac's RAM

/// Which precision fits this Mac. Precision changes the size of the DiT weights, so it changes the memory of the DiT phase
/// of a job; the VAE phases (and with them the peak of larger jobs) are the same for q8 and q6. The rule: the highest precision
/// whose measured DiT-phase peak (reference job: SeedVR2 ×2 of a 480p shot, 21 frames, 1708x960) plus the memory gate's
/// headroom (8 GB) fits in this Mac's RAM. The sheet also shows the whole-job peak of the reference job from the memory model
/// (`MemoryModelSet`, measured seeds refined by every finished run). When nothing fits it says which Mac size q6 needs.
public struct InstallRecommendation: Equatable, Sendable {
    public static let referencePixels = 1708 * 960
    public static let referenceBatch = 21
    public static let headroomGB = 8.0
    public static let macMemoryTiersGB = [16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512]

    public struct Option: Equatable, Sendable, Identifiable {
        public var id: SeedPrecision { precision }
        public var precision: SeedPrecision
        /// Measured DiT-phase peak footprint of the reference job.
        public var ditPeakGB: Double
        /// Whole reference job (memory model).
        public var jobPeakGB: Double
        public var fits: Bool
        public var recommended: Bool
        public var diskBytes: Int64
    }
    public var model: SeedModel
    public var ramGB: Double
    public var options: [Option]
    public var recommended: SeedPrecision
    /// Smallest standard Mac whose RAM holds q6's DiT phase plus the headroom, when nothing fits this one.
    public var minimumMacGB: Int?

    public var fits: Bool { options.contains { $0.fits } }

    public static func evaluate(model: SeedModel, ramGB: Double, memory: MemoryModelSet = .seeded, sizes: InstalledModels = InstalledModels()) -> InstallRecommendation {
        var opts: [Option] = SeedPrecision.allCases.map { p in
            let dit = ModelCatalogue.ditPhasePeakGB(model, p)
            let job = memory.model("mlx-\(p.rawValue)").estimate(outputPixels: referencePixels, batch: referenceBatch)
            return Option(precision: p, ditPeakGB: dit, jobPeakGB: job, fits: dit + headroomGB <= ramGB + 1e-9, recommended: false,
                          diskBytes: sizes.bytes(model, p) ?? 0)
        }
        let smallest = SeedPrecision.allCases.last!
        let best = opts.first(where: \.fits)?.precision ?? smallest
        for i in opts.indices { opts[i].recommended = opts[i].precision == best }
        var minimum: Int? = nil
        if !opts.contains(where: \.fits) {
            let need = ModelCatalogue.ditPhasePeakGB(model, smallest) + headroomGB
            minimum = macMemoryTiersGB.first { Double($0) >= need } ?? Int(need.rounded(.up))
        }
        return InstallRecommendation(model: model, ramGB: ramGB, options: opts, recommended: best, minimumMacGB: minimum)
    }
}
