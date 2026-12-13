@preconcurrency import AVFoundation
import CryptoKit
import Foundation
import QuantumModels
import QuantumStore
@testable import QUCore

// MARK: - An in-memory model store

/// In-memory `BlobTransport`: resources by URL string; optional pause (waits until the consumer cancels) and one-shot failure.
final class FakeTransport: BlobTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var resources: [String: Data] = [:]
    private var _calls: [String] = []
    private var pauseAfter: [String: Int] = [:]
    private var failing: Set<String> = []

    func register(_ url: String, _ data: Data) { lock.withLock { resources[url] = data } }
    var calls: [String] { lock.withLock { _calls } }
    func pauseOnce(_ url: String, afterBytes n: Int) { lock.withLock { pauseAfter[url] = n } }
    func failAlways(_ url: String) { lock.withLock { _ = failing.insert(url) } }

    func fetch(_ url: URL, from offset: Int64) async throws -> TransportResponse {
        let key = url.absoluteString
        let (data, pause, fail) = lock.withLock { () -> (Data?, Int?, Bool) in
            _calls.append(key); return (resources[key], pauseAfter.removeValue(forKey: key), failing.contains(key))
        }
        guard let full = data, !fail else { throw URLError(.fileDoesNotExist) }
        let body = full.subdata(in: Int(offset)..<full.count)
        let stream = AsyncThrowingStream<Data, Error> { c in
            let producer = Task {
                var served = 0
                while served < body.count {
                    if let pause, served >= pause { try? await Task.sleep(for: .seconds(60)); c.finish(); return }
                    var end = min(served + 1024, body.count)
                    if let pause { end = min(end, pause) }
                    c.yield(body.subdata(in: served..<end)); served = end
                }
                c.finish()
            }
            c.onTermination = { _ in producer.cancel() }
        }
        return TransportResponse(startOffset: offset, totalLength: Int64(full.count), body: stream)
    }
}

/// A temp store root, a fake transport serving a synthetic catalogue that mirrors the published layout (SeedVR2 `dit/dit.safetensors`
/// + `vae/vae.safetensors`, Hone `model/model.safetensors`), and a `ModelSource` on them. Tiny files, real SHA-256 manifests.
@MainActor
struct TestStoreEnv {
    let root: URL
    let store: ModelStore
    let transport: FakeTransport
    let source: ModelSource
    let catalogueURL: String
    let release = 2

    static let repo = "quantum-suite/Fake-QU-MLX"
    static let revision = String(repeating: "b", count: 40)
    static func remote(_ path: String) -> String { "https://huggingface.co/\(repo)/resolve/\(revision)/\(path)" }
    /// Deterministic bytes that differ per tag (SHA-256 blocks of "tag#i").
    static func data(_ tag: String, _ count: Int = 3000) -> Data {
        var d = Data(); var i = 0
        while d.count < count { d.append(contentsOf: SHA256.hash(data: Data("\(tag)#\(i)".utf8))); i += 1 }
        return d.prefix(count)
    }

    /// `nets`: catalogue ids of converted nets (`NetCatalogue.modelIds`) the fake catalogue publishes too (none by default: today they are not published).
    static func make(root: URL? = nil, sequence: Int = 1, freeBytes: Int64? = nil, nets: [String] = []) async throws -> TestStoreEnv {
        let root = root ?? FileManager.default.temporaryDirectory.appendingPathComponent("qu-store-\(UUID().uuidString)", isDirectory: true)
        let transport = FakeTransport()
        var entries: [CatalogueEntry] = []
        func entry(_ id: String, _ name: String, _ variants: [(Variant, [(logical: String, component: String, tag: String)])], nonCommercial: Bool = false) throws {
            var refs: [String: CatalogueVariant] = [:]
            for (variant, files) in variants {
                var comps: [String: ComponentManifest] = [:]
                var total: Int64 = 0
                for f in files {
                    let d = data(f.tag)
                    let remote = "\(id)/\(variant.rawValue)/\(f.logical)"
                    transport.register(Self.remote(remote), d)
                    var c = comps[f.component] ?? ComponentManifest(precision: variant == .native ? .fp16 : (Precision(rawValue: variant.rawValue) ?? .q8), files: [])
                    c.files.append(FileEntry(path: f.logical, remote: remote, bytes: Int64(d.count), sha256: CanonicalJSON.sha256Hex(d)))
                    comps[f.component] = c
                    total += Int64(d.count)
                }
                let manifest = ModelManifest(
                    modelId: id, displayName: name, variant: variant, release: 2, origin: .published,
                    engine: Engine(family: "fake", formatVersion: 1, predicateVersion: 1),
                    quantization: variant == .native ? nil : Quantization(recipe: "r", bits: Int(variant.rawValue.dropFirst()) ?? 8, groupSize: 64, componentPrecision: [:]),
                    provenance: Provenance(sources: [ProvenanceSource(repo: "org/upstream", revision: revision)], createdAt: "2026-12-01T00:00:00Z"),
                    license: nonCommercial ? License(id: "cc-by-nc-4.0", name: "CC BY-NC 4.0", acceptance: .clickThrough, restrictions: ["non-commercial"], label: "Non-commercial", contentFilter: .none) : License(id: "apache-2.0", name: "Apache License 2.0", acceptance: .none, contentFilter: .none),
                    source: SourcePin(repo: repo, revision: revision), requires: Requires(storeClient: 1),
                    components: comps, files: [:], totalBytes: total)
                try manifest.validate()
                let bytes = try manifest.canonicalData
                let path = "\(id)/\(variant.rawValue)/quantum-model.json"
                transport.register(Self.remote(path), bytes)
                refs[variant.rawValue] = CatalogueVariant(
                    manifest: ManifestReference(repo: repo, revision: revision, path: path, sha256: CanonicalJSON.sha256Hex(bytes), bytes: Int64(bytes.count)),
                    totalBytes: total)
            }
            entries.append(CatalogueEntry(modelId: id, displayName: name, origin: .published,
                                          license: nonCommercial ? CatalogueLicense(id: "cc-by-nc-4.0", acceptance: .clickThrough) : CatalogueLicense(id: "apache-2.0", acceptance: .none), release: 2, variants: refs))
        }
        try entry(StoreModels.honeGeneral, "Real-ESRGAN general x4v3", [(.native, [("model/model.safetensors", "model", "hone-general")])])
        try entry(StoreModels.honeDenoise, "Real-ESRGAN general wdn x4v3", [(.native, [("model/model.safetensors", "model", "hone-wdn")])])
        for m in SeedModel.allCases {
            try entry(StoreModels.seedvr2(m), "SeedVR2 \(m.label)", SeedPrecision.allCases.map { p in
                (p.variant, [(StoreModels.ditPath, "dit", "dit-\(m.rawValue)-\(p.rawValue)"), (StoreModels.vaePath, "vae", "vae-shared")])
            })
        }
        try entry(StoreModels.vosr, "VOSR 2.0", [(.native, [(StoreModels.ditPath, "dit", "vosr-dit"), (StoreModels.vosrDitArgsPath, "dit", "vosr-args"),
                                                              (StoreModels.vaePath, "vae", "vosr-vae"), (StoreModels.vosrVaeConfigPath, "vae", "vosr-vae-config"),
                                                              (StoreModels.vosrDinoPath, "dino", "vosr-dino")])])
        try entry(StoreModels.drct, "DRCT-L Nomos2", [(.native, [(StoreModels.drctPath, "model", "drct-model")])])
        for id in nets {
            let specs = NetCatalogue.specs(inModel: id)
            try entry(id, id, [(.native, specs.map { (logical: $0.path, component: "model", tag: "net-\($0.id)") })], nonCommercial: specs.contains { $0.licence.isNonCommercial })
        }
        let catalogue = Catalogue(sequence: sequence, generatedAt: "2026-12-06T00:00:00Z", models: entries)
        try catalogue.validate()
        let url = try HuggingFaceURL.resolveDataset(repo: "quantum-suite/quantum-catalog", revision: "main", path: "catalog.json").absoluteString
        transport.register(url, try catalogue.canonicalData)
        let store = ModelStore(layout: StoreLayout(root: root), bundleId: "test.qu.\(UUID().uuidString)")
        let free = freeBytes ?? (1 << 50)
        let source = ModelSource(store: store, transport: transport, freeSpace: { _ in free })
        return TestStoreEnv(root: root, store: store, transport: transport, source: source, catalogueURL: url)
    }

    func cleanUp() { try? FileManager.default.removeItem(at: root) }

    /// Installs through the real path: the Models controller's row for each need (catalogue refresh, space check, transfer,
    /// requirement), one after the other.
    func install(_ needs: [ModelNeed]) async throws {
        for n in needs { try await source.install(n) }
    }
}

/// What the store would report for `model` at `precisions` (no store involved: for the pure-logic tests).
func installedModels(_ model: SeedModel, _ precisions: [SeedPrecision]) -> InstalledModels {
    InstalledModels(installed: Set(precisions.map { ModelKey(StoreModels.seedvr2(model), $0.variant) }))
}

/// A queue on a fresh in-memory store with Hone (default) and the given SeedVR2 models installed through `ModelSource.install`.
@MainActor
func testQueue(paths: Paths, hone: Bool = true, seedvr2: [(SeedModel, [SeedPrecision])] = []) async throws -> (QueueController, TestStoreEnv) {
    let env = try await TestStoreEnv.make(root: paths.home.appendingPathComponent("store", isDirectory: true))
    var targets: [ModelNeed] = hone ? [.hone] : []
    for (m, ps) in seedvr2 { for p in ps { targets.append(.seedvr2(m, p)) } }
    try await env.install(targets)
    return (QueueController(paths: paths, models: env.source), env)
}

/// A queue whose SeedVR2 step can start: an executable standing in for the engine (the weights come from `testQueue(seedvr2:)`).
func installFakeSeedVR2(into paths: inout Paths) {
    paths.mlxEngine = URL(fileURLWithPath: "/usr/bin/true")
}

extension Paths {
    /// The real tools and engine, with every folder (renders included) under `home`, so a test never writes outside it.
    static func testing(home: URL) -> Paths {
        var p = Paths.standard()
        p.home = home
        p.presetsDir = home.appendingPathComponent("presets")
        p.rendersDir = home.appendingPathComponent("renders", isDirectory: true)
        return p
    }
}

/// Synthetic ProRes clips for the tests (AVAssetWriter; the queue and probe tests need real files, nothing external generates them).
enum TestClips {
    static func write(_ path: String, width: Int, height: Int, frames: Int, fps: Int32 = 24, audioSeconds: Double = 0, transform: CGAffineTransform = .identity) throws {
        try? FileManager.default.removeItem(atPath: path)
        let wr = try AVAssetWriter(outputURL: URL(fileURLWithPath: path), fileType: .mov)
        let vin = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.proRes422, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_SMPTE_C, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_601_4]])
        vin.transform = transform
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        wr.add(vin)
        var ain: AVAssetWriterInput?
        if audioSeconds > 0 {
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
            wr.add(a); ain = a
        }
        guard wr.startWriting() else { throw wr.error ?? NSError(domain: "TestClips", code: 1) }
        wr.startSession(atSourceTime: .zero)
        for i in 0 ..< frames {
            while !vin.isReadyForMoreMediaData { usleep(500) }
            var pb: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, ad.pixelBufferPool!, &pb)
            CVPixelBufferLockBaseAddress(pb!, [])
            let base = CVPixelBufferGetBaseAddress(pb!)!.assumingMemoryBound(to: UInt8.self), stride = CVPixelBufferGetBytesPerRow(pb!)
            for y in 0 ..< height { for x in 0 ..< width { let o = y * stride + x * 4
                base[o] = UInt8((x * 4 + i * 9) & 255); base[o + 1] = UInt8((y * 6) & 255); base[o + 2] = UInt8((x + y + i * 5) & 255); base[o + 3] = 255 } }
            CVPixelBufferUnlockBaseAddress(pb!, [])
            ad.append(pb!, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: fps))
        }
        vin.markAsFinished()
        if let ain {
            let n = Int(audioSeconds * 48000)
            var asbd = AudioStreamBasicDescription(mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
                                                   mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 2, mBitsPerChannel: 16, mReserved: 0)
            var fmt: CMAudioFormatDescription?
            CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &fmt)
            var bb: CMBlockBuffer?
            CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: n * 4, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: n * 4,
                                               flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &bb)
            CMBlockBufferFillDataBytes(with: 0, blockBuffer: bb!, offsetIntoDestination: 0, dataLength: n * 4)
            var sb: CMSampleBuffer?
            CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: bb!, formatDescription: fmt!, sampleCount: n, presentationTimeStamp: .zero, packetDescriptions: nil, sampleBufferOut: &sb)
            while !ain.isReadyForMoreMediaData { usleep(500) }
            ain.append(sb!); ain.markAsFinished()
        }
        let sem = DispatchSemaphore(value: 0)
        wr.finishWriting { sem.signal() }
        sem.wait()
        guard wr.status == .completed else { throw wr.error ?? NSError(domain: "TestClips", code: 2) }
    }
}
