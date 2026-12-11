import XCTest
import QuantumModels
import QuantumStore
@testable import QUCore

private func obj(_ data: Data) throws -> NSDictionary { try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? NSDictionary) }
private func keys(_ v: some Encodable) throws -> Set<String> { Set(try obj(JobStore.encoder().encode(v)).allKeys.map { "\($0)" }) }
private func inst(_ ids: [String]) -> InstalledModels { InstalledModels(installed: Set(ids.map { ModelKey($0, .native) })) }

/// The image-model UI: the converted nets (anime, photo, DRCT RealWebPhoto), their choices, the request fields, the gating by the store, and
/// that every saved job / preset of the old shapes still reads and writes the same bytes.
final class NetModelsTests: XCTestCase {

    // MARK: saved jobs keep their shape

    func testSavedImageStagesKeepTheirKeysAndMeaning() throws {
        let base: Set<String> = ["model", "seedModel", "scale", "seedMode", "seed", "colourFix", "tileSize", "hone", "mix", "enabled"]
        XCTAssertEqual(try keys(ImageStageSettings(model: .vosr, scale: 4)), base)
        XCTAssertEqual(try keys(ImageStageSettings(model: .seedvr2, precision: .q8)), base.union(["precision"]))
        XCTAssertEqual(try keys(ImageStageSettings(model: .drct, scale: 4)), base, "Nomos2 DRCT writes no weights key")
        XCTAssertEqual(try keys(ImageStageSettings(model: .hone, scale: 4)), base, "compact Hone writes no net key")
        // A new choice is written only when it is not the old meaning, and only for its model.
        XCTAssertEqual(try keys(ImageStageSettings(model: .drct, drctWeights: .realWebPhoto)), base.union(["drctWeights"]))
        XCTAssertEqual(try keys(ImageStageSettings(model: .hone, honeNet: .fine)), base.union(["honeNet"]))
        XCTAssertEqual(try keys(ImageStageSettings(model: .cugan)), base.union(["cuganDenoise"]))
        XCTAssertEqual(try keys(ImageStageSettings(model: .vosr, honeNet: .fine, cuganDenoise: .level3)), base, "a choice of another model is not written")

        // Today's stored DRCT / Hone stages (no choice keys) decode to what they always meant and encode back identically.
        let old = """
        {"stages":[{"model":"drct","seedModel":"3b","scale":4,"seedMode":"auto","seed":0,"colourFix":true,"tileSize":0,
                    "hone":{"mode":"auto","scale":"2x","noise":0,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2,"stabilise":false},"mix":1,"enabled":true},
                   {"model":"hone","seedModel":"3b","scale":2,"seedMode":"auto","seed":0,"colourFix":true,"tileSize":0,
                    "hone":{"mode":"manual","scale":"2x","noise":0.3,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2,"stabilise":false},"mix":0.5,"enabled":true}],
         "format":"png","quality":0.9,"nameTemplate":"{name}_{model}_{scale}","folder":"nextToSource"}
        """.data(using: .utf8)!
        let s = try JobStore.decoder().decode(ImageJobSettings.self, from: old)
        XCTAssertEqual(s.stages[0].drctWeights, .nomos2); XCTAssertEqual(s.stages[1].honeNet, .compact)
        XCTAssertEqual(s.stages[0].requestedNeed, .drct); XCTAssertEqual(s.stages[1].requestedNeed, .hone)
        XCTAssertEqual(try obj(JobStore.encoder().encode(s)), try obj(old), "decode then encode gives the stored object")
        // The flat single-model shape of the first image jobs still reads as one stage.
        let flat = try JobStore.decoder().decode(ImageJobSettings.self, from: #"{"model":"drct","scale":4,"format":"png"}"#.data(using: .utf8)!)
        XCTAssertEqual(flat.stages.count, 1); XCTAssertEqual(flat.stages[0].drctWeights, .nomos2)
        // Every choice survives a round trip.
        let all = ImageJobSettings(stages: [ImageStageSettings(model: .hone, honeNet: .clean), ImageStageSettings(model: .community, community: .ani4Kv2),
                                           ImageStageSettings(model: .hfa2k, hfa2k: .compact), ImageStageSettings(model: .cugan, scale: 3, cuganDenoise: .level3),
                                           ImageStageSettings(model: .drct, drctWeights: .realWebPhoto)])
        XCTAssertEqual(try JobStore.decoder().decode(ImageJobSettings.self, from: JobStore.encoder().encode(all)), all)
    }

    func testSavedVideoJobsKeepTheirKeys() throws {
        let info = ShotInfo(width: 1920, height: 1080, fps: "24/1", frames: 48, duration: 2)
        let job = Job(shotPath: "/a/shot.mov", info: info, pipeline: [.seedvr2(), .hone()])
        let data = try JobStore.encoder().encode(job)
        for st in try XCTUnwrap(obj(data)["pipeline"] as? [NSDictionary]) {
            XCTAssertEqual(Set(st.allKeys.map { "\($0)" }), ["id", "kind", "enabled", "seedvr2", "hone"], "no anime key on an old stage")
        }
        let back = try JobStore.decoder().decode(Job.self, from: data)
        XCTAssertEqual(back, job); XCTAssertEqual(try obj(JobStore.encoder().encode(back)), try obj(data))
        // The anime stage is the only one that writes its key, and survives a round trip.
        let withAnime = Job(shotPath: "/a/shot.mov", info: info, pipeline: [.anime(.init(model: .community, community: .aniScale2, scale: .x2))])
        let d2 = try JobStore.encoder().encode(withAnime)
        XCTAssertEqual(try JobStore.decoder().decode(Job.self, from: d2), withAnime)
        XCTAssertEqual(Set((try XCTUnwrap(obj(d2)["pipeline"] as? [NSDictionary]))[0].allKeys.map { "\($0)" }), ["id", "kind", "enabled", "seedvr2", "hone", "anime"])
    }

    // MARK: the table

    func testNetTableIsConsistent() throws {
        XCTAssertEqual(NetCatalogue.all.count, 15 + 11)
        XCTAssertEqual(Set(NetCatalogue.all.map(\.id)).count, NetCatalogue.all.count, "ids are unique")
        XCTAssertEqual(NetCatalogue.all.filter { $0.licence.isNonCommercial }.map(\.id).sorted(),
                       CommunityModel.allCases.map(\.netID).sorted(), "the six community models are the non-commercial ones, nothing else is")
        XCTAssertEqual(NetCatalogue.spec("2x-animejanai-hd-v3-compact")?.licence, .nonCommercial("CC-BY-NC-SA-4.0"))
        XCTAssertEqual(NetCatalogue.spec("2x-ani4kv2-compact")?.licence, .nonCommercial("CC-BY-NC-4.0"))
        XCTAssertEqual(CommunityModel.videoModels.map(\.netID), ["2x-animejanai-hd-v3-compact", "2x-animejanai-hd-v3-ultracompact", "2x-aniscale-2-compact", "2x-ani4kv2-compact"],
                       "the ESRGAN-sized community models are stills only")
        // Every stage a user can build names a net of the table, and the engine family / scale match the checkpoint.
        for m in ImageModel.allCases {
            for sc in m.validScales {
                for d in CuganDenoise.allCases {
                    for h in HFA2kWeights.allCases {
                        for c in CommunityModel.allCases {
                            for w in DRCTWeights.allCases {
                                let st = ImageStageSettings(model: m, scale: sc, drctWeights: w, cuganDenoise: d, hfa2k: h, community: c)
                                if let id = st.netID { XCTAssertNotNil(NetCatalogue.spec(id), "\(m) ×\(sc) \(id)") }
                            }
                        }
                    }
                }
            }
        }
        // Real-CUGAN: the checkpoint of the scale; ×3 / ×4 have no level 1 or 2.
        XCTAssertEqual(ImageStageSettings(model: .cugan, scale: 2, cuganDenoise: .level1).netID, "realcugan-up2x-denoise1x")
        XCTAssertEqual(ImageStageSettings(model: .cugan, scale: 4, cuganDenoise: .off).netID, "realcugan-up4x-no-denoise")
        XCTAssertEqual(ImageStageSettings(model: .cugan, scale: 3, cuganDenoise: .level2).netID, "realcugan-up3x-denoise3x", "level 2 has no ×3 file: the nearest one")
        XCTAssertEqual(CuganDenoise.available(forScale: 2).count, 5); XCTAssertEqual(CuganDenoise.available(forScale: 4), [.conservative, .off, .level3])
    }

    @MainActor func testRequirementsHaveOneRowPerCatalogueId() throws {
        let r = ModelSource.bundledRequirements()
        let ids = r.models.map(\.modelId)
        XCTAssertEqual(Set(ids).count, ids.count, "no id twice")
        for m in NetCatalogue.modelIds { XCTAssertEqual(ids.filter { $0 == m }.count, 1, m) }
        XCTAssertFalse(ids.contains { $0.hasPrefix("realcugan-") || $0 == "2xhfa2kcompact" }, "no per-file rows")
        let byId = Dictionary(uniqueKeysWithValues: r.models.map { ($0.modelId, $0) })
        XCTAssertTrue(NetCatalogue.modelIds.allSatisfy { byId[$0]?.optional == true && byId[$0]?.defaultVariant == .native && byId[$0]?.group == nil })
        for n in NetCatalogue.all where n.licence.isNonCommercial { XCTAssertEqual(byId[n.modelId]?.section, "Anime · community", n.id) }
        // The published ids (catalogue sequence 23): files per id.
        XCTAssertEqual(NetCatalogue.specs(inModel: "real-cugan").count, 11)
        XCTAssertEqual(NetCatalogue.specs(inModel: "hfa2k").map(\.path), ["model/2xHFA2kCompact.safetensors", "model/4xHFA2k.safetensors"])
        XCTAssertEqual(NetCatalogue.specs(inModel: "animejanai-hd-v3").map(\.path), ["model/2x-AnimeJaNai-HD-V3-Compact.safetensors", "model/2x-AnimeJaNai-HD-V3-UltraCompact.safetensors"])
        XCTAssertEqual(NetCatalogue.spec("realcugan-up3x-denoise3x")?.path, "model/up3x-denoise3x.safetensors")
        XCTAssertEqual(NetCatalogue.spec("realcugan-up2x-no-denoise")?.path, "model/up2x-no-denoise.safetensors")
        XCTAssertEqual(Set(NetCatalogue.all.filter { $0.id.hasPrefix("realcugan") }.map(\.path)).count, 11)
        XCTAssertEqual(NetCatalogue.spec("2x-ani4kv2-compact")?.modelId, "ani4kv2-compact")
        XCTAssertEqual(ImageStageSettings(model: .community, community: .animeSharp).requestedNeed.modelIds, ["animesharp-4x"])
        XCTAssertEqual(ImageStageSettings(model: .hfa2k, hfa2k: .compact).modelIds, ["hfa2k"])
    }

    // MARK: menu, tags, scales, presets

    func testMenuSectionsFollowTheMockup() {
        XCTAssertEqual(ImageModel.menuSections.map { $0.group.rawValue }, ["Generative", "Photo", "Anime", "Anime · community", "Finishing"])
        XCTAssertEqual(ImageModel.menuSections.map { $0.models.map(\.menuName) }, [
            ["SeedVR2", "VOSR 2.0"], ["DRCT-L", "DAT-2", "HAT-L", "SwinIR-L", "Real-ESRGAN x4plus"],
            ["Real-CUGAN", "Anime Video v3", "HFA2k", "Real-ESRGAN anime 6B"], ["Community anime"], ["Hone Image"]])
        XCTAssertEqual(Set(ImageModel.menuOrder), Set(ImageModel.allCases))
        XCTAssertEqual(ImageModel.cugan.validScales, [2, 3, 4]); XCTAssertEqual(ImageModel.hfa2k.validScales, [2, 4])
        XCTAssertEqual(ImageUIRules.scaleOptions(for: .hone).filter { !$0.enabled }.map(\.scale), [3])
        XCTAssertEqual(ImageUIRules.scaleOptions(for: .drct).filter { !$0.enabled }.map(\.scale), [1, 3])
    }

    func testTagsDenoiseAndScaleRules() {
        func texts(_ s: ImageStageSettings) -> [String] { ImageUIRules.tags(for: s).map(\.text) }
        XCTAssertEqual(texts(ImageStageSettings(model: .community)), ["Deterministic", "Non-commercial licence", "Images and video"])
        XCTAssertEqual(ImageUIRules.tags(for: ImageStageSettings(model: .community)).map(\.style), [.live, .nonCommercial, .plain])
        XCTAssertEqual(texts(ImageStageSettings(model: .community, community: .animeSharp)), ["Deterministic", "Non-commercial licence", "Images only"])
        XCTAssertEqual(texts(ImageStageSettings(model: .cugan)), ["Deterministic", "Images and video"])
        XCTAssertEqual(texts(ImageStageSettings(model: .hfa2k, hfa2k: .full)), ["Deterministic", "Images only"])
        XCTAssertEqual(texts(ImageStageSettings(model: .hfa2k, hfa2k: .compact)), ["Deterministic", "Images and video"])
        XCTAssertEqual(texts(ImageStageSettings(model: .anime6b)), ["Deterministic", "Images only"])
        XCTAssertEqual(texts(ImageStageSettings(model: .dat)), ["Deterministic"])
        XCTAssertEqual(texts(ImageStageSettings(model: .vosr)), ["Generative — may alter faces"])
        // Changing the scale keeps a Real-CUGAN level its checkpoints have.
        var st = ImageStageSettings(model: .cugan, scale: 2, cuganDenoise: .level1)
        st = ImageUIRules.setting(scale: 4, on: st); XCTAssertEqual(st.cuganDenoise, .level3); XCTAssertEqual(st.scale, 4)
        XCTAssertEqual(ImageUIRules.setting(scale: 1, on: st).scale, 4, "a scale the model lacks is ignored")
        XCTAssertEqual(ImageUIRules.denoiseOptions(scale: 3).filter { !$0.enabled }.map(\.level), [.level1, .level2])
        XCTAssertEqual(ImageUIRules.denoiseOptions(scale: 2).filter { !$0.enabled }.count, 0)
        // Hone: Noise is only for the compact network.
        XCTAssertEqual(HoneNet.allCases.filter(\.usesNoise), [.compact])
    }

    func testPresetsAreTheMockupsFive() {
        let p = ImagePresets.builtIns
        XCTAssertEqual(p.map(\.name), ["Fast (Hone Compact)", "Balanced (Hone Fine)", "Detail (SeedVR2 7B → VOSR 35%)", "Anime clean (Real-CUGAN)", "Anime painted (HFA2k)"])
        XCTAssertEqual(p[0].settings.stages.map { [$0.model, $0.honeNet == .compact ? .hone : .vosr] }, [[.hone, .hone]])
        XCTAssertEqual(p[1].settings.stages[0].honeNet, .fine); XCTAssertEqual(p[1].settings.stages[0].requestedNeed, .net("drct-l-realwebphoto-v4"))
        XCTAssertEqual(p[2].settings.stages.map(\.model), [.seedvr2, .vosr]); XCTAssertEqual(p[2].settings.stages[0].seedModel, .b7)
        XCTAssertEqual(p[2].settings.stages.map(\.scale), [2, 1]); XCTAssertEqual(p[2].settings.stages[1].mix, 0.35)
        XCTAssertEqual(p[3].settings.stages[0].netID, "realcugan-up2x-conservative")
        XCTAssertEqual(p[4].settings.stages[0].netID, "2xhfa2kcompact"); XCTAssertEqual(p[4].settings.stages[0].scale, 2)
        // Every built-in ends at x2 overall (the product of its stage scales).
        XCTAssertTrue(p.allSatisfy { $0.settings.stages.filter(\.enabled).map(\.scale).reduce(1, *) == 2 }, "every built-in preset ends at x2")
        XCTAssertTrue(p.allSatisfy { $0.builtIn && $0.settings.format == .png })
    }

    // MARK: request fields

    private func request(_ s: ImageStageSettings, weights: ImageEngineRequest.Weights) throws -> NSDictionary {
        let settings = ImageJobSettings(stages: [s])
        let r = ImageEngineRequest.make(settings: settings, input: URL(fileURLWithPath: "/in.png"), output: URL(fileURLWithPath: "/out.png"), seeds: [0], region: nil, weights: [weights])
        return try XCTUnwrap(obj(try r.encoded())["stages"] as? [NSDictionary])[0]
    }

    func testRequestFieldsOfTheConvertedNets() throws {
        let w = ImageEngineRequest.Weights(model: "/w/model.safetensors")
        func stage(_ d: NSDictionary) -> [String: Any] { d as! [String: Any] }
        // Real-CUGAN ×2 denoise 1: anime / cugan / netScale 2, scale = the output factor.
        var d = stage(try request(ImageStageSettings(model: .cugan, scale: 2, cuganDenoise: .level1), weights: w))
        XCTAssertEqual(d["model"] as? String, "anime"); XCTAssertEqual(d["scale"] as? Int, 2)
        XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "cugan", "netScale": 2])
        XCTAssertEqual(d["weights"] as? NSDictionary, ["model": "/w/model.safetensors"]); XCTAssertEqual((d["tile"] as? NSDictionary)?["size"] as? Int, 0)
        XCTAssertNil(d["seed"]); XCTAssertNil(d["colourFix"]); XCTAssertNil(d["photo"]); XCTAssertNil(d["hone"])
        // HFA2k Full is RRDB x4, Compact is compact x2; the community card sends the chosen model's family and scale; x4plus is the rrdb family.
        d = stage(try request(ImageStageSettings(model: .hfa2k, scale: 4, hfa2k: .full), weights: w)); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "rrdb", "netScale": 4])
        d = stage(try request(ImageStageSettings(model: .hfa2k, scale: 2, hfa2k: .compact), weights: w)); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "compact", "netScale": 2])
        d = stage(try request(ImageStageSettings(model: .community, scale: 4, community: .animeSharp), weights: w)); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "rrdb", "netScale": 4])
        d = stage(try request(ImageStageSettings(model: .community, scale: 2, community: .aniScale2), weights: w)); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "compact", "netScale": 2])
        d = stage(try request(ImageStageSettings(model: .x4plus, scale: 4), weights: w)); XCTAssertEqual(d["model"] as? String, "anime"); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "rrdb", "netScale": 4])
        d = stage(try request(ImageStageSettings(model: .animeVideo, scale: 2), weights: w)); XCTAssertEqual(d["anime"] as? NSDictionary, ["family": "compact", "netScale": 4])
        // DAT / HAT / SwinIR: model photo with the family (img-port's contract, not yet committed in the engine).
        for (m, f) in [(ImageModel.dat, "dat"), (.hat, "hat"), (.swinir, "swinir")] {
            d = stage(try request(ImageStageSettings(model: m, scale: 4), weights: w))
            XCTAssertEqual(d["model"] as? String, "photo"); XCTAssertEqual(d["photo"] as? NSDictionary, ["family": f, "netScale": 4]); XCTAssertNil(d["anime"])
        }
        // DRCT-L keeps `drct` whatever the weights file; Hone: no net key on compact (the request is the old one), "drct" with `model` only on Fine / Clean.
        d = stage(try request(ImageStageSettings(model: .drct, scale: 4, drctWeights: .realWebPhoto), weights: w)); XCTAssertEqual(d["model"] as? String, "drct")
        let honeW = ImageEngineRequest.Weights(model: "/w/g", wdn: "/w/wdn")
        d = stage(try request(ImageStageSettings(model: .hone, scale: 4, honeNet: .compact), weights: honeW))
        XCTAssertNil((d["hone"] as? NSDictionary)?["net"]); XCTAssertEqual(d["weights"] as? NSDictionary, ["model": "/w/g", "wdn": "/w/wdn"]); XCTAssertNil(d["tile"])
        d = stage(try request(ImageStageSettings(model: .hone, scale: 4, honeNet: .fine), weights: w))
        XCTAssertEqual((d["hone"] as? NSDictionary)?["net"] as? String, "drct"); XCTAssertEqual(d["weights"] as? NSDictionary, ["model": "/w/model.safetensors"])
        XCTAssertEqual((d["hone"] as? NSDictionary)?["mode"] as? String, "auto")
    }

    // MARK: gating by the store

    func testPendingModelsAreNotInstalledUntilTheStoreHasThem() throws {
        let none = InstalledModels()
        for m: ImageModel in [.dat, .hat, .swinir, .cugan, .community, .animeVideo, .hfa2k, .anime6b, .x4plus] {
            let s = ImageStageSettings(model: m, scale: 2)
            XCTAssertFalse(ImageUIRules.isInstalled(s, installed: none), "\(m)")
            let msg = try XCTUnwrap(ImageUIRules.notInstalledMessage(s, installed: none))
            XCTAssertTrue(msg.contains("is not installed."), msg)
        }
        XCTAssertEqual(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .dat), installed: none), "DAT-2 RealWebPhoto v4 is not installed.")
        XCTAssertEqual(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .drct), installed: none), "DRCT-L Nomos2 is not installed.")
        XCTAssertEqual(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .hone, honeNet: .fine), installed: none), "DRCT-L RealWebPhoto is not installed.",
                       "Hone Fine needs the RealWebPhoto weights, not the Hone pair")
        XCTAssertTrue(ImageUIRules.isInstalled(ImageStageSettings(model: .cugan, scale: 3, cuganDenoise: .level3), installed: inst(["real-cugan"])))
        XCTAssertTrue(ImageUIRules.isInstalled(ImageStageSettings(model: .cugan, scale: 2), installed: inst(["real-cugan"])), "one install holds all 11 checkpoints")
        XCTAssertFalse(ImageUIRules.isInstalled(ImageStageSettings(model: .cugan, scale: 2), installed: inst(["hfa2k"])), "another model")
        // A job is installed when every enabled stage is; a bypassed one does not count.
        var job = ImageJobSettings(stages: [ImageStageSettings(model: .dat), ImageStageSettings(model: .hone, enabled: false, honeNet: .fine)])
        XCTAssertFalse(ImageUIRules.isInstalled(job, installed: inst(["realesr-general-x4v3", "realesr-general-wdn-x4v3"])))
        job.stages[0].enabled = false; job.stages[1].enabled = true
        XCTAssertTrue(ImageUIRules.isInstalled(job, installed: inst(["drct-l-realwebphoto-v4"])))
    }

    func testNewStagesStartOnWeightsThatRun() {
        let nomos = inst([StoreModels.drct]), web = inst([DRCTWeights.realWebPhotoID]), both = inst([StoreModels.drct, DRCTWeights.realWebPhotoID])
        XCTAssertEqual(ImageStageSettings.added(.drct, installed: nomos).drctWeights, .nomos2, "only Nomos2 there: the stage that runs today")
        XCTAssertEqual(ImageStageSettings.added(.drct, installed: web).drctWeights, .realWebPhoto)
        XCTAssertEqual(ImageStageSettings.added(.drct, installed: both).drctWeights, .realWebPhoto, "the mockup's default when it can run")
        XCTAssertEqual(ImageStageSettings.added(.drct, installed: InstalledModels()).drctWeights, .realWebPhoto, "nothing there: the mockup's default, the card says to install it")
        XCTAssertEqual(ImageStageSettings.added(.hone, installed: both).honeNet, .fine)
        XCTAssertEqual(ImageStageSettings.added(.hone, installed: nomos).honeNet, .compact, "Fine is only the default once its weights are installed")
        XCTAssertEqual(ImageStageSettings.added(.cugan).scale, 2); XCTAssertEqual(ImageStageSettings.added(.vosr).scale, 1)
        XCTAssertEqual(ImageUIRules.switching(ImageStageSettings(model: .vosr, scale: 1), to: .hone, installed: both).honeNet, .fine)
        XCTAssertEqual(ImageUIRules.switching(ImageStageSettings(model: .vosr, scale: 1), to: .cugan).scale, 4, "a scale the model lacks falls back to ×4")
    }

    @MainActor func testPublishedNetsInstallAndResolveTheFileInsideTheModel() async throws {
        let env = try await TestStoreEnv.make(nets: ["real-cugan", "hfa2k", "dat2-realwebphoto-v4", "drct-l-realwebphoto-v4"]); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        let cugan = ImageStageSettings(model: .cugan, scale: 2, cuganDenoise: .level1)
        XCTAssertFalse(ImageUIRules.isInstalled(cugan, installed: env.source.installed))
        XCTAssertNotNil(env.source.installed.bytes(of: cugan.requestedNeed), "published: the catalogue gives the size the yellow message shows")
        try await env.source.install(cugan.requestedNeed)           // one install per catalogue id: all 11 checkpoints
        for sc in [2, 3, 4] { XCTAssertTrue(ImageUIRules.isInstalled(ImageStageSettings(model: .cugan, scale: sc, cuganDenoise: .level3), installed: env.source.installed), "×\(sc)") }
        try await env.source.install(.net("dat2-realwebphoto-v4")); try await env.source.install(.net("drct-l-realwebphoto-v4"))
        let fine = ImageStageSettings(model: .hone, scale: 4, honeNet: .fine)
        let job = ImageJobSettings(stages: [ImageStageSettings(model: .dat, scale: 4), cugan, ImageStageSettings(model: .cugan, scale: 4, cuganDenoise: .off), fine])
        let needs = try job.needs(installed: env.source.installed)
        let lease = try await env.source.acquire(needs)
        let w = try lease.imageWeights(for: job, needs: needs, textPos: URL(fileURLWithPath: "/tp"))
        XCTAssertEqual(w.count, 4)
        let paths = try w.map { try XCTUnwrap($0.model) }
        for p in paths { XCTAssertTrue(FileManager.default.fileExists(atPath: p), "a store blob") }
        XCTAssertEqual(Set(paths).count, 4, "each checkpoint resolves to its own file in the model")
        XCTAssertNotEqual(paths[1], paths[2], "two files of the same catalogue model")
        let d1 = try Data(contentsOf: URL(fileURLWithPath: paths[1])), d2 = try Data(contentsOf: URL(fileURLWithPath: paths[2]))
        XCTAssertEqual(d1, TestStoreEnv.data("net-realcugan-up2x-denoise1x")); XCTAssertEqual(d2, TestStoreEnv.data("net-realcugan-up4x-no-denoise"))
        await lease.release()
        // HFA2k: not installed until its model is; the two weights are two files of one model.
        XCTAssertFalse(ImageUIRules.isInstalled(ImageStageSettings(model: .hfa2k, hfa2k: .full), installed: env.source.installed))
        try await env.source.install(.net("4xhfa2k"))
        XCTAssertTrue(ImageUIRules.isInstalled(ImageStageSettings(model: .hfa2k, hfa2k: .compact), installed: env.source.installed))
    }

    /// Non-commercial models are `click-through`: the install stops at the licence step of the Models controller (the sheet shows it) and
    /// goes on only after `acceptLicense`; permissive ones install without it.
    @MainActor func testNonCommercialModelAsksForItsLicenceBeforeTheInstall() async throws {
        let env = try await TestStoreEnv.make(nets: ["animesharp-4x", "real-cugan"]); defer { env.cleanUp() }
        await env.source.refreshCatalogue()
        try await env.source.install(.net("realcugan-up2x-conservative"))
        XCTAssertNil(env.source.models.licenseRequest, "MIT: no step")
        let sharp = ImageStageSettings(model: .community, scale: 4, community: .animeSharp)
        XCTAssertTrue(ImageUIRules.isNonCommercial(sharp))
        XCTAssertTrue(try XCTUnwrap(ImageUIRules.notInstalledMessage(sharp, installed: env.source.installed)).contains("non-commercial licence is shown before the download"))
        do { try await env.source.install(sharp.requestedNeed); XCTFail("must stop at the licence") }
        catch ModelSourceError.licenseNotAccepted { }
        let req = try XCTUnwrap(env.source.models.licenseRequest, "the Models sheet shows this request")
        XCTAssertEqual(req.modelId, "animesharp-4x")
        XCTAssertFalse(ImageUIRules.isInstalled(sharp, installed: env.source.installed), "nothing was downloaded")
        XCTAssertNil(env.source.models.activities["animesharp-4x"].flatMap { if case .downloading = $0 { true } else { nil } })
        env.source.models.declineLicense()
        XCTAssertFalse(ImageUIRules.isInstalled(sharp, installed: env.source.installed))
        // Ask again, accept: the install runs.
        do { try await env.source.install(sharp.requestedNeed) } catch ModelSourceError.licenseNotAccepted { }
        env.source.models.acceptLicense()
        await env.source.models.waitForInstall()
        await env.source.reload()
        XCTAssertTrue(ImageUIRules.isInstalled(sharp, installed: env.source.installed))
        // Once accepted for this licence id, another model under it does not ask again.
        XCTAssertNil(env.source.models.licenseRequest)
    }

    // MARK: video

    func testVideoAnimeStage() throws {
        // Real-CUGAN picks the checkpoint that reaches the target: 1080p → UHD ×2, 720p ×3, 480p ×4 (the stage resizes the rest).
        let p = AnimeVideoParams(model: .cugan, cuganDenoise: .level1, scale: .uhd)
        XCTAssertEqual(p.netID(input: Size(1920, 1080)), "realcugan-up2x-denoise1x")
        XCTAssertEqual(p.netID(input: Size(1280, 720)), "realcugan-up3x-denoise3x", "level 1 has no ×3 file")
        XCTAssertEqual(p.netID(input: Size(854, 480)), "realcugan-up4x-denoise3x")
        XCTAssertEqual(AnimeVideoParams(model: .animeVideo).netID(input: nil), "realesr-animevideov3")
        XCTAssertEqual(AnimeVideoParams(model: .hfa2k).netID(input: nil), "2xhfa2kcompact", "video offers HFA2k Compact only")
        XCTAssertEqual(AnimeVideoParams(model: .community, community: .animeSharp).netID(input: nil), "2x-animejanai-hd-v3-compact", "a stills-only community model falls back to a compact one")
        XCTAssertEqual(AnimeVideoParams.models, [.cugan, .animeVideo, .hfa2k, .community])
        XCTAssertTrue(AnimeVideoParams.models.allSatisfy { ImageModel.menuOrder.contains($0) })
        // Engine params: family and the target as WxH; weights are added by the queue from the lease.
        let st = Stage.anime(p)
        let e = st.engineParams(input: Size(1920, 1080))
        XCTAssertEqual(e["family"] as? String, "cugan"); XCTAssertEqual(e["scale"] as? String, "3840x2160"); XCTAssertEqual(Set(e.keys), ["family", "scale"])
        let params = QueueController.animeParams(st, input: Size(1920, 1080), weights: URL(fileURLWithPath: "/w/model.safetensors"))
        XCTAssertEqual(params["weights"] as? String, "/w/model.safetensors")
        XCTAssertEqual(Stage.anime(AnimeVideoParams(model: .community, community: .aniScale2, scale: .x2)).engineParams(input: Size(1280, 720))["scale"] as? String, "2560x1440")
        // Size, summary, name token, store need, licence.
        XCTAssertEqual(Resolution.output(of: st, input: Size(1920, 1080)), Size(3840, 2160))
        XCTAssertEqual(ChainSummary.text([st]), "CUGAN 4K only")
        XCTAssertEqual(OutputNaming.chain([st]), "CUGAN4K"); XCTAssertEqual(OutputNaming.chain([.anime(.init(model: .animeVideo, scale: .x2))]), "AVv3x2")
        XCTAssertEqual(ModelNeed.of(st), .net("realcugan-up2x-denoise1x"), "a Hone-style UHD target without an input size counts as ×2")
        XCTAssertTrue(AnimeVideoParams(model: .community).isNonCommercial); XCTAssertFalse(p.isNonCommercial)
        XCTAssertEqual(ProgressParser.stageFraction(kind: .anime, phase: "enhance", done: 1, total: 2), 0.485, accuracy: 1e-9)
        XCTAssertGreaterThan(Estimate.stage(st, input: Size(1920, 1080), frames: 24).seconds, 0)
        XCTAssertNil(RuntimeSelection.refusal(of: st, input: Size(1920, 1080)))
    }
}
