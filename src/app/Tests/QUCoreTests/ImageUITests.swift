import XCTest
import QuantumModels
import QuantumStore
@testable import QUCore

// M6b: the decisions of the image-mode window that live in QUCore (scales per model, the model switch, the preview region,
// the strip's multi-selection, open / drop routing).
final class ImageUITests: XCTestCase {
    func testScaleOptionsPerModel() {
        XCTAssertEqual(ImageUIRules.scaleOptions(for: .seedvr2).map(\.scale), [1, 2, 3, 4])
        XCTAssertEqual(ImageUIRules.scaleOptions(for: .vosr).map(\.scale), [1, 2, 4])
        let drct = ImageUIRules.scaleOptions(for: .drct)
        XCTAssertEqual(drct.map(\.scale), [1, 2, 3, 4])
        XCTAssertEqual(drct.map(\.enabled), [false, true, false, true])
        XCTAssertNotNil(drct[0].help); XCTAssertNil(drct[1].help)
        let hone = ImageUIRules.scaleOptions(for: .hone)
        XCTAssertEqual(hone.map(\.enabled), [true, true, false, true])
        XCTAssertNotNil(hone[2].help)
        // every enabled button is a scale the engine request accepts
        for m in ImageModel.allCases { for o in ImageUIRules.scaleOptions(for: m) where o.enabled { XCTAssertTrue(m.validScales.contains(o.scale)) } }
    }

    func testSwitchingModelKeepsAValidScale() {
        let s = ImageStageSettings(model: .seedvr2, scale: 3)
        XCTAssertEqual(ImageUIRules.switching(s, to: .vosr).scale, 4)
        XCTAssertEqual(ImageUIRules.switching(s, to: .drct).scale, 4)
        XCTAssertEqual(ImageUIRules.switching(ImageStageSettings(model: .vosr, scale: 2), to: .hone).scale, 2)
        XCTAssertEqual(ImageUIRules.switching(ImageStageSettings(model: .vosr, scale: 4), to: .seedvr2).precision, .q8)
        XCTAssertEqual(ImageStageChain.chainText(ImageJobSettings(model: .hone, scale: 4)), "Hone×4")
        XCTAssertEqual(ImageStageChain.chainText(ImageJobSettings(model: .seedvr2, scale: 2)), "SVR2×2")
        XCTAssertEqual(ImageUIRules.installName(ImageStageSettings(model: .seedvr2, seedModel: .b7sharp)), "SeedVR2 7B sharp")
    }

    func testModelLook() {
        XCTAssertEqual(ImageModel.menuOrder, [.seedvr2, .vosr, .drct, .dat, .hat, .swinir, .x4plus, .cugan, .animeVideo, .hfa2k, .anime6b, .community, .hone])
        XCTAssertEqual(ImageModel.hone.colourHex, 0x5eb8ff)
        XCTAssertEqual(ImageModel.hone.subtitle, "Clean upscale — denoise, details, sharpen, grain")
        XCTAssertTrue(ImageModel.vosr.isGenerative); XCTAssertFalse(ImageModel.drct.isGenerative); XCTAssertFalse(ImageModel.hone.isGenerative)
    }

    func testNotInstalledWithAnEmptyStore() {
        let empty = InstalledModels()
        for m in ImageModel.allCases { XCTAssertFalse(ImageUIRules.isInstalled(ImageStageSettings(model: m), installed: empty)) }
        let vosr = InstalledModels(installed: [ModelKey(StoreModels.vosr, .native)])
        XCTAssertTrue(ImageUIRules.isInstalled(ImageStageSettings(model: .vosr), installed: vosr))
        XCTAssertFalse(ImageUIRules.isInstalled(ImageStageSettings(model: .drct), installed: vosr))
    }

    func testNotInstalledMessage() {
        let key = ModelKey(StoreModels.vosr, .native)
        let inst = InstalledModels(installed: [], catalogueBytes: [key: 3_490_000_000])
        XCTAssertEqual(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .vosr), installed: inst), "VOSR 2.0 is not installed (3.49 GB from the model store).")
        XCTAssertEqual(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .drct), installed: InstalledModels()), "DRCT-L Nomos2 is not installed.")
        XCTAssertNil(ImageUIRules.notInstalledMessage(ImageStageSettings(model: .vosr), installed: InstalledModels(installed: [key])))
        XCTAssertEqual(ImageUIRules.requestedNeed(ImageStageSettings(model: .seedvr2, seedModel: .b7)), .seedvr2(.b7, .q8))
    }

    func testPreviewRegion() {
        // Fit: 512×512 centred, clamped inside the picture
        var r = ImageUIRules.previewRegion(sourceWidth: 640, sourceHeight: 640, centerX: 0.5, centerY: 0.5, zoom: nil, viewportWidth: 714, viewportHeight: 574)
        XCTAssertEqual(r, ImageRegion(x: 64, y: 64, w: 512, h: 512))
        r = ImageUIRules.previewRegion(sourceWidth: 640, sourceHeight: 640, centerX: 0, centerY: 1, zoom: nil, viewportWidth: 714, viewportHeight: 574)
        XCTAssertEqual(r, ImageRegion(x: 0, y: 128, w: 512, h: 512))
        // small picture: the region is the whole picture
        r = ImageUIRules.previewRegion(sourceWidth: 200, sourceHeight: 100, centerX: 0.9, centerY: 0.9, zoom: nil, viewportWidth: 714, viewportHeight: 574)
        XCTAssertEqual(r, ImageRegion(x: 0, y: 0, w: 200, h: 100))
        // 200 %: inside 80 % of what the stage shows (714 × 0.8 / 2 = 285, 574 × 0.8 / 2 = 229)
        r = ImageUIRules.previewRegion(sourceWidth: 4000, sourceHeight: 3000, centerX: 0.5, centerY: 0.5, zoom: 2, viewportWidth: 714, viewportHeight: 574)
        XCTAssertEqual(r.w, 285); XCTAssertEqual(r.h, 229)
        XCTAssertEqual(r.x, 2000 - 142); XCTAssertEqual(r.y, 1500 - 114)
        XCTAssertEqual(r, r.clampedForPreview(sourceWidth: 4000, sourceHeight: 3000))
    }

    func testHalfScaleAndApprox() {
        let e = ImageOutputEstimate(sourceWidth: 5120, sourceHeight: 2880, scale: 4, format: .png)
        XCTAssertTrue(e.isLarge)
        XCTAssertEqual(ImageUIRules.halfScaleSize(e, scale: 4).width, 10240)
        XCTAssertEqual(ImageUIRules.approx(40), "~40 s"); XCTAssertEqual(ImageUIRules.approx(0.2), "~1 s"); XCTAssertEqual(ImageUIRules.approx(1500), "~25 min")
    }

    func testStripSelection() {
        var s = ImageSelection()
        s.select("a", extend: false)
        XCTAssertEqual(s.ids, ["a"]); XCTAssertEqual(s.current, "a")
        s.select("b", extend: true); s.select("c", extend: true)
        XCTAssertEqual(s.ids, ["a", "b", "c"]); XCTAssertEqual(s.current, "c")
        s.select("b", extend: true)                       // toggles b off, b becomes current
        XCTAssertEqual(s.ids, ["a", "c"]); XCTAssertEqual(s.current, "b")
        s.select("a", extend: false)
        XCTAssertEqual(s.ids, ["a"])
        s.select("a", extend: true)                       // never an empty selection
        XCTAssertEqual(s.ids, ["a"])
        s.select("b", extend: true)
        s.remove("b", fallback: "a")                      // the current one closes: back to the last selected
        XCTAssertEqual(s.ids, ["a"]); XCTAssertEqual(s.current, "a")
        s.remove("a", fallback: nil)
        XCTAssertTrue(s.ids.isEmpty); XCTAssertNil(s.current)
    }

    func testFileRouting() {
        let u = { (n: String) in URL(fileURLWithPath: "/tmp/\(n)") }
        XCTAssertEqual(FileRouting.kind(of: u("a.MOV")), .video)
        XCTAssertEqual(FileRouting.kind(of: u("a.mp4")), .video)
        XCTAssertEqual(FileRouting.kind(of: u("a.png")), .image)
        XCTAssertEqual(FileRouting.kind(of: u("a.JP2")), .image)
        XCTAssertEqual(FileRouting.kind(of: u("a.j2k")), .image)
        XCTAssertNil(FileRouting.kind(of: u("a.txt")))
        let r = FileRouting.route([u("x.txt"), u("p.jpg"), u("v.mov"), u("q.heic")])
        XCTAssertEqual(r.images.map(\.lastPathComponent), ["p.jpg", "q.heic"])
        XCTAssertEqual(r.videos.map(\.lastPathComponent), ["v.mov"])
        XCTAssertEqual(r.ignored.map(\.lastPathComponent), ["x.txt"])
        XCTAssertEqual(r.firstKind, .image)                // the first openable file decides the mode
        XCTAssertEqual(FileRouting.route([u("v.mov"), u("p.jpg")]).firstKind, .video)
        XCTAssertNil(FileRouting.route([u("x.txt")]).firstKind)
        XCTAssertEqual(FileRouting.toast(videos: 2, images: 0, videoTabs: 5, imagesOpen: 6), "2 videos opened in Video — Image keeps its 6 images")
        XCTAssertEqual(FileRouting.toast(videos: 1, images: 0), "1 video opened in Video")
        XCTAssertEqual(FileRouting.toast(videos: 0, images: 1, videoTabs: 3, imagesOpen: 1), "1 image opened in Image — Video keeps its 3 tabs")
        XCTAssertEqual(FileRouting.toast(videos: 1, images: 3), "1 video opened in Video · 3 images opened in Image")
        XCTAssertNil(FileRouting.toast(videos: 0, images: 0))
    }

    func testClampedCenterCentresASmallPictureAndKeepsALargeOneInside() {
        // 600 px at 200 % = 1200 pt in a 574 pt box: the centre stays within 574/2/1200 of each edge.
        XCTAssertEqual(ImageUIRules.clampedCenter(0.1, sourcePixels: 600, zoom: 2, boxPoints: 574), 287.0 / 1200, accuracy: 1e-9)
        XCTAssertEqual(ImageUIRules.clampedCenter(0.95, sourcePixels: 600, zoom: 2, boxPoints: 574), 1 - 287.0 / 1200, accuracy: 1e-9)
        XCTAssertEqual(ImageUIRules.clampedCenter(0.4, sourcePixels: 600, zoom: 2, boxPoints: 574), 0.4, accuracy: 1e-9)
        // 250 px at 200 % = 500 pt in a 574 pt box: centred, whatever the navigator says (the bug: empty space above the picture).
        XCTAssertEqual(ImageUIRules.clampedCenter(0.2, sourcePixels: 250, zoom: 2, boxPoints: 574), 0.5)
        XCTAssertEqual(ImageUIRules.clampedCenter(0.2, sourcePixels: 250, zoom: nil, boxPoints: 574), 0.5)
    }

    func testPreviewRegionFollowsTheShownCentreWhenZoomed() {
        // 2000×300 at 200 %: 600 pt tall in a 574 pt box, so a centre at the top edge is shown as 287/600.
        let r = ImageUIRules.previewRegion(sourceWidth: 2000, sourceHeight: 300, centerX: 0.5, centerY: 0, zoom: 2, viewportWidth: 714, viewportHeight: 574)
        let shownY = Int(287.0 / 600 * 300)
        XCTAssertEqual(r.y, max(0, shownY - r.h / 2))
    }
}
