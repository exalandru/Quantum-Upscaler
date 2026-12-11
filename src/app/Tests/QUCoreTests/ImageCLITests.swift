import XCTest
@testable import QUCore

/// `qu-cli image` takes its model list, help and accepted ids from `ImageCLI`, which is derived from the app's image model menu.
/// These tests pin that the CLI list is the app's list (the same models, in the menu's order, in the menu's sections) and that every
/// id it lists resolves to a stage of that model.
final class ImageCLITests: XCTestCase {
    /// The app's image model list: the menu, flattened (the order the model menu shows).
    private var appModels: [ImageModel] { ImageModel.menuSections.flatMap(\.models) }

    func testCLIListIsTheAppsImageModelList() {
        // One ImageModel per CLI id, in the app's menu order, no model missing or extra.
        var cliModels: [ImageModel] = []
        for e in ImageCLI.entries where !cliModels.contains(e.model) { cliModels.append(e.model) }
        XCTAssertEqual(cliModels, appModels)
        XCTAssertEqual(cliModels, ImageModel.menuOrder)
        XCTAssertEqual(Set(cliModels), Set(ImageModel.allCases))
    }

    func testEveryAppModelIsNamedInTheCLI() {
        // The CLI's id for a model is its raw value (the name saved jobs use), except SeedVR2 which has its three variants.
        for m in appModels where m != .seedvr2 {
            XCTAssertEqual(ImageCLI.entries.filter { $0.model == m }.map(\.key), [m.rawValue], "\(m)")
        }
        XCTAssertEqual(ImageCLI.entries.filter { $0.model == .seedvr2 }.map(\.key), ["3b", "7b", "7b_sharp"])
    }

    func testEveryIdResolvesToItsModelAndSettings() {
        for e in ImageCLI.entries {
            let s = ImageCLI.settings(for: e.key)
            XCTAssertNotNil(s, e.key)
            XCTAssertEqual(s?.stages.first?.model, e.model, e.key)
            XCTAssertEqual(s?.stages.first?.seedModel, e.seedModel ?? .b3, e.key)
            XCTAssertTrue(s?.stages.first?.model.validScales.contains(s!.stages[0].scale) ?? false, e.key)
        }
    }

    func testNewModelsAreAccepted() {
        // The models the list used to lack: the photo transformers, the anime nets, the community card, Hone's clean-source path.
        for key in ["dat", "hat", "swinir", "x4plus", "cugan", "animeVideo", "hfa2k", "anime6b", "community", "hone", "vosr", "drct"] {
            XCTAssertEqual(ImageCLI.settings(for: key)?.stages.first?.model.rawValue, key, key)
        }
        XCTAssertNil(ImageCLI.settings(for: "nope"))
    }

    func testSeedVR2AliasAndModelOverride() {
        XCTAssertEqual(ImageCLI.settings(for: "seedvr2", seedModel: .b7)?.stages.first?.seedModel, .b7)
        XCTAssertEqual(ImageCLI.settings(for: "seedvr2")?.stages.first?.seedModel, .b3)
        // A named variant ignores --model, as before.
        XCTAssertEqual(ImageCLI.settings(for: "7b_sharp", seedModel: .b3)?.stages.first?.seedModel, .b7sharp)
    }

    func testListingShowsEveryModelOnce() {
        let text = ImageCLI.listing.joined(separator: "\n")
        for m in appModels {
            XCTAssertTrue(text.contains(m.menuName) || m == .seedvr2, "\(m) missing from listing")
        }
        XCTAssertEqual(ImageCLI.listing.filter { $0.hasPrefix("  ") }.count, ImageCLI.entries.count)
        XCTAssertEqual(ImageCLI.keyUsage.split(separator: "|").count, ImageCLI.entries.count)
    }
}
