import Foundation

// The `qu-cli image` model names. Derived from the app's own image model menu (`ImageModel.menuOrder`, the sections of `menuSections`):
// the CLI list, its help text and the ids it accepts all come from here, so a model added to the app is added to the CLI with no second list.

public enum ImageCLI {
    /// One id `qu-cli image` accepts. SeedVR2 has one entry per variant (3b, 7b, 7b_sharp: `SeedModel` raw values); every other model
    /// is one entry named by its `ImageModel` raw value (the same name saved jobs store).
    public struct Entry: Equatable, Sendable {
        public let key: String
        public let model: ImageModel
        public let seedModel: SeedModel?
    }

    /// Every id, in the app's menu order (SeedVR2's variants in `SeedModel.allCases` order).
    public static var entries: [Entry] {
        ImageModel.menuOrder.flatMap { m -> [Entry] in
            m == .seedvr2
                ? SeedModel.allCases.map { Entry(key: $0.rawValue, model: .seedvr2, seedModel: $0) }
                : [Entry(key: m.rawValue, model: m, seedModel: nil)]
        }
    }

    /// The ids, joined for usage lines: `3b|7b|7b_sharp|vosr|...`.
    public static var keyUsage: String { entries.map(\.key).joined(separator: "|") }

    /// The model `key` names (the `seedvr2` alias resolves to `seedModel`, default 3b), or nil for an unknown id.
    public static func resolve(_ key: String, seedModel: SeedModel? = nil) -> (model: ImageModel, seedModel: SeedModel?)? {
        if key == "seedvr2" { return (.seedvr2, seedModel ?? .b3) }
        guard let e = entries.first(where: { $0.key == key }) else { return nil }
        return (e.model, e.seedModel)
    }

    /// Stage settings for `key` with the CLI's defaults: scale x4 for VOSR and DRCT-L (their native scale), x2 otherwise; the
    /// model's own default weights (Community: AnimeJaNai compact, HFA2k full, DRCT Nomos2, the Hone compact network).
    public static func settings(for key: String, seedModel: SeedModel? = nil) -> ImageJobSettings? {
        guard let r = resolve(key, seedModel: seedModel) else { return nil }
        let scale = r.model == .vosr || r.model == .drct ? 4 : 2
        return ImageJobSettings(model: r.model, seedModel: r.seedModel ?? .b3, scale: scale)
    }

    /// The model list as printed by `qu-cli image models`: one section per app menu group, one line per id.
    public static var listing: [String] {
        var lines: [String] = []
        for section in ImageModel.menuSections where !section.models.isEmpty {
            lines.append(section.group.rawValue)
            for m in section.models {
                for e in entries where e.model == m {
                    let scales = m.validScales.map { "x\($0)" }.joined(separator: " ")
                    let name = m == .seedvr2 ? "SeedVR2 \(e.seedModel?.label ?? "")" : m.menuName
                    lines.append("  " + e.key.padding(toLength: 12, withPad: " ", startingAt: 0) + " " + name + " (" + scales + ") - " + m.subtitle)
                }
            }
        }
        return lines
    }
}
