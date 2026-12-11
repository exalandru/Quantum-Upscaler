import Foundation

/// A named set of image job settings: five built-ins that are never stored, plus user presets in `Paths.imagePresetsDir`.
public struct ImagePreset: Codable, Equatable, Identifiable, Sendable {
    public var name: String
    public var settings: ImageJobSettings
    /// True for the shipped presets: never written to disk, cannot be deleted.
    public var builtIn: Bool
    public var id: String { name }

    public init(name: String, settings: ImageJobSettings, builtIn: Bool = false) { self.name = name; self.settings = settings; self.builtIn = builtIn }

    private enum CodingKeys: String, CodingKey { case name, settings }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decode(String.self, forKey: .name)
        settings = try c.decode(ImageJobSettings.self, forKey: .settings)
        builtIn = false      // files on disk are always user presets
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name); try c.encode(settings, forKey: .settings)
    }
}

public enum ImagePresetError: Error, Equatable, LocalizedError {
    case builtInNotDeletable(String)
    case notFound(String)
    public var errorDescription: String? {
        switch self {
        case .builtInNotDeletable(let n): "The built-in preset “\(n)” cannot be deleted"
        case .notFound(let n): "No preset named “\(n)”"
        }
    }
}

public enum ImagePresets {
    /// The five built-ins, every one ending at ×2 overall: Fast = Hone Compact ×2, Balanced = Hone Fine ×2, Detail = SeedVR2 7B ×2 → VOSR ×1 at Mix 35 %,
    /// Anime clean = Real-CUGAN ×2 (Conservative), Anime painted = HFA2k Compact ×2 (the x2 weights; Full is x4-native).
    public static let builtIns: [ImagePreset] = [
        ImagePreset(name: "Fast (Hone Compact)", settings: ImageJobSettings(stages: [ImageStageSettings(model: .hone, scale: 2, honeNet: .compact)], format: .png), builtIn: true),
        ImagePreset(name: "Balanced (Hone Fine)", settings: ImageJobSettings(stages: [ImageStageSettings(model: .hone, scale: 2, honeNet: .fine)], format: .png), builtIn: true),
        ImagePreset(name: "Detail (SeedVR2 7B → VOSR 35%)", settings: ImageJobSettings(stages: [
            ImageStageSettings(model: .seedvr2, seedModel: .b7, precision: .q8, scale: 2),
            ImageStageSettings(model: .vosr, scale: 1, mix: 0.35),
        ], format: .png), builtIn: true),
        ImagePreset(name: "Anime clean (Real-CUGAN)", settings: ImageJobSettings(stages: [ImageStageSettings(model: .cugan, scale: 2, cuganDenoise: .conservative)], format: .png), builtIn: true),
        ImagePreset(name: "Anime painted (HFA2k)", settings: ImageJobSettings(stages: [ImageStageSettings(model: .hfa2k, scale: 2, hfa2k: .compact)], format: .png), builtIn: true),
    ]
    static var builtInNames: Set<String> { Set(builtIns.map(\.name)) }

    /// Built-ins first, then the user presets (sorted by name; corrupt files skipped).
    public static func all(userDir dir: URL) -> [ImagePreset] { builtIns + loadUser(from: dir) }

    static func loadUser(from dir: URL) -> [ImagePreset] {
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "json" }
            .compactMap { url in (try? Data(contentsOf: url)).flatMap { try? JobStore.decoder().decode(ImagePreset.self, from: $0) } }
            .sorted { $0.name < $1.name }
    }

    public static func saveUser(_ preset: ImagePreset, to dir: URL) throws {
        guard !builtInNames.contains(preset.name) else { throw ImagePresetError.builtInNotDeletable(preset.name) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JobStore.atomicWrite(JobStore.encoder().encode(preset), to: dir.appendingPathComponent(preset.name.replacingOccurrences(of: "/", with: "-") + ".json"))
    }

    static func delete(_ name: String, from dir: URL) throws {
        guard !builtInNames.contains(name) else { throw ImagePresetError.builtInNotDeletable(name) }
        let url = dir.appendingPathComponent(name.replacingOccurrences(of: "/", with: "-") + ".json")
        guard FileManager.default.fileExists(atPath: url.path) else { throw ImagePresetError.notFound(name) }
        try FileManager.default.removeItem(at: url)
    }
}
