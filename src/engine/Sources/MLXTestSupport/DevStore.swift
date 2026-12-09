import Foundation

/// Read-only access to the development model store (QuantumKit's store layout; normative spec:
/// QuantumPortal/docs/specs/model-store-format.md). The root is `$QP_STORE_ROOT`, else
/// `$QUANTUM_DEV_DATA/QuantumStore` — the same default the Upscaler app uses (ModelSource.standard).
///
/// A model is *installed* when `installs.json` lists it (`installed[]`: modelId, variant, release) and its
/// manifest `manifests/<modelId>/<variant>/<release>.json` is on disk. The manifest names every file by its
/// logical path and sha256 (`components.<name>.files[]` and the top-level `files`); the blob of sha256 `s`
/// lives at `blobs/sha256/<s[0..2]>/<s>`. A file whose blob is missing is reported as not there.
public enum DevStore {
    public static var root: URL {
        if let r = ProcessInfo.processInfo.environment["QP_STORE_ROOT"], !r.isEmpty {
            return URL(fileURLWithPath: r, isDirectory: true)
        }
        return URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QuantumStore", isDirectory: true)
    }

    // MARK: installs

    struct Installed: Decodable { let modelId: String; let variant: String; let release: Int }
    struct Installs: Decodable { let installed: [Installed] }

    /// The highest release of (modelId, variant) that `installs.json` lists and whose manifest exists, or nil.
    static func installedRelease(modelId: String, variant: String) -> Int? {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("installs.json")),
              let j = try? JSONDecoder().decode(Installs.self, from: data) else { return nil }
        return j.installed
            .filter { $0.modelId == modelId && $0.variant == variant }
            .map(\.release)
            .filter { FileManager.default.fileExists(atPath: manifest(modelId: modelId, variant: variant, release: $0).path) }
            .max()
    }

    static func manifest(modelId: String, variant: String, release: Int) -> URL {
        root.appendingPathComponent("manifests")
            .appendingPathComponent(modelId)
            .appendingPathComponent(variant)
            .appendingPathComponent("\(release).json")
    }

    // MARK: files

    /// Every logical path of the installed (modelId, variant) whose blob exists on disk: the component files
    /// (`components.<name>.files[].path`) and the top-level files (licence texts). Empty when not installed.
    public static func files(modelId: String, variant: String) -> [String: URL] {
        guard let release = installedRelease(modelId: modelId, variant: variant),
              let data = try? Data(contentsOf: manifest(modelId: modelId, variant: variant, release: release)),
              let m = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return [:] }
        var out: [String: URL] = [:]
        func add(_ path: Any?, _ sha: Any?) {
            guard let p = path as? String, let s = sha as? String, !s.isEmpty else { return }
            let blob = root.appendingPathComponent("blobs/sha256")
                .appendingPathComponent(String(s.prefix(2)))
                .appendingPathComponent(s)
            if FileManager.default.fileExists(atPath: blob.path) { out[p] = blob }
        }
        if let components = m["components"] as? [String: Any] {
            for (_, component) in components {
                guard let files = (component as? [String: Any])?["files"] as? [[String: Any]] else { continue }
                for f in files { add(f["path"], f["sha256"]) }
            }
        }
        if let files = m["files"] as? [String: Any] {
            for (path, entry) in files { add(path, (entry as? [String: Any])?["sha256"]) }
        }
        return out
    }

    /// The blob of one logical file of the installed (modelId, variant); nil when the model is not installed
    /// or its blob is missing.
    public static func file(modelId: String, variant: String, logicalPath: String) -> URL? {
        files(modelId: modelId, variant: variant)[logicalPath]
    }
}