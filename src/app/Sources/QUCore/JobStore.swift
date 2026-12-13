import Foundation

/// Jobs live in `<jobsDir>/<id>/job.json`; the folder is the source of truth for the queue.
public final class JobStore: @unchecked Sendable {
    public let root: URL
    public init(root: URL) { self.root = root; try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true) }

    public static func encoder() -> JSONEncoder {
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys]; return e
    }
    public static func decoder() -> JSONDecoder { JSONDecoder() }

    public func dir(_ id: String) -> URL { root.appendingPathComponent(id) }
    public func jobFile(_ id: String) -> URL { dir(id).appendingPathComponent("job.json") }

    /// Atomic write: temp file in the same folder, then rename over job.json.
    public func save(_ job: Job) throws {
        try FileManager.default.createDirectory(at: dir(job.id), withIntermediateDirectories: true)
        try Self.atomicWrite(try Self.encoder().encode(job), to: jobFile(job.id))
    }

    public static func atomicWrite(_ data: Data, to url: URL) throws {
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString.prefix(6)).tmp")
        try data.write(to: tmp)
        if rename(tmp.path, url.path) != 0 {
            let err = errno
            try? FileManager.default.removeItem(at: tmp)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err), userInfo: [NSLocalizedDescriptionKey: "rename failed: \(String(cString: strerror(err)))"])
        }
    }

    public func load(_ id: String) throws -> Job { try Self.decoder().decode(Job.self, from: Data(contentsOf: jobFile(id))) }

    /// What `loadAllReport` found: the readable jobs, and the ids of folders that hold a `job.json` this version cannot read.
    public struct LoadReport: Sendable {
        public var jobs: [Job]
        public var unreadable: [String]
    }

    /// All jobs on disk; a job that was `running` when the app died comes back as `ready` (resumes at its first unfinished step).
    /// Each job is decoded on its own: one that this version cannot read (an unknown stage kind or model, a field of the wrong shape, a
    /// truncated file) is reported by id and its folder is never touched. A job whose chain holds a stage this version does not know is
    /// unreadable as a whole, so a chain is never run with a stage silently removed. A folder without a `job.json` is not a job.
    public func loadAllReport() -> LoadReport {
        let ids = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        var out: [Job] = [], unreadable: [String] = []
        for id in ids.sorted() where !id.hasPrefix(".") {
            guard FileManager.default.fileExists(atPath: jobFile(id).path) else { continue }
            guard var job = try? load(id) else { unreadable.append(id); continue }
            if job.state == .running { job.state = .ready }
            out.append(job)
        }
        return LoadReport(jobs: out.sorted { ($0.order, $0.createdAt) < ($1.order, $1.createdAt) }, unreadable: unreadable)
    }

    public func loadAll() -> [Job] { loadAllReport().jobs }

    public func delete(_ id: String) { try? FileManager.default.removeItem(at: dir(id)) }
}
