import Foundation

/// The store lease of the models the warm preview server has loaded. Lease lifetime = loaded lifetime: the lease taken for a
/// preview render is handed over here once the server ran it, and is released when the server stops (requested, idle, died),
/// when another model replaces it, or when the app removes the model (`PreviewRenderer.releaseWarm`). Without this the
/// per-render lease ended with the render while the server kept the weights open, and another app's garbage collection
/// could delete blobs the server still reads.
public final class WarmModelHold: @unchecked Sendable {
    private let lock = NSLock()
    private var lease: JobLease?
    private var modelIds: Set<String> = []
    private var generation = 0
    private var releasing: Task<Void, Never>?

    public init() {}

    /// Bumped every time the server stops. A render reads it before it uses the server and passes it to `adopt`: a stop in
    /// between means the weights are gone and the lease must not be kept.
    public var epoch: Int { lock.withLock { generation } }
    /// Number of models under the warm lease.
    public var heldCount: Int { lock.withLock { lease?.heldCount ?? 0 } }
    public var isHolding: Bool { lock.withLock { lease != nil } }

    /// True when the warm lease covers any of `ids`.
    public func holds(anyOf ids: [String]) -> Bool { lock.withLock { lease != nil && !modelIds.isDisjoint(with: ids) } }

    /// Keeps `new` as the warm lease and releases the previous one (the server switched). When the server stopped since
    /// `epoch` was read, `new` is released instead. Returns whether the hold kept it.
    @discardableResult
    public func adopt(_ new: JobLease, modelIds ids: [String], epoch seen: Int) async -> Bool {
        let (kept, old): (Bool, JobLease?) = lock.withLock {
            guard seen == generation else { return (false, nil) }
            let old = lease
            lease = new; modelIds = Set(ids)
            return (true, old)
        }
        if kept { await old?.release() } else { await new.release() }
        return kept
    }

    /// The server stopped: the lease is released in the background. Called from `MLXServer.onStop` (any thread).
    public func serverStopped() {
        let taken = takeAll()
        let previous = lock.withLock { releasing }
        let task = Task { await previous?.value; await taken?.release() }
        lock.withLock { releasing = task }
    }

    /// Releases the warm lease and returns when it is released (also waits for a release `serverStopped` started).
    public func releaseAll() async {
        let pending = lock.withLock { releasing }
        await pending?.value
        await takeAll()?.release()
    }

    private func takeAll() -> JobLease? {
        lock.withLock {
            generation += 1
            let l = lease; lease = nil; modelIds = []
            return l
        }
    }
}
