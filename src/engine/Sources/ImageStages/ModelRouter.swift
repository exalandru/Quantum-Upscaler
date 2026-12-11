import Foundation
import Imaging
import SeedVR2MLX

/// `ImageRunning` for DRCT.
public final class DRCTServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = DRCTImageRunner()
    public init() {}
    public var isLoaded: Bool { runner.isLoaded }
    public func componentsToLoad(for r: ModelRequest) -> [String] { runner.isLoaded ? [] : ["model"] }
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try runner.render(r, input: input, cancel: cancel, progress: progress)
    }
    public func unload() { runner.unload() }
}

/// `ImageRunning` for VOSR.
public final class VOSRServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = VOSRImageRunner()
    public init() {}
    public var isLoaded: Bool { runner.isLoaded }
    public func componentsToLoad(for r: ModelRequest) -> [String] { runner.isLoaded ? [] : ["dit", "vae", "dino"] }
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try runner.render(r, input: input, cancel: cancel, progress: progress)
    }
    public func unload() { runner.unload() }
}

/// `ImageRunning` for Hone (still picture).
public final class HoneServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = HoneImageRunner()
    public init() {}
    public var isLoaded: Bool { runner.isLoaded }
    public func componentsToLoad(for r: ModelRequest) -> [String] {
        runner.isLoaded ? [] : (r.hone?.net == "drct" ? ["model"] : ["model", "wdn"])
    }
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try runner.render(r, input: input, cancel: cancel, progress: progress)
    }
    public func unload() { runner.unload() }
}

/// `ImageRunning` for the dedicated anime upscalers (still picture).
public final class AnimeServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = AnimeImageRunner()
    public init() {}
    public var isLoaded: Bool { runner.isLoaded }
    public func componentsToLoad(for r: ModelRequest) -> [String] { runner.isLoaded ? [] : ["model"] }
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try runner.render(r, input: input, cancel: cancel, progress: progress)
    }
    public func unload() { runner.unload() }
}

/// `ImageRunning` for the photo transformer upscalers (still picture).
public final class PhotoServerRunner: ImageRunning, @unchecked Sendable {
    public let runner: PhotoImageRunner
    public init(runner: PhotoImageRunner = PhotoImageRunner()) { self.runner = runner }
    public var isLoaded: Bool { runner.isLoaded }
    public func componentsToLoad(for r: ModelRequest) -> [String] { runner.isLoaded ? [] : ["model"] }
    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        try runner.render(r, input: input, cancel: cancel, progress: progress)
    }
    public func unload() { runner.unload() }
}

/// Dispatches by `request.model` and keeps ONE model resident: before a run on model X every other
/// runner is unloaded (brief B1e §4). Called from the server's worker thread only.
public final class ModelRouter: ImageRunning, @unchecked Sendable {
    public let runners: [String: ImageRunning]
    /// Models unloaded by the router because another model was requested (for tests/logs).
    public private(set) var switchLog: [String] = []

    public init(runners: [String: ImageRunning]) { self.runners = runners }

    public convenience init() {
        self.init(runners: ["seedvr2": SeedVR2ImageServerRunner(),
                            "drct": DRCTServerRunner(),
                            "vosr": VOSRServerRunner(),
                            "hone": HoneServerRunner(),
                            "anime": AnimeServerRunner(),
                            "photo": PhotoServerRunner()])
    }

    public var isLoaded: Bool { runners.values.contains { $0.isLoaded } }

    private func runner(for r: ModelRequest) throws -> ImageRunning {
        guard let x = runners[r.model] else { throw EngineError("no runner for model '\(r.model)'") }
        return x
    }

    public func componentsToLoad(for r: ModelRequest) -> [String] {
        (try? runner(for: r))?.componentsToLoad(for: r) ?? []
    }

    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        let target = try runner(for: r)
        for (name, other) in runners.sorted(by: { $0.key < $1.key }) where name != r.model && other.isLoaded {
            other.unload()
            switchLog.append("\(name)->\(r.model)")
        }
        return try target.render(r, input: input, cancel: cancel, progress: progress)
    }

    public func unload() { for r in runners.values { r.unload() } }
}
