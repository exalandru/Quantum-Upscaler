import Foundation
import Imaging
import SeedVR2MLX

/// `ImageRunning` conformance over the B1c `SeedVR2ImageRunner` (brief B1d §2): converts the
/// protocol `EngineRequest` into a `SeedVR2ImageRequest`, reports warm/cold components for the
/// `loading` events, and plans output geometry from the source image.
///
/// Thread confinement: the server calls every method from its single worker thread; the class is
/// `@unchecked Sendable` on that basis (the underlying runner is not Sendable).
public final class SeedVR2ImageServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = SeedVR2ImageRunner()
    public init() {}

    public var isLoaded: Bool { runner.isLoaded }

    public func componentsToLoad(for r: EngineRequest) -> [String] {
        var out: [String] = []
        if !runner.isVAELoaded { out.append("vae") }
        if !runner.isDiTLoaded { out.append("dit") }
        return out
    }

    public func plan(_ r: EngineRequest) throws -> RunPlanInfo {
        let decoded = try ImageFile.read(URL(fileURLWithPath: r.input))
        let (w, h) = try r.outputSize(sourceWidth: decoded.width, sourceHeight: decoded.height)
        let tiles = try r.tilePlan(sourceWidth: decoded.width, sourceHeight: decoded.height)
        return RunPlanInfo(width: w, height: h, tiles: tiles.count)
    }

    public func run(_ r: EngineRequest, cancel: CancelToken,
                    progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> RunResult {
        let seedRequest = r.seedVR2Request(inputURL: URL(fileURLWithPath: r.input),
                                           outputURL: URL(fileURLWithPath: r.output))
        return try runner.run(seedRequest, cancel: cancel) { p in try progress(p) }
    }

    public func unload() { runner.unload() }
}