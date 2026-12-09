import Foundation
import Imaging
import SeedVR2MLX

/// `ImageRunning` conformance over the B1c `SeedVR2ImageRunner` (brief B1d §2): converts a stage's `ModelRequest` into a
/// `SeedVR2ImageRequest` and reports warm/cold components for the `loading` events.
///
/// Thread confinement: the server calls every method from its single worker thread; the class is
/// `@unchecked Sendable` on that basis (the underlying runner is not Sendable).
public final class SeedVR2ImageServerRunner: ImageRunning, @unchecked Sendable {
    public let runner = SeedVR2ImageRunner()
    public init() {}

    public var isLoaded: Bool { runner.isLoaded }

    public func componentsToLoad(for r: ModelRequest) -> [String] {
        var out: [String] = []
        if !runner.isVAELoaded { out.append("vae") }
        if !runner.isDiTLoaded { out.append("dit") }
        return out
    }

    public func render(_ r: ModelRequest, input: StageImage, cancel: CancelToken,
                       progress: @escaping @Sendable (RunProgress) throws -> Void) throws -> StageRender {
        let seedRequest = r.seedVR2Request(inputURL: URL(fileURLWithPath: r.input),
                                           outputURL: URL(fileURLWithPath: r.output))
        return try runner.render(seedRequest, input: input, cancel: cancel) { p in try progress(p) }
    }

    public func unload() { runner.unload() }
}
