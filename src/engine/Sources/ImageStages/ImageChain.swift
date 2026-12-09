import CoreGraphics
import Foundation
import MLX
import Imaging
import QUStages
import SeedVR2MLX

/// The chain executor: one request = one source picture through 1 ... 4 stages. The ONE place that runs a request, used by
/// `qu-engine image --run` and `image --serve` alike (both go through `EngineServer.execute`).
///
/// Stage k reads stage k-1's output (kept in memory as 16-bit RGB), is mixed with it when `mix` < 1, and `out_k` is what the next
/// stage reads and what `keepStages/stage-<k>.tif` holds. The final picture is written exactly as a single-stage request was.
public enum ImageChain {
    /// The decoded source and the chain's geometry, computed BEFORE the run so `started` can be emitted first.
    public struct Prepared: @unchecked Sendable {
        public let plan: EngineRequest.ChainPlan
        let decoded: DecodedImage
    }

    public struct Result: Sendable {
        public var width: Int
        public var height: Int
        public var seconds: Double
        /// Max over the stages.
        public var peakGB: Double
        /// One entry per stage: the seed of a seedvr2 / vosr stage, nil for drct and hone.
        public var seeds: [UInt64?]
        /// `stage-<k>.tif` paths, k = 1 ... n-1 (empty without `keepStages`).
        public var stageOutputs: [String]
        /// Per stage: the Hone auto values of the stage's whole input, nil for other models.
        public var stageEstimates: [[String: Double]?]
        /// The first Hone stage's estimates.
        public var estimates: [String: Double]? { stageEstimates.compactMap { $0 }.first }
    }

    /// Reads the source and plans the chain. Throws for an unreadable input (`io`) or a region that is empty after clamping.
    public static func prepare(_ r: EngineRequest) throws -> Prepared {
        let decoded = try ImageFile.read(URL(fileURLWithPath: r.input))
        return Prepared(plan: try r.plan(sourceWidth: decoded.width, sourceHeight: decoded.height), decoded: decoded)
    }

    /// `stage-<k>.tif` (k is 1-based) in `dir`.
    static func stageFile(_ dir: String, _ k: Int) -> String { (dir as NSString).appendingPathComponent("stage-\(k).tif") }

    /// `mix * stage + (1 - mix) * resize(previous -> stage size)` on the encoded 0...1 values (the resize is the video Hone stage's).
    static func mixed(previous: StageImage, stage: StageImage, mix: Double) -> StageImage {
        func unit(_ i: StageImage) -> MLXArray {
            let a = i.rgb48.withUnsafeBytes { MLXArray($0.bindMemory(to: UInt16.self), [i.height, i.width, 3]) }
            return a.asType(.float32) / 65535.0
        }
        var prev = unit(previous)
        if (previous.width, previous.height) != (stage.width, stage.height) {
            prev = HoneFrame.resizeToTarget(prev, width: previous.width, height: previous.height, tw: stage.width, th: stage.height)
        }
        let m = Float(mix)
        let out = unit(stage) * m + prev * (1 - m)
        return StageImage(width: stage.width, height: stage.height, rgb48: MediaIO.rgb48Data(out))
    }

    /// Runs the chain and writes `output` (atomically). On cancel or error no `output` / `.part` is left and the `stage-<k>.tif`
    /// files this run wrote are removed; the intermediates live in memory only.
    public static func run(_ r: EngineRequest, prepared: Prepared, runner: ImageRunning, cancel: CancelToken,
                           onLoading: (_ stage: Int, _ what: String) -> Void,
                           onProgress: @escaping @Sendable (_ stage: Int, RunProgress) throws -> Void) throws -> Result {
        let started = Date()
        var written: [String] = []
        do {
            var current = StageImage(width: prepared.decoded.width, height: prepared.decoded.height, rgb48: prepared.decoded.rgb48)
            var peak = 0.0
            var estimates: [[String: Double]?] = []
            for k in r.stages.indices {
                try cancel.check()
                let stage = r.stages[k]
                let m = r.modelRequest(forStage: k)
                for what in runner.componentsToLoad(for: m) { onLoading(k + 1, what) }
                let rendered = try runner.render(m, input: current, cancel: cancel) { p in try onProgress(k + 1, p) }
                let expected = prepared.plan.stages[k]
                guard (rendered.image.width, rendered.image.height) == (expected.width, expected.height) else {
                    throw EngineError("stage \(k + 1) (\(stage.model)) produced \(rendered.image.width)x\(rendered.image.height), expected \(expected.width)x\(expected.height)")
                }
                peak = max(peak, rendered.peakGB)
                estimates.append(rendered.estimates)
                try cancel.check()
                current = k > 0 && stage.resolvedMix < 1
                    ? mixed(previous: current, stage: rendered.image, mix: stage.resolvedMix) : rendered.image
                if k < r.stages.count - 1, let dir = r.keepStages {
                    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
                    let file = stageFile(dir, k + 1)
                    try ImageFile.write(rgb48: current.rgb48, width: current.width, height: current.height,
                                        colorSpace: prepared.decoded.colorSpace, format: .tiff16, to: URL(fileURLWithPath: file))
                    written.append(file)
                }
            }
            try cancel.check()
            try ImageFile.write(rgb48: current.rgb48, width: current.width, height: current.height,
                                colorSpace: prepared.decoded.colorSpace, format: r.imageFormat, to: URL(fileURLWithPath: r.output))
            return Result(width: current.width, height: current.height, seconds: Date().timeIntervalSince(started), peakGB: peak,
                          seeds: r.stages.map { $0.reportedSeed }, stageOutputs: written, stageEstimates: estimates)
        } catch {
            for f in written { try? FileManager.default.removeItem(atPath: f) }
            throw error
        }
    }
}
