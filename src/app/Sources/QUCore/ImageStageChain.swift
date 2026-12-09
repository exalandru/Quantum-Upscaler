import Foundation

// The stacked image stages as pure functions (M8b): sizes per stage, the chain token of a queue card, tile counts, the Mix hint, and the
// A / B side options of the viewer. The views only draw what these return.

public enum ImageStageChain {
    /// One stage card's place in the chain.
    public struct Step: Equatable, Sendable {
        /// Index in `ImageJobSettings.stages` (the card number is `index + 1`).
        public var index: Int
        /// 1-based position among the enabled stages (the engine's `stage` and `stage-<k>.tif`); nil when bypassed.
        public var position: Int?
        public var inWidth: Int, inHeight: Int
        /// The size after this stage (a bypassed stage keeps its input size).
        public var outWidth: Int, outHeight: Int
        public var enabled: Bool { position != nil }
        public var outSize: String { "\(outWidth)×\(outHeight)" }
    }

    /// Size per stage for a source (or region) of `width`×`height`: each enabled stage multiplies by its scale; bypassed ones pass the picture on.
    public static func steps(_ s: ImageJobSettings, width: Int, height: Int) -> [Step] {
        var w = width, h = height, pos = 0
        return s.stages.enumerated().map { i, st in
            let inW = w, inH = h
            var position: Int?
            if st.enabled { pos += 1; position = pos; w *= st.validScale; h *= st.validScale }
            return Step(index: i, position: position, inWidth: inW, inHeight: inH, outWidth: w, outHeight: h)
        }
    }

    public static func finalSize(_ s: ImageJobSettings, width: Int, height: Int) -> (width: Int, height: Int) {
        (width * s.totalScale, height * s.totalScale)
    }

    /// Index (in `stages`) of the enabled stage before `index`, nil for the first enabled one.
    public static func previousEnabled(_ s: ImageJobSettings, before index: Int) -> Int? {
        s.stages[..<min(index, s.stages.count)].lastIndex { $0.enabled }
    }

    /// `VOSR×4` / `SVR2×1 60%` (the percentage only below 100 and only when a stage runs before this one).
    public static func token(_ s: ImageJobSettings, at index: Int) -> String {
        guard let st = s.stage(at: index) else { return "" }
        var t = "\(st.model.shortName)×\(st.validScale)"
        if st.mix < 1, previousEnabled(s, before: index) != nil { t += " \(mixPercent(st.mix))%" }
        return t
    }

    /// One token per enabled stage, in order.
    public static func tokens(_ s: ImageJobSettings) -> [String] { s.enabledStages.map { token(s, at: $0.index) } }

    /// `VOSR×4 → SVR2×1 60%` (the one-line form: tooltip, notifications, CLI).
    public static func chainText(_ s: ImageJobSettings) -> String { tokens(s).joined(separator: " → ") }

    public static func mixPercent(_ mix: Double) -> Int { Int((mix * 100).rounded()) }

    /// The line under the Mix slider: `This stage only` at 100 %, else `60% of this stage over stage 1 (resized to 2048×2048)` (the resize part
    /// only when the stage changes the size). Mix does nothing on the first enabled stage.
    public static func mixHint(_ s: ImageJobSettings, at index: Int, width: Int, height: Int) -> String {
        guard let st = s.stage(at: index) else { return "" }
        guard let prev = previousEnabled(s, before: index) else { return "Nothing runs before this stage — Mix does not apply" }
        if st.mix >= 1 { return "This stage only" }
        var t = "\(mixPercent(st.mix))% of this stage over stage \(prev + 1)"
        let step = steps(s, width: width, height: height)[index]
        if step.inWidth != step.outWidth || step.inHeight != step.outHeight { t += " (resized to \(step.outSize))" }
        return t
    }

    /// Tiles per enabled stage as the engine will plan them (the progress total before `started` arrives); Hone counts its 320 px source tiles.
    public static func tileCounts(_ s: ImageJobSettings, width: Int, height: Int) -> [Int] {
        let st = steps(s, width: width, height: height)
        return s.enabledStages.map { e in
            let step = st[e.index]
            if e.stage.model == .hone { return max(1, Int((Double(step.inWidth) / 320).rounded(.up)) * Int((Double(step.inHeight) / 320).rounded(.up))) }
            return TileEstimate.count(model: e.stage.model, sourceWidth: step.inWidth, sourceHeight: step.inHeight, scale: e.stage.validScale, tileSize: e.stage.tileSize)
        }
    }

    /// The progress bar of a running job: one segment per enabled stage, each as its share of the WHOLE bar (the stage's tiles over all tiles, filled
    /// by the tiles done). `stage` is 1-based, `done` the tiles of that stage finished.
    public static func barSegments(stageTiles: [Int], stage: Int, done: Int) -> [Double] {
        let all = Double(max(1, stageTiles.reduce(0, +)))
        return stageTiles.enumerated().map { i, n in
            let share = Double(n) / all
            if i + 1 < stage { return share }
            if i + 1 == stage { return share * min(1, Double(done) / Double(max(1, n))) }
            return 0
        }
    }

    /// `VOSR ×4` (the A / B menus and the viewer labels).
    public static func shortLabel(_ st: ImageStageSettings) -> String { "\(st.model.shortName) ×\(st.validScale)" }

    /// `VOSR ×4 → SVR2 ×1 60%` (the Final label).
    public static func finalChain(_ s: ImageJobSettings) -> String {
        s.enabledStages.map { e in
            var t = shortLabel(e.stage)
            if e.stage.mix < 1, previousEnabled(s, before: e.index) != nil { t += " \(mixPercent(e.stage.mix))%" }
            return t
        }.joined(separator: " → ")
    }
}

// MARK: - A / B sides

/// What a viewer side shows. `source`; `previewStage(k)` the preview region after enabled stage k (k = 1 … n−1); `previewFinal` the preview region
/// after the last one; for a finished job `jobStage(id, k)` (kept stage file) and `job(id)` its Final output.
public enum ImageSide: Hashable, Sendable {
    case source
    case previewStage(Int)
    case previewFinal
    case jobStage(String, Int)
    case job(String)
}

public enum ImageSideSection: String, Sendable { case source = "", previewRegion = "Preview region", finishedJobs = "Finished jobs" }

public struct ImageSideOption: Equatable, Sendable {
    public var side: ImageSide
    public var section: ImageSideSection
    /// `Source`, `Stage 1 · VOSR ×4`, `Final · VOSR ×4 → SVR2 ×1`, `Job 14:02 · Final` (the menu item and the viewer label; the menu adds `A · ` / `B · `).
    public var label: String
    /// What the closed picker shows: the label, but `Final` alone for the preview's Final of a chain.
    public var title: String
    public var detail: String?
    public var colourHex: UInt32?

    init(side: ImageSide, section: ImageSideSection, label: String, title: String? = nil, detail: String?, colourHex: UInt32?) {
        self.side = side; self.section = section; self.label = label; self.title = title ?? label; self.detail = detail; self.colourHex = colourHex
    }
}

/// A finished job of the current image, as the side menu needs it.
public struct ImageSideJob: Equatable, Sendable {
    public var id: String
    /// `14:02`
    public var clock: String
    public var settings: ImageJobSettings
    /// The kept `stage-<k>.tif` files that exist (index 0 = stage 1).
    public var stageFiles: [URL]
    public var outputName: String
    public init(id: String, clock: String, settings: ImageJobSettings, stageFiles: [URL], outputName: String) {
        self.id = id; self.clock = clock; self.settings = settings; self.stageFiles = stageFiles; self.outputName = outputName
    }
}

/// The result of a preview-region render: every stage's picture (the last one is the Final), the seconds and the region that was rendered.
public enum ImagePreviewState: Equatable, Sendable {
    case idle
    /// A queue job holds the GPU: the preview waits for it.
    case paused
    /// Rendering stage `stage` of `stages` (1 / 1 for a single stage).
    case rendering(stage: Int, stages: Int)
    case ready(files: [URL], seconds: Double, region: ImageRegion)
    case failed(String)
    case notInstalled
}

public enum ImageSides {
    /// `Stage 2 · SVR2 ×1` for the k-th enabled stage.
    public static func stageLabel(_ s: ImageJobSettings, k: Int) -> String {
        let e = s.enabledStages
        guard k >= 1, k <= e.count else { return "Stage \(k)" }
        return "Stage \(k) · \(ImageStageChain.shortLabel(e[k - 1].stage))"
    }

    /// `Final · VOSR ×4 → SVR2 ×1 60%`.
    public static func finalLabel(_ s: ImageJobSettings) -> String { "Final · " + ImageStageChain.finalChain(s) }

    /// The A / B menu: Source, then the preview region (stage k for each enabled stage but the last, then Final; a single stage keeps
    /// `Preview`), then the finished jobs with their stage files and Final.
    public static func options(settings s: ImageJobSettings, jobs: [ImageSideJob]) -> [ImageSideOption] {
        let n = s.enabledStages.count
        func colour(_ k: Int) -> UInt32? { k >= 1 && k <= n ? s.enabledStages[k - 1].stage.model.colourHex : nil }
        var o = [ImageSideOption(side: .source, section: .source, label: "Source", detail: nil, colourHex: nil)]
        // Final (with the chain) as soon as there are several stage cards, bypassed or not (the v10 bypass state says `Final`); one card keeps `Preview`.
        if s.stages.count > 1 {
            if n > 1 { for k in 1..<n { o.append(ImageSideOption(side: .previewStage(k), section: .previewRegion, label: stageLabel(s, k: k), detail: nil, colourHex: colour(k))) } }
            o.append(ImageSideOption(side: .previewFinal, section: .previewRegion, label: finalLabel(s), title: "Final", detail: nil, colourHex: colour(n)))
        } else {
            o.append(ImageSideOption(side: .previewFinal, section: .previewRegion, label: "Preview · " + (s.enabledStages.first.map { ImageStageChain.shortLabel($0.stage) } ?? ""), detail: nil, colourHex: colour(1)))
        }
        for j in jobs {
            let js = j.settings, jn = js.enabledStages.count
            for (i, _) in j.stageFiles.enumerated() where i + 1 < jn {
                o.append(ImageSideOption(side: .jobStage(j.id, i + 1), section: .finishedJobs, label: "Job \(j.clock) · " + stageLabel(js, k: i + 1),
                                         detail: "kept with the job until it is removed", colourHex: js.enabledStages[i].stage.model.colourHex))
            }
            o.append(ImageSideOption(side: .job(j.id), section: .finishedJobs, label: "Job \(j.clock) · Final", detail: j.outputName,
                                     colourHex: js.enabledStages.last?.stage.model.colourHex))
        }
        return o
    }

    /// The picture of a side: nil = nothing rendered yet (the viewer falls back to the source).
    public static func url(for side: ImageSide, source: URL, preview: ImagePreviewState, job: (String) -> (output: URL?, stages: [URL])?) -> URL? {
        switch side {
        case .source: return source
        case .previewStage(let k):
            if case .ready(let files, _, _) = preview, k >= 1, k < files.count { return files[k - 1] }
            return nil
        case .previewFinal:
            if case .ready(let files, _, _) = preview { return files.last }
            return nil
        case .jobStage(let id, let k):
            guard let st = job(id)?.stages, k >= 1, k <= st.count else { return nil }
            return st[k - 1]
        case .job(let id): return job(id)?.output
        }
    }
}
