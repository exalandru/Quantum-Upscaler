import SwiftUI
import AppKit
import QUCore
import QuantumModels

struct InspectorView: View {
    @Bindable var app: AppModel
    var q: QueueController { app.queue }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.s2) {
                    if let tab = app.tab { content(tab) }
                    else { Hint(text: "Open a video to edit its settings.") }
                }
                .padding(Theme.s3)
            }
            footer
        }
        .background(Theme.panel)
    }

    @ViewBuilder func content(_ job: DocTab) -> some View {
        presetRow(job)
        let src = Size(job.info.width, job.info.height)
        HStack(spacing: 8) {
            Tag(text: "Source"); Tag(text: src.label, mono: true)
            Text("\(fpsText(job.info)) fps").font(Theme.fontXS()).foregroundStyle(Theme.faint)
        }
        .padding(.leading, 22).overlay(Rectangle().fill(Theme.line).frame(width: 1, height: 18).padding(.trailing, 4), alignment: .leading)
        let chain = Resolution.chain(source: src, stages: job.pipeline)
        VStack(spacing: Theme.s2) {
            ForEach(Array(job.pipeline.enumerated()), id: \.element.id) { i, st in
                StageCard(app: app, job: job, index: i, stage: st)
                resChip(chain[i], stage: st)
            }
        }
        addStage(job)
        outputBox(job).padding(.top, 6)
    }

    func fpsText(_ i: ShotInfo) -> String { let f = i.fpsValue; return f == f.rounded() ? "\(Int(f))" : String(format: "%.2f", f) }

    // MARK: preset row
    func presetRow(_ job: DocTab) -> some View {
        let src = Size(job.info.width, job.info.height)
        let entries = PresetPlanner.catalog(for: src)
        let match = Presets.matching(job.pipeline, in: app.presets(for: src), source: src)
        return HStack(spacing: Theme.s2) {
            SelectMenu(title: "Preset · " + (match?.name ?? "Custom"), width: nil) {
                ForEach(PresetTarget.all, id: \.shortSide) { t in
                    Section(t.heading) {
                        ForEach(entries.filter { $0.target == t }) { e in
                            Button(e.tier.label + "  ·  " + e.tier.blurb + "  ·  " + e.size.label + (e.isEnabled ? "" : "  (below the input)")) { app.applyPreset(e.preset) }
                                .disabled(!e.isEnabled)
                                .help(e.disabledReason ?? "\(e.tier.blurb) → \(e.size.label)")
                        }
                    }
                }
                if !app.userPresets.isEmpty {
                    Divider()
                    ForEach(app.userPresets) { p in Button(p.name) { app.applyPreset(p) } }
                }
                if match == nil { Divider(); Text("Custom").foregroundStyle(.secondary) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Button("Save…") { app.saveCurrentAsPreset() }.buttonStyle(QUButtonStyle())
        }
    }

    // MARK: resolution chip
    func resChip(_ link: Resolution.Link, stage: Stage) -> some View {
        StageSizeLine {
            Tag(text: link.size.label, style: link.downscales ? .warn : .plain, mono: true)
            Text(link.bypassed ? "\(stage.kind.title) bypassed" : "after \(stage.kind.title)").font(Theme.fontXS()).foregroundStyle(Theme.faint)
            if link.downscales { Tag(text: "downscales the previous stage", style: .warn) }
        }
    }

    // MARK: add stage
    func addStage(_ job: DocTab) -> some View {
        Menu {
            Section(ImageModel.Group.generative.rawValue) {
                Button { app.editPipeline { $0.append(.seedvr2(.init(model: .b7, output: .x2))) } } label: { Text("SeedVR2 — Generative restoration (Starlight-like)") }
            }
            // The same Anime sections as the image menu, with the video-suitable models only (stills-only nets are not offered here).
            ForEach([ImageModel.Group.anime, .community], id: \.self) { g in
                Section(g.rawValue) {
                    ForEach(AnimeVideoParams.models.filter { $0.group == g }, id: \.self) { m in
                        Button { app.editPipeline { $0.append(.anime(.init(model: m, scale: .uhd))) } } label: {
                            Text(m.menuName + (m == .hfa2k ? " Compact" : "") + (m == .community ? " · NC" : "")); Text(m.subtitle)
                        }
                    }
                }
            }
            Section(ImageModel.Group.finishing.rawValue) {
                Button { app.editPipeline { $0.append(.hone(.init(mode: .auto, scale: .x2))) } } label: { Text("Hone 1.0"); Text("Upscale, denoise, sharpen, grain") }
            }
        } label: {
            Text("＋ Add stage").font(Theme.fontSM()).foregroundStyle(Theme.muted)
                .frame(maxWidth: .infinity).frame(height: 42)
                .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [4, 3])))
                .contentShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
    }

    // MARK: output
    func outputBox(_ job: DocTab) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: "Output")
            field("Codec") { Tag(text: "ProRes 422 HQ") }
            field("Size") { outputSizeControl(job) }
            field("Colour") {
                SegmentedPill(options: ColourMode.allCases, label: { $0.label }, selection: outBinding(job, \.colour), height: 30, fontSize: 12)
                    .help("Rec.709 · Flat for grading (levels squeezed like Topaz, exact-inverse .cube written next to the file) · Log = DaVinci Wide Gamut / DaVinci Intermediate")
            }
            field("Audio") {
                QUSwitch(isOn: outBinding(job, \.copyAudio)).disabled(!job.info.hasAudio)
                    .help(job.info.hasAudio ? "Copy \(job.info.audioDescription ?? "audio") from the source" : "The source has no audio")
            }
            field("File name") {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: Theme.s2) {
                        TextField(OutputNaming.defaultTemplate, text: outBinding(job, \.fileTemplate)).textFieldStyle(.roundedBorder).font(Theme.mono)
                            .help("Tokens: {name} source name · {preset} · {chain} e.g. 7Bs-x4_stab_P4K · {size} 3840x2160 · {seed} · {date} yyyyMMdd-HHmmss · {n} counter. Resolved when the job is added to the queue; an existing file is never overwritten (_2, _3 …).")
                        if job.output.fileTemplate != OutputNaming.defaultTemplate {
                            IconButton(symbol: "arrow.counterclockwise", help: "Default template") { setOut(job) { $0.fileTemplate = OutputNaming.defaultTemplate } }
                        }
                    }
                    Hint(text: app.queue.previewName(for: app.tabs.tab(job.id) ?? job), mono: true).lineLimit(3).truncationMode(.middle)
                }
            }
            field("Folder") {
                HStack(spacing: Theme.s2) {
                    Hint(text: (job.output.folder ?? app.queue.outputFolderURL.path), mono: true)
                        .lineLimit(2).truncationMode(.head)
                    Spacer(minLength: 0)
                    Button("Choose…") { app.chooseOutputFolder() }.buttonStyle(QUButtonStyle(height: 26))
                }
            }
        }
        .padding(.init(top: 14, leading: 16, bottom: 14, trailing: 16))
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }

    // MARK: output size menu: 4K UHD (fit) / Last stage / the standard sizes of the last stage's aspect / Custom
    func lastStageSize(_ job: DocTab) -> Size {
        Resolution.chain(source: Size(job.info.width, job.info.height), stages: job.pipeline).last?.size ?? Size(job.info.width, job.info.height)
    }
    func outputSizeTitle(_ job: DocTab) -> String {
        let o = job.output
        switch o.size {
        case .uhd: return "4K UHD (fit)"
        case .lastStage: return "Last stage · \(lastStageSize(job).label)"
        case .standard: let sz = Size(o.customWidth, o.customHeight); return (StandardSizes.name(of: sz).map { $0 + " · " } ?? "") + sz.label
        case .custom: return "Custom"
        }
    }
    func outputSizeControl(_ job: DocTab) -> some View {
        let sizes = StandardSizes.outputSizes(for: lastStageSize(job))
        return VStack(alignment: .leading, spacing: 6) {
            SelectMenu(title: outputSizeTitle(job), fill: true) {
                ForEach(sizes, id: \.self) { sz in
                    Button((StandardSizes.name(of: sz).map { $0 + " · " } ?? "") + sz.label) { setOut(job) { $0.size = .standard; $0.customWidth = sz.w; $0.customHeight = sz.h } }
                }
                Divider()
                Button("Last stage · \(lastStageSize(job).label)") { setOut(job) { $0.size = .lastStage } }
                Button("Custom…") { setOut(job) { $0.size = .custom } }
            }
            if job.output.size == .custom {
                HStack(spacing: 6) {
                    TextField("W", value: outBinding(job, \.customWidth), format: .number.grouping(.never)).textFieldStyle(.roundedBorder).frame(width: 64)
                    Text("×").foregroundStyle(Theme.faint)
                    TextField("H", value: outBinding(job, \.customHeight), format: .number.grouping(.never)).textFieldStyle(.roundedBorder).frame(width: 64)
                }
            }
            let fin = Resolution.finalSize(source: Size(job.info.width, job.info.height), stages: job.pipeline, output: job.output)
            let last = lastStageSize(job)
            if (job.output.size == .custom || job.output.size == .standard), !Resolution.aspectMatches(fin, last) {
                Hint(text: "Different aspect from the last stage (\(last.label)): the picture is fitted inside with black bars, never stretched.", color: Theme.warn)
            }
        }
    }

    func setOut(_ job: DocTab, _ body: (inout OutputSettings) -> Void) { app.editOutput(body) }

    func field<C: View>(_ label: String, @ViewBuilder _ content: () -> C) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Text(label).font(Theme.fontSM()).foregroundStyle(Theme.muted).frame(width: 104, alignment: .leading).frame(minHeight: 30, alignment: .leading)
            content().frame(maxWidth: .infinity, alignment: .leading).frame(minHeight: 30, alignment: .leading)
        }
    }

    func outBinding<V>(_ job: DocTab, _ kp: WritableKeyPath<OutputSettings, V>) -> Binding<V> {
        Binding(get: { (app.tabs.tab(job.id) ?? job).output[keyPath: kp] }, set: { v in app.editOutput { $0[keyPath: kp] = v } })
    }

    // MARK: footer: the one primary action
    var footer: some View {
        Button { app.addToQueue() } label: { Text("Add to render queue") }
            .buttonStyle(QUButtonStyle(kind: .primary, height: 40, fill: true))
            .disabled(app.tab == nil)
            .padding(Theme.s3)
            .overlay(Rectangle().fill(Theme.line).frame(height: 1), alignment: .top)
    }
}

// MARK: - Stage card

struct StageCard: View {
    @Bindable var app: AppModel
    let job: DocTab
    let index: Int
    let stage: Stage
    @State private var advancedOpen = false
    @State private var targeted = false

    var color: Color {
        switch stage.kind {
        case .seedvr2: Theme.seed
        case .anime: Color(hex: stage.anime.model.colourHex)
        default: Theme.prot
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            VStack(alignment: .leading, spacing: 12) {
                if stage.kind == .seedvr2 { seedBody } else if stage.kind == .anime { animeBody } else { honeBody }
            }
            .padding(.init(top: 0, leading: 16, bottom: 14, trailing: 14))
        }
        .colourBarCard(color)
        .overlay(targeted ? Rectangle().fill(Theme.accent).frame(height: 2).frame(maxHeight: .infinity, alignment: .top) : nil)
        .opacity(stage.enabled ? 1 : 0.5)
        .dropDestination(for: String.self) { items, _ in
            guard let s = items.first, s.hasPrefix("stage:"), let id = UUID(uuidString: String(s.dropFirst(6))) else { return false }
            app.editPipeline { p in
                guard let from = p.firstIndex(where: { $0.id == id }) else { return }
                let m = p.remove(at: from); p.insert(m, at: min(index, p.count))
            }
            return true
        } isTargeted: { targeted = $0 }
    }

    var header: some View {
        HStack(spacing: Theme.s2) {
            StageGrip(payload: "stage:\(stage.id.uuidString)")
            Text("\(index + 1)").font(Theme.mono).foregroundStyle(Theme.faint)
            Text(stage.kind == .anime ? stage.anime.title : stage.kind.title).fontWeight(.semibold).frame(maxWidth: .infinity, alignment: .leading)
            IconButton(symbol: "arrow.up", help: "Move up") { app.editPipeline { p in if index > 0 { p.swapAt(index, index - 1) } } }
                .opacity(index > 0 ? 1 : 0.35).disabled(index == 0)
            QUSwitch(isOn: Binding(get: { stage.enabled }, set: { v in update { $0.enabled = v } })).help("Bypass")
            IconButton(symbol: "xmark", help: "Remove", danger: true) { app.editPipeline { p in p.remove(at: index) } }
        }
        .padding(.init(top: 12, leading: 16, bottom: 12, trailing: 12))
    }

    func update(_ body: @escaping (inout Stage) -> Void) {
        app.editPipeline { p in if index < p.count { body(&p[index]) } }
    }

    // MARK: SeedVR2
    @ViewBuilder var seedBody: some View {
        let s = stage.seedvr2
        row("Model") { SegmentedPill(options: SeedModel.allCases, label: { $0.label }, selection: bind(\.seedvr2.model), height: 30, fontSize: 12) }
        row("Output size") { SegmentedPill(options: SeedOutput.all, label: { $0.label }, selection: bind(\.seedvr2.output), height: 30, fontSize: 12) }
        sliderRow("Softness", value: bind(\.seedvr2.softness), range: 0...1, text: String(format: "%.2f", s.softness))
        row("Stabilisation") {
            HStack(spacing: 8) {
                QUSwitch(isOn: bind(\.seedvr2.stabilise))
                    .help("Temporal stabilisation of the fine detail (eye / nose shimmer), run right after SeedVR2 on its output: motion-compensated blend of the high-pass band of the neighbouring frames. Not applied in the single-frame preview.")
                Slider(value: bind(\.seedvr2.stabiliseStrength), in: 0...1).tint(Theme.accent)
                    .disabled(!s.stabilise).opacity(s.stabilise ? 1 : 0.4)
                Text(String(format: "%.2f", s.stabiliseStrength)).font(Theme.mono).foregroundStyle(s.stabilise ? Theme.muted : Theme.faint).frame(width: 36, alignment: .trailing)
            }
        }
        DisclosureGroup(isExpanded: $advancedOpen) {
            VStack(alignment: .leading, spacing: 12) {
                row("Stabil. band") {
                    SegmentedPill(options: StabBand.allCases, label: { $0.label }, selection: bind(\.seedvr2.stabiliseBand), height: 30, fontSize: 12)
                        .opacity(s.stabilise ? 1 : 0.4).disabled(!s.stabilise)
                        .help("Fine: detail below 2 px. Fine + medium (default): below 8 px on the 1920-line grid (scaled with the output height) - the medium band is where SeedVR2 still shimmers at eyes and nose.")
                }
                row("Stabil. radius") {
                    SegmentedPill(options: [1, 2, 3, 4, 5, 6], label: { "\($0)" }, selection: bind(\.seedvr2.stabiliseRadius), height: 30, fontSize: 12)
                        .opacity(s.stabilise ? 1 : 0.4).disabled(!s.stabilise)
                        .help("Neighbouring frames on each side that are blended into the band (default 4; the step keeps 2 x radius + 1 frames in memory)")
                }
                row("Colour fix") { SegmentedPill(options: ColourFix.allCases, label: { $0.label }, selection: bind(\.seedvr2.colour), height: 30, fontSize: 12) }
                precisionRows
                batchRows
                row("Seed") {
                    HStack(spacing: 8) {
                        QUSwitch(isOn: bind(\.seedvr2.seedAuto))
                        Text("Auto").font(Theme.fontSM()).foregroundStyle(s.seedAuto ? Theme.text : Theme.muted)
                        if !s.seedAuto {
                            TextField("", value: bind(\.seedvr2.seed), format: .number.grouping(.never)).textFieldStyle(.roundedBorder).font(Theme.mono).frame(width: 90)
                            IconButton(symbol: "dice", help: "New fixed seed") { update { $0.seedvr2.seed = Int.random(in: 1...999_999) } }
                        }
                    }
                }
            }.padding(.top, 10)
        } label: { Text("Advanced").font(Theme.fontSM()).foregroundStyle(Theme.muted) }
        .tint(Theme.faint)
    }

    // MARK: precision
    @ViewBuilder var precisionRows: some View {
        let s = stage.seedvr2
        row("Precision") {
            VStack(alignment: .leading, spacing: 4) {
                SegmentedPill(options: SeedPrecision.allCases, label: { $0.label }, selection: bind(\.seedvr2.precision), height: 30, fontSize: 12)
                    .help("DiT weights, MLX affine quantisation: q8, q6 or q4 (fewer bits: less memory in the DiT phase). Sizes: \(SeedPrecision.allCases.map { p in "\(p.label) \(app.installedModels.bytes(s.model, p).map(SystemInfo.formatBytes) ?? "—")" }.joined(separator: ", ")).")
                if let problem = app.queue.runtimeProblem(of: stage) {
                    Hint(text: problem, color: Theme.warn)
                    if app.queue.paths.mlxEngineAvailable {
                        Button("Install SeedVR2 \(s.model.label)…") { app.openModels(forSeedVR2: s.model, precision: nil) }.buttonStyle(QUButtonStyle(height: 26))
                    }
                } else if let n = app.queue.effectiveRuntime(of: stage)?.note {
                    Hint(text: n, color: Theme.warn)
                    Button("Install \(s.precision.label)…") { app.openModels(forSeedVR2: s.model, precision: s.precision) }.buttonStyle(QUButtonStyle(height: 26))
                }
                else { Hint(text: "MLX; the DiT is freed before the decode", color: Theme.muted) }
            }
        }
    }

    // MARK: batch size + estimated peak memory
    var seedShortOut: Int { Resolution.seedvr2ShortOut(stage.seedvr2.output, input: inputSize) }
    var batchResolved: (batch: Int, overlap: Int) { BatchRule.resolve(stage.seedvr2.batch, frames: job.frameCount, shortOut: seedShortOut) }
    var batchEstimateGB: Double { Estimate.seedvr2PeakGB(stage, input: inputSize, frames: job.frameCount, model: app.queue.memoryModel(for: stage)) }

    @ViewBuilder var batchRows: some View {
        let frames = job.frameCount
        let opts = BatchRule.customOptions(frames: frames)
        let kinds = opts.isEmpty ? ["Auto", "Whole shot"] : ["Auto", "Whole shot", "Custom"]
        let cur: String = { switch stage.seedvr2.batch { case .auto: "Auto"; case .whole: "Whole shot"; case .custom: "Custom" } }()
        row("Batch") {
            SegmentedPill(options: kinds, label: { $0 }, selection: Binding(get: { kinds.contains(cur) ? cur : "Auto" }, set: { v in
                update { $0.seedvr2.batch = v == "Auto" ? .auto : (v == "Whole shot" ? .whole : .custom(opts.last(where: { $0 <= 33 }) ?? opts.first ?? 5)) }
            }), height: 30, fontSize: 12)
        }
        if case .custom(let n) = stage.seedvr2.batch, !opts.isEmpty {
            let i = opts.enumerated().min { abs($0.element - n) < abs($1.element - n) }?.offset ?? 0
            row("") {
                HStack(spacing: 6) {
                    IconButton(symbol: "minus", help: "Smaller batch (4n+1)") { update { $0.seedvr2.batch = .custom(opts[max(0, i - 1)]) } }.disabled(i == 0)
                    Text("\(opts[i]) frames").font(Theme.mono).foregroundStyle(Theme.text).frame(minWidth: 70)
                    IconButton(symbol: "plus", help: "Larger batch (4n+1)") { update { $0.seedvr2.batch = .custom(opts[min(opts.count - 1, i + 1)]) } }.disabled(i == opts.count - 1)
                    Hint(text: "of \(opts.last ?? 5)")
                }
            }
        }
        row("") {
            let r = batchResolved
            let est = batchEstimateGB
            let ram = MemoryModel.physicalMemoryGB
            let over = est > MemoryModel.warnThresholdGB(ramGB: ram)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Hint(text: r.batch >= frames
                         ? "all \(frames) frames in one batch"
                         : "all \(frames) frames, in \(Int(ceil(Double(max(frames - r.overlap, 1)) / Double(max(r.batch - r.overlap, 1))))) batches of \(r.batch) (overlap \(r.overlap))",
                         color: Theme.muted)
                    Tag(text: String(format: "est. %.0f GB", est), style: over ? .warn : .plain, mono: true)
                        .help("Peak memory, fitted on measured runs on this machine (\(Int(ram.rounded())) GB RAM); refined from every finished SeedVR2 stage")
                }
                if over { Hint(text: MemoryModel.warnHint, color: Theme.warn) }
            }
        }
    }

    var inputSize: Size {
        var cur = Size(job.info.width, job.info.height)
        for s in job.pipeline.prefix(index) where s.enabled { cur = Resolution.output(of: s, input: cur) }
        return cur
    }

    // MARK: Hone
    @ViewBuilder var honeBody: some View {
        let p = stage.hone
        let est = job.autoEstimates?["\(index + 1)"]
        row("Settings") { SegmentedPill(options: HoneMode.allCases, label: { $0.label }, selection: bind(\.hone.mode), height: 30, fontSize: 12) }
        scaleRows
        HoneSliders(params: bind(\.hone), labelWidth: 104, estimates: est)
        row("Stabilisation") {
            QUSwitch(isOn: bind(\.hone.stabilise))
                .help("Temporal stabilisation of the finished Hone frames (fine band, ±4 frames): Hone works frame by frame, and its detail / sharpen otherwise bring back the shimmer the SeedVR2 stabilisation removed. Grain is added after it.")
        }
        HoneGrainDisclosure(params: bind(\.hone), labelWidth: 104, isExpanded: $advancedOpen)
    }

    // MARK: Anime (video)
    @ViewBuilder var animeBody: some View {
        let p = stage.anime
        Hint(text: p.model.subtitle)
        if p.model == .community {
            row("Model") {
                SelectMenu(title: p.community.label, fill: true) {
                    ForEach(CommunityModel.videoModels, id: \.self) { m in Button(m.label + " — " + m.hint) { update { $0.anime.community = m } } }
                }
            }
        }
        if p.model == .cugan {
            FormRow(label: "Denoise", labelWidth: 72) {
                SegmentedPill(options: CuganDenoise.allCases, label: { $0.label }, selection: Binding(get: { p.cuganDenoise.clamped(forScale: p.cuganScale(input: inputSize)) }, set: { v in update { $0.anime.cuganDenoise = v } }),
                              height: 30, fontSize: 12, hPad: 5, stretch: true,
                              isEnabled: { CuganDenoise.available(forScale: p.cuganScale(input: inputSize)).contains($0) },
                              help: { CuganDenoise.available(forScale: p.cuganScale(input: inputSize)).contains($0) ? nil : "Real-CUGAN ×\(p.cuganScale(input: inputSize)) has Conservative, None and 3 only" })
            }
        }
        scaleRows
        FlowTags {
            Tag(text: "Deterministic", style: .live)
            if p.isNonCommercial { Tag(text: "Non-commercial licence", style: .down) }
            Tag(text: "Images and video")
        }
        if let id = p.spec(input: inputSize)?.id, !app.installedModels.installed.contains(ModelKey(NetCatalogue.spec(id)?.modelId ?? id, .native)) {
            let title = NetCatalogue.spec(id)?.title ?? id
            Text("\(title) is not installed." + (p.isNonCommercial ? " Its non-commercial licence is shown before the download." : "")).font(Theme.fontXS()).foregroundStyle(Theme.warn)
            Button { app.openModels(forNet: id, reason: "Video: \(title) is not installed.") } label: {
                HStack(spacing: 8) { Image(systemName: "arrow.down.circle").font(.system(size: 13, weight: .medium)); Text("Install \(title)…") }
            }.buttonStyle(QUButtonStyle())
        }
        Hint(text: "Each frame goes through the net and is resized to the target. No temporal stabilisation in this stage.")
    }

    // MARK: Hone scale: standard sizes of the input's aspect + factors + Custom
    /// The target size setting of the stage: Hone's or the anime stage's (same control).
    var scaleValue: HoneScale { stage.kind == .anime ? stage.anime.scale : stage.hone.scale }
    func setScale(_ v: HoneScale) { update { if $0.kind == .anime { $0.anime.scale = v } else { $0.hone.scale = v } } }
    var honeIsCustom: Bool {
        switch scaleValue {
        case .custom: true
        case .size(let w, let h): !StandardSizes.sizes(for: inputSize).contains(Size(w, h))
        default: false
        }
    }
    func scaleTitle() -> String {
        let out = Resolution.honeTarget(input: inputSize, scale: scaleValue)
        switch scaleValue {
        case .x1, .x2, .x4: return "\(scaleValue.label) · \(out.label)"
        case .size(let w, let h) where !honeIsCustom: return Size(w, h).label + (StandardSizes.name(of: Size(w, h)).map { " · " + $0 } ?? "")
        default: return "Custom · \(out.label)"
        }
    }
    @ViewBuilder var scaleRows: some View {
        let sizes = StandardSizes.sizes(for: inputSize)
        row("Scale") {
            SelectMenu(title: scaleTitle(), fill: true) {
                if !sizes.isEmpty {
                    ForEach(sizes, id: \.self) { sz in
                        Button(sz.label + (StandardSizes.name(of: sz).map { " · " + $0 } ?? "")) { setScale(.size(sz.w, sz.h)) }
                    }
                    Divider()
                }
                ForEach([HoneScale.x1, .x2, .x4], id: \.self) { f in
                    Button("\(f.label) · \(Resolution.honeTarget(input: inputSize, scale: f).label)") { setScale(f) }
                }
                Divider()
                Button("Custom…") {
                    let cur = Resolution.honeTarget(input: inputSize, scale: scaleValue)
                    setScale(.custom(cur.w, cur.h))
                }
            }
        }
        if honeIsCustom {
            let box: (Int, Int) = { switch scaleValue { case .custom(let w, let h), .size(let w, let h): (w, h); default: (3840, 2160) } }()
            row("") {
                HStack(spacing: 6) {
                    TextField("W", value: Binding(get: { box.0 }, set: { v in setScale(.custom(max(2, v), box.1)) }), format: .number.grouping(.never)).textFieldStyle(.roundedBorder).frame(width: 64)
                    Text("×").foregroundStyle(Theme.faint)
                    TextField("H", value: Binding(get: { box.1 }, set: { v in setScale(.custom(box.0, max(2, v))) }), format: .number.grouping(.never)).textFieldStyle(.roundedBorder).frame(width: 64)
                }
            }
        }
        if sizes.isEmpty {
            Hint(text: "Input \(inputSize.label) is not a standard aspect: factors and Custom only. A size is a box the picture is fitted into, aspect kept.").padding(.top, -6)
        } else if honeIsCustom, !Resolution.aspectMatches(Size(box0, box1), inputSize) {
            Hint(text: "Different aspect: fitted inside the box, never stretched.", color: Theme.warn).padding(.top, -6)
        }
    }
    var box0: Int { switch scaleValue { case .custom(let w, _), .size(let w, _): w; default: 0 } }
    var box1: Int { switch scaleValue { case .custom(_, let h), .size(_, let h): h; default: 0 } }

    // MARK: helpers
    func bind<V>(_ kp: WritableKeyPath<Stage, V>) -> Binding<V> {
        Binding(get: { stage[keyPath: kp] }, set: { v in update { $0[keyPath: kp] = v } })
    }

    func row<C: View>(_ label: String, @ViewBuilder _ content: @escaping () -> C) -> some View {
        FormRow(label: label, labelWidth: 104, content: content)
    }

    func sliderRow(_ label: String, value: Binding<Double>, range: ClosedRange<Double>, text: String, auto: Bool = false) -> some View {
        SliderRow(label: label, labelWidth: 104, value: value, range: range, text: text, auto: auto)
    }
}

// MARK: - Hone controls shared by the video stage card and the image model card

/// Noise / Details / Sharpen. In Auto the sliders show the estimate (video: measured by the last run) and are disabled.
struct HoneSliders: View {
    @Binding var params: HoneParams
    var labelWidth: CGFloat = 72
    var estimates: [String: Double]? = nil
    /// False on Hone Image's DRCT networks: Noise blends the two Compact networks, the DRCT ones clean noise themselves (greyed, shows —).
    var noiseEnabled = true
    var body: some View {
        ForEach([("Noise", \HoneParams.noise, "noise"), ("Details", \HoneParams.details, "details"), ("Sharpen", \HoneParams.sharpen, "sharpen")], id: \.0) { item in
            let auto = params.mode == .auto
            let off = item.2 == "noise" && !noiseEnabled
            let shown: Double = auto ? (estimates?[item.2] ?? 0) : params[keyPath: item.1]
            let hasEstimate = estimates != nil
            SliderRow(label: item.0, labelWidth: labelWidth, value: Binding(get: { shown }, set: { params[keyPath: item.1] = $0 }), range: -1...1,
                      text: off ? "—" : (hasEstimate || !auto ? (auto ? "auto " : "") + String(format: "%.2f", shown) : "auto"), auto: auto || off)
                .opacity(off ? 0.4 : 1).disabled(off)
                .help(off ? "Noise blends two Compact networks; the DRCT networks clean noise themselves" : "")
        }
    }
}

/// "Grain & original detail": Grain, Grain size, Recover original.
struct HoneGrainDisclosure: View {
    @Binding var params: HoneParams
    var labelWidth: CGFloat = 72
    @Binding var isExpanded: Bool
    var body: some View {
        let p = params
        DisclosureGroup(isExpanded: $isExpanded) {
            VStack(alignment: .leading, spacing: 12) {
                SliderRow(label: "Grain", labelWidth: labelWidth, value: Binding(get: { p.grain * 100 }, set: { params.grain = $0 / 100 }), range: 0...10, text: String(format: "%.2f", p.grain))
                FormRow(label: "Grain size", labelWidth: labelWidth) {
                    SegmentedPill(options: [0.8, 1.5, 2.5], label: { $0 == 0.8 ? "Fine" : ($0 == 1.5 ? "Medium" : "Coarse") },
                                  selection: Binding(get: { [0.8, 1.5, 2.5].min(by: { abs($0 - p.grainSize) < abs($1 - p.grainSize) })! }, set: { params.grainSize = $0 }), height: 30, fontSize: 12)
                }
                SliderRow(label: "Recover original", labelWidth: labelWidth, value: Binding(get: { p.recover * 100 }, set: { params.recover = $0 / 100 }), range: 0...100, text: String(format: "%.0f", p.recover * 100))
            }.padding(.top, 10)
        } label: { Text("Grain & original detail").font(Theme.fontSM()).foregroundStyle(Theme.muted) }
        .tint(Theme.faint)
    }
}
