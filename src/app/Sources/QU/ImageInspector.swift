import SwiftUI
import AppKit
import QUCore

/// Image mode, left sidebar (the image inspector, now part of Upscaler): settings of the current selection + the one primary button at the foot.
struct ImageInspectorView: View {
    @Bindable var app: AppModel
    var img: ImageSession { app.image }
    var bi: Bindable<ImageSession> { Bindable(app.image) }

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    presetRow
                    sourceTags
                    stageCards
                    addStageButton
                    outputLine
                    outputNotes
                    outputBox
                }
                .padding(Theme.s3)
            }
            footer
        }
        .background(Theme.panel)
        // The model menu hangs over the whole inspector (a card near the bottom of the scroll view must not clip it).
        .overlayPreferenceValue(ModelMenuAnchorKey.self) { anchors in
            GeometryReader { g in
                if let target = img.modelMenu, let a = anchors[target] {
                    let r = g[a]
                    let h = modelMenuHeight
                    let below = r.maxY + 4 + h <= g.size.height
                    ZStack(alignment: .topLeading) {
                        Color.clear.contentShape(Rectangle()).onTapGesture { img.modelMenu = nil }
                        modelMenu(for: target)
                            .frame(width: g.size.width - 2 * Theme.s3)
                            .offset(x: Theme.s3, y: below ? r.maxY + 4 : max(4, r.minY - 4 - h))
                    }
                }
            }
        }
        .onExitCommand { img.modelMenu = nil }
        // A model installed from the Models sheet while the preview said "not installed": render it now.
        .onChange(of: img.installed) { _, _ in
            if case .notInstalled = img.previewState { img.schedulePreview() }
        }
    }

    // MARK: preset + source

    var presetRow: some View {
        HStack(spacing: Theme.s2) {
            SelectMenu(title: "Preset · \(img.presetName)", fill: true) {
                ForEach(img.presets) { p in Button(p.name) { img.apply(p) } }
            }
            Button("Save…") { promptPresetName() }.buttonStyle(QUButtonStyle())
        }
    }

    func promptPresetName() {
        let alert = NSAlert()
        alert.messageText = "Save image preset"
        alert.informativeText = "The current model, scale and output settings. Stored as a small JSON file in \(img.userPresetsDir.path)."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.placeholderString = "Preset name"
        alert.accessoryView = field
        alert.addButton(withTitle: "Save"); alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        img.savePreset(named: field.stringValue)
    }

    var sourceTags: some View {
        FlowTags {
            let sel = img.selectedImages
            if sel.isEmpty { Tag(text: "No image") }
            else if sel.count > 1 {
                let ws = sel.map(\.probe.width)
                Tag(text: "\(sel.count) images", style: .acc)
                Tag(text: "\(ws.min()!)–\(ws.max()!) px wide", mono: true)
                Tag(text: sel[0].probe.formatName)
                Tag(text: ImageText.colourTag(sel[0].probe.colourSpaceName))
            } else if let c = img.current {
                Tag(text: "Source")
                Tag(text: "\(c.probe.width)×\(c.probe.height)", mono: true)
                Tag(text: c.probe.formatName)
                Tag(text: ImageText.colourTag(c.probe.colourSpaceName))
            }
        }
    }

    // MARK: stage cards

    var stageCards: some View {
        let steps = img.steps()
        let n = img.settings.stages.count
        return VStack(spacing: Theme.s2) {
            ForEach(0..<n, id: \.self) { i in
                ImageStageCard(app: app, index: i)
                if i < steps.count, let st = img.settings.stage(at: i) {
                    StageSizeLine {
                        Tag(text: img.current == nil ? "—" : steps[i].outSize, style: img.isLargeOutput && i == n - 1 ? .warn : .plain, mono: true)
                        if n > 1 {
                            if !st.enabled { Tag(text: "bypassed") } else if i == n - 1 { Tag(text: "final") }
                        }
                    }
                }
            }
        }
    }

    var addStageButton: some View {
        let full = img.settings.stages.count >= ImageJobSettings.maxStages
        return Button { img.modelMenu = img.modelMenu == .add ? nil : .add } label: {
            HStack(spacing: 6) {
                Image(systemName: "plus").font(.system(size: 11, weight: .medium))
                Text("Add stage").font(Theme.fontSM())
            }
            .foregroundStyle(Theme.muted)
            .frame(maxWidth: .infinity).frame(height: 42)
            .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [4, 3])))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
        }
        .buttonStyle(.plain).disabled(full).opacity(full ? 0.5 : 1)
        .help(full ? "An image job has at most \(ImageJobSettings.maxStages) stages" : "Add a stage after the last one")
        .anchorPreference(key: ModelMenuAnchorKey.self, value: .bounds) { [ImageSession.ModelMenuTarget.add: $0] }
    }

    /// `Output  2048×2048 · ×4  ~43 s`: the final size, the total factor and the time estimate (from finished jobs of these models).
    @ViewBuilder var outputLine: some View {
        if let c = img.current {
            let multi = img.selection.ids.count > 1
            let e = img.estimate(for: c)
            FormRow(label: "Output") {
                FlowTags {
                    Tag(text: multi ? "per image · ×\(img.settings.totalScale)" : "\(e.width)×\(e.height) · ×\(img.settings.totalScale)",
                        style: img.isLargeOutput ? .warn : .plain, mono: true)
                    if let sec = img.estimatedSeconds(for: c) {
                        Tag(text: multi ? "\(ImageUIRules.approx(sec * Double(img.selection.ids.count))) total" : ImageUIRules.approx(sec))
                    }
                }
            }
        }
    }

    @ViewBuilder var outputNotes: some View {
        if img.isLargeOutput, let e = img.largestEstimate {
            let half = ImageUIRules.halfScaleSize(e, scale: img.settings.totalScale)
            let note = "Large output: \(Int(e.megapixels.rounded())) megapixels, about ~\(ImageText.fileSize(e.estimatedBytes)) as \(e.format.label). It renders in tiles and takes long; ×2 gives \(half.width)×\(half.height)."
            (Text(Image(systemName: "exclamationmark.triangle")) + Text(verbatim: " " + note))
                .font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
        }
        if let note = img.alphaNote {
            (Text(Image(systemName: "exclamationmark.triangle")) + Text(verbatim: " " + note))
                .font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: model menu (stage model buttons and + Add stage)

    /// The menu is at most 560 high (a scroll view beyond that, as in the mockup): 49 per model, 26 per section header.
    var modelMenuHeight: CGFloat {
        min(560, CGFloat(ImageModel.menuOrder.count) * 49 + CGFloat(ImageModel.Group.allCases.count) * 26 + 12)
    }

    func modelMenu(for target: ImageSession.ModelMenuTarget) -> some View {
        var current: ImageModel?
        if case .stage(let i) = target { current = img.settings.stage(at: i)?.model }
        return ScrollView {
            VStack(spacing: 0) {
                ForEach(Array(ImageModel.menuSections.enumerated()), id: \.offset) { n, section in
                    VStack(alignment: .leading, spacing: 0) {
                        if n > 0 { Rectangle().fill(Theme.line).frame(height: 1).padding(.top, 4) }
                        Text(section.group.rawValue.uppercased()).font(Theme.fontXS()).tracking(0.7).foregroundStyle(Theme.faint)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 10).padding(.top, n > 0 ? 9 : 8).padding(.bottom, 3)
                    }
                    ForEach(section.models, id: \.self) { k in modelMenuItem(k, current: current, target: target) }
                }
            }
            .padding(6)
        }
        .frame(maxHeight: 560).fixedSize(horizontal: false, vertical: true)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.raised).shadow(color: .black.opacity(0.6), radius: 12, y: 8))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
    }

    func modelMenuItem(_ k: ImageModel, current: ImageModel?, target: ImageSession.ModelMenuTarget) -> some View {
        Button {
            switch target { case .stage(let i): img.setModel(k, at: i); case .add: img.addStage(k) }
        } label: {
            HStack(alignment: .top, spacing: 10) {
                ModelDot(color: Color(hex: k.colourHex)).padding(.top, 6)
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 6) {
                        Text(k.menuName).font(Theme.fontSM(.semibold)).foregroundStyle(Theme.text).cssLine(13)
                        if k == .community { Tag(text: "NC", style: .down) }
                    }
                    Text(k.subtitle).font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1).minimumScaleFactor(0.9).cssLine(12)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10).padding(.vertical, 9)
            .overlay(alignment: .topTrailing) {
                if k == current { Image(systemName: "checkmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.accent).padding(.top, 12).padding(.trailing, 12) }
            }
            .contentShape(Rectangle())
        }.buttonStyle(.plain)
    }

    // MARK: output box

    var outputBox: some View {
        VStack(alignment: .leading, spacing: 12) {
            HeaderLabel(text: "Output").cssLine(12)
            FormRow(label: "Format") {
                SegmentedPill(options: ImageOutputFormat.allCases, label: { $0.label }, selection: Binding(get: { img.settings.format }, set: { img.settings.format = $0 }), fontSize: 12, hPad: 6, stretch: true,
                              help: { $0 == .jp2 ? "JPEG 2000" : nil })
            }
            if img.settings.format.takesQuality {
                FormRow(label: "Quality") {
                    HStack(spacing: 8) {
                        Slider(value: Binding(get: { img.settings.quality }, set: { img.settings.quality = $0 }), in: 0.5...1).tint(Theme.accent)
                        Text("\(Int((img.settings.quality * 100).rounded()))").font(Theme.mono).foregroundStyle(Theme.muted).frame(width: 40, alignment: .trailing)
                    }
                }
            }
            FormRow(label: "Name") { QField(text: Binding(get: { img.settings.nameTemplate }, set: { img.settings.nameTemplate = $0 })) }
            if let r = img.resolvedLine {
                Text("→ " + r).font(Theme.mono).foregroundStyle(Theme.muted).lineLimit(1).truncationMode(.tail)
                    .padding(.leading, 82).padding(.top, -4).help(r)
            }
            FormRow(label: "Folder") {
                SegmentedPill(options: [true, false], label: { $0 ? "Next to source" : "Choose…" },
                              selection: Binding(get: { img.settings.folder == .nextToSource }, set: { next in if next { img.settings.folder = .nextToSource } else { chooseFolder() } }),
                              hPad: 9, stretch: true)
            }
            if case .custom(let p) = img.settings.folder {
                Text(p.isEmpty ? "—" : p).font(Theme.mono).foregroundStyle(Theme.muted).lineLimit(1).truncationMode(.middle)
                    .padding(.leading, 82).padding(.top, -4)
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }

    func chooseFolder() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true
        p.prompt = "Choose"
        if p.runModal() == .OK, let u = p.url { img.settings.folder = .custom(u.path) }
    }

    // MARK: foot

    var footer: some View {
        VStack(spacing: 8) {
            if let why = img.addDisabledReason { Text(why).font(Theme.fontXS()).foregroundStyle(Theme.muted) }
            Button { app.addImagesToQueue() } label: { Text(img.addTitle) }
                .buttonStyle(QUButtonStyle(kind: .primary, height: Theme.sizePrimary, fill: true))
                .disabled(img.addDisabledReason != nil)
        }
        .padding(Theme.s3)
        .overlay(Rectangle().fill(Theme.line).frame(height: 1), alignment: .top)
    }
}

/// Field: 32 high, mono 12, sunken.
struct QField: View {
    @Binding var text: String
    var width: CGFloat? = nil
    var body: some View {
        TextField("", text: $text)
            .textFieldStyle(.plain).font(Theme.mono).foregroundStyle(Theme.text)
            .padding(.horizontal, 10).frame(width: width, height: Theme.sizeL)
            .frame(maxWidth: width == nil ? .infinity : nil)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
    }
}

/// Icon-only button, L (32 × 32).
struct QIconButton: View {
    let symbol: String
    let help: String
    let action: () -> Void
    @State private var hover = false
    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 12, weight: .medium)).foregroundStyle(Theme.text)
                .frame(width: Theme.sizeL, height: Theme.sizeL)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(hover ? Theme.raised : Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).onHover { hover = $0 }.help(help)
    }
}

/// Where the model menu hangs: the model button of a stage card or `+ Add stage` publish their bounds, the inspector draws the menu over everything.
struct ModelMenuAnchorKey: PreferenceKey {
    nonisolated(unsafe) static var defaultValue: [ImageSession.ModelMenuTarget: Anchor<CGRect>] = [:]
    static func reduce(value: inout [ImageSession.ModelMenuTarget: Anchor<CGRect>], nextValue: () -> [ImageSession.ModelMenuTarget: Anchor<CGRect>]) {
        value.merge(nextValue()) { $1 }
    }
}

/// One stage of the image chain (v10): grip, number, model button, bypass switch and remove appear with 2+ stages; the body is the v9 model card
/// (variant / Hone settings, Scale, Mix on stages 2+, tags, Advanced). Grip, switch and remove are the video stage cards' own components.
struct ImageStageCard: View {
    @Bindable var app: AppModel
    let index: Int
    @State private var advancedOpen = false
    @State private var honeGrainOpen = false
    @State private var targeted = false

    var img: ImageSession { app.image }
    /// A card that is being removed is drawn once more with its old index: it gets a placeholder instead of an out-of-range crash.
    var stage: ImageStageSettings { img.settings.stage(at: index) ?? .added(.vosr) }
    var stacked: Bool { img.settings.stages.count > 1 }
    var colour: Color { Color(hex: stage.model.colourHex) }

    func bind<V>(_ kp: WritableKeyPath<ImageStageSettings, V>) -> Binding<V> {
        Binding(get: { stage[keyPath: kp] }, set: { v in img.updateStage(index) { $0[keyPath: kp] = v } })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if img.settings.stage(at: index) != nil {
                header
                VStack(alignment: .leading, spacing: 12) { cardBody }.padding(.bottom, 2)
            }
        }
        .padding(.init(top: 0, leading: 16, bottom: 12, trailing: 14))
        .colourBarCard(colour, clip: false)
        .overlay(targeted ? Rectangle().fill(Theme.accent).frame(height: 2).frame(maxHeight: .infinity, alignment: .top) : nil)
        .opacity(stage.enabled ? 1 : 0.5)
        .dropDestination(for: String.self) { items, _ in
            guard let s = items.first, s.hasPrefix("imgstage:"), let from = Int(s.dropFirst(9)) else { return false }
            img.moveStage(from: from, to: index)
            return true
        } isTargeted: { targeted = $0 }
    }

    // MARK: header

    var header: some View {
        HStack(spacing: 6) {
            if stacked {
                StageGrip(payload: "imgstage:\(index)", symbol: "line.3.horizontal").fixedSize()
                Text("\(index + 1)").font(Theme.mono).foregroundStyle(Theme.faint).fixedSize().layoutPriority(2)
            }
            modelButton.frame(maxWidth: stacked ? 164 : .infinity)
            if stacked {
                Spacer(minLength: 0)
                QUSwitch(isOn: bind(\.enabled)).help("Bypass").fixedSize()
                IconButton(symbol: "xmark", help: "Remove", danger: true) { img.removeStage(at: index) }
            }
        }
        .padding(.init(top: 12, leading: 0, bottom: 0, trailing: 0))
        .zIndex(5)
    }

    var modelButton: some View {
        Button { img.modelMenu = img.modelMenu == .stage(index) ? nil : .stage(index) } label: {
            HStack(spacing: stacked ? 8 : 10) {
                ModelDot(color: colour)
                Text(stage.model.menuName).font(Theme.fontSM(.semibold)).lineLimit(1).minimumScaleFactor(0.85).layoutPriority(1)
                Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.muted)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .padding(.horizontal, stacked ? 10 : 12).frame(height: Theme.sizeL)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.panel))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .anchorPreference(key: ModelMenuAnchorKey.self, value: .bounds) { [ImageSession.ModelMenuTarget.stage(index): $0] }
    }

    var subtitle: some View {
        Hint(text: stage.enabled ? stage.model.subtitle : "Bypassed — the next stage gets the previous output").cssLine(12)
    }

    // MARK: body

    @ViewBuilder var cardBody: some View {
        let s = stage
        subtitle
        if let msg = img.notInstalledMessage(forStage: index) {
            Text(msg).font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
            Button { app.openModels(forImage: s) } label: {
                HStack(spacing: 8) { Image(systemName: "arrow.down.circle").font(.system(size: 13, weight: .medium)); Text("Install \(ImageUIRules.installName(s))…") }
            }.buttonStyle(QUButtonStyle())
        }
        if s.model == .seedvr2 {
            FormRow(label: "Variant") {
                SegmentedPill(options: SeedModel.allCases, label: { $0.label }, selection: bind(\.seedModel), stretch: true)
            }
        }
        weightsRows(s)
        if s.model == .hone {
            FormRow(label: "Network") {
                SegmentedPill(options: HoneNet.allCases, label: { $0.label }, selection: bind(\.honeNet), fontSize: 12, hPad: 6, stretch: true)
            }
            Hint(text: s.honeNet.hint).padding(.leading, 82).cssLine(12)
            FormRow(label: "Settings") {
                SegmentedPill(options: HoneMode.allCases, label: { $0.label }, selection: bind(\.hone.mode), stretch: true)
            }
        }
        FormRow(label: "Scale") {
            let opts = ImageUIRules.scaleOptions(for: s.model)
            SegmentedPill(options: opts.map(\.scale), label: { "×\($0)" }, selection: Binding(get: { s.scale }, set: { img.setScale($0, at: index) }), stretch: true,
                          isEnabled: { sc in opts.first { $0.scale == sc }?.enabled ?? true }, help: { sc in opts.first { $0.scale == sc }?.help })
        }
        if index > 0 { mix }
        FlowTags {
            ForEach(Array(ImageUIRules.tags(for: s).enumerated()), id: \.offset) { _, t in
                Tag(text: t.text, style: t.style == .warn ? .warn : t.style == .live ? .live : t.style == .nonCommercial ? .down : .plain)
            }
        }
        if s.model == .hone { honeBody }
        if s.model.isGenerative { advanced }
    }

    /// The weights / model / denoise rows of the converted nets: DRCT-L weights, Real-CUGAN denoise, HFA2k weights, the Community model.
    @ViewBuilder func weightsRows(_ s: ImageStageSettings) -> some View {
        switch s.model {
        case .drct:
            weightsSelect("Weights", title: s.drctWeights.label, options: DRCTWeights.allCases,
                          label: { $0.label + " — " + $0.hint }, set: { w in img.updateStage(index) { $0.drctWeights = w } })
        case .hfa2k:
            weightsSelect("Weights", title: s.hfa2k.label, options: HFA2kWeights.allCases,
                          label: { $0.label + " — " + $0.hint }, set: { w in img.updateStage(index) { $0.hfa2k = w } })
        case .community:
            weightsSelect("Model", title: s.community.label, options: CommunityModel.allCases,
                          label: { $0.label + " — " + $0.hint }, set: { w in img.updateStage(index) { $0.community = w } })
        case .cugan:
            let opts = ImageUIRules.denoiseOptions(scale: s.validScale)
            FormRow(label: "Denoise") {
                SegmentedPill(options: CuganDenoise.allCases, label: { $0.label }, selection: Binding(get: { s.cuganDenoise.clamped(forScale: s.validScale) }, set: { v in img.updateStage(index) { $0.cuganDenoise = v } }),
                              fontSize: 12, hPad: 5, stretch: true, isEnabled: { l in opts.first { $0.level == l }?.enabled ?? true }, help: { l in opts.first { $0.level == l }?.help })
            }
        default:
            EmptyView()
        }
    }

    func weightsSelect<T: Hashable>(_ label: String, title: String, options: [T], label item: @escaping (T) -> String, set: @escaping (T) -> Void) -> some View {
        FormRow(label: label) {
            SelectMenu(title: title, fill: true) {
                ForEach(options, id: \.self) { o in Button(item(o)) { set(o) } }
            }
        }
    }

    /// Mix (stages 2+): 0–100 %, default 100, with the hint line under the slider.
    @ViewBuilder var mix: some View {
        VStack(alignment: .leading, spacing: 6) {
            SliderRow(label: "Mix", value: Binding(get: { stage.mix * 100 }, set: { v in img.updateStage(index) { $0.mix = (v / 100 * 20).rounded() / 20 } }),
                      range: 0...100, text: "\(ImageStageChain.mixPercent(stage.mix))%")
            Hint(text: ImageStageChain.mixHint(img.settings, at: index, width: img.current?.probe.width ?? 0, height: img.current?.probe.height ?? 0))
                .padding(.leading, 82).cssLine(12)
        }
    }

    @ViewBuilder var honeBody: some View {
        HoneSliders(params: bind(\.hone), estimates: img.current.flatMap { img.honeEstimates[$0.id]?[index] }, noiseEnabled: stage.honeNet.usesNoise)
        if stage.hone.mode == .auto {
            Hint(text: "Auto reads the picture and sets these; Relative offsets them, Manual frees them.").lineSpacing(2)
        }
        HoneGrainDisclosure(params: bind(\.hone), isExpanded: $honeGrainOpen)
    }

    var advanced: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button { withAnimation(.easeOut(duration: 0.15)) { advancedOpen.toggle() } } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold)).rotationEffect(.degrees(advancedOpen ? 0 : -90))
                    Text("Advanced").font(Theme.fontSM()).cssLine(13)
                    Spacer(minLength: 0)
                }.foregroundStyle(Theme.muted).contentShape(Rectangle())
            }.buttonStyle(.plain)
            if advancedOpen {
                FormRow(label: "Seed") {
                    HStack(spacing: 8) {
                        QUSwitch(isOn: Binding(get: { stage.seedMode == .auto }, set: { v in img.updateStage(index, markCustom: false) { $0.seedMode = v ? .auto : .fixed } }))
                        Text("Auto").font(Theme.fontSM())
                        if stage.seedMode == .fixed {
                            QField(text: Binding(get: { String(stage.seed) }, set: { v in img.updateStage(index, markCustom: false) { $0.seed = UInt64(v.filter(\.isNumber)) ?? 0 } }), width: 96)
                            QIconButton(symbol: "dice", help: "New fixed seed") { img.newFixedSeed(at: index) }
                        }
                    }
                }
                FormRow(label: "Colour fix") {
                    HStack(spacing: 8) {
                        QUSwitch(isOn: bind(\.colourFix))
                        Hint(text: stage.model == .vosr ? "wavelet, keeps source colours" : "keeps source colours")
                    }
                }
                FormRow(label: "Tiles") {
                    FlowTags {
                        Tag(text: stage.tileSize == 0 ? "Auto" : "\(stage.tileSize) px")
                        if let n = img.tileCount(forStage: index) { Tag(text: n == 1 ? "1 tile" : "\(n) tiles", mono: true) }
                    }
                }
            }
        }
    }
}
