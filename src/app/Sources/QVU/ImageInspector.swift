import SwiftUI
import AppKit
import QVUCore

/// Image mode, left sidebar (QIU's Inspector moved into QVU): settings of the current selection + the one primary button at the foot.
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
                    modelCard.zIndex(10)
                    outputBox
                }
                .padding(Theme.s3)
            }
            footer
        }
        .background(Theme.panel)
    }

    // MARK: preset + source

    var presetRow: some View {
        HStack(spacing: Theme.s2) {
            SelectMenu(title: "Preset · \(img.presetName)", fill: true) {
                ForEach(img.presets) { p in Button(p.name) { img.apply(p) } }
            }
            Button("Save…") { promptPresetName() }.buttonStyle(QVUButtonStyle())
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

    // MARK: model card

    var modelCard: some View {
        let m = img.settings.model
        let colour = Color(hex: m.colourHex)
        return VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 6) {
                Button { img.modelMenuOpen.toggle() } label: {
                    HStack(spacing: 10) {
                        ModelDot(color: colour)
                        Text(m.menuName).font(Theme.fontSM(.semibold))
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.muted)
                    }
                    .padding(.horizontal, 12).frame(height: Theme.sizeL)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.panel))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                    .contentShape(Rectangle())
                }.buttonStyle(.plain)
                Hint(text: m.subtitle).cssLine(12)
            }
            .padding(.init(top: 12, leading: 0, bottom: 0, trailing: 0))
            .overlay(alignment: .topLeading) {
                // a click anywhere else in the sidebar closes the menu
                if img.modelMenuOpen { Color.clear.frame(width: 4000, height: 4000).offset(x: -2000, y: -2000).contentShape(Rectangle()).onTapGesture { img.modelMenuOpen = false } }
            }
            .overlay(alignment: .topLeading) { if img.modelMenuOpen { modelMenu.offset(y: 46) } }
            .zIndex(5)
            cardBody.padding(.bottom, 2)
        }
        .padding(.init(top: 0, leading: 16, bottom: 12, trailing: 14))
        .colourBarCard(colour, clip: false)
        .onExitCommand { img.modelMenuOpen = false }
    }

    var modelMenu: some View {
        VStack(spacing: 0) {
            ForEach(ImageModel.menuOrder, id: \.self) { k in
                Button { img.setModel(k) } label: {
                    HStack(alignment: .top, spacing: 10) {
                        ModelDot(color: Color(hex: k.colourHex)).padding(.top, 6)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(k.menuName).font(Theme.fontSM(.semibold)).foregroundStyle(Theme.text).cssLine(13)
                            Text(k.subtitle).font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1).minimumScaleFactor(0.9).cssLine(12)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 10).padding(.vertical, 9)
                    .overlay(alignment: .topTrailing) {
                        if k == img.settings.model { Image(systemName: "checkmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.accent).padding(.top, 12).padding(.trailing, 12) }
                    }
                    .contentShape(Rectangle())
                }.buttonStyle(.plain)
            }
        }
        .padding(6)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.raised).shadow(color: .black.opacity(0.6), radius: 12, y: 8))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
    }

    @ViewBuilder var cardBody: some View {
        let s = img.settings
        VStack(alignment: .leading, spacing: 12) {
            if let msg = img.notInstalledMessage {
                Text(msg).font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
                Button { app.openModels(forImage: s) } label: {
                    HStack(spacing: 8) { Image(systemName: "arrow.down.circle").font(.system(size: 13, weight: .medium)); Text("Install \(ImageUIRules.installName(s))…") }
                }.buttonStyle(QVUButtonStyle())
            }
            if s.model == .hone {
                FormRow(label: "Settings") {
                    SegmentedPill(options: HoneMode.allCases, label: { $0.label }, selection: bi.settings.hone.mode, stretch: true)
                }
            }
            if s.model == .seedvr2 {
                FormRow(label: "Variant") {
                    SegmentedPill(options: SeedModel.allCases, label: { $0.label }, selection: Binding(get: { s.seedModel }, set: { img.settings.seedModel = $0; img.presetName = "Custom" }), stretch: true)
                }
            }
            FormRow(label: "Scale") {
                let opts = ImageUIRules.scaleOptions(for: s.model)
                SegmentedPill(options: opts.map(\.scale), label: { "×\($0)" }, selection: Binding(get: { s.scale }, set: { img.setScale($0) }), stretch: true,
                              isEnabled: { sc in opts.first { $0.scale == sc }?.enabled ?? true }, help: { sc in opts.first { $0.scale == sc }?.help })
            }
            if let c = img.current {
                let multi = img.selection.ids.count > 1
                let e = img.estimate(for: c)
                FormRow(label: "Output") {
                    FlowTags {
                        Tag(text: multi ? "per image" : "\(e.width)×\(e.height)", style: img.isLargeOutput ? .warn : .plain, mono: true)
                        if let sec = img.estimatedSeconds(for: c) {
                            Tag(text: multi ? "\(ImageUIRules.approx(sec * Double(img.selection.ids.count))) total" : ImageUIRules.approx(sec))
                        }
                    }
                }
            }
            if img.isLargeOutput, let e = img.largestEstimate {
                let half = ImageUIRules.halfScaleSize(e, scale: s.scale)
                let note = "Large output: \(Int(e.megapixels.rounded())) megapixels, about ~\(ImageText.fileSize(e.estimatedBytes)) as \(e.format.label). It renders in tiles and takes long; ×2 gives \(half.width)×\(half.height)."
                (Text(Image(systemName: "exclamationmark.triangle")) + Text(verbatim: " " + note))
                    .font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
            }
            if let note = img.alphaNote {
                (Text(Image(systemName: "exclamationmark.triangle")) + Text(verbatim: " " + note))
                    .font(Theme.fontXS()).foregroundStyle(Theme.warn).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
            }
            Tag(text: s.model.isGenerative ? "Generative — may alter faces" : "Deterministic", style: s.model.isGenerative ? .warn : .live)
            if s.model == .hone { honeBody }
            if s.model.isGenerative { advanced }
        }
    }

    @ViewBuilder var honeBody: some View {
        HoneSliders(params: bi.settings.hone, estimates: img.current.flatMap { img.honeEstimates[$0.id] })
        if img.settings.hone.mode == .auto {
            Hint(text: "Auto reads the picture and sets these; Relative offsets them, Manual frees them.").lineSpacing(2)
        }
        HoneGrainDisclosure(params: bi.settings.hone, isExpanded: bi.honeGrainOpen)
    }

    var advanced: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button { withAnimation(.easeOut(duration: 0.15)) { img.advancedOpen.toggle() } } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold)).rotationEffect(.degrees(img.advancedOpen ? 0 : -90))
                    Text("Advanced").font(Theme.fontSM()).cssLine(13)
                    Spacer(minLength: 0)
                }.foregroundStyle(Theme.muted).contentShape(Rectangle())
            }.buttonStyle(.plain)
            if img.advancedOpen {
                FormRow(label: "Seed") {
                    HStack(spacing: 8) {
                        QVUSwitch(isOn: Binding(get: { img.settings.seedMode == .auto }, set: { img.settings.seedMode = $0 ? .auto : .fixed }))
                        Text("Auto").font(Theme.fontSM())
                        if img.settings.seedMode == .fixed {
                            QField(text: Binding(get: { String(img.settings.seed) }, set: { img.settings.seed = UInt64($0.filter(\.isNumber)) ?? 0 }), width: 96)
                            QIconButton(symbol: "dice", help: "New fixed seed") { img.newFixedSeed() }
                        }
                    }
                }
                FormRow(label: "Colour fix") {
                    HStack(spacing: 8) {
                        QVUSwitch(isOn: Binding(get: { img.settings.colourFix }, set: { img.settings.colourFix = $0 }))
                        Hint(text: img.settings.model == .vosr ? "wavelet, keeps source colours" : "keeps source colours")
                    }
                }
                FormRow(label: "Tiles") {
                    FlowTags {
                        Tag(text: img.settings.tileSize == 0 ? "Auto" : "\(img.settings.tileSize) px")
                        if let n = img.tileCount { Tag(text: n == 1 ? "1 tile" : "\(n) tiles", mono: true) }
                    }
                }
            }
        }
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
                .buttonStyle(QVUButtonStyle(kind: .primary, height: Theme.sizePrimary, fill: true))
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
