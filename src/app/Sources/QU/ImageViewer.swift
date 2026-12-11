import SwiftUI
import AppKit
import QUCore

/// Image mode, centre (the image viewer, now part of Upscaler): viewer bar, stage (Split / Side by side / A-B, zoom overlay, navigator, region) and the image strip.
struct ImageViewerView: View {
    @Bindable var app: AppModel
    var body: some View {
        VStack(spacing: Theme.s3) {
            ImageViewerBar(app: app)
            ImageStageView(app: app)
            ImageStripView(app: app)
        }
        .padding(Theme.s3)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.bg)
    }
}

struct ImageViewerBar: View {
    @Bindable var app: AppModel
    var img: ImageSession { app.image }
    var body: some View {
        HStack(spacing: Theme.s2) {
            SegmentedPill(options: ViewerMode.allCases, label: { $0.rawValue }, selection: Bindable(img).viewMode)
            picker(prefix: "A", side: img.sideA) { img.sideA = $0 }
            Text("vs").font(Theme.fontMD()).foregroundStyle(Theme.faint).fixedSize()
            picker(prefix: "B", side: img.sideB) { img.sideB = $0 }
            Spacer(minLength: 0)
            HStack(spacing: 8) {
                Text("Preview region").font(Theme.fontSM()).lineLimit(1).fixedSize()
                QUSwitch(isOn: Bindable(img).previewRegionOn)
            }
            .padding(.leading, 12).padding(.trailing, 8).frame(height: Theme.sizeL)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(img.previewRegionOn ? Theme.accentTint : Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(img.previewRegionOn ? Theme.accentLine : Theme.line, lineWidth: 1))
        }
    }
    /// A / B: a menu with the sides listed by section (Source; Preview region: stages and Final; Finished jobs: their stage pictures and Final).
    func picker(prefix: String, side: ImageSide, set: @escaping (ImageSide) -> Void) -> some View {
        let opts = img.sideOptions
        let title = opts.first { $0.side == side }?.title ?? "Source"
        return SelectMenu(title: "\(prefix) · \(title)") {
            ForEach([ImageSideSection.source, .previewRegion, .finishedJobs], id: \.self) { sec in
                let items = opts.filter { $0.section == sec }
                if !items.isEmpty {
                    Section(sec.rawValue) {
                        ForEach(Array(items.enumerated()), id: \.offset) { _, o in
                            // a Toggle draws the check mark of the picked side in the native menu
                            Toggle(isOn: Binding(get: { o.side == side }, set: { _ in set(o.side) })) {
                                Text("\(prefix) · \(o.label)")
                                if let d = o.detail { Text(d) }
                            }
                        }
                    }
                }
            }
        }
    }
}

struct ImageStageView: View {
    @Bindable var app: AppModel
    var img: ImageSession { app.image }

    var body: some View {
        GeometryReader { g in
            ZStack {
                Color.black
                if let c = img.current { content(c, size: g.size) } else { dropZone }
                if let t = app.toast { ToastBadge(text: t) }
            }
            .frame(width: g.size.width, height: g.size.height)
            .coordinateSpace(name: "imagestage")
            .animation(.easeOut(duration: 0.2), value: app.toast)
            .clipShape(RoundedRectangle(cornerRadius: Theme.radiusXl))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radiusXl))
            .shadow(color: .black.opacity(0.6), radius: 12, y: 8)
            .onAppear { img.viewportSize = g.size }
            .onChange(of: g.size) { _, s in img.viewportSize = s }
        }
    }

    var dropZone: some View {
        VStack(spacing: 14) {
            Image(systemName: "photo.on.rectangle").font(.system(size: 30, weight: .light)).foregroundStyle(Theme.faint).frame(height: 44)
            Text("Drop images here").font(.system(size: 17, weight: .semibold)).foregroundStyle(Theme.text)
            Text("PNG, JPEG, HEIC, TIFF, JPEG 2000 — one or many").font(Theme.fontMD()).foregroundStyle(Theme.muted)
            Button { app.openPanel() } label: { HStack(spacing: 8) { Image(systemName: "folder").font(.system(size: 13, weight: .medium)); Text("Open…") } }
                .buttonStyle(QUButtonStyle())
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])).padding(22))
    }

    @ViewBuilder func content(_ c: OpenImage, size: CGSize) -> some View {
        let split = img.splitFraction
        ZStack {
            switch img.viewMode {
            case .split:
                pane(img.sideA, c, size)
                pane(img.sideB, c, size).mask(alignment: .trailing) { Rectangle().frame(width: size.width * (1 - split)) }
                splitHandle(size)
            case .sideBySide:
                HStack(spacing: 2) {
                    pane(img.sideA, c, CGSize(width: size.width / 2 - 1, height: size.height)).frame(width: size.width / 2 - 1).clipped()
                    pane(img.sideB, c, CGSize(width: size.width / 2 - 1, height: size.height)).frame(width: size.width / 2 - 1).clipped()
                }
            case .ab:
                pane(img.abShowsB ? img.sideB : img.sideA, c, size).onTapGesture { img.abShowsB.toggle() }
            }
            if img.zoom != .fit, img.previewRegionOn, let r = regionRect(c, size) { regionOutline(r) }
            labels(c)
            VStack { Spacer(); HStack { zoomOverlay; Spacer() } }.padding(14)
            if img.zoom != .fit { navigator(c).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing).padding(.trailing, 14).padding(.bottom, 50) }
        }
    }

    // MARK: picture

    func fitSize(_ c: OpenImage, _ box: CGSize) -> CGSize {
        let ar = CGFloat(c.probe.width) / CGFloat(c.probe.height)
        return ar > box.width / box.height ? CGSize(width: box.width, height: box.width / ar) : CGSize(width: box.height * ar, height: box.height)
    }

    /// One side: aspect-fit at Fit; at 100 / 200 % the source drawn at z × its pixel size around the view centre. A finished job's output is a
    /// whole picture; the preview is only the rendered region, so it is drawn over the source inside that region (A and B stay aligned).
    func pane(_ side: ImageSide, _ c: OpenImage, _ box: CGSize) -> some View {
        let maxPixel = img.zoom == .fit ? 2400 : 4096
        let disp: CGSize = {
            if let z = img.zoom.factor { return CGSize(width: CGFloat(c.probe.width) * z, height: CGFloat(c.probe.height) * z) }
            return fitSize(c, box)
        }()
        let ctr = img.shownCenter(in: box)
        let off = CGSize(width: (0.5 - ctr.x) * disp.width, height: (0.5 - ctr.y) * disp.height)
        // A finished job's picture is a whole one; a preview side is only the rendered region, drawn over the source inside that region.
        let isJob: Bool = { switch side { case .job, .jobStage: return true; default: return false } }()
        let mainURL: URL = isJob ? (img.imageURL(for: side) ?? c.url) : c.url
        let main = ThumbCache.image(mainURL, maxPixel: maxPixel)
        var patch: (image: NSImage, rect: CGRect)?
        let isPreview: Bool = { switch side { case .previewStage, .previewFinal: return true; default: return false } }()
        if isPreview, case .ready(_, _, let r) = img.previewState, let url = img.imageURL(for: side), let pi = ThumbCache.image(url, maxPixel: 2048) {
            let sx = disp.width / CGFloat(c.probe.width), sy = disp.height / CGFloat(c.probe.height)
            patch = (pi, CGRect(x: CGFloat(r.x) * sx, y: CGFloat(r.y) * sy, width: CGFloat(r.w) * sx, height: CGFloat(r.h) * sy))
        }
        return ZStack {
            ZStack(alignment: .topLeading) {
                if let main { Image(nsImage: main).resizable().interpolation(img.zoom == .fit ? .high : .none).frame(width: disp.width, height: disp.height) }
                if let patch {
                    Image(nsImage: patch.image).resizable().interpolation(img.zoom == .fit ? .high : .none)
                        .frame(width: patch.rect.width, height: patch.rect.height).offset(x: patch.rect.minX, y: patch.rect.minY)
                }
            }
            .frame(width: disp.width, height: disp.height)
            .offset(img.zoom == .fit ? .zero : off)
            .allowsHitTesting(false)      // at 100 / 200 % the picture is far larger than the stage: clipped() does not clip hits,
        }                                 // so it would swallow clicks on the settings column and the strip
        .frame(width: box.width, height: box.height).clipped().contentShape(Rectangle())
    }

    func splitHandle(_ size: CGSize) -> some View {
        let x = size.width * img.splitFraction
        return ZStack {
            Rectangle().fill(Theme.text).frame(width: 2)
            Image(systemName: "arrow.left.and.right").font(.system(size: 12, weight: .medium)).foregroundStyle(Theme.text)
                .frame(width: 34, height: 34).background(Circle().fill(Theme.bg.opacity(0.75)))
                .overlay(Circle().stroke(Theme.text.opacity(0.3), lineWidth: 1))
        }
        .frame(width: 40, height: size.height).contentShape(Rectangle())
        .position(x: x, y: size.height / 2)
        .highPriorityGesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("imagestage")).onChanged { v in img.splitFraction = min(1, max(0, Double(v.location.x / size.width))) })
    }

    // MARK: labels / overlays

    func labels(_ c: OpenImage) -> some View {
        VStack { HStack(alignment: .top) {
            label { sideLabel("A", img.sideA, c) }
            Spacer(minLength: 0)
            label { bLabel(c) }
        }; Spacer() }.padding(14)
    }
    /// What a side is called on the viewer (the picker's label without the `A · ` prefix) plus the time of a ready preview.
    func sideText(_ side: ImageSide, _ c: OpenImage) -> String {
        switch side {
        case .source: return "Source · \(c.probe.width)×\(c.probe.height)"
        case .previewStage, .previewFinal, .jobStage, .job:
            return img.sideOptions.first { $0.side == side }?.label ?? "Preview"
        }
    }
    func aText(_ c: OpenImage) -> String { sideText(img.sideA, c) }
    func b(_ s: String) -> some View { Text(s).fontWeight(.semibold).foregroundStyle(Theme.text) }
    func isPreviewSide(_ side: ImageSide) -> Bool { switch side { case .previewStage, .previewFinal: true; default: false } }

    /// The preview state a preview side adds to its label: `· 4.1 s`, `· region · stage 2/3 rendering…`, `· waiting for the queue`, `not installed`.
    @ViewBuilder func previewSuffix(_ side: ImageSide, _ c: OpenImage) -> some View {
        let name = sideText(side, c)
        switch img.previewState {
        case .notInstalled: Text(name); Tag(text: "not installed", style: .down, height: 18)
        case .rendering(let k, let n): Spinner(); Text(n > 1 ? "region · stage \(k)/\(n) rendering…" : "\(name) · region · rendering…")
        case .paused: Text("\(name) · waiting for the queue")
        case .ready(_, let sec, _): Text("\(name) · \(PreviewLabel.time(sec))")
        case .failed(let m): Text("Preview failed").foregroundStyle(Theme.down).help(m)
        case .idle: Text(img.previewRegionOn ? name : "Preview off")
        }
    }
    @ViewBuilder func sideLabel(_ prefix: String, _ side: ImageSide, _ c: OpenImage) -> some View {
        b(prefix)
        if isPreviewSide(side) { previewSuffix(side, c) } else { Text(sideText(side, c)) }
    }
    @ViewBuilder func bLabel(_ c: OpenImage) -> some View {
        if img.viewMode == .ab && !img.abShowsB {
            b("A"); Text("(click for B)")
        } else {
            sideLabel("B", img.sideB, c)
        }
    }
    func label<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        HStack(spacing: 8) { content() }
            .font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1).fixedSize()
            .padding(.horizontal, 10).padding(.vertical, 5)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Color(hex: 0x0d1117, opacity: 0.72)))
    }

    var zoomOverlay: some View {
        HStack(spacing: 2) {
            ForEach(ImageZoom.allCases, id: \.self) { z in
                Button { img.zoom = z } label: {
                    Text(z.label).font(Theme.fontXS()).foregroundStyle(img.zoom == z ? Theme.text : Theme.muted)
                        .padding(.horizontal, 10).frame(height: Theme.sizeS)
                        .background(RoundedRectangle(cornerRadius: 7).fill(img.zoom == z ? Theme.raised : .clear))
                        .contentShape(Rectangle())
                }.buttonStyle(.plain)
            }
        }
        .padding(2).background(RoundedRectangle(cornerRadius: 9).fill(Theme.overlayFill))
    }

    /// The preview region on screen (display points inside the stage), nil at Fit.
    func regionRect(_ c: OpenImage, _ size: CGSize) -> CGRect? {
        guard let z = img.zoom.factor, let r = img.previewRegion else { return nil }
        let dispW = CGFloat(c.probe.width) * z, dispH = CGFloat(c.probe.height) * z
        let ctr = img.shownCenter(in: size)
        let ox = size.width / 2 - ctr.x * dispW, oy = size.height / 2 - ctr.y * dispH
        return CGRect(x: ox + CGFloat(r.x) * z, y: oy + CGFloat(r.y) * z, width: CGFloat(r.w) * z, height: CGFloat(r.h) * z)
    }
    func regionOutline(_ r: CGRect) -> some View {
        let reg = img.previewRegion
        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 4).stroke(Theme.accent, style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
            HStack(spacing: 6) {
                Image(systemName: "cube").font(.system(size: 11, weight: .medium))
                Text("region \(reg?.w ?? 0)×\(reg?.h ?? 0) of source").font(Theme.fontXS())
            }
            .foregroundStyle(Theme.accent).padding(.horizontal, 9).frame(height: Theme.sizeTag)
            .background(Capsule().fill(Color(hex: 0x0d1117, opacity: 0.82))).padding(8)
        }
        .frame(width: r.width, height: r.height)
        .position(x: r.midX, y: r.midY)
        .allowsHitTesting(false)
    }

    func navigator(_ c: OpenImage) -> some View {
        let navW: CGFloat = 164
        let navH = (navW * CGFloat(c.probe.height) / CGFloat(c.probe.width)).rounded()
        let z = img.zoom.factor ?? 1
        let vw = min(1, img.viewportSize.width / (CGFloat(c.probe.width) * z)), vh = min(1, img.viewportSize.height / (CGFloat(c.probe.height) * z))
        let ctr = img.shownCenter(in: img.viewportSize), cx = ctr.x, cy = ctr.y
        return VStack(spacing: 4) {
            ZStack(alignment: .topLeading) {
                if let t = ThumbCache.image(c.url, maxPixel: 400) { Image(nsImage: t).resizable().scaledToFill().frame(width: navW, height: navH).clipped() }
                RoundedRectangle(cornerRadius: 3).stroke(Theme.text, lineWidth: 1.5)
                    .frame(width: navW * vw, height: navH * vh)
                    .offset(x: navW * max(0, min(1 - vw, cx - vw / 2)), y: navH * max(0, min(1 - vh, cy - vh / 2)))
            }
            .frame(width: navW, height: navH).clipShape(RoundedRectangle(cornerRadius: 6))
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                let p = CGPoint(x: max(0, min(1, v.location.x / navW)), y: max(0, min(1, v.location.y / navH)))
                img.viewCenter = p
                img.viewCenter = img.shownCenter(in: img.viewportSize)   // stored as shown: no dead zone at the edges
            })
            Text("\(img.zoom.percent)% · drag to move").font(Theme.mono).foregroundStyle(Theme.faint)
        }
        .padding(6).frame(width: 176)
        .background(RoundedRectangle(cornerRadius: 10).fill(Theme.overlayFill))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.text.opacity(0.12), lineWidth: 1))
    }
}

// MARK: - Image strip

struct ImageStripView: View {
    @Bindable var app: AppModel
    var img: ImageSession { app.image }
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: Theme.s2) {
                HeaderLabel(text: "Images")
                Tag(text: img.images.isEmpty ? "none open" : "\(img.images.count) open")
                Spacer(minLength: 0)
                if img.images.count >= 2 { Hint(text: "⌘-click or Shift-click to select several") }
            }
            ScrollView(.horizontal, showsIndicators: true) {
                HStack(alignment: .top, spacing: 10) {
                    ForEach(img.images) { i in thumb(i) }
                    Button { app.openPanel() } label: {
                        Image(systemName: "plus").font(.system(size: 13, weight: .medium)).foregroundStyle(Theme.muted)
                            .frame(width: 104, height: 66)
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.line, style: StrokeStyle(lineWidth: 1.5, dash: [5, 4])))
                            .contentShape(Rectangle())
                    }.buttonStyle(.plain).help("Open (⌘O) — or drop files anywhere")
                }
                .padding(.bottom, 2)
            }
        }
        .padding(.init(top: 10, leading: Theme.s3, bottom: 12, trailing: Theme.s3))
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }

    func thumb(_ i: OpenImage) -> some View {
        let cur = i.id == img.currentID, sel = img.selection.contains(i.id)
        let done = img.jobCount(for: i)
        return VStack(alignment: .leading, spacing: 4) {
            Group {
                if let t = ThumbCache.image(i.url, maxPixel: 240) { Image(nsImage: t).resizable().scaledToFill() } else { Theme.raised }
            }
            .frame(width: 104, height: 66).clipped()
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(cur ? Theme.accent : (sel ? Theme.accentLine : .clear), lineWidth: 2))
            .overlay(alignment: .topLeading) {
                if sel {
                    Image(systemName: "checkmark").font(.system(size: 10, weight: .bold)).foregroundStyle(Color(hex: 0x06121f))
                        .frame(width: 18, height: 18).background(Circle().fill(Theme.accent)).padding(5)
                }
            }
            .overlay(alignment: .bottomTrailing) {
                if done > 0 {
                    HStack(spacing: 3) { Image(systemName: "checkmark").font(.system(size: 8, weight: .bold)); Text("\(done)").font(.system(size: 10, design: .monospaced)) }
                        .foregroundStyle(Theme.live).padding(.horizontal, 6).frame(height: 18)
                        .background(Capsule().fill(Color(hex: 0x0d1117, opacity: 0.82))).padding(4)
                }
            }
            Text(i.name).font(.system(size: 11)).foregroundStyle(cur ? Theme.text : Theme.muted).lineLimit(1).truncationMode(.tail).frame(width: 104, alignment: .leading)
        }
        .frame(width: 104)
        .contentShape(Rectangle())
        // ⌘-click and Shift-click toggle the image in the selection; a plain click selects only it.
        .gesture(TapGesture().modifiers(.command).onEnded { img.select(i.id, extend: true) }
            .exclusively(before: TapGesture().modifiers(.shift).onEnded { img.select(i.id, extend: true) }
                .exclusively(before: TapGesture().onEnded { img.select(i.id, extend: false) })))
        .contextMenu { Button("Close") { img.close(i.id) } }
        .help(i.name)
    }
}
