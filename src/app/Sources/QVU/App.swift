import SwiftUI
import AppKit

/// Finder "Open With" / `open -a "Quantum Video Upscaler" clip.mov` / dock drops arrive here as one batch (a WindowGroup's onOpenURL
/// would be called per file and open a window for each).
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// The warm MLX preview engine must not outlive the app.
    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { AppModel.shared.mlxServer.stop(); AppModel.shared.image.renderer.stopForGPU() }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        Task { @MainActor in AppModel.shared.openFiles(urls) }
    }
}

@main
struct QVUApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel.shared

    var body: some Scene {
        Window("Quantum Video Upscaler", id: "main") {
            MainView(app: model)
                .frame(minWidth: 1180, minHeight: 760)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open…") { model.openPanel() }.keyboardShortcut("o")
            }
            CommandGroup(replacing: .saveItem) {
                Button(model.mode == .image ? "Close Image" : "Close Tab") {
                    if model.mode == .image { if let id = model.image.currentID { model.image.close(id) } } else { model.closeTab() }
                }.keyboardShortcut("w").disabled(model.mode == .image ? model.image.current == nil : model.tab == nil)
            }
        }
    }
}
