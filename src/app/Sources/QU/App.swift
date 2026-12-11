import SwiftUI
import AppKit

/// Finder "Open With" / `open -a "Quantum Upscaler" clip.mov` / dock drops arrive here as one batch (a WindowGroup's onOpenURL
/// would be called per file and open a window for each).
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// A model downloading: warn first (Quit pauses it, the next launch offers Resume; Keep downloading stays).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated { AppModel.shared.models.terminateReply() }
    }

    /// No engine process may outlive the app: the warm preview servers are stopped, and the running queue step and a one-shot preview
    /// render are signalled (SIGTERM to their process group). The queue job is left as a crash would leave it.
    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            let m = AppModel.shared
            m.queue.stopForQuit(); m.lane.cancelRender()
            m.mlxServer.stop(); m.image.renderer.stopForGPU()
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        Task { @MainActor in AppModel.shared.openFiles(urls) }
    }
}

@main
struct QUApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel.shared

    var body: some Scene {
        Window("Quantum Upscaler", id: "main") {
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
