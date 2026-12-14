import Foundation

/// Root of the developer data (golden references, real-weight checkpoints): `QUANTUM_DEV_DATA`.
/// Unset, every path points at a folder that does not exist, so the tests that need it skip with the reason.
public enum DevData {
    public static func path(_ subtree: String) -> String {
        let root = ProcessInfo.processInfo.environment["QUANTUM_DEV_DATA"].flatMap { $0.isEmpty ? nil : $0 } ?? "/QUANTUM_DEV_DATA-not-set"
        return root + "/" + subtree
    }
}
