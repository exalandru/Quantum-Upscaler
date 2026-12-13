import Foundation

/// The one line shown in the queue when saved jobs or tabs were written by a version this one cannot read. They stay on disk untouched.
public enum UnreadableSaved {
    public static func sentence(jobs: Int, tabs: Int) -> String? {
        func noun(_ n: Int, _ one: String, _ many: String) -> String { "\(n) saved \(n == 1 ? one : many)" }
        let tail = "could not be read by this version of Quantum Upscaler."
        switch (jobs > 0, tabs > 0) {
        case (false, false): return nil
        case (true, false): return "\(noun(jobs, "job", "jobs")) \(tail)"
        case (false, true): return "\(noun(tabs, "tab", "tabs")) \(tail)"
        case (true, true): return "\(noun(jobs, "job", "jobs")) and \(tabs) saved \(tabs == 1 ? "tab" : "tabs") \(tail)"
        }
    }
}
