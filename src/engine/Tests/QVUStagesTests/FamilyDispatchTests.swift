import MLXTestSupport
import XCTest
@testable import QVUStages
import SeedVR2MLX

/// Step C1: stage names of model families this build cannot run get an explicit error from the dispatch, never SeedVR2Engine.
final class FamilyDispatchTests: MLXTestCase {
    func testKandinskyAndLTXStagesAnswerNotAvailable() {
        for name in ["kandinsky", "ltx"] {
            var events: [String] = []
            let sink = EventSink.capturing { events.append($0) }
            XCTAssertThrowsError(try NativeStages.run(StageSpec(stage: name, input: "/nonexistent.mov", output: "/nonexistent-out.mov"), events: sink)) { e in
                XCTAssertEqual((e as? EngineError)?.message, "stage '\(name)' is not available in this build")
            }
            XCTAssertTrue(events.isEmpty, "the dispatch must not start any work")
        }
    }

    func testUnknownStageStillUnknown() {
        XCTAssertThrowsError(try NativeStages.run(StageSpec(stage: "nope", input: "a", output: "b"), events: EventSink.capturing { _ in })) { e in
            XCTAssertEqual((e as? EngineError)?.message, "unknown stage 'nope'")
        }
    }
}
