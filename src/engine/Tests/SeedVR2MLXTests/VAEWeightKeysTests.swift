import MLXTestSupport
import XCTest
import MLX
@testable import SeedVR2MLX

final class VAEWeightKeysTests: MLXTestCase {
    /// The explicit key table must match the checkpoint exactly: nothing missing, nothing silently ignored.
    func testKeyTableEqualsCheckpoint() throws {
        let ws = try WeightStore(safetensors: try Paths.requireVAE())
        let expected = Set(vaeExpectedKeys())
        let actual = Set(ws.keys)
        XCTAssertEqual(expected.subtracting(actual), [], "keys the model wants but the file lacks")
        XCTAssertEqual(actual.subtracting(expected), [], "keys in the file the model ignores")
        XCTAssertEqual(actual.count, 250)
    }

    func testLoaderConsumesEverything() throws {
        let vae = try SeedVR2VAE.load(from: try Paths.requireVAE(), dtype: .float16)   // finish() throws on leftovers
        XCTAssertEqual(vae.cfg.blockOut, [128, 256, 512, 512])
        XCTAssertEqual(vae.cfg.temporalDownBlocks, [1, 2])
        XCTAssertEqual(vae.cfg.temporalUpBlocks, [0, 1])
    }

    func testMissingKeyIsAnError() throws {
        var t = try loadSafetensors(try Paths.requireVAE())   // the store blob has no file extension: loadSafetensors, not loadArrays
        t.removeValue(forKey: "decoder.conv_out.bias")
        XCTAssertThrowsError(try SeedVR2VAE(weights: WeightStore(tensors: t)))
    }
}
