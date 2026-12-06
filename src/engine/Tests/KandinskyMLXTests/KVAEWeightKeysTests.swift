import MLXTestSupport
import XCTest
import MLX
import KandinskyMLX
@testable import SeedVR2MLX

final class KVAEWeightKeysTests: MLXTestCase {
    /// The explicit key table equals the checkpoint: nothing missing, nothing ignored, no key listed twice.
    func testKeyTableEqualsCheckpoint() throws {
        try KPaths.requireVAE()
        let expected = kvaeExpectedKeys()
        XCTAssertEqual(expected.count, Set(expected).count, "key table lists a key twice")
        let actual = Set(try WeightStore(safetensors: KPaths.vaeWeights).keys)
        XCTAssertEqual(Set(expected).subtracting(actual), [], "keys the model wants but the file lacks")
        XCTAssertEqual(actual.subtracting(expected), [], "keys in the file the model ignores")
        XCTAssertEqual(actual.count, 378)
    }

    /// The loader takes every checkpoint tensor exactly once (a second take throws, `finish()` fails on leftovers).
    func testLoaderConsumesEveryKeyExactlyOnce() throws {
        let vae = try KPaths.loadVAE()
        let store = try WeightStore(safetensors: KPaths.vaeWeights)
        XCTAssertEqual(vae.consumedKeys.count, store.keys.count)
        XCTAssertEqual(Set(vae.consumedKeys).count, vae.consumedKeys.count, "a key was consumed twice")
        XCTAssertEqual(Set(vae.consumedKeys), Set(store.keys))
        XCTAssertEqual(vae.config.encoderBlockOut, [16, 128, 256, 512, 1024])
        XCTAssertEqual(vae.config.decoderBlockOut, [16, 256, 512, 1024, 2048])
        XCTAssertEqual(vae.config.scalingFactor, 0.910344, accuracy: 1e-6)
    }

    func testMissingKeyIsAnError() throws {
        try KPaths.requireVAE()
        var t = try loadArrays(url: KPaths.vaeWeights)
        t.removeValue(forKey: "decoder.conv_out.conv.bias")
        XCTAssertThrowsError(try KandinskyVAE(weights: WeightStore(tensors: t)))
    }

    func testUnusedKeyIsAnError() throws {
        try KPaths.requireVAE()
        var t = try loadArrays(url: KPaths.vaeWeights)
        t["decoder.surplus"] = MLXArray(0)
        XCTAssertThrowsError(try KandinskyVAE(weights: WeightStore(tensors: t)))
    }
}
