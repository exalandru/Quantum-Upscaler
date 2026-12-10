import Foundation
import MLX
import MLXTestSupport
import XCTest
@testable import DRCTMLX

enum DRCTPaths {
    static var goldens: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QU_GOLDENS"] ?? "$QUANTUM_DEV_DATA/QU/goldens")
            .appendingPathComponent("drct")
    }
    /// The upstream checkpoint (1000 original keys), not the store's converted file: `$QU_WEIGHTS/drct/...`.
    static var weights: URL {
        URL(fileURLWithPath: ProcessInfo.processInfo.environment["QU_WEIGHTS"] ?? "$QUANTUM_DEV_DATA/QU/weights")
            .appendingPathComponent("drct/4xNomos2_hq_drct-l.safetensors")
    }
    static func requireWeights() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: weights.path), "DRCT upstream weights absent: \(weights.path) (set QU_WEIGHTS)")
    }
    static func golden(_ name: String) throws -> [String: MLXArray] {
        let u = goldens.appendingPathComponent("drct_\(name).safetensors")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: u.path), "DRCT golden absent: \(u.path) (goldens are frozen; no generator script is kept)")
        return try loadArrays(url: u)
    }
    /// Safetensors header keys read straight from the file (independent of MLX's loader).
    static func headerKeys(_ url: URL) throws -> [String] {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        let n = try h.read(upToCount: 8)!.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let json = try JSONSerialization.jsonObject(with: try h.read(upToCount: Int(n))!) as! [String: Any]
        return json.keys.filter { $0 != "__metadata__" }.sorted()
    }
}

func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
    let a = a.asType(.float32), b = b.asType(.float32)
    let num = sqrt(((a - b) * (a - b)).sum()).item(Float.self)
    let den = sqrt((b * b).sum()).item(Float.self)
    return num / max(den, 1e-30)
}
func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) }

final class DRCTKeyTests: MLXTestCase {
    func testKeyTableEqualsCheckpoint() throws {
        try DRCTPaths.requireWeights()
        let store = try DRCTWeights(safetensors: DRCTPaths.weights)
        _ = try DRCT(weights: store)                       // throws on any missing / unused / mis-shaped key
        let header = try DRCTPaths.headerKeys(DRCTPaths.weights)
        XCTAssertEqual(store.consumed.sorted(), header)
        XCTAssertEqual(Set(store.consumed).count, store.consumed.count, "a key was consumed twice")
        XCTAssertEqual(header.count, 1000)
        print("key table: \(store.consumed.count) keys consumed once each == checkpoint header keys")
    }

    func testUnusedKeyFails() throws {
        try DRCTPaths.requireWeights()
        var t = try loadArrays(url: DRCTPaths.weights)
        t["layers.0.bogus"] = MLXArray(0)
        XCTAssertThrowsError(try DRCT(weights: DRCTWeights(tensors: t)))
        var t2 = try loadArrays(url: DRCTPaths.weights)
        t2["norm.bias"] = nil
        XCTAssertThrowsError(try DRCT(weights: DRCTWeights(tensors: t2)))
    }
}

final class DRCTParityTests: MLXTestCase {
    static let stageOrder: [String] = ["padded_input", "conv_first"] + (0..<12).map { String(format: "rdg%02d", $0) }
        + ["norm_unembed", "after_body", "before_upsample", "upsample"]
    static let swinStages = (1...5).map { "rdg00_swin\($0)" }

    /// Golden tensor in the Swift (channels-last) layout; token tensors [1,HW,C] reshaped to the padded map.
    static func nhwc(_ g: MLXArray, hp: Int, wp: Int) -> MLXArray {
        g.ndim == 3 ? g.reshaped(1, hp, wp, g.dim(2)) : g.transposed(0, 2, 3, 1)
    }

    func runParity(_ name: String) throws {
        try DRCTPaths.requireWeights()
        let g = try DRCTPaths.golden(name)
        let model = try DRCT(safetensors: DRCTPaths.weights)
        let x = g["input"]!.transposed(0, 2, 3, 1)
        let hp = g["padded_input"]!.dim(2), wp = g["padded_input"]!.dim(3)
        var rows: [(String, Float, Float)] = []
        let out = model.upscale4x(x) { key, val in
            guard let ref = g[key] else { return }
            let r = Self.nhwc(ref, hp: hp, wp: wp)
            rows.append((key, relL2(val, r), maxAbs(val, r)))
        }
        let ref = g["output"]!.transposed(0, 2, 3, 1)
        XCTAssertEqual(out.shape, ref.shape)
        let finalRel = relL2(out, ref), finalMax = maxAbs(out, ref)
        print("DRCT parity fp32 [\(name)]:")
        for (k, r, m) in rows { print(String(format: "  %-16@ relL2 %.3e  maxAbs %.3e", k as NSString, r, m)) }
        print(String(format: "  %-16@ relL2 %.3e  maxAbs %.3e", "output" as NSString, finalRel, finalMax))
        let got = Set(rows.map(\.0))
        for k in Self.stageOrder + Self.swinStages { XCTAssertTrue(got.contains(k), "stage \(k) not traced") }
        for (k, r, _) in rows { XCTAssertLessThanOrEqual(r, 1e-4, "\(name) stage \(k)") }
        XCTAssertLessThanOrEqual(finalMax, 1e-3, "\(name) final max abs")
        XCTAssertLessThanOrEqual(finalRel, 1e-4, "\(name) final rel L2")
    }

    func testParity64x48() throws { try runParity("64x48") }
    func testParity32x32() throws { try runParity("32x32") }
    func testParity37x29PaddedPath() throws { try runParity("37x29") }

    func testFP16FinalRelL2() throws {
        try DRCTPaths.requireWeights()
        let model = try DRCT(safetensors: DRCTPaths.weights, dtype: .float16)
        for name in ["64x48", "37x29"] {
            let g = try DRCTPaths.golden(name)
            let out = model.upscale4x(g["input"]!.transposed(0, 2, 3, 1))
            XCTAssertEqual(out.dtype, .float32)
            let ref = g["output"]!.transposed(0, 2, 3, 1)
            let r = relL2(out, ref)
            print(String(format: "DRCT fp16 vs golden [%@]: final relL2 %.3e maxAbs %.3e", name, r, maxAbs(out, ref)))
            XCTAssertLessThanOrEqual(r, 5e-3, name)
        }
    }
}

final class DRCTShapeTests: MLXTestCase {
    func testOddSizes() throws {
        try DRCTPaths.requireWeights()
        let model = try DRCT(safetensors: DRCTPaths.weights)
        for (h, w) in [(9, 17), (1, 1), (16, 16), (33, 5)] {
            let x = MLXRandom.uniform(low: 0, high: 1, [1, h, w, 3])
            let y = model.upscale4x(x)
            eval(y)
            XCTAssertEqual(y.shape, [1, 4 * h, 4 * w, 3], "\(w)x\(h)")
            XCTAssertEqual(y.dtype, .float32)
            XCTAssertFalse(y.asType(.float32).sum().item(Float.self).isNaN)
        }
        print("odd sizes: 17x9 -> 68x36 ok")
    }

    func testPadMatchesSpandrelRule() {
        // 3 wide, window 16: reflect clamps to w-1 = 2 columns, the rest replicates the last reflected column.
        let x = MLXArray([Float(0), 1, 2]).reshaped(1, 1, 3, 1)
        let p = DRCTGeometry.padBottomRight(x, multiple: 16)
        let v = p[0, 0, 0..., 0].asArray(Float.self)   // first row; height 1 pads too (replicate)
        XCTAssertEqual(v.count, 16)
        XCTAssertEqual(Array(v[0..<5]), [0, 1, 2, 1, 0])
        XCTAssertTrue(v[5...].allSatisfy { $0 == 0 })
    }
}
