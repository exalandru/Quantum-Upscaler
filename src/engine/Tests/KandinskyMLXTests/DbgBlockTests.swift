import XCTest
import MLX
import MLXNN
import SeedVR2MLX
@testable import KandinskyMLX

// [DEBUG-kh] throwaway minimal repro
final class DbgBlockTests: XCTestCase {
    func testBlock() throws {
        setvbuf(stdout, nil, _IONBF, 0)
        let env = ProcessInfo.processInfo.environment
        let iters = Int(env["DBG_ITERS"] ?? "300")!
        let pre = Int(env["DBG_PRE"] ?? "0")!
        dbgTraceOn = env["DBG_TRACE"] == "1"
        dbgSplit = env["DBG_SPLIT"] == "1"
        let vae = try KPaths.loadVAE()
        let d = try loadArrays(url: try KPaths.golden("x4_9f", "vae_decode_and_blend.safetensors"))
        let z = toNTHWC(d["tile0.decode_in_latents_BCTHW"]!)
        for i in 0 ..< pre { _ = try vae.decode(z); print("[dbg] pre decode \(i)") }
        let store = try WeightStore(safetensors: KPaths.vaeWeights)
        let ws = KVAEWeights(store)
        let blk = try KResnetBlock3D("decoder.up.0.block.0", cin: 256, cout: 16, zq: 64, ws: ws, dtype: .float32)
        MLXRandom.seed(1)
        let h = MLXRandom.normal([1, 5, 512, 768, 256])
        let zq = z[0..., 0 ..< 2]
        eval(h, zq)
        let mode = env["DBG_MODE"] ?? "block"
        let extra = mode != "block" || env["DBG_EXTRA"] == "1"
        let h7 = extra ? MLXRandom.normal([1, 7, 512, 768, 256]) : MLXArray(0)
        let rconv = KConv(weightPT: MLXRandom.normal([16, 256, 3, 3, 3]) * 0.05, bias: MLXRandom.normal([16]), padH: 1, padW: 1, dtype: .float32)
        eval(h7)
        print("[dbg] \(mode) loop \(iters)")
        var worst = 0.0
        let t0 = Date()
        for i in 0 ..< iters {
            blk.reset()
            let t = Date()
            let y: MLXArray
            switch mode {
            case "causal": blk.conv1.reset(); y = blk.conv1(h)
            case "kconv": y = blk.conv1.conv(h7)
            case "rconv": y = rconv(h7)
            default: y = blk(h, zq: zq)
            }
            if i % 20 == 0 { print("[dbg] iter \(i)") }
            eval(y)
            let dt = Date().timeIntervalSince(t)
            if dt > worst { worst = dt; print("[dbg] iter \(i) new worst \(String(format: "%.3f", dt))") }
        }
        print("[dbg] done \(iters) in \(Date().timeIntervalSince(t0)) s, worst \(worst)")
    }
}
