import XCTest
import MLX
import SeedVR2MLX
@testable import KandinskyMLX

// [DEBUG-kh] throwaway
final class DbgTests: XCTestCase {
    func testDbg() throws {
        setvbuf(stdout, nil, _IONBF, 0)
        let env = ProcessInfo.processInfo.environment
        let n = Int(env["DBG_N"] ?? "1")!
        dbgTraceOn = env["DBG_TRACE"] == "1"
        let t0 = Date()
        func ts() -> String { String(format: "%.2f", Date().timeIntervalSince(t0)) }
        let vae = try KPaths.loadVAE()
        print("[dbg] loaded \(ts())")
        let d = try loadArrays(url: try KPaths.golden("x4_9f", "vae_decode_and_blend.safetensors"))
        let z = toNTHWC(d["tile0.decode_in_latents_BCTHW"]!)
        if env["DBG_EVALZ"] == "1" { eval(z); print("[dbg] z eval \(ts())") }
        for i in 0 ..< n {
            print("[dbg] decode \(i) start \(ts())")
            let y = try vae.decode(z)
            print("[dbg] decode \(i) done \(ts())")
            if env["DBG_PARITY"] == "1" {
                let p = parity(y, toNTHWC(d["tile0.vae_decode_raw"]!))
                print("[dbg] parity \(p) \(ts())")
            }
        }
    }
}
