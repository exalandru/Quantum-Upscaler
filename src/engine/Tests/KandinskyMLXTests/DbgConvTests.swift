import XCTest
import MLX
import MLXNN
@testable import KandinskyMLX

// [DEBUG-kh] throwaway minimal repro
final class DbgConvTests: XCTestCase {
    func testConv() throws {
        setvbuf(stdout, nil, _IONBF, 0)
        let env = ProcessInfo.processInfo.environment
        let iters = Int(env["DBG_ITERS"] ?? "100")!
        let cin = Int(env["DBG_CIN"] ?? "256")!, cout = Int(env["DBG_COUT"] ?? "16")!
        let h = Int(env["DBG_H"] ?? "512")!, w = Int(env["DBG_W"] ?? "768")!
        let tf = Int(env["DBG_T"] ?? "7")!
        MLXRandom.seed(1)
        let conv = KConv(weightPT: MLXRandom.normal([cout, cin, 3, 3, 3]) * 0.05, bias: MLXRandom.normal([cout]), padH: 1, padW: 1, dtype: .float32)
        let x = MLXRandom.normal([1, tf, h, w, cin])
        eval(x)
        print("[dbg] KConv \(x.shape) \(cin)->\(cout) iters \(iters)")
        var worst = 0.0
        let t0 = Date()
        for i in 0 ..< iters {
            let t = Date()
            let y = conv(x)
            eval(y)
            let dt = Date().timeIntervalSince(t)
            if dt > worst { worst = dt; print("[dbg] iter \(i) new worst \(String(format: "%.3f", dt))") }
        }
        print("[dbg] done \(iters) in \(Date().timeIntervalSince(t0)) s, worst \(worst)")
    }
}
