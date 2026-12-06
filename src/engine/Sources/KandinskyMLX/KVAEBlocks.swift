// Kandinsky 6.0 VSR 2.0 K-VAE building blocks (MLX, channels-last [B, T, H, W, C]).
// Reference: diffusers 12d5c7a53a7c7673c07f834d7f4149973fe94455,
//   src/diffusers/models/autoencoders/autoencoder_kandinsky6_sr.py (Kandinsky6SRCausalConv3d, Kandinsky6VAERMSNorm,
//   Kandinsky6SRSpatialNorm3D, Kandinsky6SRResnetBlock3D, Kandinsky6SRDownsample, Kandinsky6SRUpsample).
import Foundation
import MLX
import MLXFast
import MLXNN
import class SeedVR2MLX.WeightStore

/// `WeightStore` front-end that hands every checkpoint key out at most once (`WeightStore.finish()` then proves each
/// was consumed at least once, so together: exactly once).
final class KVAEWeights {
    let store: WeightStore
    private(set) var taken: [String] = []
    private var seen = Set<String>()
    init(_ store: WeightStore) { self.store = store }

    func take(_ key: String, shape: [Int]? = nil) throws -> MLXArray {
        guard seen.insert(key).inserted else { throw KVAEError.duplicateTake(key) }
        taken.append(key)
        return try store.take(key, shape: shape)
    }
    func finish() throws { try store.finish() }
}

/// Convolution over [B, T, H, W, C] as `kt` 2D convolutions (frames folded into the batch) summed over the temporal
/// taps. A single `conv3d` would unfold the input 27-fold in MLX's GPU path; this keeps the working set at one tap.
struct KConv {
    let weight: MLXArray          // [O, kt, kh, kw, I]
    let bias: MLXArray
    let kt: Int, kh: Int, kw: Int
    let strideT: Int, strideS: Int
    let padH: Int, padW: Int

    /// - Parameter weightPT: PyTorch layout [O, I, kt, kh, kw]. Pointwise (1x1x1) convolutions also run as `conv2d`:
    ///   MLX picks its matmul kernel by the row count, so a `matmul` would round differently for different segment sizes.
    init(weightPT: MLXArray, bias: MLXArray, strideT: Int = 1, strideS: Int = 1, padH: Int = 0, padW: Int = 0, dtype: DType) {
        let s = weightPT.shape
        kt = s[2]; kh = s[3]; kw = s[4]
        self.strideT = strideT; self.strideS = strideS; self.padH = padH; self.padW = padW
        weight = contiguous(weightPT.transposed(0, 2, 3, 4, 1).asType(dtype))
        self.bias = bias.asType(dtype)
        eval(weight, self.bias)     // convert now: the load cost and the resident size are not part of the first call
    }

    /// Valid convolution along time (the caller supplies the temporal context), zero padding in H and W.
    /// Output frames are independent, so a large call is split into frame groups of about `chunkElements`
    /// input elements and each group is evaluated before the next starts: the conv's internal buffers (MLX unfolds
    /// the input) never exceed one group, whatever the segment holds.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let to = (x.dim(1) - kt) / strideT + 1
        let perFrame = strideT * x.dim(2) * x.dim(3) * max(x.dim(4), weight.dim(0))
        let group = max(1, Int(Self.chunkElements) / perFrame)
        if to <= group { return apply(x) }
        var outs: [MLXArray] = []
        var o = 0
        while o < to {
            let n = min(group, to - o)
            let y = apply(x[0..., (o * strideT) ..< ((o + n - 1) * strideT + kt)])
            dbgEval("convchunk", y)
            outs.append(y)
            o += n
        }
        return concatenated(outs, axis: 1)
    }

    /// Elements per conv call above which the frames are processed in groups (2^27 = 512 MB of float32).
    nonisolated(unsafe) static var chunkElements = 1 << 27

    private func apply(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0), tf = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
        let to = (tf - kt) / strideT + 1
        var acc: MLXArray? = nil
        for dt in 0 ..< kt {
            let slab = x[0..., .stride(from: dt, to: dt + (to - 1) * strideT + 1, by: strideT)]
            let wdt = weight[0..., dt]   // [DEBUG-kh]
            let sl = slab.reshaped(n * to, h, w, c)   // [DEBUG-kh]
            if dbgSplit && weight.dim(0) == 16 && c == 256 { dbgEval("op-wslice", wdt); dbgEval("op-slab", sl) }   // [DEBUG-kh]
            let y = conv2d(sl, wdt, stride: IntOrPair(strideS), padding: IntOrPair((padH, padW)))
            if dbgSplit && weight.dim(0) == 16 && c == 256 { dbgEval("op-conv\(dt)", y) }   // [DEBUG-kh]
            acc = acc.map { $0 + y } ?? y
            if dbgSplit && weight.dim(0) == 16 && c == 256, dt > 0 { dbgEval("op-add\(dt)", acc!) }   // [DEBUG-kh]
        }
        let ho = acc!.dim(1), wo = acc!.dim(2), o = acc!.dim(3)
        return (acc! + bias).reshaped(n, to, ho, wo, o)
    }
}

/// Evaluates `a` now. The K-VAE keeps every command buffer small by settling after each convolution-sized step.
@inline(__always) func settle(_ a: MLXArray, _ tag: String = #function, line: Int = #line) -> MLXArray { dbgEval("settle:\(line)", a); return a }
// [DEBUG-kh] begin
nonisolated(unsafe) var dbgTraceOn = false
nonisolated(unsafe) var dbgCount = 0
nonisolated(unsafe) var dbgSplit = false
func dbgEval(_ tag: String, _ a: MLXArray...) {
    guard dbgTraceOn else { eval(a); return }
    dbgCount += 1
    let n = dbgCount
    print("[dbg] >\(n) \(tag) \(a.map { $0.shape })")
    let t0 = Date()
    eval(a)
    print("[dbg] <\(n) \(String(format: "%.3f", Date().timeIntervalSince(t0))) at \(String(format: "%.3f", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 1000))) act \(Memory.activeMemory >> 20) cache \(Memory.cacheMemory >> 20)")
}
// [DEBUG-kh] end


/// A stateful module: `reset()` returns it to "first segment".
protocol KStateful: AnyObject { func reset() }

/// `Kandinsky6SRCausalConv3d`: the temporal context carries over between segments. The first segment is padded with
/// its own first frame (`kt - 1` copies); later ones with the frames the previous segment's last window did not
/// consume, so the sequence of windows equals one pass over the whole clip. (The reference stores the frames after
/// zero-padding H/W; zero padding commutes with the temporal slice, so storing them unpadded is the same.)
final class KCausalConv3d: KStateful {
    let conv: KConv
    private(set) var started = false
    private var memory: MLXArray?

    init(_ p: String, cin: Int, cout: Int, kernel: (Int, Int, Int), strideT: Int = 1, ws: KVAEWeights, dtype: DType) throws {
        let (kt, kh, kw) = kernel
        conv = KConv(weightPT: try ws.take("\(p).conv.weight", shape: [cout, cin, kt, kh, kw]),
                     bias: try ws.take("\(p).conv.bias", shape: [cout]),
                     strideT: strideT, padH: kh / 2, padW: kw / 2, dtype: dtype)
    }

    func reset() { started = false; memory = nil }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let kt = conv.kt, st = conv.strideT
        let prefix = started ? memory : repeated(x[0..., 0 ..< 1], count: kt - 1, axis: 1)
        let seq = prefix.map { concatenated([$0, x], axis: 1) } ?? x
        let outFrames = (seq.dim(1) - kt) / st + 1
        let consumed = outFrames * st
        if consumed < seq.dim(1) {
            // Materialise the leftover now: a lazy slice would pin the whole segment input.
            let m = seq[0..., consumed...] * MLXArray(1, dtype: seq.dtype)
            dbgEval("causalmem", m)
            memory = m
        } else {
            memory = nil
        }
        started = true
        return conv(seq)
    }
}

/// `Kandinsky6VAERMSNorm`: L2-normalise over channels (float32), times sqrt(C) and a learned gain.
struct KRMSNorm {
    let gamma: MLXArray   // [C] float32
    init(_ p: String, c: Int, ws: KVAEWeights) throws {
        gamma = try ws.take("\(p).gamma", shape: [c, 1, 1, 1]).reshaped(c).asType(.float32)
        eval(gamma)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x / max(||x||, 1e-12) * sqrt(C) == x * rsqrt(mean(x^2) + eps) up to the 1e-12 clamp.
        MLXFast.rmsNorm(x.asType(.float32), weight: gamma, eps: 1e-12).asType(x.dtype)
    }
}

/// Nearest-neighbour upsample of [B, T, h, w, C] by integer factors (time `t`, space `s`).
func nearestUp(_ a: MLXArray, t: Int, s: Int) -> MLXArray {
    if t == 1 && s == 1 { return a }
    let b = a.dim(0), tt = a.dim(1), h = a.dim(2), w = a.dim(3), c = a.dim(4)
    let e = a.reshaped(b, tt, 1, h, 1, w, 1, c)
    return broadcast(e, to: [b, tt, t, h, s, w, s, c]).reshaped(b, tt * t, h * s, w * s, c)
}

/// `Kandinsky6SRSpatialNorm3D`: RMS norm modulated by 1x1x1 convolutions of the nearest-upsampled latent `zq`.
/// The convolutions are pointwise, so they commute with the nearest upsample; they run at latent resolution and the
/// result is upsampled (same values, a fraction of the memory). In the first segment the first latent frame maps to
/// the first output frame alone, the others to `factor` frames each.
final class KSpatialNorm3D: KStateful {
    let norm: KRMSNorm
    let convY: KConv, convB: KConv
    private var first = true

    init(_ p: String, c: Int, zq: Int, ws: KVAEWeights, dtype: DType) throws {
        norm = try KRMSNorm("\(p).norm_layer", c: c, ws: ws)
        convY = KConv(weightPT: try ws.take("\(p).conv_y.weight", shape: [c, zq, 1, 1, 1]), bias: try ws.take("\(p).conv_y.bias", shape: [c]), dtype: dtype)
        convB = KConv(weightPT: try ws.take("\(p).conv_b.weight", shape: [c, zq, 1, 1, 1]), bias: try ws.take("\(p).conv_b.bias", shape: [c]), dtype: dtype)
    }

    func reset() { first = true }

    func callAsFunction(_ x: MLXArray, zq: MLXArray) -> MLXArray {
        let y = convY(zq), b = convB(zq)
        let n = norm(x)
        defer { first = false }
        if first {
            let head = KSpatialNorm3D.modulate(n[0..., 0 ..< 1], y[0..., 0 ..< 1], b[0..., 0 ..< 1])
            guard zq.dim(1) > 1 else { return head }
            let rest = KSpatialNorm3D.modulate(n[0..., 1...], y[0..., 1...], b[0..., 1...])
            return concatenated([head, rest], axis: 1)
        }
        return KSpatialNorm3D.modulate(n, y, b)
    }

    /// `n * up(y) + up(b)` with `up` the nearest upsample from the latent grid to `n`'s grid, done by broadcasting
    /// (no upsampled copy of y or b is ever materialised).
    static func modulate(_ n: MLXArray, _ y: MLXArray, _ b: MLXArray) -> MLXArray {
        let bs = n.dim(0), c = n.dim(4)
        let tz = y.dim(1), hz = y.dim(2), wz = y.dim(3)
        let t = n.dim(1) / tz, s = n.dim(2) / hz
        let nn = n.reshaped(bs, tz, t, hz, s, wz, s, c)
        let yy = y.reshaped(bs, tz, 1, hz, 1, wz, 1, c), bb = b.reshaped(bs, tz, 1, hz, 1, wz, 1, c)
        return (nn * yy + bb).reshaped(n.shape)
    }
}

final class KResnetBlock3D: KStateful {
    let cin: Int, cout: Int
    let rms1: KRMSNorm?, rms2: KRMSNorm?
    let sn1: KSpatialNorm3D?, sn2: KSpatialNorm3D?
    let conv1: KCausalConv3d, conv2: KCausalConv3d
    let shortcut: KConv?

    init(_ p: String, cin: Int, cout: Int, zq: Int?, ws: KVAEWeights, dtype: DType) throws {
        self.cin = cin; self.cout = cout
        if let zq {
            sn1 = try KSpatialNorm3D("\(p).norm1", c: cin, zq: zq, ws: ws, dtype: dtype)
            sn2 = try KSpatialNorm3D("\(p).norm2", c: cout, zq: zq, ws: ws, dtype: dtype)
            rms1 = nil; rms2 = nil
        } else {
            rms1 = try KRMSNorm("\(p).norm1", c: cin, ws: ws)
            rms2 = try KRMSNorm("\(p).norm2", c: cout, ws: ws)
            sn1 = nil; sn2 = nil
        }
        conv1 = try KCausalConv3d("\(p).conv1", cin: cin, cout: cout, kernel: (3, 3, 3), ws: ws, dtype: dtype)
        conv2 = try KCausalConv3d("\(p).conv2", cin: cout, cout: cout, kernel: (3, 3, 3), ws: ws, dtype: dtype)
        shortcut = cin == cout ? nil : KConv(weightPT: try ws.take("\(p).nin_shortcut.weight", shape: [cout, cin, 1, 1, 1]),
                                             bias: try ws.take("\(p).nin_shortcut.bias", shape: [cout]), dtype: dtype)
    }

    func reset() { sn1?.reset(); sn2?.reset(); conv1.reset(); conv2.reset() }

    func callAsFunction(_ x: MLXArray, zq: MLXArray? = nil) -> MLXArray {
        // Each half is evaluated before the next one starts: one command buffer then holds a norm + conv, never a
        // whole level (long command buffers intermittently caused GPU hangs).
        var h = sn1.map { $0(x, zq: zq!) } ?? rms1!(x)
        h = settle(conv1(silu(h)))
        h = sn2.map { $0(h, zq: zq!) } ?? rms2!(h)
        h = conv2(silu(h))
        return settle((shortcut.map { $0(x) } ?? x) + h)
    }
}

/// `Kandinsky6SRDownsample`: 2x spatial (strided conv + pixel-unshuffle average), optional causal 2x in time.
final class KDownsample: KStateful {
    let spatial: KConv, linear: KConv
    let temporal: [KCausalConv3d]

    init(_ p: String, c: Int, compressTime: Bool, ws: KVAEWeights, dtype: DType) throws {
        let o = 2 * c
        spatial = KConv(weightPT: try ws.take("\(p).spatial_conv.weight", shape: [o, c, 1, 3, 3]), bias: try ws.take("\(p).spatial_conv.bias", shape: [o]),
                        strideS: 2, padH: 1, padW: 1, dtype: dtype)
        if compressTime {
            temporal = [try KCausalConv3d("\(p).temporal_conv.0", cin: o, cout: o, kernel: (2, 1, 1), strideT: 1, ws: ws, dtype: dtype),
                        try KCausalConv3d("\(p).temporal_conv.1", cin: o, cout: o, kernel: (2, 1, 1), strideT: 2, ws: ws, dtype: dtype)]
        } else { temporal = [] }
        linear = KConv(weightPT: try ws.take("\(p).linear.weight", shape: [o, o, 1, 1, 1]), bias: try ws.take("\(p).linear.bias", shape: [o]), dtype: dtype)
    }

    func reset() { temporal.forEach { $0.reset() } }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
        // PixelUnshuffle(2) then `.view(.., 2C, 2, ..).mean(2)`: output channel c*2+i averages the two column parities
        // j of row parity i (unshuffled channel = c*4 + i*2 + j).
        let pooled = x.reshaped(b * t, h / 2, 2, w / 2, 2, c).mean(axis: 4)               // [BT, h/2, i, w/2, C]
            .transposed(0, 1, 3, 4, 2).reshaped(b, t, h / 2, w / 2, 2 * c)
        var y = spatial(x) + pooled
        if temporal.isEmpty { return linear(y) }
        // Time: average pairs of frames (the first segment keeps its first frame), add the causal convolutions.
        let avg: MLXArray
        if !temporal[0].started {
            let rest = y[0..., 1...]
            avg = rest.dim(1) > 0 ? concatenated([y[0..., 0 ..< 1], KDownsample.pairMean(rest)], axis: 1) : y[0..., 0 ..< 1]
        } else {
            avg = KDownsample.pairMean(y)
        }
        y = temporal[1](temporal[0](y))
        return linear(y + avg)
    }

    /// avg_pool1d(kernel 2, stride 2) along time (an odd trailing frame is dropped, as in torch).
    static func pairMean(_ a: MLXArray) -> MLXArray {
        let n = a.dim(1) / 2
        let b = a.dim(0), h = a.dim(2), w = a.dim(3), c = a.dim(4)
        return a[0..., 0 ..< (2 * n)].reshaped(b, n, 2, h, w, c).mean(axis: 2)
    }
}

/// `Kandinsky6SRUpsample`: optional causal 2x in time, then 2x nearest in space with a convolutional residual.
final class KUpsample: KStateful {
    let spatial: KConv, linear: KConv
    let temporal: KCausalConv3d?

    init(_ p: String, c: Int, compressTime: Bool, ws: KVAEWeights, dtype: DType) throws {
        spatial = KConv(weightPT: try ws.take("\(p).spatial_conv.weight", shape: [c, c, 1, 3, 3]), bias: try ws.take("\(p).spatial_conv.bias", shape: [c]),
                        padH: 1, padW: 1, dtype: dtype)
        temporal = compressTime ? try KCausalConv3d("\(p).temporal_conv", cin: c, cout: c, kernel: (3, 1, 1), ws: ws, dtype: dtype) : nil
        linear = KConv(weightPT: try ws.take("\(p).linear.weight", shape: [c, c, 1, 1, 1]), bias: try ws.take("\(p).linear.bias", shape: [c]), dtype: dtype)
    }

    func reset() { temporal?.reset() }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        if let temporal {
            // T + 1 frames become 2T + 1: every frame twice, the first segment drops the extra copy of its first.
            var rep = nearestUp(h, t: 2, s: 1)
            if !temporal.started { rep = rep[0..., 1...] }
            h = settle(temporal(rep) + rep)
        }
        h = nearestUp(h, t: 1, s: 2)
        h = settle(h + spatial(h))
        return settle(linear(h))
    }
}
