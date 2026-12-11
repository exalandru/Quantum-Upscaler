import Foundation
import MLX
import SeedVR2MLX

/// Real-CUGAN's UpCunet2x / 3x / 4x (bilibili/ailab, MIT) on MLX: two U-Nets with valid (unpadded) 3x3 convolutions, 2x2 stride-2
/// down convolutions, ConvTranspose2d up layers and squeeze-excitation blocks (SE, spatial mean), `deconv` heads (ConvTranspose
/// 4/2/3 for 2x and 4x, 5/3/2 for 3x), and for 4x a final 3x3 conv, PixelShuffle(2) and a nearest-x4 residual.
/// Keys are the upstream torch names (`unet1.conv1.conv.0.weight`, ...); convolution weights are [out, kh, kw, in] and ConvTranspose
/// weights [out, kh, kw, in] too (tools/anime_convert.py permutes torch's [in, out, kh, kw] for them).
///
/// Tiling follows the official tiled forward (`UpCunet<s>x.forward(x, tile_mode, cache_mode = 0, alpha = 1, pro = False)`,
/// the path `RealWaifuUpScaler.__call__` takes): the picture is reflect-padded by `pre` (18 / 14 / 19) pixels (and to a multiple of
/// the tile size), cut into tiles of `crop` pixels with `2 * pre` pixels of overlap, and every SE block of every tile uses the mean of
/// the PER-TILE spatial means over all tiles (five passes over the tiles, one per SE barrier); `tile_mode` 0 is the single-tile
/// whole-picture path with its own pad-to-multiple rule. cache_mode 0 keeps the tiles' intermediates unquantised, as here.
/// `alpha` (fixed 1) and the "pro" value range are not supported.
public final class RealCUGANNet {
    public let scale: Int
    /// Pixels of reflect padding on each side and the size multiple the picture is padded to.
    let pre: Int, unit: Int

    struct Conv {
        let w: MLXArray, b: MLXArray
        func valid(_ x: MLXArray) -> MLXArray { conv2d(x, w) + b }
        func down(_ x: MLXArray) -> MLXArray { conv2d(x, w, stride: 2) + b }
        func up(_ x: MLXArray) -> MLXArray { convTransposed2d(x, w, stride: 2) + b }
    }
    /// Squeeze-excitation: 1x1 conv (reduction 8), ReLU, 1x1 conv, sigmoid, on the spatial mean.
    struct SE {
        let w1: MLXArray, b1: MLXArray, w2: MLXArray, b2: MLXArray     // w1 [out, in], w2 [out, in]
        func apply(_ x: MLXArray, mean: MLXArray) -> MLXArray {
            let y = maximum(matmul(mean, w1.T) + b1, 0)
            let s = sigmoid(matmul(y, w2.T) + b2)
            return x * s.reshaped(s.dim(0), 1, 1, s.dim(1))
        }
    }
    /// `UNetConv`: conv 3x3, LeakyReLU 0.1, conv 3x3, LeakyReLU 0.1 (+ SE).
    struct UNetConv {
        let c0: Conv, c2: Conv, se: SE?
        func convs(_ x: MLXArray) -> MLXArray { RealCUGANNet.leaky(c2.valid(RealCUGANNet.leaky(c0.valid(x)))) }
    }
    struct UNet1 { let conv1: UNetConv, down: Conv, conv2: UNetConv, up: Conv, conv3: Conv, bottom: Conv }
    struct UNet2 { let conv1: UNetConv, down1: Conv, conv2: UNetConv, down2: Conv, conv3: UNetConv, up3: Conv, conv4: UNetConv, up4: Conv, conv5: Conv, bottom: Conv }

    let unet1: UNet1, unet2: UNet2
    let convFinal: Conv?
    let bottomStride: Int, bottomPad: Int      // unet1.conv_bottom: ConvTranspose2d(k, stride, pad) = (4, 2, 3) or (5, 3, 2)

    static func leaky(_ x: MLXArray) -> MLXArray { maximum(x, 0) + Float(0.1) * minimum(x, 0) }

    public convenience init(file: URL, dtype: DType) throws {
        guard FileManager.default.fileExists(atPath: file.path) else { throw EngineError("weights are not installed: \(file.path) is missing") }
        try self.init(tensors: try loadSafetensors(file), dtype: dtype)
    }

    /// The scale is read off the tensors: `conv_final` = 4x, a 5 x 5 `unet1.conv_bottom` = 3x, else 2x.
    public init(tensors: [String: MLXArray], dtype: DType) throws {
        guard let bottom = tensors["unet1.conv_bottom.weight"], bottom.ndim == 4 else { throw EngineError("real-cugan: unet1.conv_bottom.weight is missing") }
        let s = tensors["conv_final.weight"] != nil ? 4 : (bottom.dim(1) == 5 ? 3 : 2)
        scale = s
        pre = [2: 18, 3: 14, 4: 19][s]!
        unit = [2: 2, 3: 4, 4: 2][s]!
        bottomStride = bottom.dim(1) == 5 ? 3 : 2
        bottomPad = bottom.dim(1) == 5 ? 2 : 3
        let store = WeightStore(tensors: tensors)
        func conv(_ name: String) throws -> Conv {
            Conv(w: try store.take("\(name).weight").asType(dtype), b: try store.take("\(name).bias").asType(dtype))
        }
        func se(_ name: String) throws -> SE {
            func m(_ k: String) throws -> MLXArray { let a = try store.take("\(name).\(k).weight"); return a.reshaped(a.dim(0), a.dim(3)).asType(dtype) }
            return SE(w1: try m("conv1"), b1: try store.take("\(name).conv1.bias").asType(dtype), w2: try m("conv2"), b2: try store.take("\(name).conv2.bias").asType(dtype))
        }
        func unetConv(_ name: String, se hasSE: Bool) throws -> UNetConv {
            UNetConv(c0: try conv("\(name).conv.0"), c2: try conv("\(name).conv.2"), se: hasSE ? try se("\(name).seblock") : nil)
        }
        unet1 = UNet1(conv1: try unetConv("unet1.conv1", se: false), down: try conv("unet1.conv1_down"), conv2: try unetConv("unet1.conv2", se: true),
                      up: try conv("unet1.conv2_up"), conv3: try conv("unet1.conv3"), bottom: try conv("unet1.conv_bottom"))
        unet2 = UNet2(conv1: try unetConv("unet2.conv1", se: false), down1: try conv("unet2.conv1_down"), conv2: try unetConv("unet2.conv2", se: true),
                      down2: try conv("unet2.conv2_down"), conv3: try unetConv("unet2.conv3", se: true), up3: try conv("unet2.conv3_up"),
                      conv4: try unetConv("unet2.conv4", se: true), up4: try conv("unet2.conv4_up"), conv5: try conv("unet2.conv5"), bottom: try conv("unet2.conv_bottom"))
        convFinal = s == 4 ? try conv("conv_final") : nil
        try store.finish()
        eval(allArrays())
    }

    func allArrays() -> [MLXArray] {
        var cs: [Conv] = [unet1.down, unet1.up, unet1.conv3, unet1.bottom, unet2.down1, unet2.down2, unet2.up3, unet2.up4, unet2.conv5, unet2.bottom]
        var out: [MLXArray] = []
        for u in [unet1.conv1, unet1.conv2, unet2.conv1, unet2.conv2, unet2.conv3, unet2.conv4] {
            cs += [u.c0, u.c2]
            if let se = u.se { out += [se.w1, se.b1, se.w2, se.b2] }
        }
        if let f = convFinal { cs.append(f) }
        return out + cs.flatMap { [$0.w, $0.b] }
    }

    // MARK: - tile plan (the official arithmetic)

    /// The tile geometry the official forward computes for an `h0 x w0` picture and `tileMode`: tile (crop) size and the padded size
    /// (a multiple of the crop). tile_mode 0: one tile, the picture padded to a multiple of `unit`. 1: the long side halved.
    /// >= 2: `min(shorter side / 128, tileMode)` tiles per side (a shorter side under 128 px, where the official code divides by zero,
    /// runs as one tile).
    public func plan(height h0: Int, width w0: Int, tileMode: Int) -> (cropH: Int, cropW: Int, padH: Int, padW: Int) {
        Self.plan(unit: unit, height: h0, width: w0, tileMode: tileMode)
    }

    static func plan(unit: Int, height h0: Int, width w0: Int, tileMode: Int) -> (cropH: Int, cropW: Int, padH: Int, padW: Int) {
        var crop: (Int, Int)
        if tileMode <= 0 {
            crop = (((h0 - 1) / unit + 1) * unit, ((w0 - 1) / unit + 1) * unit)
        } else if tileMode == 1 {
            let u2 = 2 * unit
            if w0 >= h0 { crop = (((h0 - 1) / unit) * unit + unit, ((w0 - 1) / u2 * u2 + u2) / 2) }
            else { crop = (((h0 - 1) / u2 * u2 + u2) / 2, ((w0 - 1) / unit) * unit + unit) }
        } else {
            let tm = min(min(h0, w0) / 128, tileMode)
            if tm == 0 {
                crop = (((h0 - 1) / unit + 1) * unit, ((w0 - 1) / unit + 1) * unit)
            } else {
                let t = tm * unit
                crop = (((h0 - 1) / t * t + t) / tm, ((w0 - 1) / t * t + t) / tm)
            }
        }
        return (crop.0, crop.1, ((h0 - 1) / crop.0 + 1) * crop.0, ((w0 - 1) / crop.1 + 1) * crop.1)
    }

    /// Tile mode for an `h0 x w0` picture: whole picture (0) up to `target` pixels on the long side, else the smallest `tileMode` whose
    /// tiles are about `target` pixels.
    public static func autoTileMode(height: Int, width: Int, target: Int = 288) -> Int {
        let n = (max(height, width) + target - 1) / target
        return n <= 1 ? 0 : n
    }

    /// Number of tiles the plan of an `h0 x w0` picture makes for a net of native `scale`, before any weight is read.
    public static func tileCount(scale: Int, height: Int, width: Int, tileMode: Int) -> Int {
        let p = plan(unit: [2: 2, 3: 4, 4: 2][scale] ?? 2, height: height, width: width, tileMode: tileMode)
        return (p.padH / p.cropH) * (p.padW / p.cropW)
    }

    /// Number of tiles `plan` makes.
    public func tileCount(height: Int, width: Int, tileMode: Int) -> Int {
        let p = plan(height: height, width: width, tileMode: tileMode)
        return (p.padH / p.cropH) * (p.padW / p.cropW)
    }

    /// torch's `F.pad(x, (before, after, before, after), 'reflect')` of an NHWC picture (the reflection is folded, so a pad larger
    /// than the picture, where torch refuses, still reflects).
    static func reflectPad(_ x: MLXArray, before: Int, afterH: Int, afterW: Int) -> MLXArray {
        func index(_ n: Int, _ after: Int) -> MLXArray {
            let period = max(2 * (n - 1), 1)
            return MLXArray((-before ..< n + after).map { k -> Int32 in
                var m = ((k % period) + period) % period
                if m >= n { m = period - m }
                return Int32(m)
            })
        }
        return x.take(index(x.dim(1), afterH), axis: 1).take(index(x.dim(2), afterW), axis: 2)
    }

    static func crop(_ x: MLXArray, _ n: Int) -> MLXArray { x[0..., n ..< x.dim(1) - n, n ..< x.dim(2) - n, 0...] }

    /// Spatial mean [N, C] of the tile's feature map, accumulated in float32.
    static func spatialMean(_ x: MLXArray) -> MLXArray { x.asType(.float32).mean(axes: [1, 2]) }

    /// One tile's state between the passes.
    struct TileState {
        var t0: MLXArray?, x2: MLXArray?, optU1: MLXArray?, x1: MLXArray?, x2b: MLXArray?, x3: MLXArray?, x4: MLXArray?
    }

    /// rgb float32 [H, W, 3] in 0...1 -> float32 [s H, s W, 3] (unclamped, as the official code before its uint8 rounding).
    /// `dtype` is the computation type of the net's weights. `tap` (tests) sees the whole-picture stage tensors (one tile only) under the
    /// upstream module names. `onTiles` is called with the number of tiles finished in the last pass; it may throw to stop.
    func run(_ rgb: MLXArray, tileMode: Int, dtype: DType, tap: ((String, MLXArray) -> Void)? = nil,
             onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        let h0 = rgb.dim(0), w0 = rgb.dim(1), s = scale, P = pre
        let p = plan(height: h0, width: w0, tileMode: tileMode)
        let x = RealCUGANNet.reflectPad(rgb.asType(dtype).expandedDimensions(axis: 0), before: P, afterH: P + p.padH - h0, afterW: P + p.padW - w0)
        let rowsAt = Array(stride(from: 0, to: p.padH, by: p.cropH)), colsAt = Array(stride(from: 0, to: p.padW, by: p.cropW))
        let nTiles = rowsAt.count * colsAt.count
        var tiles = [[TileState]](repeating: [TileState](repeating: TileState(), count: colsAt.count), count: rowsAt.count)
        let single = nTiles == 1
        func t(_ name: String, _ a: MLXArray) { if single { tap?(name, a) } }

        // pass 1: unet1 up to the SE of conv2 (its means over the tiles)
        var sum = MLXArray.zeros([1, 64], dtype: .float32)
        for (r, i) in rowsAt.enumerated() { for (c, j) in colsAt.enumerated() {
            let xc = x[0..., i ..< i + p.cropH + 2 * P, j ..< j + p.cropW + 2 * P, 0...]
            let x1 = unet1.conv1.convs(xc)
            t("unet1.conv1", x1)
            let down = RealCUGANNet.leaky(unet1.down.down(x1))
            let x2 = unet1.conv2.convs(down)
            sum = sum + RealCUGANNet.spatialMean(x2)
            tiles[r][c].t0 = RealCUGANNet.crop(x1, 4); tiles[r][c].x2 = x2
            eval(tiles[r][c].t0!, tiles[r][c].x2!, sum)
        } }
        var mean = (sum / Float(nTiles)).asType(dtype)

        // pass 2: unet1 rest, unet2 conv1 / conv2 (means of conv2's input to SE)
        sum = MLXArray.zeros([1, 128], dtype: .float32)
        for r in rowsAt.indices { for c in colsAt.indices {
            let x2 = unet1.conv2.se!.apply(tiles[r][c].x2!, mean: mean)
            t("unet1.conv2", x2)
            let up = RealCUGANNet.leaky(unet1.up.up(x2))
            let x3 = RealCUGANNet.leaky(unet1.conv3.valid(tiles[r][c].t0! + up))
            let z = bottomConv(x3)
            t("unet1.conv_bottom", z)
            let u1 = unet2.conv1.convs(z)
            t("unet2.conv1", u1)
            let d = RealCUGANNet.leaky(unet2.down1.down(u1))
            let u2 = unet2.conv2.convs(d)
            sum = sum + RealCUGANNet.spatialMean(u2)
            tiles[r][c] = TileState(optU1: RealCUGANNet.crop(z, 20), x1: RealCUGANNet.crop(u1, 16), x2b: u2)
            eval(tiles[r][c].optU1!, tiles[r][c].x1!, tiles[r][c].x2b!, sum)
        } }
        mean = (sum / Float(nTiles)).asType(dtype)

        // pass 3: unet2 conv2's SE, down to conv3 (means of conv3's input to SE)
        sum = MLXArray.zeros([1, 128], dtype: .float32)
        for r in rowsAt.indices { for c in colsAt.indices {
            let x2 = unet2.conv2.se!.apply(tiles[r][c].x2b!, mean: mean)
            t("unet2.conv2", x2)
            let x3 = RealCUGANNet.leaky(unet2.down2.down(x2))
            let x3c = unet2.conv3.convs(x3)
            sum = sum + RealCUGANNet.spatialMean(x3c)
            tiles[r][c].x2b = RealCUGANNet.crop(x2, 4); tiles[r][c].x3 = x3c
            eval(tiles[r][c].x2b!, tiles[r][c].x3!, sum)
        } }
        mean = (sum / Float(nTiles)).asType(dtype)

        // pass 4: unet2 conv3's SE, up, conv4 (means of conv4's input to SE)
        sum = MLXArray.zeros([1, 64], dtype: .float32)
        for r in rowsAt.indices { for c in colsAt.indices {
            let x3 = unet2.conv3.se!.apply(tiles[r][c].x3!, mean: mean)
            t("unet2.conv3", x3)
            let up = RealCUGANNet.leaky(unet2.up3.up(x3))
            let x4 = unet2.conv4.convs(tiles[r][c].x2b! + up)
            sum = sum + RealCUGANNet.spatialMean(x4)
            tiles[r][c].x4 = x4; tiles[r][c].x2b = nil; tiles[r][c].x3 = nil
            eval(tiles[r][c].x4!, sum)
        } }
        mean = (sum / Float(nTiles)).asType(dtype)

        // pass 5: unet2 conv4's SE and the head; the tiles are joined
        var bands: [MLXArray] = []
        var done = 0
        for (r, i) in rowsAt.enumerated() {
            var band: [MLXArray] = []
            for (c, j) in colsAt.enumerated() {
                let x4 = unet2.conv4.se!.apply(tiles[r][c].x4!, mean: mean)
                t("unet2.conv4", x4)
                let up = RealCUGANNet.leaky(unet2.up4.up(x4))
                let c5 = unet2.conv5.valid(tiles[r][c].x1! + up)
                t("unet2.conv5", c5)
                let x0 = unet2.bottom.valid(RealCUGANNet.leaky(c5))
                t("unet2.conv_bottom", x0)
                var out = x0 + tiles[r][c].optU1!
                if let f = convFinal {
                    let cf = f.valid(out)
                    t("conv_final", cf)
                    let q = RealCUGANNet.crop(cf, 1)
                    let n = q.dim(0), H = q.dim(1), W = q.dim(2)
                    out = q.reshaped(n, H, W, 3, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(n, H * 2, W * 2, 3)
                    // + nearest x4 of the tile's own source pixels (the part inside the picture)
                    let src = rgb[i ..< min(i + p.cropH, h0), j ..< min(j + p.cropW, w0)].asType(dtype).expandedDimensions(axis: 0)
                    let near = repeated(repeated(src, count: 4, axis: 1), count: 4, axis: 2)
                    out = RealCUGANNet.addTopLeft(out, near)
                }
                eval(out)
                band.append(out)
                done += 1
                tiles[r][c] = TileState()
                try onTiles?(done)
            }
            bands.append(concatenated(band, axis: 2))
        }
        let full = concatenated(bands, axis: 1)
        return full[0, 0 ..< h0 * s, 0 ..< w0 * s, 0...].asType(.float32)
    }

    /// `out[:, :h, :w] += near` (the nearest-upsampled source reaches only the part of a border tile that lies inside the picture).
    static func addTopLeft(_ out: MLXArray, _ near: MLXArray) -> MLXArray {
        let h2 = near.dim(1), w2 = near.dim(2)
        if h2 == out.dim(1) && w2 == out.dim(2) { return out + near }
        let head = out[0..., 0 ..< h2, 0 ..< w2, 0...] + near
        let top = concatenated([head, out[0..., 0 ..< h2, w2..., 0...]], axis: 2)
        return concatenated([top, out[0..., h2..., 0..., 0...]], axis: 1)
    }

    /// unet1.conv_bottom: ConvTranspose2d(64, out, k, stride, pad).
    func bottomConv(_ x: MLXArray) -> MLXArray {
        convTransposed2d(x, unet1.bottom.w, stride: IntOrPair(bottomStride), padding: IntOrPair(bottomPad)) + unet1.bottom.b
    }

    /// The tiled upscale of the stage: rgb float32 [H, W, 3] in 0...1 -> float32 [s H, s W, 3] clamped to 0...1 (the official uint8
    /// rounding is left to the stage's own 16-bit output).
    public func upscale(_ rgb: MLXArray, tileMode: Int, dtype: DType, onTiles: ((Int) throws -> Void)? = nil) rethrows -> MLXArray {
        clip(try run(rgb, tileMode: tileMode, dtype: dtype, onTiles: onTiles), min: 0, max: 1)
    }
}
