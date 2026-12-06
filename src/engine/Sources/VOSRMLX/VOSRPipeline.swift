import Foundation
import MLX

public enum VOSRPhase: Sendable { case encode, denoise, decode }

/// Latent tiling of `tiled_latent_inference` (decision: the DiT only ever sees SQUARE latent tiles).
public struct VOSRTiling: Sendable {
    /// `ltDefault`: latent tile side before capping (`args.resolution / 8` = 64 in production; the reference's
    /// `--tile_size 256` corresponds to 32).
    public var latentTile: Int
    /// Reference `--tile_overlap` in pixels (default 32).
    public var overlapPx: Int
    public init(latentTile: Int, overlapPx: Int = 32) { self.latentTile = latentTile; self.overlapPx = overlapPx }
}

public enum VOSRPipelineError: Error, CustomStringConvertible {
    case badInput(String)
    public var description: String {
        switch self { case .badInput(let m): return "VOSR: \(m)" }
    }
}

/// One-step VOSR 2.0 upscaler: PIL-bicubic LQ -> VAE encode -> (tiled) LightningDiT, one flow step -> VAE decode -> colour fix.
public final class VOSRPipeline {
    public static let aeFactor = 8

    public let config: LightningDiTConfig
    public let dit: LightningDiT
    public let vae: QwenVAE2D
    public let dino: DINOv2
    public let dtype: VOSRComputeDType

    public init(dit: LightningDiT, vae: QwenVAE2D, dino: DINOv2) {
        self.dit = dit; self.vae = vae; self.dino = dino
        self.config = dit.config
        self.dtype = dit.dtype
    }

    /// Loads the five files of the published `vosr-2.0` layout (store blobs: `dit/dit.safetensors`, `dit/args.json`,
    /// `vae/vae.safetensors`, `vae/vae-config.json`, `dino/dino.safetensors`), each by its own file URL.
    public convenience init(dit ditURL: URL, ditArgs: URL, vae vaeURL: URL, vaeConfig: URL, dino dinoURL: URL,
                            dtype: VOSRComputeDType = .float16) throws {
        let cfg = try LightningDiTConfig(argsURL: ditArgs)
        let dit = try LightningDiT(safetensors: ditURL, config: cfg, dtype: dtype)
        let vae = try QwenVAE2D(safetensors: vaeURL, config: QwenVAE2DConfig(configURL: vaeConfig), dtype: dtype)
        let dino = try DINOv2(safetensors: dinoURL, dtype: dtype)
        self.init(dit: dit, vae: vae, dino: dino)
    }

    public var defaultTiling: VOSRTiling { VOSRTiling(latentTile: config.resolution / Self.aeFactor) }

    // MARK: tiling helpers (1:1 ports)

    /// `_make_tile_grid`.
    public static func makeTileGrid(length: Int, tile: Int, overlap: Int) -> [Int] {
        let stride = max(tile - overlap, 1)
        if length <= tile { return [0] }
        var pos = Array(Swift.stride(from: 0, through: length - tile, by: stride))
        if pos.last! + tile < length { pos.append(length - tile) }
        return Array(Set(pos)).sorted()
    }

    /// `_gaussian_weights(tile, tile, 1)` as `[tile, tile, 1]` fp32.
    public static func gaussianWeights(tile: Int) -> MLXArray {
        let v: Float = 0.01
        let mid = Float(tile - 1) / 2
        let y = MLXArray((0 ..< tile).map { Float($0) })
        let d = (y - mid) / Float(tile)
        let wv = exp(-(d * d) / (2 * v))
        return (wv.expandedDimensions(axis: 1) * wv.expandedDimensions(axis: 0)).expandedDimensions(axis: 2)
    }

    /// Latent tile side / overlap exactly as `tiled_latent_inference` (+ decision 1: rounded down to a patch multiple
    /// after capping to the latent). The overlap uses the uncapped tile like the reference.
    public static func tileParams(tiling: VOSRTiling, latentH lh: Int, latentW lw: Int, patch: Int) throws -> (tile: Int, overlap: Int) {
        let base = max((tiling.latentTile / patch) * patch, patch)
        var overlap = max(tiling.overlapPx / aeFactor, base / 8)
        var lt = min(base, min(lh, lw))
        lt = (lt / patch) * patch
        guard lt >= patch else { throw VOSRPipelineError.badInput("image too small: latent \(lh)x\(lw) < patch size \(patch)") }
        overlap = min(overlap, lt - 1)
        return (lt, overlap)
    }

    /// Number of DiT tiles for an `H x W` (already upscaled) image.
    public func tileCount(height: Int, width: Int, tiling: VOSRTiling? = nil) throws -> Int {
        let lh = (height + 7) / 8, lw = (width + 7) / 8
        let p = try Self.tileParams(tiling: tiling ?? defaultTiling, latentH: lh, latentW: lw, patch: config.patchSize)
        return Self.makeTileGrid(length: lh, tile: p.tile, overlap: p.overlap).count
            * Self.makeTileGrid(length: lw, tile: p.tile, overlap: p.overlap).count
    }

    // MARK: pipeline

    /// - Parameters:
    ///   - lq: `[1,H,W,3]` float in [0,1] (quantised to the 8-bit grid like the reference's PIL image).
    ///   - scale: 1, 2 or 4 (PIL bicubic upsample before the network, as `main()`).
    ///   - noise: optional `[1, ceil(H*s/8), ceil(W*s/8), 16]` fp32 latent noise (parity tests inject the golden); otherwise
    ///     drawn with MLX's RNG from `seed`.
    ///   - onProgress: `(tile k, tiles n, phase)`; called before the encode (0,n), before every DiT tile (k,n),
    ///     and before the decode (n,n). Throwing aborts the run (cancellation).
    public func upscale(lq: MLXArray, scale: Int, seed: UInt64, noise: MLXArray? = nil, colourFix: Bool,
                        tiling: VOSRTiling? = nil, trace: VOSRTrace? = nil,
                        onProgress: (Int, Int, VOSRPhase) throws -> Void = { _, _, _ in }) throws -> MLXArray {
        guard [1, 2, 4].contains(scale) else { throw VOSRPipelineError.badInput("scale must be 1, 2 or 4") }
        guard lq.ndim == 4, lq.dim(0) == 1, lq.dim(3) == 3 else { throw VOSRPipelineError.badInput("lq must be [1,H,W,3]") }
        let h0 = lq.dim(1), w0 = lq.dim(2)
        let hs = h0 * scale, ws = w0 * scale
        let ps = config.patchSize

        // --- PIL-exact LQ (uint8) ---
        let raw = (clip(lq.asType(.float32), min: 0, max: 1) * 255).round().asType(.uint8).reshaped(-1)
        let rawBytes = raw.asArray(UInt8.self)
        let lqBytes = PILBicubic.resize(rawBytes, height: h0, width: w0, toHeight: hs, toWidth: ws)
        let lqU8 = MLXArray(lqBytes, [hs, ws, 3])
        let lqT = (lqU8.asType(.float32) / 255 * 2.0 - 1.0).expandedDimensions(axis: 0)      // [1,Hs,Ws,3] in [-1,1]
        trace?("lq", lqT)

        // --- latent geometry (reflect-pad to a multiple of 8 for the VAE, crop back after) ---
        let hp = (hs + 7) / 8 * 8, wp = (ws + 7) / 8 * 8
        let lh = hp / 8, lw = wp / 8
        guard hp - hs < hs, wp - ws < ws else { throw VOSRPipelineError.badInput("image too small for reflect padding") }
        let tp = try Self.tileParams(tiling: tiling ?? defaultTiling, latentH: lh, latentW: lw, patch: ps)
        let hPos = Self.makeTileGrid(length: lh, tile: tp.tile, overlap: tp.overlap)
        let wPos = Self.makeTileGrid(length: lw, tile: tp.tile, overlap: tp.overlap)
        let nTiles = hPos.count * wPos.count

        try onProgress(0, nTiles, .encode)
        var lqPad = lqT
        if hp != hs { lqPad = lqPad.take(MLXArray((0 ..< hp).map { Int32($0 < hs ? $0 : 2 * (hs - 1) - $0) }), axis: 1) }
        if wp != ws { lqPad = lqPad.take(MLXArray((0 ..< wp).map { Int32($0 < ws ? $0 : 2 * (ws - 1) - $0) }), axis: 2) }
        let lqLatent = vae.encode(lqPad)                                                       // [1,lh,lw,16] fp32
        eval(lqLatent)
        trace?("lq_latent", lqLatent)

        var z: MLXArray
        if let noise {
            guard noise.shape == lqLatent.shape else { throw VOSRPipelineError.badInput("noise shape \(noise.shape) != latent \(lqLatent.shape)") }
            z = noise.asType(.float32)
        } else {
            z = MLXRandom.normal(lqLatent.shape, key: MLXRandom.key(seed))
        }

        // reference: t_seq = linspace(1, 0, 2); one step with t_cur = 1 (= args t_end), t_next = 0 (= args t_start)
        let tCur = config.tEnd, tNext = config.tStart
        let dt = tCur - tNext
        let wt = Self.gaussianWeights(tile: tp.tile)

        var update: MLXArray
        if nTiles == 1 {
            // fast path of the reference (single tile == non-tiled sample_onestep)
            try onProgress(0, 1, .denoise)
            let u = try denoise(lqLatent: lqLatent, z: z, hi: 0, wi: 0, tile: tp.tile, lq: lqT, tCur: tCur, trace: trace)
            eval(u)
            update = u
        } else {
            var uAcc = MLXArray.zeros(lqLatent.shape, dtype: .float32)
            var wAcc = MLXArray.zeros(lqLatent.shape, dtype: .float32)
            var k = 0
            for hi in hPos {
                for wi in wPos {
                    try onProgress(k, nTiles, .denoise)
                    let u = try denoise(lqLatent: lqLatent, z: z, hi: hi, wi: wi, tile: tp.tile, lq: lqT, tCur: tCur, trace: trace)
                    let r = hi ..< hi + tp.tile, c = wi ..< wi + tp.tile
                    uAcc[0..., r, c, 0...] = uAcc[0..., r, c, 0...] + u * wt
                    wAcc[0..., r, c, 0...] = wAcc[0..., r, c, 0...] + wt
                    eval(uAcc, wAcc)
                    k += 1
                }
            }
            update = uAcc / wAcc
        }
        z = z - dt * update
        eval(z)
        trace?("sr_latent", z)

        try onProgress(nTiles, nTiles, .decode)
        var sr = vae.decode(z)                                                                 // [1,Hp,Wp,3] in [-1,1]
        if hp != hs || wp != ws { sr = sr[0..., 0 ..< hs, 0 ..< ws, 0...] }
        trace?("sr_tensor", sr)

        // ToPILImage: (x*0.5+0.5).mul(255).byte() (truncation)
        let srU8 = floor((sr[0] * 0.5 + 0.5) * 255)
        var out = srU8
        if colourFix { out = VOSRColorFix.wavelet(target: srU8, source: lqU8.asType(.float32)) }
        trace?("sr_u8", srU8)
        let result = (out / 255).expandedDimensions(axis: 0)
        eval(result)
        return result
    }

    private func denoise(lqLatent: MLXArray, z: MLXArray, hi: Int, wi: Int, tile: Int, lq: MLXArray, tCur: Float,
                         trace: VOSRTrace?) throws -> MLXArray {
        let r = hi ..< hi + tile, c = wi ..< wi + tile
        let inp = concatenated([lqLatent[0..., r, c, 0...], z[0..., r, c, 0...]], axis: -1)
        // DINOv2 features from the tile's LQ pixel crop (unpadded image), as the reference
        let ae = Self.aeFactor
        let hEnd = min((hi + tile) * ae, lq.dim(1)), wEnd = min((wi + tile) * ae, lq.dim(2))
        let crop = lq[0..., (hi * ae) ..< hEnd, (wi * ae) ..< wEnd, 0...]
        let fea = dino.vencFeatures(crop, size: config.dinov2Size, layerList: config.layerList)
        let u = dit(inp, t: tCur, fea: fea[0], trace: trace)
        return u.asType(.float32)
    }
}
