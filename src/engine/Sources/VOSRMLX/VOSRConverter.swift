import CryptoKit
import Foundation
import MLX

/// Expected checkpoint key sets of the three official networks (generated from the architecture, compared against the
/// real checkpoints in the tests and by the converter, which refuses any other key set).
public enum VOSRKeys {
    private static func wb(_ p: String) -> [String] { ["\(p).weight", "\(p).bias"] }

    public static func dit(_ c: LightningDiTConfig) -> Set<String> {
        var k: [String] = []
        k += wb("x_embedder.proj") + wb("t_embedder.mlp.0") + wb("t_embedder.mlp.2") + wb("t_block.1")
        k += wb("layer_norm") + wb("mlp_ca.fc1") + wb("mlp_ca.fc2")
        for i in 0 ..< c.depth {
            let p = "blocks.\(i)"
            k += ["\(p).norm1.weight", "\(p).norm2.weight", "\(p).scale_shift_table"]
            k += wb("\(p).attn.qkv") + wb("\(p).attn.proj") + ["\(p).attn.q_norm.weight", "\(p).attn.k_norm.weight"]
            for n in ["q_linear", "k_linear", "v_linear", "proj"] { k += wb("\(p).cross_attn.\(n)") }
            k += ["\(p).cross_attn.q_norm.weight", "\(p).cross_attn.k_norm.weight"]
            k += wb("\(p).mlp.w12") + wb("\(p).mlp.w3")
        }
        k += ["final_layer.norm_final.weight"] + wb("final_layer.adaLN_modulation.1") + wb("final_layer.linear")
        k += ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
        return Set(k)
    }

    public static func dino(_ c: DINOv2Config = .vitL14) -> Set<String> {
        var k = wb("patch_embed.proj") + ["cls_token", "pos_embed", "mask_token"] + wb("norm")
        for i in 0 ..< c.depth {
            let p = "blocks.\(i)"
            k += wb("\(p).norm1") + wb("\(p).attn.qkv") + wb("\(p).attn.proj") + ["\(p).ls1.gamma"]
            k += wb("\(p).norm2") + wb("\(p).mlp.fc1") + wb("\(p).mlp.fc2") + ["\(p).ls2.gamma"]
        }
        return Set(k)
    }

    public static func vae(_ c: QwenVAE2DConfig) -> Set<String> {
        var k: [String] = []
        func res(_ p: String, _ i: Int, _ o: Int) {
            k += ["\(p).norm1.gamma", "\(p).norm2.gamma"] + wb("\(p).conv1") + wb("\(p).conv2")
            if i != o { k += wb("\(p).conv_shortcut") }
        }
        func mid(_ p: String, _ d: Int) {
            res("\(p).resnets.0", d, d); res("\(p).resnets.1", d, d)
            k += ["\(p).attentions.0.norm.gamma"] + wb("\(p).attentions.0.to_qkv") + wb("\(p).attentions.0.proj")
        }
        let n = c.dimMult.count
        let edims = ([1] + c.dimMult).map { c.baseDim * $0 }
        k += wb("encoder.conv_in")
        var idx = 0
        for i in 0 ..< n {
            var inD = edims[i]
            let outD = edims[i + 1]
            for _ in 0 ..< c.numResBlocks { res("encoder.down_blocks.\(idx)", inD, outD); idx += 1; inD = outD }
            if i != n - 1 { k += wb("encoder.down_blocks.\(idx).resample.1"); idx += 1 }
        }
        mid("encoder.mid_block", edims[n])
        k += ["encoder.norm_out.gamma"] + wb("encoder.conv_out") + wb("quant_conv") + wb("post_quant_conv")
        let ddims = ([c.dimMult.last!] + c.dimMult.reversed()).map { c.baseDim * $0 }
        k += wb("decoder.conv_in")
        mid("decoder.mid_block", ddims[0])
        for i in 0 ..< n {
            var inD = ddims[i]
            let outD = ddims[i + 1]
            if i > 0 { inD /= 2 }
            for j in 0 ... c.numResBlocks { res("decoder.up_blocks.\(i).resnets.\(j)", inD, outD); inD = outD }
            if i != n - 1 { k += wb("decoder.up_blocks.\(i).upsamplers.0.resample.1") }
        }
        k += ["decoder.norm_out.gamma"] + wb("decoder.conv_out")
        return Set(k)
    }
}

public enum VOSRConverterError: Error, CustomStringConvertible {
    case wrongKeys(file: String, missing: [String], unexpected: [String])
    case unsupportedDType(file: String, key: String, dtype: String)
    case badFile(String)
    case exists(String)

    public var description: String {
        switch self {
        case .wrongKeys(let f, let m, let u):
            return "\(f): wrong key set (missing \(m.count): \(m.prefix(3)), unexpected \(u.count): \(u.prefix(3)))"
        case .unsupportedDType(let f, let k, let d): return "\(f): tensor \(k) has unsupported dtype \(d)"
        case .badFile(let m): return "bad safetensors file: \(m)"
        case .exists(let p): return "destination exists: \(p)"
        }
    }
}

/// Official files -> the QIU on-disk model folder `<out>/{dit,vae,dino}.safetensors, args.json, vae-config.json,
/// qiu-model.json`, every tensor fp16, keys unchanged. Written into `<out>.part`, then renamed.
public enum VOSRConverter {
    public static let vaeConfigName = "vae-config.json"
    public static let modelName = "vosr-2.0"

    public struct FileRecord: Equatable, Sendable {
        public var path: String, sha256: String, bytes: Int
        var json: [String: Any] { ["path": path, "sha256": sha256, "bytes": bytes] }
    }

    public struct Input {
        public var dit: URL, vae: URL, dino: URL, args: URL, vaeConfig: URL
        /// Files to record under `source.files` as (repo-relative path, local url).
        public var sourceFiles: [(String, URL)]
        public var repo: String, revision: String
        public init(dit: URL, vae: URL, dino: URL, args: URL, vaeConfig: URL, sourceFiles: [(String, URL)], repo: String, revision: String) {
            self.dit = dit; self.vae = vae; self.dino = dino; self.args = args; self.vaeConfig = vaeConfig
            self.sourceFiles = sourceFiles; self.repo = repo; self.revision = revision
        }
    }

    public struct Expected {
        public var dit: Set<String>, vae: Set<String>, dino: Set<String>
        public init(dit: Set<String>, vae: Set<String>, dino: Set<String>) { self.dit = dit; self.vae = vae; self.dino = dino }
        /// The official VOSR 2.0 key sets.
        public static func official(args: URL, vaeConfig: URL) throws -> Expected {
            Expected(dit: VOSRKeys.dit(try LightningDiTConfig(argsURL: args)),
                     vae: VOSRKeys.vae(try QwenVAE2DConfig(configURL: vaeConfig)), dino: VOSRKeys.dino())
        }
    }

    public static func sha256(of url: URL) throws -> (String, Int) {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var hasher = SHA256()
        var total = 0
        while let chunk = try h.read(upToCount: 4 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
            total += chunk.count
        }
        return (hasher.finalize().map { String(format: "%02x", $0) }.joined(), total)
    }

    private struct Header { var dataStart: Int; var entries: [(key: String, dtype: String, shape: [Int], begin: Int, end: Int)] }

    private static func readHeader(_ h: FileHandle, name: String) throws -> Header {
        guard let lenData = try h.read(upToCount: 8), lenData.count == 8 else { throw VOSRConverterError.badFile("\(name): short") }
        let n = Int(lenData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
        guard n > 0, n < (1 << 28), let jd = try h.read(upToCount: n), jd.count == n,
              let j = try JSONSerialization.jsonObject(with: jd) as? [String: Any] else { throw VOSRConverterError.badFile("\(name): header") }
        var entries: [(String, String, [Int], Int, Int)] = []
        for (k, v) in j where k != "__metadata__" {
            guard let d = v as? [String: Any], let dt = d["dtype"] as? String, let sh = d["shape"] as? [NSNumber],
                  let off = d["data_offsets"] as? [NSNumber], off.count == 2 else { throw VOSRConverterError.badFile("\(name): entry \(k)") }
            entries.append((k, dt, sh.map { $0.intValue }, off[0].intValue, off[1].intValue))
        }
        entries.sort { $0.0 < $1.0 }
        return Header(dataStart: 8 + n, entries: entries)
    }

    /// Reads `url` tensor by tensor (never holds the fp32 file in memory), validates the key set, casts to fp16.
    static func loadAsFloat16(_ url: URL, expected: Set<String>) throws -> [String: MLXArray] {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        let hdr = try readHeader(h, name: url.lastPathComponent)
        let keys = Set(hdr.entries.map { $0.key })
        if keys != expected {
            throw VOSRConverterError.wrongKeys(file: url.lastPathComponent, missing: expected.subtracting(keys).sorted(),
                                               unexpected: keys.subtracting(expected).sorted())
        }
        var out: [String: MLXArray] = [:]
        for e in hdr.entries {
            try autoreleasepool {
                try h.seek(toOffset: UInt64(hdr.dataStart + e.begin))
                let data = try h.read(upToCount: e.end - e.begin) ?? Data()
                guard data.count == e.end - e.begin else { throw VOSRConverterError.badFile("\(url.lastPathComponent): truncated \(e.key)") }
                let a: MLXArray
                switch e.dtype {
                case "F32": a = MLXArray(data, e.shape, type: Float.self)
                case "F16": a = MLXArray(data, e.shape, type: Float16.self)
                default: throw VOSRConverterError.unsupportedDType(file: url.lastPathComponent, key: e.key, dtype: e.dtype)
                }
                let f = a.asType(.float16)
                eval(f)
                out[e.key] = f
            }
            Memory.clearCache()
        }
        return out
    }

    /// Deterministic safetensors writer for fp16 tensors: tensors sorted by key, compact sorted-key header padded with
    /// spaces to a multiple of 8, `__metadata__ = {"format": "pt"}`. (MLX's `save` orders the header by hash order, which
    /// changes the file bytes from run to run.)
    public static func writeSafetensorsF16(_ t: [String: MLXArray], to url: URL) throws {
        let keys = t.keys.sorted()
        var header: [String: Any] = ["__metadata__": ["format": "pt"]]
        var offset = 0
        var sizes: [Int] = []
        for k in keys {
            let a = t[k]!
            precondition(a.dtype == .float16)
            let n = a.size * 2
            header[k] = ["dtype": "F16", "shape": a.shape, "data_offsets": [offset, offset + n]] as [String: Any]
            offset += n
            sizes.append(n)
        }
        var hd = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys, .withoutEscapingSlashes])
        while hd.count % 8 != 0 { hd.append(0x20) }
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let h = try FileHandle(forWritingTo: url)
        defer { try? h.close() }
        var len = UInt64(hd.count).littleEndian
        try h.write(contentsOf: Data(bytes: &len, count: 8))
        try h.write(contentsOf: hd)
        for k in keys {
            let a = contiguous(t[k]!)
            eval(a)
            try h.write(contentsOf: a.asData(access: .copy).data)
        }
    }

    @discardableResult
    public static func convert(_ input: Input, expected: Expected, to out: URL,
                               progress: ((Double) -> Void)? = nil) throws -> [String: Any] {
        let fm = FileManager.default
        if fm.fileExists(atPath: out.path) { throw VOSRConverterError.exists(out.path) }
        let part = out.deletingLastPathComponent().appendingPathComponent(out.lastPathComponent + ".part")
        try? fm.removeItem(at: part)
        try fm.createDirectory(at: part, withIntermediateDirectories: true)
        do {
            // key sets are validated before anything is written
            for (url, keys) in [(input.dit, expected.dit), (input.vae, expected.vae), (input.dino, expected.dino)] {
                let h = try FileHandle(forReadingFrom: url)
                let hdr = try readHeader(h, name: url.lastPathComponent)
                try? h.close()
                let ks = Set(hdr.entries.map { $0.key })
                if ks != keys {
                    throw VOSRConverterError.wrongKeys(file: url.lastPathComponent, missing: keys.subtracting(ks).sorted(),
                                                       unexpected: ks.subtracting(keys).sorted())
                }
            }
            progress?(0.02)
            // weights by size: dit ~ 0.8, vae ~ 0.03, dino ~ 0.17 of the tensor work
            var done = 0.02
            for (src, name, keys, share) in [(input.dit, "dit.safetensors", expected.dit, 0.60),
                                             (input.vae, "vae.safetensors", expected.vae, 0.03),
                                             (input.dino, "dino.safetensors", expected.dino, 0.15)] {
                let t = try loadAsFloat16(src, expected: keys)
                try writeSafetensorsF16(t, to: part.appendingPathComponent(name))
                done += share
                progress?(done)
            }
            try fm.copyItem(at: input.args, to: part.appendingPathComponent("args.json"))
            try fm.copyItem(at: input.vaeConfig, to: part.appendingPathComponent(vaeConfigName))

            var files: [FileRecord] = []
            for (k, name) in ["args.json", "dit.safetensors", "dino.safetensors", vaeConfigName, "vae.safetensors"].enumerated() {
                let (s, b) = try sha256(of: part.appendingPathComponent(name))
                files.append(FileRecord(path: name, sha256: s, bytes: b))
                progress?(0.80 + 0.04 * Double(k + 1))
            }
            var srcs: [FileRecord] = []
            for (k, (p, u)) in input.sourceFiles.enumerated() {
                let (s, b) = try sha256(of: u)
                srcs.append(FileRecord(path: p, sha256: s, bytes: b))
                progress?(min(0.99, 0.80 + 0.04 * 5 + 0.03 * Double(k + 1)))
            }
            let manifest: [String: Any] = [
                "model": modelName,
                "source": ["repo": input.repo, "revision": input.revision, "files": srcs.map { $0.json }],
                "files": files.map { $0.json },
                "dtype": "float16",
            ]
            let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            try data.write(to: part.appendingPathComponent("qiu-model.json"))
            try fm.moveItem(at: part, to: out)
            return manifest
        } catch {
            try? fm.removeItem(at: part)
            throw error
        }
    }
}
