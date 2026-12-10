import CoreGraphics
import CryptoKit
import ImageIO
import UniformTypeIdentifiers
import XCTest
import QuantumModels
import QuantumStore
@testable import QUCore

// M6a: image jobs in QUCore: job → engine request, naming, the one mixed queue (order, persistence, old video queues), cancel, preview region.
// A shell script stands in for `qu-engine image --run` / `image --serve` (no GPU, no network); the store is the in-memory one of TestSupport.

private func tmp() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("qu-img-\(UUID().uuidString)", isDirectory: true) }

/// A PNG of `w`×`h` pixels.
private func writePNG(_ url: URL, w: Int, h: Int) throws {
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.setFillColor(CGColor(red: 0.2, green: 0.5, blue: 0.8, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    XCTAssertTrue(CGImageDestinationFinalize(dest))
}

/// Stand-in for `qu-engine`: `image --run <request.json>`, `image --serve` (JSON lines) and, for any other first argument, a video step.
/// Logs `image-start <input file>` / `image-end …` / `video-start` / `video-end` to `log`, every request (one line) to `log.requests`; an input
/// whose name contains `hang` never finishes on its own (cancel or SIGTERM ends it).
func makeFakeImageEngine(in dir: URL, log: URL) throws -> URL {
    let script = #"""
    #!/bin/sh
    LOG='\#(log.path)'
    if [ "$1" != "image" ]; then
      echo "video-start" >> "$LOG"; sleep 0.1; echo "video-end" >> "$LOG"
      echo '{"event":"done","frames":1,"width":8,"height":8,"seconds":0.1,"peak_gb":1.0}'; exit 0
    fi
    field() { printf '%s' "$1" | tr -d '\n' | sed -n "s/.*\"$2\" *: *\"\([^\"]*\)\".*/\1/p" | sed 's#\\/#/#g'; }
    begin() {
      REQ="$1"; in=$(field "$1" input); out=$(field "$1" output); name=$(basename "$in")
      echo "image-start $name" >> "$LOG"
      printf '%s' "$1" | tr -d '\n' | sed 's#\\/#/#g' >> "$LOG.requests"; echo >> "$LOG.requests"
    }
    finish() {
      n=$(printf '%s' "$REQ" | grep -o '"scale"' | wc -l | tr -d ' ')
      keep=$(field "$REQ" keepStages)
      tl=""; sd=""; so=""; k=1
      while [ "$k" -le "$n" ]; do
        tl="$tl${tl:+,}2"; sd="$sd${sd:+,}7"; k=$((k+1))
      done
      printf '{"event":"started","id":"%s","stages":%s,"width":64,"height":48,"tiles":%s,"stageTiles":[%s]}\n' "$1" "$n" "$((n*2))" "$tl"
      k=1
      while [ "$k" -le "$n" ]; do
        printf '{"event":"loading","id":"%s","stage":%s,"what":"dit"}\n' "$1" "$k"
        printf '{"event":"progress","id":"%s","stage":%s,"tile":1,"tiles":2,"phase":"dit","fraction":0.5}\n' "$1" "$k"
        sleep 0.1
        printf '{"event":"progress","id":"%s","stage":%s,"tile":2,"tiles":2,"phase":"decode","fraction":1.0}\n' "$1" "$k"
        if [ "$k" -lt "$n" ] && [ -n "$keep" ]; then
          mkdir -p "$keep"; printf 'stg' > "$keep/stage-$k.tif"; so="$so${so:+,}\"$keep/stage-$k.tif\""
        fi
        k=$((k+1))
      done
      printf 'img' > "$out"
      echo "image-end $name" >> "$LOG"
      printf '{"event":"done","id":"%s","output":"%s","width":64,"height":48,"seconds":0.3,"peakGB":1.5,"seeds":[%s],"stageOutputs":[%s]}\n' "$1" "$out" "$sd" "$so"
    }
    if [ "$2" = "--run" ]; then
      begin "$(cat "$3")"
      case "$in" in *hang*) sleep 20; exit 1 ;; esac
      finish run; exit 0
    fi
    printf '{"event":"ready","pid":%s,"version":"fake"}\n' $$
    hang=""; hangid=""
    while IFS= read -r line; do
      case "$line" in
        *'"quit"'*) [ -n "$hang" ] && kill -9 "$hang" 2>/dev/null; exit 0 ;;
        *'"cancel"'*)
          if [ -n "$hang" ] && kill -9 "$hang" 2>/dev/null; then wait "$hang" 2>/dev/null; printf '{"event":"cancelled","id":"%s"}\n' "$hangid"; fi
          hang="" ;;
        *'"run"'*)
          id=$(printf '%s' "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
          begin "$line"
          case "$in" in *hang*) sleep 20 >/dev/null 2>&1 & hang=$!; hangid=$id ;; *) finish "$id" ;; esac ;;
      esac
    done
    exit 0
    """#
    let url = dir.appendingPathComponent("fake-image-engine.sh")
    try script.write(to: url, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    return url
}

/// Collects the (stage, stages) pairs a preview reports from the engine's reader thread.
private final class StageLog: @unchecked Sendable {
    private let lock = NSLock()
    private var seen = Set<Int>()
    func add(_ v: Int) { lock.withLock { _ = seen.insert(v) } }
    var values: Set<Int> { lock.withLock { seen } }
}

@MainActor
final class ImageCoreTests: XCTestCase {
    var root: URL!
    var log: URL!
    var env: TestStoreEnv!
    var q: QueueController!
    var paths: Paths!

    override func setUp() async throws {
        root = tmp()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        log = root.appendingPathComponent("engine-calls.txt")
        env = try await TestStoreEnv.make(root: root.appendingPathComponent("store", isDirectory: true))
        try await env.install([.hone, .vosr, .drct, .seedvr2(.b7sharp, .q8)])
        paths = Paths.testing(home: root.appendingPathComponent("home", isDirectory: true))
        paths.mlxEngine = try makeFakeImageEngine(in: root, log: log)
        q = QueueController(paths: paths, models: env.source)
        q.freeMemoryGB = { 999 }; q.jetsamLookup = { _, _ in false }
        var n: UInt64 = 100
        q.imageSeedGenerator = { n += 1; return n }
    }
    override func tearDown() async throws {
        env?.cleanUp()
        try? FileManager.default.removeItem(at: root)
    }

    func source(_ name: String = "photo.png", w: Int = 40, h: Int = 30) throws -> URL {
        let u = root.appendingPathComponent(name)
        try writePNG(u, w: w, h: h)
        return u
    }
    func lines(_ u: URL) -> [String] { ((try? String(contentsOf: u, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init) }
    func requests() throws -> [[String: Any]] {
        try lines(URL(fileURLWithPath: log.path + ".requests")).map {
            let o = try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])
            return (o["request"] as? [String: Any]) ?? o       // `--serve` wraps the request in a run command
        }
    }
    func leaseCount() async -> Int { await env.store.currentLease()?.manifests.count ?? 0 }
    func waitFor(_ timeout: Double = 8, _ cond: () async -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end { if await cond() { return true }; try? await Task.sleep(for: .milliseconds(20)) }
        return await cond()
    }

    // MARK: job → engine request

    /// The request of `s` as the engine reads it (top-level object).
    private func fullRequest(_ s: ImageJobSettings, region: ImageRegion? = nil, seeds: [UInt64]? = nil, keep: URL? = nil, format: ImageOutputFormat? = nil) async throws -> [String: Any] {
        let needs = try s.needs(installed: env.source.installed)
        let lease = try await env.source.acquire(needs)
        defer { Task { await lease.release() } }
        let w = try lease.imageWeights(for: s, needs: needs, textPos: paths.textPos)
        let r = ImageEngineRequest.make(settings: s, input: URL(fileURLWithPath: "/in/photo.png"), output: URL(fileURLWithPath: "/out/photo.png"),
                                        seeds: seeds ?? s.stages.map { _ in 7 }, region: region, weights: w, keepStages: keep, format: format)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: r.encoded()) as? [String: Any])
    }
    /// The first (only) stage object of a single-stage job's request, with the shared fields merged in under their own keys.
    private func request(_ s: ImageJobSettings, region: ImageRegion? = nil, seed: UInt64 = 7, format: ImageOutputFormat? = nil) async throws -> [String: Any] {
        var top = try await fullRequest(s, region: region, seeds: [seed], format: format)
        var st = try XCTUnwrap((top["stages"] as? [[String: Any]])?.first)
        top["stages"] = nil
        for (k, v) in top { st[k] = v }
        return st
    }
    private func blob(_ path: String?, _ tag: String) throws {
        let p = try XCTUnwrap(path)
        XCTAssertTrue(p.hasPrefix(env.root.path), "a store blob: \(p)")
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: p)), TestStoreEnv.data(tag))
    }

    func testSeedVR2RequestHasTheLeasedWeightsAndTheJobsSettings() async throws {
        var s = ImageJobSettings(model: .seedvr2, seedModel: .b7sharp, precision: .q8, scale: 3, seedMode: .fixed, seed: 7, colourFix: false, tileSize: 1024, format: .jpeg, quality: 0.8)
        s.nameTemplate = "ignored"
        let r = try await request(s, region: ImageRegion(x: 1, y: 2, w: 3, h: 4))
        XCTAssertEqual(r["model"] as? String, "seedvr2"); XCTAssertEqual(r["variant"] as? String, "7b_sharp")
        XCTAssertEqual(r["scale"] as? Int, 3); XCTAssertEqual(r["seed"] as? Int, 7); XCTAssertEqual(r["colourFix"] as? Bool, false)
        XCTAssertEqual(r["format"] as? String, "jpeg"); XCTAssertEqual(r["quality"] as? Double, 0.8)
        XCTAssertEqual((r["tile"] as? [String: Any])?["size"] as? Int, 1024)
        XCTAssertEqual(r["region"] as? [String: Int], ["x": 1, "y": 2, "w": 3, "h": 4])
        XCTAssertNil(r["hone"])
        let w = try XCTUnwrap(r["weights"] as? [String: Any])
        try blob(w["dit"] as? String, "dit-7b_sharp-q8"); try blob(w["vae"] as? String, "vae-shared")
        XCTAssertEqual(w["textPos"] as? String, paths.textPos.path)
        XCTAssertEqual(w["bits"] as? Int, 8); XCTAssertEqual(w["groupSize"] as? Int, 64)
        XCTAssertNil(w["model"])
    }

    func testVOSRDRCTAndHoneRequests() async throws {
        let v = try await request(ImageJobSettings(model: .vosr, scale: 4, format: .tiff16))
        XCTAssertEqual(v["model"] as? String, "vosr"); XCTAssertNil(v["variant"]); XCTAssertEqual(v["seed"] as? Int, 7)
        XCTAssertEqual(v["format"] as? String, "tiff16"); XCTAssertNil(v["quality"], "TIFF takes no quality")
        let vw = try XCTUnwrap(v["weights"] as? [String: Any])
        try blob(vw["dit"] as? String, "vosr-dit"); try blob(vw["ditArgs"] as? String, "vosr-args"); try blob(vw["vae"] as? String, "vosr-vae")
        try blob(vw["vaeConfig"] as? String, "vosr-vae-config"); try blob(vw["dino"] as? String, "vosr-dino")

        let d = try await request(ImageJobSettings(model: .drct, scale: 2, seed: 5))
        XCTAssertEqual(d["model"] as? String, "drct"); XCTAssertNil(d["seed"], "DRCT ignores the seed"); XCTAssertNil(d["colourFix"])
        try blob((d["weights"] as? [String: Any])?["model"] as? String, "drct-model")

        var hs = ImageJobSettings(model: .hone, scale: 4)
        hs.stages[0].hone = HoneParams(mode: .manual, noise: 0.25, details: -0.5, sharpen: 0.1, grain: 0.02, grainSize: 1.5, recover: 0.3)
        let h = try await request(hs)
        XCTAssertEqual(h["model"] as? String, "hone"); XCTAssertEqual(h["scale"] as? Int, 4); XCTAssertNil(h["seed"])
        let hw = try XCTUnwrap(h["weights"] as? [String: Any])
        try blob(hw["model"] as? String, "hone-general"); try blob(hw["wdn"] as? String, "hone-wdn")
        let hone = try XCTUnwrap(h["hone"] as? [String: Any])
        XCTAssertEqual(hone["mode"] as? String, "manual"); XCTAssertEqual(hone["noise"] as? Double, 0.25); XCTAssertEqual(hone["details"] as? Double, -0.5)
        XCTAssertEqual(hone["sharpen"] as? Double, 0.1); XCTAssertEqual(hone["grain"] as? Double, 0.02)
        XCTAssertEqual(hone["grainSize"] as? Double, 1.5); XCTAssertEqual(hone["recover"] as? Double, 0.3)
    }

    func testJPEG2000FormatRequestAndInputs() async throws {
        let r = try await request(ImageJobSettings(model: .drct, scale: 2, format: .jp2, quality: 0.75))
        XCTAssertEqual(r["format"] as? String, "jp2"); XCTAssertEqual(r["quality"] as? Double, 0.75, "jp2 takes the quality slider")
        XCTAssertEqual(ImageOutputFormat.allCases.map(\.label), ["PNG", "TIFF 16", "JPEG", "HEIC", "JP2"])
        XCTAssertEqual(ImageOutputFormat.jp2.title, "JPEG 2000"); XCTAssertEqual(ImageOutputFormat.png.title, "PNG")
        XCTAssertTrue(ImageOutputFormat.jp2.takesQuality); XCTAssertFalse(ImageOutputFormat.tiff16.takesQuality)
        for n in ["a.jp2", "b.J2K", "c.png", "d.HEIC"] { XCTAssertTrue(ImageProbe.isImageFile(URL(fileURLWithPath: "/x/\(n)")), n) }
        for n in ["a.mov", "b.mp4", "c.txt"] { XCTAssertFalse(ImageProbe.isImageFile(URL(fileURLWithPath: "/x/\(n)")), n) }
        // a real .jp2 probes as an image (ImageIO reads and writes JPEG 2000)
        let u = root.appendingPathComponent("p.jp2")
        let ctx = CGContext(data: nil, width: 20, height: 10, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 20, height: 10))
        let d = CGImageDestinationCreateWithURL(u as CFURL, "public.jpeg-2000" as CFString, 1, nil)!
        CGImageDestinationAddImage(d, ctx.makeImage()!, nil)
        XCTAssertTrue(CGImageDestinationFinalize(d))
        let p = try ImageProbe.probe(u)
        XCTAssertEqual(p.width, 20); XCTAssertEqual(p.formatName, "JPEG 2000")
    }

    func testScalesPerModelAndPrecisionFromTheInstalledVariant() throws {
        XCTAssertEqual(ImageModel.seedvr2.validScales, [1, 2, 3, 4]); XCTAssertEqual(ImageModel.vosr.validScales, [1, 2, 4])
        XCTAssertEqual(ImageModel.drct.validScales, [2, 4]); XCTAssertEqual(ImageModel.hone.validScales, [1, 2, 4])
        XCTAssertEqual(ImageStageSettings(model: .drct, scale: 1).validScale, 2, "DRCT has no ×1")
        XCTAssertEqual(ImageStageSettings(model: .vosr, scale: 3).validScale, 2)
        // asked q6, only q8 installed: the installed precision runs
        let s = ImageStageSettings(model: .seedvr2, seedModel: .b7sharp, precision: .q6)
        XCTAssertEqual(try s.need(installed: env.source.installed), .seedvr2(.b7sharp, .q8))
        XCTAssertThrowsError(try ImageStageSettings(model: .seedvr2, seedModel: .b3).need(installed: env.source.installed), "3B is not installed")
    }

    func testProtocolEventsMapOntoEngineEvents() {
        XCTAssertEqual(ImageProtocol.parse(#"{"event":"started","id":"a","stages":2,"width":8,"height":8,"tiles":6,"stageTiles":[4,2]}"#),
                       .imageStarted(stages: 2, stageTiles: [4, 2], width: 8, height: 8))
        XCTAssertEqual(ImageProtocol.parse(#"{"event":"loading","id":"a","stage":2,"what":"dino"}"#), .imageProgress(stage: 2, tile: 0, tiles: 1, phase: "load-dino"))
        XCTAssertEqual(ImageProtocol.parse(#"{"event":"progress","id":"a","stage":2,"tile":3,"tiles":6,"phase":"dit","fraction":0.4}"#),
                       .imageProgress(stage: 2, tile: 3, tiles: 6, phase: "dit"))
        XCTAssertEqual(ImageProtocol.parse(#"{"event":"done","id":"a","output":"/o.png","width":64,"height":48,"seconds":1.5,"peakGB":9.8,"seeds":[3,null],"stageOutputs":["/d/stage-1.tif"],"estimates":{"noise":0.3},"stageEstimates":[null,{"noise":0.3,"details":0.25,"sharpen":0.1}]}"#),
                       .imageDone(ImageDone(width: 64, height: 48, seconds: 1.5, peakGB: 9.8, seeds: [3, nil], stageOutputs: ["/d/stage-1.tif"],
                                            stageEstimates: [nil, ["noise": 0.3, "details": 0.25, "sharpen": 0.1]])))
        XCTAssertEqual(ImageProtocol.parse(#"{"event":"error","id":"a","message":"boom","code":"io"}"#), .error(message: "boom"))
        XCTAssertNil(ImageProtocol.parse("library noise")); XCTAssertNil(ImageProtocol.parse(#"{"event":"ready","pid":1,"version":"x"}"#))
    }

    // MARK: naming

    func testNamingTokensExtensionsAndCollisions() throws {
        let src = try source("My:Photo.png")
        var s = ImageJobSettings(model: .drct, scale: 4)
        let a = try q.addImage(url: src, settings: s)
        let b = try q.addImage(url: src, settings: s)
        XCTAssertEqual(a.outputName, "My_Photo_DRCT_x4", "`:` cannot be in a file name: it becomes `_`")
        XCTAssertEqual(b.outputName, "My_Photo_DRCT_x4_2", "another queued job holds the first name")
        // a file on disk takes the name too
        try Data().write(to: root.appendingPathComponent("My_Photo_DRCT_x4_3.png"))
        let c = try q.addImage(url: src, settings: s)
        XCTAssertEqual(c.outputName, "My_Photo_DRCT_x4_4")
        // formats: extension follows the format; a .jpg and a .png of the same base do not collide
        s.format = .jpeg
        XCTAssertEqual(try q.addImage(url: src, settings: s).outputName, "My_Photo_DRCT_x4")
        XCTAssertEqual(q.finalURL(for: q.visibleJobs.last!).lastPathComponent, "My_Photo_DRCT_x4.jpg")
        s.format = .tiff16
        XCTAssertEqual(q.finalURL(for: try q.addImage(url: src, settings: s)).pathExtension, "tif")
        s.format = .heic
        XCTAssertEqual(q.finalURL(for: try q.addImage(url: src, settings: s)).pathExtension, "heic")
        s.format = .jp2
        XCTAssertEqual(q.finalURL(for: try q.addImage(url: src, settings: s)).pathExtension, "jp2")
        // template tokens, chosen folder
        let out = root.appendingPathComponent("elsewhere")
        var t = ImageJobSettings(model: .seedvr2, seedModel: .b7sharp, scale: 2, seedMode: .fixed, seed: 9, nameTemplate: "{name}_{model}_{scale}_{seed}", folder: .custom(out.path))
        let j = try q.addImage(url: src, settings: t)
        XCTAssertEqual(j.outputName, "My_Photo_SVR2_x2_9")
        XCTAssertEqual(q.finalURL(for: j), out.appendingPathComponent("My_Photo_SVR2_x2_9.png"))
        t.stages[0].model = .hone; t.nameTemplate = "{model}-{date}"
        XCTAssertEqual(try q.addImage(url: src, settings: t).outputName, "Hone-" + ImageOutputNaming.dateString(Date()))
        t.nameTemplate = "  "
        XCTAssertEqual(try q.addImage(url: src, settings: t).outputName, "My_Photo_Hone_x2", "an empty template is the default template")
    }

    func testNextToSourceFolderIsTheSourcesFolder() throws {
        let j = try q.addImage(url: try source(), settings: ImageJobSettings(model: .vosr, scale: 2))
        XCTAssertEqual(q.outputFolder(for: j).standardizedFileURL, root.standardizedFileURL)
    }

    // MARK: running an image job through the real queue

    func testImageJobRunsWithProgressTagsAndLeases() async throws {
        var gpu = 0
        q.willUseGPU = { gpu += 1 }
        let src = try source()
        let s = ImageJobSettings(model: .seedvr2, seedModel: .b7sharp, precision: .q8, scale: 2, seedMode: .fixed, seed: 7, format: .png)
        let job = try q.addImage(url: src, settings: s)
        XCTAssertEqual(job.image?.probe.width, 40); XCTAssertEqual(job.image?.probe.height, 30); XCTAssertEqual(job.image?.probe.formatName, "PNG")
        XCTAssertTrue(FileManager.default.fileExists(atPath: q.thumbnailURL(job.id).path), "card thumbnail")
        q.start()
        var seen: [RunProgress] = []
        while q.running { if let p = q.progress { seen.append(p) }; try await Task.sleep(nanoseconds: 10_000_000) }
        await q.waitUntilIdle()
        let done = try XCTUnwrap(q.job(job.id))
        XCTAssertEqual(done.state, .done, done.error ?? "-")
        XCTAssertEqual(URL(fileURLWithPath: try XCTUnwrap(done.outputPath)).lastPathComponent, "photo_SVR2_x2.png")
        XCTAssertTrue(FileManager.default.fileExists(atPath: done.outputPath!)); XCTAssertEqual(done.outputBytes, 3)
        let tags = try XCTUnwrap(done.imageTags)
        XCTAssertEqual(tags.seeds, [7]); XCTAssertEqual(tags.width, 64); XCTAssertEqual(tags.height, 48); XCTAssertEqual(tags.seconds, 0.3, accuracy: 0.001)
        XCTAssertEqual(done.records.first?.runtime, "SeedVR2 7B sharp q8")
        XCTAssertTrue(tags.line.contains("seed 7") && tags.line.contains("64×48"), tags.line)
        XCTAssertGreaterThanOrEqual(gpu, 1, "willUseGPU fires for image jobs")
        XCTAssertTrue(seen.contains { $0.total == 2 && $0.stepCount == 1 }, "progress is tile k of n")
        let leasesLeft = await leaseCount(); XCTAssertEqual(leasesLeft, 0, "lease released after the job")
        XCTAssertNil(q.progress)
        // the request the engine got
        let top = try XCTUnwrap(requests().first)
        let r = try XCTUnwrap((top["stages"] as? [[String: Any]])?.first)
        XCTAssertEqual(r["model"] as? String, "seedvr2"); XCTAssertEqual(r["seed"] as? Int, 7)
        XCTAssertNil(top["keepStages"], "a single stage keeps nothing")
        XCTAssertEqual(top["input"] as? String, src.path); XCTAssertEqual(top["output"] as? String, done.outputPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: q.store.dir(job.id).appendingPathComponent("request.json").path))
    }

    func testAutoSeedIsDrawnAtEnqueueAndRetryKeepsIt() async throws {
        let job = try q.addImage(url: try source(), settings: ImageJobSettings(model: .vosr, scale: 2, seedMode: .auto))
        XCTAssertEqual(job.image?.seeds, [101])
        q.onlyJobIDs = [job.id]; q.start(); await q.waitUntilIdle()
        q.retry(job.id); q.start(); await q.waitUntilIdle()
        XCTAssertEqual(try requests().map { (($0["stages"] as? [[String: Any]])?.first?["seed"]) as? Int }, [101, 101])
        XCTAssertEqual(try requests().compactMap { $0["output"] as? String }.count, 2)
        // the first run's file exists, so the retry of a done job is named `_2`
        XCTAssertTrue(try requests()[1]["output"] as! String == root.appendingPathComponent("photo_VOSR_x2_2.png").path)
    }

    func testMissingModelFailsTheJobWithTheStoreMessage() async throws {
        let job = try q.addImage(url: try source(), settings: ImageJobSettings(model: .seedvr2, seedModel: .b3, scale: 2))
        q.onlyJobIDs = [job.id]; q.start(); await q.waitUntilIdle()
        XCTAssertEqual(q.job(job.id)?.state, .failed)
        XCTAssertTrue(q.job(job.id)?.error?.contains("not installed") == true, q.job(job.id)?.error ?? "-")
        XCTAssertTrue(lines(log).isEmpty, "the engine never started")
    }

    func testCancelKillsTheEngineLeavesNoFileAndReleasesTheLease() async throws {
        let job = try q.addImage(url: try source("hang.png"), settings: ImageJobSettings(model: .drct, scale: 2))
        q.onlyJobIDs = [job.id]; q.start()
        let started = await waitFor { !lines(log).isEmpty }
        XCTAssertTrue(started)
        let held = await leaseCount(); XCTAssertEqual(held, 1, "leased while the engine runs")
        q.cancelCurrent(); await q.waitUntilIdle()
        XCTAssertEqual(q.job(job.id)?.state, .cancelled); XCTAssertEqual(q.job(job.id)?.error, "Cancelled")
        let out = try XCTUnwrap(q.job(job.id)?.reservedPath)
        XCTAssertFalse(FileManager.default.fileExists(atPath: out)); XCTAssertFalse(FileManager.default.fileExists(atPath: out + ".part"))
        let left = await leaseCount(); XCTAssertEqual(left, 0)
        XCTAssertFalse(q.running)
    }

    // MARK: one mixed queue

    func testMixedQueueRunsOneJobAtATimeInInsertionOrder() async throws {
        let a = try q.addImage(url: try source("a.png"), settings: ImageJobSettings(model: .drct, scale: 2))
        let v = q.enqueue(Job(shotPath: root.appendingPathComponent("clip.mov").path, info: ShotInfo(width: 64, height: 36, fps: "24/1", frames: 1, duration: 0.04), pipeline: [.hone()]))
        let b = try q.addImage(url: try source("b.png"), settings: ImageJobSettings(model: .vosr, scale: 2))
        XCTAssertEqual(q.visibleJobs.map(\.id), [a.id, v.id, b.id])
        XCTAssertEqual([a, v, b].map(\.isImage), [true, false, true])
        q.start(); await q.waitUntilIdle()
        // never two at once: every start is followed by its own end before the next start
        XCTAssertEqual(lines(log), ["image-start a.png", "image-end a.png", "video-start", "video-end", "image-start b.png", "image-end b.png"])
        XCTAssertEqual(q.job(a.id)?.state, .done); XCTAssertEqual(q.job(b.id)?.state, .done)
        XCTAssertEqual(q.job(v.id)?.state, .failed, "the fake video engine writes no movie")
    }

    func testReorderAndPersistenceRoundTripAcrossKinds() async throws {
        let a = try q.addImage(url: try source("a.png"), settings: ImageJobSettings(model: .seedvr2, seedModel: .b7sharp, precision: .q6, scale: 4, seedMode: .fixed, seed: 42,
                                                                                    colourFix: false, tileSize: 1024, format: .heic, quality: 0.7, folder: .custom("~/out")),
                               region: ImageRegion(x: 5, y: 6, w: 7, h: 8))
        let v = q.enqueue(Job(shotPath: "/x.mov", info: ShotInfo(width: 10, height: 10, fps: "24/1", frames: 5, duration: 1), pipeline: [.hone()]))
        let h = try q.addImage(url: try source("h.png"), settings: ImageJobSettings(model: .hone, scale: 4))
        q.moveJob(h.id, before: a.id)
        XCTAssertEqual(q.visibleJobs.map(\.id), [h.id, a.id, v.id])
        let reopened = QueueController(paths: paths, models: env.source)
        reopened.loadFromDisk()
        XCTAssertEqual(reopened.visibleJobs.map(\.id), [h.id, a.id, v.id], "order persisted")
        XCTAssertEqual(reopened.job(a.id)?.image, q.job(a.id)?.image, "image spec round-trips")
        XCTAssertEqual(reopened.job(a.id)?.image?.settings.folder, .custom("~/out"))
        XCTAssertEqual(reopened.job(a.id)?.image?.region, ImageRegion(x: 5, y: 6, w: 7, h: 8))
        XCTAssertNil(reopened.job(v.id)?.image); XCTAssertEqual(reopened.job(v.id)?.pipeline.count, 1)
        XCTAssertEqual(reopened.job(h.id)?.outputName, "h_Hone_x4")
        // a job that was running when the app died comes back ready
        var running = try XCTUnwrap(q.job(a.id)); running.state = .running
        try q.store.save(running)
        let again = QueueController(paths: paths, models: env.source); again.loadFromDisk()
        XCTAssertEqual(again.job(a.id)?.state, .ready)
    }

    /// A `job.json` exactly as the video-only app wrote it (no `image` key anywhere).
    func testAVideoQueueWrittenBeforeImageJobsStillLoadsAndIsRewrittenUnchanged() throws {
        let oldJSON = """
        {
          "id" : "20261101-120000-ab12",
          "shotPath" : "/Volumes/Shots/clip.mov",
          "name" : "clip",
          "info" : { "width" : 854, "height" : 480, "fps" : "24/1", "frames" : 48, "duration" : 2, "colorSpace" : "smpte170m", "codec" : "prores", "hasAudio" : true },
          "pipeline" : [
            { "id" : "5A1B2C3D-0000-4000-8000-000000000001", "kind" : "seedvr2", "enabled" : true,
              "seedvr2" : { "model" : "7b_sharp", "output" : "x2", "softness" : 0, "colour" : "lab", "seed" : 42, "seedAuto" : true, "batch" : "auto", "precision" : "q8",
                            "stabilise" : false, "stabiliseStrength" : 1, "stabiliseRadius" : 4, "stabiliseBand" : "medium" },
              "hone" : { "mode" : "auto", "scale" : "3840x2160", "noise" : 0, "details" : 0, "sharpen" : 0, "grain" : 0, "grainSize" : 1, "recover" : 0.2, "stabilise" : false } },
            { "id" : "5A1B2C3D-0000-4000-8000-000000000002", "kind" : "hone", "enabled" : true }
          ],
          "output" : { "size" : "uhd", "customWidth" : 3840, "customHeight" : 2160, "copyAudio" : true, "colour" : "flat", "fileTemplate" : "{name}_{chain}_{size}_{date}" },
          "state" : "done",
          "order" : 3,
          "createdAt" : 786000000,
          "records" : [ { "stepID" : "final", "file" : "/Volumes/Out/clip.mov", "frames" : 48, "width" : 3840, "height" : 2160, "seconds" : 91.5, "peakGB" : 22.5 } ],
          "outputPath" : "/Volumes/Out/clip.mov",
          "outputBytes" : 123456789,
          "outputName" : "clip_7Bs-x2_H4K_3840x2160_20261101-120000"
        }
        """
        let dir = q.store.dir("20261101-120000-ab12")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(oldJSON.utf8).write(to: q.store.jobFile("20261101-120000-ab12"))
        q.loadFromDisk()
        let j = try XCTUnwrap(q.job("20261101-120000-ab12"))
        XCTAssertNil(j.image); XCTAssertFalse(j.isImage)
        XCTAssertEqual(j.state, .done); XCTAssertEqual(j.order, 3); XCTAssertEqual(j.pipeline.map(\.kind), [.seedvr2, .hone])
        XCTAssertEqual(j.pipeline[0].seedvr2.model, .b7sharp); XCTAssertEqual(j.outputBytes, 123456789); XCTAssertEqual(j.records.first?.seconds, 91.5)
        // re-saving it writes the same keys: no `image` key appears on a video job
        try q.store.save(j)
        let written = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: q.store.jobFile(j.id))) as? [String: Any])
        let original = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(oldJSON.utf8)) as? [String: Any])
        XCTAssertNil(written["image"])
        XCTAssertTrue(Set(written.keys).isSuperset(of: Set(original.keys)))
        XCTAssertEqual(try JobStore.decoder().decode(Job.self, from: Data(contentsOf: q.store.jobFile(j.id))), j)
    }

    func testQueuedImageJobsCountForTheRemoveDialog() throws {
        _ = try q.addImage(url: try source(), settings: ImageJobSettings(model: .vosr, scale: 2))
        _ = try q.addImage(url: try source("b.png"), settings: ImageJobSettings(model: .drct, scale: 2))
        XCTAssertEqual(q.queuedJobs(using: [StoreModels.vosr]), 1)
        XCTAssertEqual(q.queuedJobs(using: [StoreModels.vosr, StoreModels.drct]), 2)
        XCTAssertEqual(q.queuedJobs(using: [StoreModels.honeGeneral]), 0)
    }

    // MARK: preview region (warm image server)

    private func previewRenderer(idle: Double = 300) -> ImagePreviewRenderer {
        var c = MLXServer.Config(executable: paths.mlxEngine, logURL: root.appendingPathComponent("server.log"))
        c.arguments = ImageProtocol.serveArguments; c.dialect = ImageProtocol.serverDialect; c.idleSeconds = idle; c.checkInterval = 0.1
        return ImagePreviewRenderer(paths: paths, models: env.source, server: MLXServer(config: c))
    }

    func testPreviewRegionIsClampedTo512SentAsPNGAndStaysWarmUnderALease() async throws {
        let src = try source("big.png", w: 1200, h: 900)
        let r = previewRenderer(); defer { r.server.stop() }
        let s = ImageJobSettings(model: .drct, scale: 4, format: .tiff16)
        let first = try await r.render(source: src, settings: s, region: ImageRegion(x: 800, y: 500, w: 900, h: 700), seeds: [1])
        XCTAssertEqual(first.region, ImageRegion(x: 688, y: 388, w: 512, h: 512), "≤ 512×512 and inside the picture")
        XCTAssertFalse(first.cached); XCTAssertEqual(first.width, 64); XCTAssertTrue(FileManager.default.fileExists(atPath: first.file.path))
        let req = try XCTUnwrap(requests().first)
        let st = try XCTUnwrap((req["stages"] as? [[String: Any]])?.first)
        XCTAssertEqual(st["model"] as? String, "drct"); XCTAssertEqual(req["format"] as? String, "png", "previews are always PNG")
        XCTAssertEqual(req["region"] as? [String: Int], ["x": 688, "y": 388, "w": 512, "h": 512]); XCTAssertEqual(st["scale"] as? Int, 4)
        XCTAssertEqual(req["input"] as? String, src.path); XCTAssertEqual(req["output"] as? String, first.file.path)
        try blob((st["weights"] as? [String: Any])?["model"] as? String, "drct-model")
        XCTAssertTrue(first.file.path.hasPrefix(paths.previewsDir.path))
        // same request again: cached, the engine does not run
        let again = try await r.render(source: src, settings: s, region: ImageRegion(x: 800, y: 500, w: 900, h: 700), seeds: [1])
        XCTAssertTrue(again.cached); XCTAssertEqual(try requests().count, 1)
        // another seed/region: same server process (warm), still one lease
        _ = try await r.render(source: src, settings: s, region: ImageRegion(x: 0, y: 0, w: 100, h: 100), seeds: [2])
        XCTAssertEqual(r.server.starts, 1, "the engine stays warm between previews")
        let held = await leaseCount(); XCTAssertEqual(held, 1, "lease while loaded")
        XCTAssertTrue(r.warm.isHolding); XCTAssertTrue(r.warm.holds(anyOf: [StoreModels.drct]))
        let small = try XCTUnwrap(requests().last?["region"] as? [String: Int]); XCTAssertEqual(small, ["x": 0, "y": 0, "w": 100, "h": 100])
        // a queue job needing the GPU stops it, and the lease goes with it
        r.stopForGPU()
        let released = await waitFor { await leaseCount() == 0 }; XCTAssertTrue(released)
        XCTAssertFalse(r.server.isRunning); XCTAssertFalse(r.warm.isHolding)
    }

    func testPreviewSeedAndSettingsChangeTheCacheKey() throws {
        let src = try source()
        let s = ImageJobSettings(model: .vosr, scale: 2)
        let region = ImageRegion(x: 0, y: 0, w: 10, h: 10)
        let k = ImagePreviewRenderer.cacheKey(source: src, region: region, seeds: [1], settings: s)
        XCTAssertEqual(k, ImagePreviewRenderer.cacheKey(source: src, region: region, seeds: [1], settings: s))
        XCTAssertNotEqual(k, ImagePreviewRenderer.cacheKey(source: src, region: region, seeds: [2], settings: s))
        var t = s; t.stages[0].scale = 4
        XCTAssertNotEqual(k, ImagePreviewRenderer.cacheKey(source: src, region: region, seeds: [1], settings: t))
        var u = s; u.stages.append(.added(.hone))
        XCTAssertNotEqual(k, ImagePreviewRenderer.cacheKey(source: src, region: region, seeds: [1, 0], settings: u), "a second stage changes the picture")
    }

    func testImageJobStartingStopsTheWarmPreviewServerAndModelRemovalDoes() async throws {
        let r = previewRenderer(); defer { r.server.stop() }
        q.willUseGPU = { [r] in r.stopForGPU() }
        let src = try source("big.png", w: 600, h: 600)
        _ = try await r.render(source: src, settings: ImageJobSettings(model: .vosr, scale: 2), region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [1])
        XCTAssertTrue(r.server.isRunning)
        // removing a model it does not hold: nothing happens; the held one: stop + lease released
        await r.releaseWarm(ifHolding: [StoreModels.drct]); XCTAssertTrue(r.server.isRunning)
        let job = try q.addImage(url: try source("job.png"), settings: ImageJobSettings(model: .drct, scale: 2))
        q.onlyJobIDs = [job.id]; q.start(); await q.waitUntilIdle()
        XCTAssertEqual(q.job(job.id)?.state, .done, q.job(job.id)?.error ?? "-")
        let stopped = await waitFor { !r.server.isRunning }; XCTAssertTrue(stopped, "the image job took the GPU: the warm server stopped")
        let released = await waitFor { await leaseCount() == 0 }; XCTAssertTrue(released)
        _ = try await r.render(source: src, settings: ImageJobSettings(model: .vosr, scale: 2), region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [2])
        let heldAgain = await leaseCount(); XCTAssertEqual(heldAgain, 1)
        await r.releaseWarm(ifHolding: [StoreModels.vosr])
        XCTAssertFalse(r.server.isRunning)
        let none = await leaseCount(); XCTAssertEqual(none, 0, "released before the garbage collection that follows a removal")
    }

    func testCancellingAWarmPreviewKeepsTheServerLoaded() async throws {
        let r = previewRenderer(); defer { r.server.stop() }
        let src = try source("hang.png", w: 600, h: 600)
        let task = Task { try await r.render(source: src, settings: ImageJobSettings(model: .drct, scale: 2), region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [1]) }
        let started = await waitFor { !lines(log).isEmpty }; XCTAssertTrue(started)
        r.cancel()
        do { _ = try await task.value; XCTFail("must be cancelled") } catch { XCTAssertTrue(error is CancellationError, "\(error)") }
        XCTAssertTrue(r.server.isRunning, "the model stays loaded")
    }

    // MARK: probe, presets, estimates

    func testProbeReadsSizeFormatAndProfileWithoutDecoding() throws {
        let p = try ImageProbe.probe(try source(w: 123, h: 45))
        XCTAssertEqual(p.width, 123); XCTAssertEqual(p.height, 45); XCTAssertEqual(p.formatName, "PNG"); XCTAssertEqual(p.orientation, 1)
        XCTAssertFalse(p.colourSpaceName.isEmpty); XCTAssertGreaterThan(p.fileBytes, 0)
        XCTAssertThrowsError(try ImageProbe.probe(root.appendingPathComponent("nope.png")))
        let notImage = root.appendingPathComponent("a.txt"); try Data("hi".utf8).write(to: notImage)
        XCTAssertThrowsError(try ImageProbe.probe(notImage))
        XCTAssertThrowsError(try q.addImage(url: notImage, settings: ImageJobSettings(model: .drct)), "a non-image is refused at add time")
        XCTAssertTrue(q.visibleJobs.isEmpty)
    }

    func testImagePresetsBuiltInsUserFilesAndVideoLoaderIsolation() throws {
        XCTAssertEqual(ImagePresets.builtIns.map(\.name), ["Faithful ×4", "Generative ×2", "VOSR ×4", "Clean + texture"])
        XCTAssertEqual(ImagePresets.builtIns[0].settings.stages[0].model, .drct); XCTAssertEqual(ImagePresets.builtIns[0].settings.stages[0].scale, 4)
        XCTAssertEqual(ImagePresets.builtIns[1].settings.stages[0].seedModel, .b3); XCTAssertEqual(ImagePresets.builtIns[1].settings.stages[0].precision, .q8)
        XCTAssertEqual(ImagePresets.builtIns[2].settings.stages[0].model, .vosr)
        let ct = ImagePresets.builtIns[3].settings.stages
        XCTAssertEqual(ct.map(\.model), [.vosr, .seedvr2]); XCTAssertEqual(ct.map(\.scale), [4, 1])
        XCTAssertEqual(ct[1].seedModel, .b3); XCTAssertEqual(ct[1].mix, 0.6); XCTAssertEqual(ct[0].mix, 1)
        XCTAssertTrue(ImagePresets.builtIns.allSatisfy { $0.builtIn && $0.settings.format == .png })
        let dir = paths.imagePresetsDir
        var s = ImageJobSettings(model: .hone, scale: 4, format: .jpeg, quality: 0.6); s.stages[0].hone.mode = .manual; s.stages[0].hone.grain = 0.05
        try ImagePresets.saveUser(ImagePreset(name: "My Hone/4", settings: s), to: dir)
        XCTAssertEqual(ImagePresets.all(userDir: dir).map(\.name), ["Faithful ×4", "Generative ×2", "VOSR ×4", "Clean + texture", "My Hone/4"])
        XCTAssertEqual(ImagePresets.all(userDir: dir).last?.settings, s)
        XCTAssertFalse(ImagePresets.all(userDir: dir).last!.builtIn)
        XCTAssertThrowsError(try ImagePresets.saveUser(ImagePreset(name: "VOSR ×4", settings: s), to: dir))
        XCTAssertThrowsError(try ImagePresets.delete("Faithful ×4", from: dir))
        XCTAssertThrowsError(try ImagePresets.delete("nope", from: dir))
        XCTAssertTrue(Presets.loadUser(from: paths.presetsDir).isEmpty, "video presets never see the image folder")
        try ImagePresets.delete("My Hone/4", from: dir)
        XCTAssertEqual(ImagePresets.all(userDir: dir).count, 4)
    }

    func testSettingsDecodeToleratesMissingKeys() throws {
        let s = try JSONDecoder().decode(ImageJobSettings.self, from: Data(#"{"model":"drct"}"#.utf8))
        XCTAssertEqual(s, ImageJobSettings(model: .drct, scale: 2))
        XCTAssertEqual(s.stages.count, 1)
        XCTAssertEqual(s.nameTemplate, "{name}_{model}_{scale}"); XCTAssertEqual(s.folder, .nextToSource)
        XCTAssertEqual(try JSONDecoder().decode(ImageOutputFolder.self, from: Data(#""\/tmp\/x""#.utf8)), .custom("/tmp/x"))
    }

    func testTileAndOutputEstimates() {
        XCTAssertEqual(TileEstimate.count(model: .drct, sourceWidth: 1000, sourceHeight: 1000, scale: 4, tileSize: 0), 81)
        XCTAssertEqual(TileEstimate.count(model: .vosr, sourceWidth: 1000, sourceHeight: 1000, scale: 2, tileSize: 0), 1)
        XCTAssertEqual(TileEstimate.count(model: .hone, sourceWidth: 9000, sourceHeight: 9000, scale: 4, tileSize: 0), 1)
        let e = ImageOutputEstimate(sourceWidth: 8000, sourceHeight: 6000, scale: 2, format: .png)
        XCTAssertEqual(e.width, 16000); XCTAssertEqual(e.megapixels, 192, accuracy: 0.001); XCTAssertTrue(e.isLarge)
        XCTAssertFalse(ImageOutputEstimate(sourceWidth: 1000, sourceHeight: 1000, scale: 4, format: .jpeg).isLarge)
        XCTAssertEqual(ImageRegion(x: -5, y: -5, w: 0, h: 9999).clampedForPreview(sourceWidth: 300, sourceHeight: 200), ImageRegion(x: 0, y: 0, w: 1, h: 200))
        XCTAssertEqual(ImageText.colourTag("sRGB IEC61966-2.1"), "sRGB"); XCTAssertEqual(ImageText.colourTag("Display P3"), "Display P3")
    }

    // MARK: stacked stages (M8b)

    private func chain3() -> ImageJobSettings {
        ImageJobSettings(stages: [
            ImageStageSettings(model: .vosr, scale: 4, seedMode: .fixed, seed: 11),
            ImageStageSettings(model: .seedvr2, seedModel: .b7sharp, precision: .q8, scale: 1, seedMode: .fixed, seed: 22, mix: 0.6),
            ImageStageSettings(model: .hone, scale: 2, mix: 0.5),
        ], format: .png)
    }
    private func stageObjects(_ top: [String: Any]) throws -> [[String: Any]] { try XCTUnwrap(top["stages"] as? [[String: Any]]) }

    func testPersistedSingleModelJobAndPresetDecodeAsOneStage() throws {
        // a job.json image spec and a preset file exactly as the single-model app wrote them (flat settings, one `seed`)
        let flatSettings = #"{"model":"seedvr2","seedModel":"7b_sharp","precision":"q8","scale":2,"seedMode":"fixed","seed":42,"colourFix":false,"tileSize":1024,"format":"jpeg","quality":0.8,"nameTemplate":"{name}_{model}","folder":"nextToSource"}"#
        let spec = try JobStore.decoder().decode(ImageJobSpec.self, from: Data(#"{"settings":\#(flatSettings),"seed":42,"probe":{"width":40,"height":30,"formatName":"PNG","bitsPerComponent":8,"colourSpaceName":"sRGB","hasAlpha":false,"fileBytes":10,"orientation":1}}"#.utf8))
        XCTAssertEqual(spec.settings.stages.count, 1)
        let st = spec.settings.stages[0]
        XCTAssertEqual(st.model, .seedvr2); XCTAssertEqual(st.seedModel, .b7sharp); XCTAssertEqual(st.precision, .q8); XCTAssertEqual(st.scale, 2)
        XCTAssertEqual(st.seedMode, .fixed); XCTAssertEqual(st.seed, 42); XCTAssertFalse(st.colourFix); XCTAssertEqual(st.tileSize, 1024)
        XCTAssertEqual(st.mix, 1); XCTAssertTrue(st.enabled)
        XCTAssertEqual(spec.settings.format, .jpeg); XCTAssertEqual(spec.settings.quality, 0.8); XCTAssertEqual(spec.settings.nameTemplate, "{name}_{model}")
        XCTAssertEqual(spec.seeds, [42]); XCTAssertEqual(spec.usedSeeds, [42])
        // the preset file
        let preset = try JobStore.decoder().decode(ImagePreset.self, from: Data(#"{"name":"Old","settings":\#(flatSettings)}"#.utf8))
        XCTAssertEqual(preset.settings.stages, [st]); XCTAssertFalse(preset.builtIn)
        // a legacy job in a real queue folder loads, and saving writes the new shape that reads back equal
        let job = Job(imageSource: try source(), spec: spec)
        try q.store.save(job)
        q.loadFromDisk()
        XCTAssertEqual(q.job(job.id)?.image, spec)
        let written = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: q.store.jobFile(job.id))) as? [String: Any])
        let img = try XCTUnwrap(written["image"] as? [String: Any])
        XCTAssertNotNil((img["settings"] as? [String: Any])?["stages"]); XCTAssertEqual(img["seeds"] as? [Int], [42]); XCTAssertNil(img["seed"])
        // a stage without `mix` / `enabled` keys: 100 %, on
        let bare = try JSONDecoder().decode(ImageJobSettings.self, from: Data(#"{"stages":[{"model":"drct","scale":4},{"model":"hone","mix":0.25,"enabled":false}]}"#.utf8))
        XCTAssertEqual(bare.stages.map(\.mix), [1, 0.25]); XCTAssertEqual(bare.stages.map(\.enabled), [true, false])
        XCTAssertEqual(try JSONDecoder().decode(ImageJobSettings.self, from: JSONEncoder().encode(chain3())), chain3())
    }

    func testRequestShapeForOneTwoAndThreeStages() async throws {
        // 1 stage: no keepStages, no mix
        let one = try await fullRequest(ImageJobSettings(model: .vosr, scale: 4), keep: URL(fileURLWithPath: "/k"))
        XCTAssertEqual(try stageObjects(one).count, 1); XCTAssertNil(one["keepStages"], "nothing to keep with one stage")
        XCTAssertNil(try stageObjects(one)[0]["mix"])
        // 2 stages
        var two = chain3(); two.stages.removeLast()
        let r2 = try await fullRequest(two, region: ImageRegion(x: 1, y: 2, w: 3, h: 4), seeds: [11, 22], keep: URL(fileURLWithPath: "/k/stages"))
        let s2 = try stageObjects(r2)
        XCTAssertEqual(s2.map { $0["model"] as? String }, ["vosr", "seedvr2"]); XCTAssertEqual(s2.map { $0["scale"] as? Int }, [4, 1])
        XCTAssertEqual(s2.map { $0["seed"] as? Int }, [11, 22]); XCTAssertEqual(s2[1]["variant"] as? String, "7b_sharp")
        XCTAssertNil(s2[0]["mix"]); XCTAssertEqual(s2[1]["mix"] as? Double, 0.6)
        XCTAssertEqual(r2["keepStages"] as? String, "/k/stages"); XCTAssertEqual(r2["region"] as? [String: Int], ["x": 1, "y": 2, "w": 3, "h": 4])
        XCTAssertNil(r2["model"], "no single-model shape any more"); XCTAssertNil(r2["seed"])
        try blob((s2[0]["weights"] as? [String: Any])?["dit"] as? String, "vosr-dit")
        try blob((s2[1]["weights"] as? [String: Any])?["dit"] as? String, "dit-7b_sharp-q8")
        // 3 stages
        let r3 = try await fullRequest(chain3(), seeds: [11, 22, 0], keep: URL(fileURLWithPath: "/k/stages"))
        let s3 = try stageObjects(r3)
        XCTAssertEqual(s3.map { $0["model"] as? String }, ["vosr", "seedvr2", "hone"])
        XCTAssertNil(s3[2]["seed"], "Hone is deterministic"); XCTAssertNotNil(s3[2]["hone"]); XCTAssertEqual(s3[2]["mix"] as? Double, 0.5)
        XCTAssertNil(s3[2]["tile"], "Hone takes no tile size")
        try blob((s3[2]["weights"] as? [String: Any])?["wdn"] as? String, "hone-wdn")
    }

    func testBypassedStagesLeaveTheRequestAndTheFirstEnabledStageCarriesNoMix() async throws {
        var s = chain3()
        s.stages[0].enabled = false                       // VOSR bypassed: SeedVR2 (mix 60 %) is now the first stage that runs
        let r = try await fullRequest(s, seeds: [11, 22, 33], keep: URL(fileURLWithPath: "/k"))
        let st = try stageObjects(r)
        XCTAssertEqual(st.map { $0["model"] as? String }, ["seedvr2", "hone"])
        XCTAssertNil(st[0]["mix"], "the engine refuses a Mix on its first stage")
        XCTAssertEqual(st[0]["seed"] as? Int, 22, "the seed of the card, not of the position"); XCTAssertEqual(st[1]["mix"] as? Double, 0.5)
        XCTAssertEqual(try s.needs(installed: env.source.installed), [.seedvr2(.b7sharp, .q8), .hone], "leases cover the stages that run")
        s.stages[1].enabled = false
        let single = try await fullRequest(s, keep: URL(fileURLWithPath: "/k"))
        XCTAssertEqual(try stageObjects(single).count, 1); XCTAssertNil(single["keepStages"])
        XCTAssertNil(try stageObjects(single)[0]["mix"])
        // Mix 100 % is not sent
        var m = chain3(); m.stages[1].mix = 1
        let mixed = try await fullRequest(m)
        XCTAssertNil(try stageObjects(mixed)[1]["mix"])
    }

    func testNameTokensJoinTheEnabledStagesAndMultiplyTheScales() throws {
        var s = chain3(); s.stages[2].enabled = false
        let src = URL(fileURLWithPath: "/x/photo.png")
        XCTAssertEqual(ImageOutputNaming.modelToken(s), "VOSR+SVR2")
        XCTAssertEqual(ImageOutputNaming.resolve(template: "{name}_{model}_{scale}", settings: s, source: src, seed: 1, date: Date()), "photo_VOSR+SVR2_x4")
        s.stages[2].enabled = true; s.stages[2].scale = 2
        XCTAssertEqual(s.totalScale, 8)
        XCTAssertEqual(ImageOutputNaming.resolve(template: "{model}-{scale}", settings: s, source: src, seed: 1, date: Date()), "VOSR+SVR2+Hone-x8")
        s.stages[0].enabled = false
        XCTAssertEqual(ImageOutputNaming.modelToken(s), "SVR2+Hone"); XCTAssertEqual(s.totalScale, 2)
        // a queued job freezes the name and collides as before
        let a = try q.addImage(url: try source("p.png"), settings: chain3())
        let b = try q.addImage(url: try source("p.png"), settings: chain3())
        XCTAssertEqual(a.outputName, "p_VOSR+SVR2+Hone_x8"); XCTAssertEqual(b.outputName, "p_VOSR+SVR2+Hone_x8_2")
    }

    func testChainTokensSizesPerStageAndMixHints() {
        var s = chain3(); s.stages.removeLast()
        XCTAssertEqual(ImageStageChain.tokens(s), ["VOSR×4", "SVR2×1 60%"])
        XCTAssertEqual(ImageStageChain.chainText(s), "VOSR×4 → SVR2×1 60%")
        XCTAssertEqual(ImageStageChain.finalChain(s), "VOSR ×4 → SVR2 ×1 60%")
        XCTAssertEqual(ImageStageChain.tokens(ImageJobSettings(model: .vosr, scale: 4)), ["VOSR×4"], "one token for a single stage")
        s.stages[1].mix = 1
        XCTAssertEqual(ImageStageChain.tokens(s), ["VOSR×4", "SVR2×1"], "Mix is shown only below 100 %")
        // bypassed stages have no token; the first enabled stage never shows a Mix
        var t = chain3()
        t.stages[2].enabled = false; t.stages[0].enabled = false
        XCTAssertEqual(ImageStageChain.tokens(t), ["SVR2×1"])
        // sizes: ×4, ×1, ×2 on 512×512; a bypassed stage keeps the running size
        let three = ImageStageChain.steps(chain3(), width: 512, height: 512)
        XCTAssertEqual(three.map(\.outSize), ["2048×2048", "2048×2048", "4096×4096"]); XCTAssertEqual(three.map(\.position), [1, 2, 3])
        var bypass = chain3(); bypass.stages[1].enabled = false
        let b = ImageStageChain.steps(bypass, width: 512, height: 512)
        XCTAssertEqual(b.map(\.outSize), ["2048×2048", "2048×2048", "4096×4096"]); XCTAssertEqual(b.map(\.position), [1, nil, 2])
        XCTAssertEqual(ImageStageChain.finalSize(bypass, width: 512, height: 512).width, 4096)
        // Mix hint
        var h = chain3()
        XCTAssertEqual(ImageStageChain.mixHint(h, at: 1, width: 512, height: 512), "60% of this stage over stage 1")
        XCTAssertEqual(ImageStageChain.mixHint(h, at: 2, width: 512, height: 512), "50% of this stage over stage 2 (resized to 4096×4096)")
        h.stages[1].mix = 1
        XCTAssertEqual(ImageStageChain.mixHint(h, at: 1, width: 512, height: 512), "This stage only")
        h.stages[0].enabled = false
        XCTAssertEqual(ImageStageChain.mixHint(h, at: 1, width: 512, height: 512), "Nothing runs before this stage — Mix does not apply")
        XCTAssertEqual(ImageStageChain.mixPercent(0.45), 45)
        // tile counts per stage (the progress total before `started`): VOSR ×4 of 600² = 2400² → 2×2 tiles of 2048; SeedVR2 ×1 of 2400² → 2×2
        XCTAssertEqual(ImageStageChain.tileCounts(ImageJobSettings(stages: [ImageStageSettings(model: .vosr, scale: 4), ImageStageSettings(model: .seedvr2, scale: 1)]),
                                                  width: 600, height: 600), [4, 4])
        // progress bar segments: stage 2 of [4, 4] with 2 tiles done = first full half + a quarter
        XCTAssertEqual(ImageStageChain.barSegments(stageTiles: [4, 4], stage: 2, done: 2), [0.5, 0.25])
        XCTAssertEqual(ImageStageChain.barSegments(stageTiles: [2, 6], stage: 1, done: 1), [0.125, 0])
    }

    func testSideOptionsPerState() throws {
        let u = { (n: String) in URL(fileURLWithPath: "/jobs/\(n)") }
        // one stage: Source + Preview (v9)
        let single = ImageSides.options(settings: ImageJobSettings(model: .vosr, scale: 4), jobs: [])
        XCTAssertEqual(single.map(\.side), [.source, .previewFinal]); XCTAssertEqual(single.map(\.label), ["Source", "Preview · VOSR ×4"])
        // three stages: stage k for each enabled stage but the last, then Final with the chain
        var s = chain3(); s.stages[2].mix = 1
        let opts = ImageSides.options(settings: s, jobs: [])
        XCTAssertEqual(opts.map(\.side), [.source, .previewStage(1), .previewStage(2), .previewFinal])
        XCTAssertEqual(opts.map(\.label), ["Source", "Stage 1 · VOSR ×4", "Stage 2 · SVR2 ×1", "Final · VOSR ×4 → SVR2 ×1 60% → Hone ×2"])
        XCTAssertEqual(opts.map(\.section), [.source, .previewRegion, .previewRegion, .previewRegion])
        XCTAssertEqual(opts[1].colourHex, ImageModel.vosr.colourHex)
        XCTAssertEqual(opts.map(\.title), ["Source", "Stage 1 · VOSR ×4", "Stage 2 · SVR2 ×1", "Final"], "the closed picker says Final, the menu item says which chain")
        // a bypassed stage is not offered; the positions renumber
        s.stages[1].enabled = false
        XCTAssertEqual(ImageSides.options(settings: s, jobs: []).map(\.label), ["Source", "Stage 1 · VOSR ×4", "Final · VOSR ×4 → Hone ×2"])
        // two cards with one bypassed: nothing before the last one runs, yet the label is `Final` (v10 bypass state), not `Preview`
        var one = ImageJobSettings(stages: [ImageStageSettings(model: .vosr, scale: 4), ImageStageSettings(model: .seedvr2, scale: 1, enabled: false)])
        XCTAssertEqual(ImageSides.options(settings: one, jobs: []).map(\.label), ["Source", "Final · VOSR ×4"])
        XCTAssertEqual(ImageSides.options(settings: one, jobs: []).map(\.title), ["Source", "Final"])
        one.stages[1].enabled = true; one.stages[0].enabled = false
        XCTAssertEqual(ImageSides.options(settings: one, jobs: []).map(\.side), [.source, .previewFinal])
        // finished jobs: their kept stage files and Final
        let job = ImageSideJob(id: "j1", clock: "14:02", settings: chain3(), stageFiles: [u("stage-1.tif"), u("stage-2.tif")], outputName: "photo_VOSR+SVR2+Hone_x8.png")
        let withJob = ImageSides.options(settings: ImageJobSettings(model: .vosr, scale: 4), jobs: [job])
        XCTAssertEqual(withJob.suffix(3).map(\.side), [.jobStage("j1", 1), .jobStage("j1", 2), .job("j1")])
        XCTAssertEqual(withJob.suffix(3).map(\.label), ["Job 14:02 · Stage 1 · VOSR ×4", "Job 14:02 · Stage 2 · SVR2 ×1", "Job 14:02 · Final"])
        XCTAssertEqual(withJob.last?.detail, "photo_VOSR+SVR2+Hone_x8.png"); XCTAssertEqual(withJob[withJob.count - 3].detail, "kept with the job until it is removed")
        XCTAssertTrue(withJob.suffix(3).allSatisfy { $0.section == .finishedJobs })
        // a job whose stage files are gone offers only Final
        let bare = ImageSideJob(id: "j2", clock: "15:00", settings: chain3(), stageFiles: [], outputName: "x.png")
        XCTAssertEqual(ImageSides.options(settings: chain3(), jobs: [bare]).suffix(1).map(\.side), [.job("j2")])
        // the picture of a side per preview state
        let src = u("src.png"), jobFiles: (String) -> (output: URL?, stages: [URL])? = { $0 == "j1" ? (u("final.png"), [u("stage-1.tif"), u("stage-2.tif")]) : nil }
        let ready = ImagePreviewState.ready(files: [u("p1.tif"), u("p2.tif"), u("p3.png")], seconds: 4.1, region: ImageRegion(x: 0, y: 0, w: 8, h: 8))
        func url(_ side: ImageSide, _ st: ImagePreviewState) -> URL? { ImageSides.url(for: side, source: src, preview: st, job: jobFiles) }
        XCTAssertEqual(url(.source, .idle), src)
        XCTAssertEqual(url(.previewStage(1), ready), u("p1.tif")); XCTAssertEqual(url(.previewStage(2), ready), u("p2.tif")); XCTAssertEqual(url(.previewFinal, ready), u("p3.png"))
        XCTAssertNil(url(.previewStage(3), ready), "Final is not a stage side")
        for st: ImagePreviewState in [.idle, .paused, .rendering(stage: 2, stages: 3), .failed("x"), .notInstalled] {
            XCTAssertNil(url(.previewFinal, st)); XCTAssertNil(url(.previewStage(1), st))
        }
        XCTAssertEqual(url(.jobStage("j1", 2), .idle), u("stage-2.tif")); XCTAssertEqual(url(.job("j1"), .idle), u("final.png"))
        XCTAssertNil(url(.job("gone"), .idle)); XCTAssertNil(url(.jobStage("j1", 3), .idle))
    }

    func testStageFilesLiveInTheJobFolderAreReportedAndDeletedWithTheJob() async throws {
        var s = chain3(); s.stages.removeLast()
        let job = try q.addImage(url: try source(), settings: s)
        XCTAssertEqual(job.image?.seeds, [11, 22], "fixed seeds are kept per stage")
        q.onlyJobIDs = [job.id]
        var seen: [RunProgress] = []
        q.start()
        while q.running { if let p = q.progress { seen.append(p) }; try await Task.sleep(nanoseconds: 10_000_000) }
        await q.waitUntilIdle()
        let done = try XCTUnwrap(q.job(job.id))
        XCTAssertEqual(done.state, .done, done.error ?? "-")
        // the request: two stages, keepStages inside the job folder
        let top = try XCTUnwrap(requests().first)
        XCTAssertEqual(top["keepStages"] as? String, q.imageStagesDir(job.id).path)
        XCTAssertTrue(q.imageStagesDir(job.id).path.hasPrefix(q.store.dir(job.id).path))
        XCTAssertEqual(try stageObjects(top).count, 2)
        // the kept picture exists and is listed (stage 1 of 2); Final is the output
        XCTAssertEqual(q.imageStageFiles(of: job.id).map(\.lastPathComponent), ["stage-1.tif"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: q.imageStagesDir(job.id).appendingPathComponent("stage-1.tif").path))
        // tags: both generative seeds; the record names the stages that ran
        XCTAssertEqual(done.imageTags?.seeds, [11, 22]); XCTAssertTrue(done.imageTags?.line.contains("seeds 11, 22") == true, done.imageTags?.line ?? "-")
        XCTAssertEqual(done.records.first?.runtime, "VOSR 2.0 → SeedVR2 7B sharp q8")
        // progress: stage k of n, then tile k of n, with the stage tile plan
        XCTAssertTrue(seen.contains { $0.stepCount == 2 && $0.stepNumber == 1 && $0.total == 2 })
        XCTAssertTrue(seen.contains { $0.stepCount == 2 && $0.stepNumber == 2 && $0.done > 0 })
        XCTAssertEqual(seen.last(where: { !$0.stageTiles.isEmpty })?.stageTiles, [2, 2])
        let fr = seen.map(\.fraction); XCTAssertEqual(fr, fr.sorted(), "the fraction never goes back between stages")
        // removing the job removes its stage pictures with it
        let dir = q.imageStagesDir(job.id)
        q.remove(job.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.path)); XCTAssertFalse(FileManager.default.fileExists(atPath: q.store.dir(job.id).path))
    }

    func testRetryStartsFromCleanStageFilesAndADuplicateRedrawsOnlyAutoSeeds() throws {
        var s = chain3(); s.stages[0].seedMode = .auto
        let job = try q.addImage(url: try source(), settings: s)
        XCTAssertEqual(job.image?.seeds, [101, 22, 0], "auto draws for generative stages only; fixed keeps its own; Hone needs none")
        try FileManager.default.createDirectory(at: q.imageStagesDir(job.id), withIntermediateDirectories: true)
        try Data("old".utf8).write(to: q.imageStagesDir(job.id).appendingPathComponent("stage-1.tif"))
        q.duplicate(job.id)
        let copy = try XCTUnwrap(q.visibleJobs.last)
        XCTAssertNotEqual(copy.id, job.id); XCTAssertEqual(copy.image?.seeds, [102, 22, 0])
        XCTAssertEqual(q.imageStageFiles(of: copy.id), [], "a duplicate starts without stage pictures")
    }

    func testPreviewKeepsEveryStagePictureAndCachesThem() async throws {
        var s = chain3(); s.stages.removeLast()
        let src = try source("big.png", w: 600, h: 600)
        let r = previewRenderer(); defer { r.server.stop() }
        let heard = StageLog()
        let first = try await r.render(source: src, settings: s, region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [11, 22, 0]) { k, n in heard.add(k * 10 + n) }
        XCTAssertEqual(first.files.count, 2, "stage 1 and Final"); XCTAssertEqual(first.files.last, first.file)
        XCTAssertTrue(first.files.allSatisfy { FileManager.default.fileExists(atPath: $0.path) })
        XCTAssertTrue(first.stageFiles[0].path.hasPrefix(paths.previewsDir.path), "stage pictures live in the preview temp dir")
        XCTAssertEqual(first.stageFiles[0].lastPathComponent, "stage-1.tif")
        let req = try XCTUnwrap(requests().first)
        XCTAssertEqual(req["keepStages"] as? String, first.stageFiles[0].deletingLastPathComponent().path)
        XCTAssertEqual(try stageObjects(req).count, 2); XCTAssertEqual(try stageObjects(req)[1]["mix"] as? Double, 0.6)
        XCTAssertEqual(heard.values, [12, 22], "the viewer hears stage 1/2 then 2/2")
        let again = try await r.render(source: src, settings: s, region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [11, 22, 0])
        XCTAssertTrue(again.cached); XCTAssertEqual(again.files, first.files); XCTAssertEqual(try requests().count, 1)
        // another Mix = another picture
        var t = s; t.stages[1].mix = 0.3
        let other = try await r.render(source: src, settings: t, region: ImageRegion(x: 0, y: 0, w: 64, h: 64), seeds: [11, 22, 0])
        XCTAssertFalse(other.cached); XCTAssertNotEqual(other.file, first.file)
        // the state the viewer keeps carries every file
        let state = ImagePreviewState.ready(files: other.files, seconds: other.seconds, region: other.region)
        if case .ready(let files, _, _) = state { XCTAssertEqual(files.count, 2) } else { XCTFail() }
    }

    func testAJobNeedsBetweenOneAndFourStagesAndAtLeastOneEnabled() throws {
        let src = try source()
        XCTAssertThrowsError(try q.addImage(url: src, settings: ImageJobSettings(stages: [])))
        var s = chain3(); s.stages.append(ImageStageSettings(model: .hone)); s.stages.append(ImageStageSettings(model: .hone))
        XCTAssertThrowsError(try q.addImage(url: src, settings: s), "the engine takes at most four stages")
        var off = chain3(); for i in off.stages.indices { off.stages[i].enabled = false }
        XCTAssertThrowsError(try q.addImage(url: src, settings: off))
        XCTAssertTrue(q.visibleJobs.isEmpty)
        s.stages.removeLast()
        XCTAssertEqual(try q.addImage(url: src, settings: s).image?.settings.stages.count, 4)
    }

    func testAStageIndexThatIsGoneIsNilNotACrash() {
        // removing a card draws it once more with its old index: every accessor must answer for it
        var s = chain3(); s.stages.removeLast()
        XCTAssertNil(s.stage(at: 2)); XCTAssertNil(s.stage(at: -1)); XCTAssertEqual(s.stage(at: 1)?.model, .seedvr2)
        XCTAssertEqual(ImageStageChain.mixHint(s, at: 2, width: 10, height: 10), "")
        XCTAssertEqual(ImageStageChain.token(s, at: 5), "")
    }

    func testEveryStageHasItsOwnNotInstalledMessage() {
        let inst = InstalledModels(installed: [ModelKey(StoreModels.vosr, .native)])
        let s = ImageJobSettings(stages: [ImageStageSettings(model: .vosr, scale: 4), ImageStageSettings(model: .drct, scale: 2)])
        XCTAssertNil(ImageUIRules.notInstalledMessage(s.stages[0], installed: inst))
        XCTAssertEqual(ImageUIRules.notInstalledMessage(s.stages[1], installed: inst), "Nomos2 DRCT-L is not installed.")
        XCTAssertFalse(ImageUIRules.isInstalled(s, installed: inst), "one missing stage: the preview waits")
        var bypass = s; bypass.stages[1].enabled = false
        XCTAssertTrue(ImageUIRules.isInstalled(bypass, installed: inst), "a bypassed stage needs nothing")
        XCTAssertEqual(ImageStageSettings.added(.drct).scale, 2); XCTAssertEqual(ImageStageSettings.added(.hone).scale, 1)
        XCTAssertEqual(ImageStageSettings.added(.seedvr2).precision, .q8)
        XCTAssertEqual(chain3().modelIds, [StoreModels.vosr, StoreModels.seedvr2(.b7sharp), StoreModels.honeGeneral, StoreModels.honeDenoise])
    }
}
