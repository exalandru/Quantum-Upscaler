# image protocol of qu-engine (was qiu-engine) (owned by the planner; amended per brief B1e decisions)

`qu-engine image --serve [--idle-exit SEC]` (default idle exit 900 s). One JSON object per line on stdin; events as JSON lines on
stdout (stdout carries ONLY protocol lines; logs go to stderr). Exactly one terminal event (`done` | `error` | `cancelled`)
per `run` request. Requests run one at a time in arrival order.

## Lifetime
- On start: `{"event":"ready","pid":N,"version":"<engine version>"}`.
- Ends on `{"cmd":"quit"}` (after the current tile), stdin EOF, parent process gone (`getppid()` changed), or idle timeout
  with nothing queued or running. Exit code 0 in all these cases.

## Commands
```json
{"cmd":"run","id":"<job id>","request":{ ...Request... }}
{"cmd":"cancel","id":"<job id>"}      // cancels that request: queued -> answered "cancelled" at once; running -> stops between tiles
{"cmd":"unload"}                      // drop warm weights now (answered {"event":"unloaded"})
{"cmd":"quit"}
```

## Request
One request = one source picture through a chain of 1…4 stages (models). The request format has no single-model shape.
```json
{
  "input": "/abs/source.png",
  "output": "/abs/dest.png",                    // written atomically: "<output>.part" then rename
  "format": "png" | "tiff16" | "jpeg" | "heic" | "jp2",   // tiff16 keeps 16 bits; png/jpeg/heic/jp2 are 8-bit
  "quality": 0.92,                              // jpeg/heic/jp2 only (jp2: 1.0 = lossless)
  "region": {"x":0,"y":0,"w":512,"h":512},      // optional, in SOURCE pixels: render only this region (preview); stage 1 only
  "keepStages": "/abs/dir",                     // optional: write stage-<k>.tif (16-bit TIFF) for k = 1 … n-1
  "stages": [
    {"model": "vosr", "scale": 4, "seed": 1, "colourFix": true, "tile": {"size": 0}, "weights": { ... }},
    {"model": "seedvr2", "variant": "3b", "scale": 1, "seed": 2, "colourFix": true, "weights": { ... }, "mix": 0.6}
  ]
}
```
Each stage object (1 … 4 of them, else `bad_request`):
```json
{
  "model": "seedvr2" | "drct" | "vosr" | "hone",
  "variant": "3b" | "7b" | "7b_sharp",          // seedvr2 only
  "scale": 1 | 2 | 3 | 4,                       // seedvr2 1-4, drct 2 or 4, vosr 1, 2 or 4, hone 1, 2 or 4 (others -> bad_request)
  "seed": 214035,                               // seedvr2 and vosr (required, always concrete: the app draws it); drct and hone ignore it
  "colourFix": true,                            // seedvr2 LAB / vosr wavelet; drct and hone ignore it
  "tile": {"size": 0},                          // 0 = engine default for the model (hone: must be 0 or absent)
  "hone": {"mode":"auto","noise":0,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2},   // hone only, optional
  "weights": { ... },                           // absolute paths chosen by the app; the engine never guesses paths
  "mix": 1.0                                    // 0...1, default 1; absent or 1 on stage 1 (else bad_request)
}
```
A validation failure inside a stage names it: `stages[2]: scale 3 is not supported by drct (2, 4)`.
`weights` per model (absolute FILE paths, QuantumStore blob URLs, extension-less; never a folder, no sibling manifest is read): seedvr2 `{"dit","vae","textPos","bits","groupSize"}` (bits 4|6|8 and the DiT group size come from the job); drct `{"model"}`; vosr `{"dit","ditArgs","vae","vaeConfig","dino"}` (published layout `dit/dit.safetensors`, `dit/args.json`, `vae/vae.safetensors`, `vae/vae-config.json`, `dino/dino.safetensors`); hone `{"model","wdn"}` (`model` = realesr-general-x4v3 and `wdn` = realesr-general-wdn-x4v3, both `model/model.safetensors`). An absent field -> `bad_request`; a path that does not exist -> `missing_weights` (the store verified the SHA-256 at install).
`tile.size` is in output pixels of the model's tile space (drct: the x4 network output, default 512, overlap 64; vosr: default
2048, overlap 128; seedvr2: default 2048, overlap 128) and must exceed the overlap when non-zero (else `bad_request`).

`hone` (Hone 1.0 as a still image; the same parameters as the video Hone stage's job, camelCase): `mode` `auto` (default: the
estimates of the picture itself) | `relative` (the numbers are added to the estimates) | `manual` (the numbers are used as they are);
`noise`, `details`, `sharpen` in -1...1; `grain` >= 0 (amount); `grainSize` >= 0 (px); `recover` in 0...1 (blend back to the Lanczos
of the input). Absent numbers take the video stage defaults: `recover` 0.2, `grainSize` 1, the others 0. The grain seed is fixed (42), so a run is deterministic. Output: the x4 result as is for
`scale` 4, the same antialiased resize as the video stage for 2 and 1. `scale` 3 -> `bad_request`.
Output size = source (or region) size × the product of the stages' scales (each side), exactly. The output keeps the source's
ICC profile (8-bit sources) or is tagged sRGB; 16-bit TIFF keeps 16 bits per channel end to end where the model output allows.

## Events (all carry "id")
```json
{"event":"started","id":"…","stages":n,"width":W,"height":H,"tiles":N,"stageTiles":[n1,…]}   // width/height = FINAL size; tiles = sum of stageTiles
{"event":"loading","id":"…","stage":k,"what":"dit|vae|model|wdn|dino"}         // only when weights are not warm: seedvr2 vae,dit; drct model; vosr dit,vae,dino; hone model,wdn
{"event":"progress","id":"…","stage":k,"tile":t,"tiles":N,"phase":"encode|dit|decode|model|dino","fraction":0.0-1.0}
{"event":"done","id":"…","output":"/abs/dest.png","width":W,"height":H,"seconds":12.3,"peakGB":9.8,"seeds":[214035,null],"stageOutputs":["/abs/dir/stage-1.tif"],"estimates":{…}}
{"event":"error","id":"…","message":"human readable","code":"bad_request|missing_weights|out_of_memory|io|internal"}
{"event":"cancelled","id":"…"}
```
`stage` is 1-based; `tile`, `tiles`, `phase` and `fraction` of a `progress` event are per stage (`tiles` = that stage's tile count,
`stageTiles[k-1]` of `started`). `loading` is emitted at the start of the stage that needs it. `seeds` has one entry per stage: the
seed of seedvr2 / vosr stages, `null` for drct and hone (replaces the former `seed`). `stageOutputs` (only with `keepStages`) lists the
`stage-<k>.tif` paths, k = 1 … n-1. When a stage is hone, `done` carries `"estimates":{"noise":n,"details":d,"sharpen":s}` (the first hone stage's) and
`"stageEstimates":[{…}|null, …]` (one entry per stage): the auto values of that stage's WHOLE input picture (a preview region uses them too,
so it renders as the same part of the full job).
On cancel or error no `<output>` and no `.part` file remains, no intermediate is left behind, and the `stage-<k>.tif` files already written by that run are removed.

Phases: seedvr2 `encode|dit|decode`; drct `model`; vosr `encode|dino|dit|decode`; hone `model`. `tile` is the 1-based output tile.
A hone request's tiles are the network's 320 px source tiles (`started.tiles` = their count, one per tile of the picture's grid).
A drct x2 request is planned and run in x4 space, then box-downscaled; `started.tiles` counts those x4 tiles.

## Conversion (`qu-engine convert drct <official .safetensors> <out folder>` | `convert vosr <official folder> <out folder>`)
Writes `<out>.part`, renames on success. stdout JSON lines: `{"event":"convert","fraction":0.0-1.0}`, final
`{"event":"converted","files":[{"path","bytes","sha256"}…]}`, errors `{"event":"error","message":"…"}` (exit 1; usage error exit 2).
The output is fp16, tensor keys unchanged, written by a deterministic safetensors writer (two runs are byte-identical).

## Residency
Warm weights stay loaded between requests for the same model+variant (drct/vosr: the same files; hone: the same two files and the same
DNI weight, since the blend is made at load: a picture whose estimated noise gives another DNI weight reloads the network); a request for another model unloads the previous one
first (one model resident at a time). `unload` and idle timeout release everything.

## Stages and Mix
- Stage k reads stage k−1's output (stage 1 reads `input`, cropped to `region` when given; later stages take the whole previous output).
  Between stages the picture is kept in memory as 16-bit RGB; nothing but the optional `keepStages` files touches the disk.
- Mix (stage k ≥ 2 with `mix` < 1): `out_k = mix · stage_k + (1 − mix) · resize(out_{k−1} → stage_k size)` on the encoded RGB values
  (0…1 floats). `resize` is the video Hone stage's antialiased resize (`HoneFrame.resizeToTarget`); equal size = no resize. `mix` 1 = the
  stage's output only, `mix` 0 = the resized previous output (the stage still runs). `out_k` is what stage k+1 reads and what `stage-<k>.tif` holds.
- `keepStages`: the directory is created when missing; `stage-<k>.tif` is a 16-bit TIFF in the source's colour space, written when out_k
  exists (k = 1 … n−1). The final picture is `out_n`, written to `output` as for any request (format, quality, ICC, atomic `.part` rename).
- Output size = source (or region) × product of the scales, exactly. One model is resident: a stage on another model unloads the previous one first.

## Examples
```json
{"cmd":"run","id":"j1","request":{"input":"/a/in.png","output":"/a/out.png","format":"png",
  "stages":[{"model":"drct","scale":4,"weights":{"model":"/s/drct"}},
            {"model":"hone","scale":1,"weights":{"model":"/s/h1","wdn":"/s/h2"},"mix":0.5}]}}
```
events: `started {stages:2,…}`, `loading {stage:1,what:"model"}`, `progress {stage:1,…}`, `loading {stage:2,what:"model"}` + `wdn`, `progress {stage:2,…}`, `done {seeds:[null,null],estimates:{…}}`.
