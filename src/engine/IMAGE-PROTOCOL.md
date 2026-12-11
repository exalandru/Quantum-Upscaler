# Image protocol of qu-engine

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
  "model": "seedvr2" | "drct" | "vosr" | "hone" | "anime" | "photo",
  "variant": "3b" | "7b" | "7b_sharp",          // seedvr2 only
  "scale": 1 | 2 | 3 | 4,                       // seedvr2 1-4, drct 2 or 4, vosr 1, 2 or 4, hone 1, 2 or 4, anime 1, 2, 3 or 4, photo 2 or 4 (others -> bad_request)
  "seed": 214035,                               // seedvr2 and vosr (required, always concrete: the app draws it); drct and hone ignore it
  "colourFix": true,                            // seedvr2 LAB / vosr wavelet; drct and hone ignore it
  "tile": {"size": 0},                          // 0 = engine default for the model (hone: must be 0 or absent)
  "anime": {"family":"compact","netScale":4,"act":"relu","tileMode":2},   // anime only, required (see below)
  "photo": {"family":"dat","netScale":4},      // photo only, required (see below)
  "hone": {"net":"compact","mode":"auto","noise":0,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2},   // hone only, optional
  "weights": { ... },                           // absolute paths chosen by the app; the engine never guesses paths
  "mix": 1.0                                    // 0...1, default 1; absent or 1 on stage 1 (else bad_request)
}
```
A validation failure inside a stage names it: `stages[2]: scale 3 is not supported by drct (2, 4)`.
`weights` per model (absolute FILE paths, QuantumStore blob URLs, extension-less; never a folder, no sibling manifest is read): seedvr2 `{"dit","vae","textPos","bits","groupSize"}` (bits 4|6|8 and the DiT group size come from the job); drct `{"model"}`; vosr `{"dit","ditArgs","vae","vaeConfig","dino"}` (published layout `dit/dit.safetensors`, `dit/args.json`, `vae/vae.safetensors`, `vae/vae-config.json`, `dino/dino.safetensors`); hone `{"model","wdn"}` (`model` = realesr-general-x4v3 and `wdn` = realesr-general-wdn-x4v3, both `model/model.safetensors`; with `hone.net` `drct` only `{"model"}`, a DRCT-L file); anime `{"model"}` (one checkpoint converted by `tools/anime_convert.py`, `model/model.safetensors`); photo `{"model"}` (one checkpoint converted by `tools/photo_convert.py`, `model/model.safetensors`). An absent field -> `bad_request`; a path that does not exist -> `missing_weights` (the store verified the SHA-256 at install).
`tile.size` is in output pixels of the model's tile space (drct: the x4 network output, default 512, overlap 64; vosr: default
2048, overlap 128; seedvr2: default 2048, overlap 128) and must exceed the overlap when non-zero (else `bad_request`).

`hone` (Hone 1.0 as a still image; the same parameters as the video Hone stage's job, camelCase): `mode` `auto` (default: the
estimates of the picture itself) | `relative` (the numbers are added to the estimates) | `manual` (the numbers are used as they are);
`noise`, `details`, `sharpen` in -1...1; `grain` >= 0 (amount); `grainSize` >= 0 (px); `recover` in 0...1 (blend back to the Lanczos
of the input). Absent numbers take the video stage defaults: `recover` 0.2, `grainSize` 1, the others 0. The grain seed is fixed (42), so a run is deterministic. Output: the x4 result as is for
`scale` 4, the same antialiased resize as the video stage for 2 and 1. `scale` 3 -> `bad_request`.

`hone.net` chooses the network of Hone's super-resolution step: `compact` (default; absent = `compact`, byte-identical to Hone before the field existed)
is the realesr-general x4v3 pair (`weights.model` + `weights.wdn`, 320 px tiles, the Noise value drives the DNI blend); `drct` runs a DRCT-L
checkpoint (`weights.model` only) over the picture with the DRCT runner's tile plan (x4 space 512 px, overlap 64) and fp16 compute, and the rest of
the chain (details, sharpen, recover, grain, exact-size finish) is the same code. The app's "Fine" is DRCT-L RealWebPhoto v4 and its "Clean source" DRCT-L
Nomos2: two weight files, one net. **Noise is ignored with `drct`** (there is no DNI blend of two DRCT checkpoints: a 50 % weight mix of the
Nomos2 and RealWebPhoto files is garbage): the request is accepted and `done.estimates` carries `"noiseIgnored": 1` besides `noise`, `details`, `sharpen`.
`started.tiles` is the DRCT plan's tile count with `drct`; `loading` names `model` only.
Output size = source (or region) size × the product of the stages' scales (each side), exactly. The output keeps the source's
ICC profile (8-bit sources) or is tagged sRGB; 16-bit TIFF keeps 16 bits per channel end to end where the model output allows.

## Events (all carry "id")
```json
{"event":"started","id":"…","stages":n,"width":W,"height":H,"tiles":N,"stageTiles":[n1,…]}   // width/height = FINAL size; tiles = sum of stageTiles
{"event":"loading","id":"…","stage":k,"what":"dit|vae|model|wdn|dino"}         // only when weights are not warm: seedvr2 vae,dit; drct model; vosr dit,vae,dino; hone model,wdn (`model` only with `hone.net` `drct`); anime model; photo model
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

Phases: seedvr2 `encode|dit|decode`; drct `model`; vosr `encode|dino|dit|decode`; hone `model`; anime `model`; photo `model`. `tile` is the 1-based output tile.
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

## `photo` (the photo transformer upscalers)

`model: "photo"` runs one converted checkpoint (`weights.model`) of a photo transformer family: `dat` (DAT-2 4xRealWebPhoto v4), `hat` (HAT-L
4xNomos8kHAT-L otf), `swinir` (SwinIR-L real-world GAN x4). Required object `photo`: `family` and `netScale` (4 for every family; a checkpoint of
another architecture fails at load, before any tile runs). `scale` is 2 or 4: x4 is the network's result clamped to 0...1, x2 its exact 2 x 2 area
average (as drct). No post filters, estimates or seed; `tile.size` must be 0 or absent: each family tiles as its reference implementation does
(fp16 compute, one resident model):

| Family | Reference tiling reproduced | `started.tiles` |
|---|---|---|
| `dat` | `DATModel.test` with `use_chop`: `h // 200 + 1` by `w // 200 + 1` partitions, mirrored padding to a multiple of the partition count, 16 px shave on the shared sides, no blending | the partition count |
| `hat` | `HATModel.tile_process` with the reference's example tile 256 / pad 32 on the picture padded (reflect) to a multiple of 16; centres copied, no blending | the tile count |
| `swinir` | `main_test_swinir.py`: mirrored padding up to the next multiple of 8 (a whole window more when already a multiple), then the whole picture, or, when the padded picture exceeds 256 px on a side and both sides exceed 40 px, `--tile 256 --tile_overlap 32` windows whose overlaps are averaged | the tile count (1 for the whole picture) |

The tiling is the reference's, not the DRCT runner's context-and-blend plan: on a picture larger than a tile the reference's own output differs from
its whole-picture output (halo and zero-padding effects, up to 27 % of the output range on the DAT golden), and the runner reproduces the reference's tiled
output. The DRCT-L RealWebPhoto checkpoint needs no `photo` family: it is `model: "drct"` with its own `weights.model` (same 1000 tensors as Nomos2).
Real-ESRGAN x4plus is `model: "anime"`, family `rrdb`, `netScale` 4.

## `anime` (the dedicated anime / illustration upscalers)

`model: "anime"` runs one converted checkpoint (`weights.model`) of the families below. The model picker offers each checkpoint as its own
card; they are not a Hone setting. Required object `anime`:

| Field | Meaning |
|---|---|
| `family` | `compact` (SRVGGNetCompact: realesr-animevideov3, 2xHFA2kCompact, AnimeJaNai ...), `rrdb` (RRDBNet: RealESRGAN_x4plus(_anime_6B), 4xHFA2k, AnimeSharp ...), `cugan` (Real-CUGAN UpCunet) |
| `netScale` | the checkpoint's own scale: 2 or 4 (`compact`), 4 (`rrdb`), 2, 3 or 4 (`cugan`). The loaded weights are checked against it (a mismatch is an error before any tile runs) |
| `act` | optional, `compact` only: `relu` or `leakyrelu` for a net whose weights carry no PReLU slopes (absent = read from the weights) |
| `tileMode` | optional, `cugan` only: the official `tile_mode` (0 whole picture, 1 long side halved, N >= 2 about N tiles per side); absent = automatic (288 px tiles) |

`scale` (1, 2, 3 or 4) is the OUTPUT factor: the net's passes run until the picture is at least that large (a x2 net asked for x4 runs twice), then
the stage's antialiased bicubic resize brings it to exactly source x scale (a x4 net asked for x2 or x1 is resized down; a x2 net asked for
x3 is resized from x4). There are no post filters, grain, estimates or seed; `tile.size` must be 0 or absent. `started.tiles` is the number of
tiles of ONE pass (`compact`: 320 px cores, `rrdb`: 192 px cores, `cugan`: the official tile plan); progress counts the tiles of all passes.
Weights are fp16 at rest and run in fp16. Tiling is the official one of each family: `compact` and `rrdb` use windows clipped to the
picture with a 32 / 24 px halo (RealESRGANer.tile_process), `cugan` the official tiled mode (cache_mode 0, alpha 1) whose squeeze-excitation
means are the mean of the per-tile means. Real-CUGAN "pro" checkpoints are not supported.

The video stage is the stage job `{"stage": "anime", "input", "output", "params": {...}}` with params `family`, `weights` (the file),
`scale` (target `"WxH"`, default `"3840x2160"`, as the Hone stage), `act`, `tile_mode`; it writes the ProRes 4444 stage file like Hone (without
estimates, post filters, grain or stabiliser) and reports the usual `progress` (`enhance` frames, `encode`), `memory` and `done`
(with `"family"`) events.
