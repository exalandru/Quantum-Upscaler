# image protocol of qvu-engine (was qiu-engine) (owned by the planner; amended per brief B1e decisions)

`qvu-engine image --serve [--idle-exit SEC]` (default idle exit 900 s). One JSON object per line on stdin; events as JSON lines on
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
```json
{
  "model": "seedvr2" | "drct" | "vosr" | "hone",
  "variant": "3b" | "7b" | "7b_sharp",          // seedvr2 only
  "input": "/abs/source.png",
  "output": "/abs/dest.png",                    // written atomically: "<output>.part" then rename
  "format": "png" | "tiff16" | "jpeg" | "heic" | "jp2",   // tiff16 keeps 16 bits; png/jpeg/heic/jp2 are 8-bit
  "quality": 0.92,                              // jpeg/heic/jp2 only (jp2: 1.0 = lossless)
  "scale": 1 | 2 | 3 | 4,                       // seedvr2 1-4, drct 2 or 4, vosr 1, 2 or 4, hone 1, 2 or 4 (others -> bad_request)
  "seed": 214035,                               // seedvr2 and vosr (required, always concrete: the app draws it); drct and hone ignore it
  "colourFix": true,                            // seedvr2 LAB / vosr wavelet; drct and hone ignore it
  "region": {"x":0,"y":0,"w":512,"h":512},      // optional, in SOURCE pixels: render only this region (preview)
  "tile": {"size": 0},                          // 0 = engine default for the model (hone: must be 0 or absent)
  "hone": {"mode":"auto","noise":0,"details":0,"sharpen":0,"grain":0,"grainSize":1,"recover":0.2},   // hone only, optional
  "weights": { ... }                            // absolute paths chosen by the app; the engine never guesses paths
}
```
`weights` per model (absolute FILE paths, QuantumStore blob URLs, extension-less; never a folder, no sibling manifest is read): seedvr2 `{"dit","vae","textPos","bits","groupSize"}` (bits 4|6|8 and the DiT group size come from the job); drct `{"model"}`; vosr `{"dit","ditArgs","vae","vaeConfig","dino"}` (published layout `dit/dit.safetensors`, `dit/args.json`, `vae/vae.safetensors`, `vae/vae-config.json`, `dino/dino.safetensors`); hone `{"model","wdn"}` (`model` = realesr-general-x4v3 and `wdn` = realesr-general-wdn-x4v3, both `model/model.safetensors`). An absent field -> `bad_request`; a path that does not exist -> `missing_weights` (the store verified the SHA-256 at install).
`tile.size` is in output pixels of the model's tile space (drct: the x4 network output, default 512, overlap 64; vosr: default
2048, overlap 128; seedvr2: default 2048, overlap 128) and must exceed the overlap when non-zero (else `bad_request`).

`hone` (Hone 1.0 as a still image; the same parameters as the video Hone stage's job, camelCase): `mode` `auto` (default: the
estimates of the picture itself) | `relative` (the numbers are added to the estimates) | `manual` (the numbers are used as they are);
`noise`, `details`, `sharpen` in -1...1; `grain` >= 0 (amount); `grainSize` >= 0 (px); `recover` in 0...1 (blend back to the Lanczos
of the input). Absent numbers take the video stage defaults: `recover` 0.2, `grainSize` 1, the others 0. The grain seed is fixed (42), so a run is deterministic. Output: the x4 result as is for
`scale` 4, the same antialiased resize as the video stage for 2 and 1. `scale` 3 -> `bad_request`.
Output size = source size × scale (each side), exactly. Region output = region size × scale. The output keeps the source's
ICC profile (8-bit sources) or is tagged sRGB; 16-bit TIFF keeps 16 bits per channel end to end where the model output allows.

## Events (all carry "id")
```json
{"event":"started","id":"…","width":W,"height":H,"tiles":N}
{"event":"loading","id":"…","what":"dit|vae|model|wdn|dino"}         // only when weights are not warm: seedvr2 vae,dit; drct model; vosr dit,vae,dino; hone model,wdn
{"event":"progress","id":"…","tile":k,"tiles":N,"phase":"encode|dit|decode|model|dino","fraction":0.0-1.0}
{"event":"done","id":"…","output":"/abs/dest.png","width":W,"height":H,"seconds":12.3,"peakGB":9.8,"seed":214035}
{"event":"error","id":"…","message":"human readable","code":"bad_request|missing_weights|out_of_memory|io|internal"}
{"event":"cancelled","id":"…"}
```
On cancel or error no `<output>` and no `.part` file remains.
A hone `done` also carries `"estimates":{"noise":n,"details":d,"sharpen":s}`: the auto values of the WHOLE picture (a preview
region uses them too, so it renders as the same part of the full job).

Phases: seedvr2 `encode|dit|decode`; drct `model`; vosr `encode|dino|dit|decode`; hone `model`. `tile` is the 1-based output tile.
A hone request's tiles are the network's 320 px source tiles (`started.tiles` = their count, one per tile of the picture's grid).
A drct x2 request is planned and run in x4 space, then box-downscaled; `started.tiles` counts those x4 tiles.

## Conversion (`qvu-engine convert drct <official .safetensors> <out folder>` | `convert vosr <official folder> <out folder>`)
Writes `<out>.part`, renames on success. stdout JSON lines: `{"event":"convert","fraction":0.0-1.0}`, final
`{"event":"converted","files":[{"path","bytes","sha256"}…]}`, errors `{"event":"error","message":"…"}` (exit 1; usage error exit 2).
The output is fp16, tensor keys unchanged, written by a deterministic safetensors writer (two runs are byte-identical).

## Residency
Warm weights stay loaded between requests for the same model+variant (drct/vosr: the same files; hone: the same two files and the same
DNI weight, since the blend is made at load: a picture whose estimated noise gives another DNI weight reloads the network); a request for another model unloads the previous one
first (one model resident at a time). `unload` and idle timeout release everything.
