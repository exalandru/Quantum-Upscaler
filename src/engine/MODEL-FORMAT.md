# Upscaler model format (engine view)

Models are installed, stored and verified by QuantumStore, the model store shared with other Quantum apps. The app resolves
every model file to a blob and passes the paths to the engine in the stage job. The engine:

- never reads a manifest or any file next to a weight file;
- never depends on a file name: a store blob is `blobs/sha256/<2>/<64>` with no extension, and safetensors files are opened by
  content (`SeedVR2MLX/SafetensorsIO.swift`, `loadSafetensors`);
- takes the DiT quantisation from the job: `bits` (4, 6 or 8) and `group_size` (64). The app takes both from the model's
  published manifest (`quantization`) and checks the bits against the precision it asks for.

## Job parameters (SeedVR2)

| Param | Meaning |
|---|---|
| `precision` | `q8`, `q6` or `q4` (the store variant, informational) |
| `bits` | DiT bits per weight: 4, 6 or 8 |
| `group_size` | MLX affine group size of the DiT weights (64) |
| `dit`, `vae`, `text_pos` | file paths (DiT and VAE from the store, `text_pos` bundled with the app) |

Before a run, the engine checks that every DiT block Linear is quantised with `bits` and `group_size`, and refuses the job
otherwise. The weights are read as stored, so a mismatch would compute the wrong result.

## Quantised DiT (`dit.safetensors`)

- Every block Linear weight (`blocks.*.attn.proj_qkv.*`, `blocks.*.attn.proj_out.*`, `blocks.*.mlp.*` `.weight`) is MLX affine
  quantised with `bits` and `group_size`: `<name>.weight` U32 packed `[out, in·bits/32]`, `<name>.scales` and `<name>.biases`
  BF16 `[out, in/group_size]`. Every other tensor is BF16 (the DiT runs in bf16; fp16 overflows in this network).
- The loader reads the bits and group size from the packed and scale shapes (`in·32 / packed columns`, `in / scale columns`).
- Keys: the checkpoint's own (numz / PyTorch naming). A checkpoint whose key set differs from the model's table (1128 keys for
  7B, 635 for 3B; `ditExpectedKeys`) is refused by the converter.
- Converted from the numz fp16 checkpoints (`numz/SeedVR2_comfyUI`, Apache-2.0) by `qu-engine convert`. Conversion is
  deterministic: tensors sorted by name, sorted JSON header, 8-byte aligned. Written to `<out>.partial/` and renamed when
  complete; streamed, about one tensor of RAM.

Sizes: 3B q8 3.66 GB, q6 2.83 GB; 7B / 7B sharp q8 8.84 GB, q6 6.80 GB.

## Hone

Two fp16 safetensors files in the upstream key names (conv weights in MLX layout `[out, 3, 3, in]`): `realesr-general-x4v3`
(job param `weights`) and its denoise twin `realesr-general-wdn-x4v3` (`weights_wdn`, read only below DNI weight 0.999).
Real-ESRGAN general x4v3, BSD-3-Clause (Xintao Wang).

## Anime upscalers (`tools/anime_convert.py`)

One safetensors file per checkpoint, `model/model.safetensors` (job param `weights` / request `weights.model`), fp16, written by
`tools/anime_convert.py <model> --src <checkpoint>` after it verifies the source's sha256. Header metadata records the source file, its
sha256 and URL, the licence, the attribution line, the family and the state-dict key used (`params_ema` if present). Conv weights are in
MLX layout `[out, kh, kw, in]` (ConvTranspose weights, torch `[in, out, kh, kw]`, too); the engine reads the shape of the net from the tensors.
Next to it `CONVERT.json` holds the same facts and the sha256 / size of the output (the engine never reads it).

| Family | Keys | Notes |
|---|---|---|
| `compact` | `body.<n>.weight/bias` (convs at even n), `body.<2k+1>.weight` PReLU slopes | `numConv`, `numFeat`, `scale` from the tensors; the same layout as Hone's files |
| `rrdb` | `conv_first`, `body.<i>.rdb<j>.conv<k>`, `conv_body`, `conv_up1`, `conv_up2`, `conv_hr`, `conv_last` | BasicSR names; the old ESRGAN layout (`model.N...`, 4xHFA2k and other community files) is remapped by the converter; block count from the tensors |
| `cugan` | `unet1.*`, `unet2.*`, `conv_final` (4x only), torch names | 60 tensors (2x, 3x), 62 (4x) |


## Photo upscalers (`tools/photo_convert.py`)

One safetensors file per checkpoint, `<model>/model.safetensors` (request `weights.model`), fp16, written by `tools/photo_convert.py <model> --src <checkpoint>`
after it verifies the source's sha256 and tensor count. Tensor names and layouts are the upstream ones (convolutions `[out, in, kh, kw]`; the engine
transposes at load), so a DRCT-L file converted from `4xRealWebPhoto_v4_drct-l.pth` loads exactly where `drct-l-4x-nomos2` does. The reference buffers
(relative position indices, shift masks) are stored and compared with the reference construction at load; a difference is refused. Header metadata and
`CONVERT.json` record the source file, sha256, URL, licence and its URL, the attribution line, the revision and the sha256 / size of the output.

| Model (folder) | Family | Tensors | Source licence |
|---|---|---|---|
| `drct-l-realwebphoto-v4` | DRCT (request `model: "drct"`) | 1000 | CC-BY-4.0 |
| `dat2-realwebphoto-v4` | `dat` | 2008 | CC-BY-4.0 |
| `hat-l-nomos8k-otf` | `hat` | 1710 | CC-BY-4.0 |
| `swinir-l-real-gan-x4` | `swinir` | 859 | Apache-2.0 |
