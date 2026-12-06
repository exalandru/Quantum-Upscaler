#!/usr/bin/env python3
"""Step K0: deterministic golden capture of the diffusers Kandinsky 6.0 VSR 2.0 reference.

Pinned reference (asserted at start-up):
  diffusers  12d5c7a53a7c7673c07f834d7f4149973fe94455  (Kandinsky6SRPipeline)
  weights    8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4  ($QUANTUM_DEV_DATA/QVU/spike-kandinsky/model)

Runs on CPU in float32 with a fixed thread count and deterministic algorithms, hooks the pipeline from the outside
(no diffusers file is edited) and writes safetensors per case to <out>/<case>/ (+ meta.json, manifest.json).

Regenerate (one process per case, peak memory is per case):
  PY=$QUANTUM_DEV_DATA/QVU/spike-kandinsky/.venv/bin/python
  for c in x2_17f x4_9f x2.25_9f; do
    $PY tools/goldens/kandinsky6_capture.py --case $c --out $QUANTUM_DEV_DATA/QVU/goldens/kandinsky6
  done
Determinism witness:
  $PY tools/goldens/kandinsky6_capture.py --compare DIR_A DIR_B        # bit-exact comparison of every tensor
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

DIFFUSERS_COMMIT = "12d5c7a53a7c7673c07f834d7f4149973fe94455"
WEIGHTS_REVISION = "8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4"
MODEL_DIR = Path("$QUANTUM_DEV_DATA/QVU/spike-kandinsky/model")
REVISION_FILE = Path("$QUANTUM_DEV_DATA/QVU/spike-kandinsky/REVISION")
CLIP = Path("$QUANTUM_DEV_DATA/QVU/spike-ltx/clips/2026-10-30_18-49-51_Lumina.mov")
THREADS = 16
SEED = 20261204
LQ_NOISE_SCALE = 0.7
MIN_OVERLAP = 0.2
STEPS = 2

# crop = (y0, x0, h, w) in the 854x480 source frame (centred); the clip is 854 wide x 480 high.
CASES = {
    # tile at scale 2 = 256x384 input px. 256x480 crop -> 2 tiles at left = 0, 96
    "x2_21f": dict(frames=21, scale=2, crop=(112, 187, 256, 480)),  # 6 latent frames: crosses the 16-frame segment boundary
    # tile at scale 4 = 128x192 input px -> exactly 1 tile
    "x4_9f": dict(frames=9, scale=4, crop=(176, 331, 128, 192)),
    # 1.125x bilinear pre-upscale: 224x336 -> round(252/16)*16 x round(378/16)*16 = 256x384 -> 1 tile of the 2x path
    "x2.25_9f": dict(frames=9, scale=2.25, crop=(128, 259, 224, 336)),
}

STAGE = ["init"]
RSS_LIMIT = 72 * 2**30
SWAP_LIMIT = 2 * 2**30


def swap_used() -> int:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    # "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"
    parts = out.split()
    used = parts[parts.index("used") + 2]
    mult = {"K": 2**10, "M": 2**20, "G": 2**30}[used[-1]]
    return int(float(used[:-1]) * mult)


class Watchdog(threading.Thread):
    """Stops THIS process if its RSS exceeds 48 GiB or swap grows by more than 4 GiB."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process()
        self.swap0 = swap_used()
        self.peak = 0
        self.peak_swap_growth = 0

    def run(self):
        while True:
            rss = self.proc.memory_info().rss
            growth = swap_used() - self.swap0
            if rss > self.peak + 2 * 2**30:
                print(f"  [mem] rss={rss/2**30:.1f}GiB stage={STAGE[0]}", flush=True)
            self.peak = max(self.peak, rss)
            self.peak_swap_growth = max(self.peak_swap_growth, growth)
            if rss > RSS_LIMIT or growth > SWAP_LIMIT:
                print(f"WATCHDOG STOP rss={rss/2**30:.1f}GiB swap_growth={growth/2**30:.2f}GiB", flush=True)
                os._exit(97)
            time.sleep(0.5)


def relieve_malloc():
    """Memory-only: ask macOS malloc to return freed pages (RSS accounting); no effect on values."""
    try:
        import ctypes
        ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief(None, 0)
    except Exception:
        pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_pins():
    import importlib.metadata as md

    d = json.loads(md.distribution("diffusers").read_text("direct_url.json"))
    commit = d["vcs_info"]["commit_id"]
    assert commit == DIFFUSERS_COMMIT, f"diffusers commit {commit} != {DIFFUSERS_COMMIT}"
    rev = REVISION_FILE.read_text().split()[-1]
    assert rev == WEIGHTS_REVISION, f"weights revision {rev} != {WEIGHTS_REVISION}"
    assert MODEL_DIR.is_dir()


def load_frames(n: int, crop) -> np.ndarray:
    y0, x0, h, w = crop
    cmd = ["ffmpeg", "-v", "error", "-i", str(CLIP), "-frames:v", str(n), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    full = np.frombuffer(raw, np.uint8).reshape(n, 480, 854, 3)
    return np.ascontiguousarray(full[:, y0 : y0 + h, x0 : x0 + w])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def run_case(name: str, out_root: Path, conv_chunk=None, segment_frames=None):
    import torch
    from safetensors.torch import save_file

    assert_pins()
    wd = Watchdog()
    wd.start()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    cfg = CASES[name]
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import diffusers
    from diffusers import Kandinsky6SRPipeline
    from diffusers.models.transformers import transformer_kandinsky6_sr as tmod
    from diffusers.pipelines.kandinsky6 import pipeline_kandinsky6_sr as pmod
    from PIL import Image

    def cpu(t):
        return t.detach().to("cpu").contiguous().clone()

    def save(fname, tensors, meta=None):
        tensors = {k: (v.contiguous() if isinstance(v, torch.Tensor) else torch.as_tensor(v)) for k, v in tensors.items()}
        save_file(tensors, str(out / fname), metadata={k: str(v) for k, v in (meta or {}).items()})
        log(f"wrote {fname} ({(out / fname).stat().st_size / 2**20:.0f} MiB, {len(tensors)} tensors)")

    if conv_chunk is not None:
        from diffusers.models.autoencoders import autoencoder_kandinsky6_sr as vmod
        vmod.CONV_CHUNK_ELEMENTS = conv_chunk
        log(f"CONV_CHUNK_ELEMENTS overridden to {conv_chunk}")
    if segment_frames is not None:
        from diffusers.models.autoencoders import autoencoder_kandinsky6_sr as vmod
        vmod.SEGMENT_FRAMES = segment_frames
        log(f"SEGMENT_FRAMES overridden to {segment_frames}")
    log(f"loading pipeline fp32 (diffusers {diffusers.__version__}, torch {torch.__version__})")
    pipe = Kandinsky6SRPipeline.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    for m in (pipe.transformer, pipe.vae, pipe.latent_upscaler):
        m.eval()
    tcfg = pipe.transformer.config
    log(f"loaded in {time.time()-t0:.0f}s  rss={wd.proc.memory_info().rss/2**30:.1f}GiB")

    # ------------------------------------------------------------------ input
    frames = load_frames(cfg["frames"], cfg["crop"])
    save("input_frames.safetensors", {"frames_u8": torch.from_numpy(frames)},
         {"layout": "F,H,W,3 uint8 RGB, first frames of the clip, ffmpeg rgb24, cropped", "crop_y0_x0_h_w": cfg["crop"]})
    pil = [Image.fromarray(f) for f in frames]

    # ------------------------------------------------------------------ state shared by hooks
    class S:
        stage_tensors = {}   # accumulated, flushed per file
        dit_call = -1        # transformer call counter
        tiles_per_call = 1   # tiles_batch_size = 1
        layer = -1
        calls = {}
        blk = {}
        rec = {"upscaler_in": [], "upscaler_out": [], "noise": [], "dec_in": [], "dec_raw": [], "dec_out": [],
               "sch_sample": [], "sch_out": [], "sch_prev": [], "sch_t": [], "dit_in": [], "dit_out": []}
        mask_mismatch = []
        n_tiles = None
        capture_tile = 0

    R = S.rec

    # preprocess / postprocess
    vp = pipe.video_processor
    orig_pre = vp.preprocess_video
    def pre(video, *a, **k):
        o = orig_pre(video, *a, **k)
        S.stage_tensors["preprocess.video"] = cpu(o)
        return o
    vp.preprocess_video = pre
    orig_post = vp.postprocess_video
    def post(video, *a, **k):
        S.stage_tensors["blend.video_final_pre_postprocess"] = cpu(video)
        o = orig_post(video, *a, **k)
        return o
    vp.postprocess_video = post

    # K-VAE encode
    orig_enc_video = pipe.encode_video
    def enc_video(video):
        STAGE[0] = "encode"
        S.stage_tensors["encode.in_video_scaled_prescaled"] = cpu(video)  # video after the (optional) 1.125x prescale
        lat = orig_enc_video(video)
        S.stage_tensors["encode.latents_scaled"] = cpu(lat)
        # memory-only: the encoder is not needed again (the 2.25x/pre-upscale path encodes the whole clip once)
        pipe.vae.encoder = torch.nn.Module()
        gc.collect()
        return lat
    pipe.encode_video = enc_video
    orig_vae_encode = pipe.vae.encode
    def vae_encode(x, return_dict=True):
        S.stage_tensors["encode.vae_in"] = cpu(x)  # after (v+1)*127.5/128-1
        res = orig_vae_encode(x, return_dict=False)
        post_ = res[0]
        S.stage_tensors["encode.moments"] = cpu(post_.parameters)
        S.stage_tensors["encode.mode"] = cpu(post_.mode())
        return res if not return_dict else orig_vae_encode(x, return_dict=True)
    pipe.vae.encode = vae_encode

    # latent upscaler
    def up_hook(mod, args, kwargs, output):
        STAGE[0] = "upscaler"
        lat = args[0] if args else kwargs["latents"]
        R["upscaler_in"].append(cpu(lat))
        R["upscaler_out"].append(cpu(output[0]))
        S.stage_tensors["upscaler.scale"] = torch.tensor([kwargs.get("scale", args[1] if len(args) > 1 else -1)])
    pipe.latent_upscaler.register_forward_hook(up_hook, with_kwargs=True)

    # tile grid
    orig_tp = pmod._tile_positions
    tp_calls = []
    def tile_positions(length, tile, min_overlap, snap):
        r = orig_tp(length, tile, min_overlap, snap)
        tp_calls.append((length, tile, min_overlap, snap, r))
        return r
    pmod._tile_positions = tile_positions
    orig_hann = pmod._hann_window_2d
    def hann(h, w, device):
        o = orig_hann(h, w, device)
        S.stage_tensors["blend.hann_window"] = cpu(o)
        return o
    pmod._hann_window_2d = hann

    # noise
    orig_randn = pmod.randn_tensor
    def randn(shape, generator=None, device=None, dtype=None, layout=None):
        o = orig_randn(shape, generator=generator, device=device, dtype=dtype)
        R["noise"].append(cpu(o))
        return o
    pmod.randn_tensor = randn

    # scheduler
    sch = pipe.scheduler
    orig_set = sch.set_timesteps
    def set_ts(*a, **k):
        r = orig_set(*a, **k)
        S.stage_tensors["scheduler.timesteps"] = cpu(sch.timesteps)
        S.stage_tensors["scheduler.sigmas"] = cpu(sch.sigmas)
        S.stage_tensors["scheduler.raw_timesteps"] = cpu(sch._piflow_raw_timesteps)
        S.stage_tensors["scheduler.segments"] = torch.tensor(sch._piflow_segments, dtype=torch.float64)
        return r
    sch.set_timesteps = set_ts
    orig_step = sch.step
    def step(model_output, timestep, sample, return_dict=True):
        r = orig_step(model_output, timestep, sample, return_dict=return_dict)
        R["sch_sample"].append(cpu(sample)); R["sch_out"].append(cpu(model_output))
        R["sch_prev"].append(cpu(r[0] if not return_dict else r.prev_sample)); R["sch_t"].append(cpu(torch.as_tensor(timestep)))
        return r
    sch.step = step

    # K-VAE decode
    orig_dec_latents = pipe.decode_latents
    orig_vae_decode = pipe.vae.decode
    def vae_decode(z, return_dict=True):
        R["dec_in"].append(cpu(z))
        res = orig_vae_decode(z, return_dict=False)
        R["dec_raw"].append(cpu(res[0]))
        return res if not return_dict else orig_vae_decode(z, return_dict=True)
    pipe.vae.decode = vae_decode
    def dec_latents(latents):
        o = orig_dec_latents(latents)
        R["dec_out"].append(cpu(o))
        return o
    pipe.decode_latents = dec_latents

    # transformer: per call capture; block outputs/NABLA only for tile 0
    tr = pipe.transformer
    def tile0():
        return S.dit_call // STEPS == S.capture_tile

    def tr_pre(mod, args, kwargs):
        S.dit_call += 1
        STAGE[0] = f"dit call {S.dit_call}"
        S.calls = {}
        S.layer = -1
        if S.dit_call == 0:
            # lq tiles are all built before the DiT loop: free the latent upscaler (13.6 GB fp32) to bound memory.
            pipe.latent_upscaler._models = torch.nn.ModuleList()
            gc.collect()
        hs = kwargs.get("hidden_states", args[0] if args else None)
        ts = kwargs.get("timestep")
        S.calls["dit.in.hidden_states"] = cpu(hs)
        S.calls["dit.in.timestep"] = cpu(ts)
    tr.register_forward_pre_hook(tr_pre, with_kwargs=True)

    def tr_post(mod, args, kwargs, output):
        S.calls["dit.out.sample"] = cpu(output[0])
        tile = S.dit_call // STEPS
        step_i = S.dit_call % STEPS
        if tile == S.capture_tile:
            save(f"dit_tile{tile}_step{step_i}.safetensors", S.calls,
                 {"tile": tile, "step": step_i, "layout": "see README (blockNN.out is (B, S, 1792) in NABLA 8x8 local order)"})
        else:
            save(f"dit_io_tile{tile}_step{step_i}.safetensors",
                 {k: v for k, v in S.calls.items() if k.startswith("dit.")}, {"tile": tile, "step": step_i})
        S.calls = {}
        if S.dit_call == len(tp_calls[0][4]) * len(tp_calls[1][4]) * STEPS - 1:
            # last DiT call: memory-only measure, free the DiT weights before the K-VAE decode (no numeric effect)
            pipe.transformer.visual_transformer_blocks = torch.nn.ModuleList()
            gc.collect()
            relieve_malloc()
            STAGE[0] = "decode"
    tr.register_forward_hook(tr_post, with_kwargs=True)

    def hook_out(name):
        def h(mod, args, output):
            if tile0():
                S.calls[name] = cpu(output)
        return h
    tr.time_embeddings.register_forward_hook(hook_out("cond.time_embeddings_out"))
    tr.time_embeddings.time_proj.register_forward_hook(hook_out("cond.time_proj_sinusoidal"))
    tr.visual_embeddings.register_forward_hook(hook_out("embed.visual_embeddings_out_BTHWC"))
    tr.visual_rope_embeddings.register_forward_hook(hook_out("embed.rope_table_T_H_W_1_32_2_2"))
    def out_layer_pre(mod, args):
        if tile0():
            S.calls["head.out_layer_in_after_block31_B_S_C"] = cpu(args[0])
            S.calls["head.temb_used"] = cpu(args[1])
    tr.out_layer.register_forward_pre_hook(out_layer_pre)
    def first_block_pre(mod, args):
        if tile0():
            S.calls["cond.temb_plus_pooled_bias"] = cpu(args[1])
            S.calls["embed.block0_in_local_order_B_S_C"] = cpu(args[0])
            S.calls["embed.rope_local_order"] = cpu(args[2])
            S.calls["nabla.sta_mask_dense_bool"] = cpu(args[3]["sta_mask"])
            S.calls["nabla.threshold"] = torch.tensor([args[3]["threshold"]], dtype=torch.float64)
    tr.visual_transformer_blocks[0].register_forward_pre_hook(first_block_pre)
    for li, blk in enumerate(tr.visual_transformer_blocks):
        def bpre(mod, args, li=li):
            S.layer = li
        def bpost(mod, args, output, li=li):
            if tile0():
                S.calls[f"block{li:02d}.out"] = cpu(output)
        blk.register_forward_pre_hook(bpre)
        blk.register_forward_hook(bpost)

    # NABLA mask capture (module-level function looked up at call time by the attention processor)
    orig_nabla = tmod.nabla_block_mask
    def nabla(q, k, sta, thr=0.9, block_size=64):
        bm = orig_nabla(q, k, sta, thr=thr, block_size=block_size)
        if tile0():
            li = S.layer
            B, h, Sq, D = q.shape
            s1 = Sq // block_size
            qa = q.reshape(B, h, s1, block_size, D).mean(-2)
            ka = k.reshape(B, h, s1, block_size, D).mean(-2)
            attn = torch.softmax((qa @ ka.transpose(-2, -1)) / math.sqrt(D), dim=-1)
            vals, inds = attn.sort(-1)
            mine = (vals.cumsum(-1) >= 1 - thr).int().gather(-1, inds.argsort(-1))
            mine = torch.logical_or(mine, sta)
            dense = bm.to_dense()  # what flex attention actually consumes (full + partial blocks)
            used = dense.bool()
            if not torch.equal(used, mine):
                S.mask_mismatch.append((S.dit_call, li, int((used != mine).sum())))
            p = f"nabla{li:02d}"
            S.calls[f"{p}.q_pooled"] = cpu(qa)      # (B,h,S/64,D) mean of RoPE'd, RMS-normed q over each 64-token block
            S.calls[f"{p}.k_pooled"] = cpu(ka)
            S.calls[f"{p}.attn_map_softmax"] = cpu(attn)   # (B,h,S/64,S/64)
            S.calls[f"{p}.mask_dense_bool"] = cpu(used)    # block mask actually used (B,h,S/64,S/64)
            S.calls[f"{p}.kept_blocks_per_row"] = cpu(used.sum(-1).to(torch.int32))
        return bm
    tmod.nabla_block_mask = nabla

    # ------------------------------------------------------------------ run
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    t1 = time.time()
    res = pipe(video=pil, resolution_scale=cfg["scale"], num_inference_steps=STEPS, lq_noise_scale=LQ_NOISE_SCALE,
               min_overlap=MIN_OVERLAP, tiles_batch_size=1, generator=gen, output_type="np", return_dict=False)
    run_s = time.time() - t1
    out_np = torch.from_numpy(np.ascontiguousarray(res[0]))
    log(f"pipeline done in {run_s:.0f}s  rss_peak={wd.peak/2**30:.1f}GiB")

    # ------------------------------------------------------------------ tile grid etc.
    grid = []
    # positions: _tile_positions is called for rows (height) then columns (width)
    tops = tp_calls[0][4]; lefts = tp_calls[1][4]
    grid = [(t, l) for t in tops for l in lefts]
    n_tiles = len(grid)
    assert len(R["upscaler_out"]) == n_tiles == len(R["noise"])
    snap = 16
    tiling_scale = 2 if cfg["scale"] == 2.25 else int(cfg["scale"])
    tile_hw = tp_calls[0][1], tp_calls[1][1]

    ps = {}
    ps["preprocess.video"] = S.stage_tensors["preprocess.video"]
    save("input_video.safetensors", {"preprocess.video": ps["preprocess.video"], **{
        k: v for k, v in S.stage_tensors.items() if k == "encode.in_video_scaled_prescaled"}},
         {"layout": "B,3,F,H,W float32; preprocess.video in [-1,1] (x/127.5-1); encode.in_video_scaled_prescaled is the "
                    "video after the optional 1.125x bilinear prescale (equal to preprocess.video for x2/x4)"})
    save("vae_encode.safetensors", {k: v for k, v in S.stage_tensors.items() if k.startswith("encode.") and k != "encode.in_video_scaled_prescaled"},
         {"layout": "vae_in: B,3,F,H,W; moments: B,128,T,h,w (mean|logvar); mode/latents_scaled: B,64,T,h,w (latents_scaled = mode*0.910344)"})

    tiles = {
        "grid.tops_lefts_input_px": torch.tensor(grid, dtype=torch.int32),
        "grid.tile_hw_input_px": torch.tensor(tile_hw, dtype=torch.int32),
        "grid.tile_hw_output_px": torch.tensor([tile_hw[0] * tiling_scale, tile_hw[1] * tiling_scale], dtype=torch.int32),
        "grid.scale": torch.tensor([tiling_scale], dtype=torch.int32),
        "grid.snap": torch.tensor([snap], dtype=torch.int32),
        "grid.frame_h_w_input_px": torch.tensor([tp_calls[0][0], tp_calls[1][0]], dtype=torch.int32),
        "scheduler.timesteps": S.stage_tensors["scheduler.timesteps"],
        "scheduler.sigmas": S.stage_tensors["scheduler.sigmas"],
        "scheduler.raw_timesteps": S.stage_tensors["scheduler.raw_timesteps"],
        "scheduler.segments": S.stage_tensors["scheduler.segments"],
        "params.lq_noise_scale": torch.tensor([LQ_NOISE_SCALE], dtype=torch.float64),
        "params.seed": torch.tensor([SEED], dtype=torch.int64),
    }
    for i in range(n_tiles):
        tiles[f"tile{i}.upscaler_in_latent_crop"] = R["upscaler_in"][i]    # B,64,T,h/16,w/16 (scaled latents)
        tiles[f"tile{i}.lq_latents"] = R["upscaler_out"][i]                 # B,64,T,H/16,W/16 == latent upscaler output
        tiles[f"tile{i}.noise"] = R["noise"][i]                             # B(1),T,H,W,64 channels-last (randn)
    save("tiles.safetensors", tiles, {"note": "lq_latents == latent upscaler output; noise is channels-last as the pipeline samples it"})

    sd = {}
    for j in range(len(R["sch_prev"])):
        t_, s_ = divmod(j, STEPS)
        p = f"tile{t_}.step{s_}"
        sd[f"{p}.timestep"] = R["sch_t"][j].reshape(1)
        sd[f"{p}.sample"] = R["sch_sample"][j]
        sd[f"{p}.model_output"] = R["sch_out"][j]
        sd[f"{p}.prev_sample"] = R["sch_prev"][j]
    for t_ in range(n_tiles):
        lat0 = math.sqrt(1 - LQ_NOISE_SCALE ** 2) * R["upscaler_out"][t_].permute(0, 2, 3, 4, 1) + LQ_NOISE_SCALE * R["noise"][t_]
        sd[f"tile{t_}.latents_init_check"] = lat0
    save("scheduler_steps.safetensors", sd, {"note": "sample/prev_sample: B,T,H,W,64; model_output: B,T,H,W,640 (10 grid x 64)"})

    dec = {}
    for i in range(n_tiles):
        dec[f"tile{i}.decode_in_latents_BCTHW"] = R["dec_in"][i]
        dec[f"tile{i}.vae_decode_raw"] = R["dec_raw"][i]
        dec[f"tile{i}.decode_latents_out_clamped"] = R["dec_out"][i]
    dec["blend.hann_window"] = S.stage_tensors["blend.hann_window"]
    dec["blend.video_final_pre_postprocess"] = S.stage_tensors["blend.video_final_pre_postprocess"]
    save("vae_decode_and_blend.safetensors", dec, {"layout": "decode_in: B,64,T,H/16,W/16 (divided by scaling_factor inside decode_latents); outputs B,3,F,Hout,Wout in [-1,1]"})
    save("output_frames.safetensors", {"frames_f32_0_1_FHWC": out_np[0] if out_np.ndim == 5 else out_np},
         {"layout": "postprocess_video(output_type='np'): F,H,W,3 float32 in [0,1]"})

    meta = dict(
        case=name, scale=cfg["scale"], frames=cfg["frames"], crop_y0_x0_h_w=cfg["crop"], clip=str(CLIP),
        segment_frames=segment_frames if segment_frames is not None else 16, conv_chunk_elements=conv_chunk if conv_chunk is not None else 2 * 10**9, steps=STEPS, lq_noise_scale=LQ_NOISE_SCALE, min_overlap=MIN_OVERLAP, tiles_batch_size=1, seed=SEED, threads=THREADS,
        diffusers_commit=DIFFUSERS_COMMIT, weights_revision=WEIGHTS_REVISION, torch=torch.__version__, dtype="float32",
        tile_grid=grid, n_tiles=n_tiles, tile_hw_input_px=list(tile_hw), tiling_scale=tiling_scale,
        transformer_config={k: (list(v) if isinstance(v, tuple) else v) for k, v in dict(tcfg).items() if not k.startswith("_")},
        nabla_mask_recompute_mismatches=S.mask_mismatch, run_seconds=round(run_s, 1), total_seconds=round(time.time() - t0, 1),
        peak_rss_gib=round(max(wd.peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 2**30, 2) if sys.platform != "darwin" else round(wd.peak / 2**30, 2),
        peak_swap_growth_gib=round(wd.peak_swap_growth / 2**30, 3),
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    # manifest with hashes (excluded from the determinism comparison: it is derived from the files)
    man = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.glob("*.safetensors"))}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    log(f"case {name} done: {n_tiles} tiles, peak rss {wd.peak/2**30:.1f} GiB, swap growth {wd.peak_swap_growth/2**30:.2f} GiB, {time.time()-t0:.0f}s")
    if S.mask_mismatch:
        log(f"WARNING NABLA recompute mismatches: {S.mask_mismatch[:5]}")


def compare(a: Path, b: Path) -> int:
    import torch
    from safetensors import safe_open

    bad = 0
    total = 0
    files_a = sorted(p.name for p in a.rglob("*.safetensors"))
    files_b = sorted(p.name for p in b.rglob("*.safetensors"))
    if files_a != files_b:
        print("FILE SET DIFFERS", set(files_a) ^ set(files_b)); bad += 1
    for rel in sorted(p.relative_to(a) for p in a.rglob("*.safetensors")):
        if not (b / rel).exists():
            continue
        with safe_open(str(a / rel), "pt") as fa, safe_open(str(b / rel), "pt") as fb:
            if set(fa.keys()) != set(fb.keys()):
                print(f"KEY SET DIFFERS {rel}"); bad += 1
            for k in fa.keys():
                if k not in fb.keys():
                    continue
                ta, tb = fa.get_tensor(k), fb.get_tensor(k)
                total += 1
                same = ta.dtype == tb.dtype and ta.shape == tb.shape and torch.equal(
                    ta.view(torch.uint8) if ta.dtype != torch.bool else ta.to(torch.uint8),
                    tb.view(torch.uint8) if tb.dtype != torch.bool else tb.to(torch.uint8))
                if not same:
                    bad += 1
                    d = (ta.float() - tb.float()).abs().max().item() if ta.shape == tb.shape else float("nan")
                    print(f"NON-IDENTICAL {rel}:{k} shape={tuple(ta.shape)} max|diff|={d}")
    print(f"compared {total} tensors in {len(files_a)} files: {bad} non-identical")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--conv-chunk-elements", type=int, default=None,
                    help="memory-only override of the K-VAE CONV_CHUNK_ELEMENTS (default: native 2e9); recorded in meta.json")
    ap.add_argument("--segment-frames", type=int, default=None,
                    help="memory-only override of the K-VAE SEGMENT_FRAMES (default: native 16); recorded in meta.json")
    ap.add_argument("--compare", nargs=2, type=Path)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    assert a.case and a.out, "--case and --out required"
    run_case(a.case, a.out, a.conv_chunk_elements, a.segment_frames)


if __name__ == "__main__":
    main()
