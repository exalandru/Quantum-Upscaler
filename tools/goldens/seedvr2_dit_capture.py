#!/usr/bin/env python3
"""Captures the SeedVR2 `dit_small*` golden: numz `inference_cli.py` (unmodified, pinned commit) on MPS in bf16, with recording hooks.

The numz CLI runs once on the recorded input frames (`input_frames.safetensors` of an earlier golden, fp16; they are not on the 8-bit
grid, so they are handed to numz in place of what it would read from the video: `_read_frames_from_cap` is replaced, everything after it
is numz's own code) with the recorded arguments (`--resolution 480 --batch_size 21 --seed 42 --vae_encode_tiled --vae_decode_tiled`,
tile 1024 / overlap 128, LAB colour correction). Recorded, with the same file names and tensor names as the earlier goldens:
  input_frames.safetensors  frames [T, H, W, 3] fp16
  vae_encode_1.safetensors  x [1, 3, T, H, W], latent_raw [1, 16, t, h, w]
  dit_call1.safetensors     vid [N, 33], txt [L, 5120], vid_shape, txt_shape, timestep, out [N, 16]   (first DiT call)
  dit_blocks1.safetensors   txt_in.0, vid_in.0, emb_in.0, block{i}.0 (vid), block{i}.1 (txt)           (first DiT call)
  vae_decode_1.safetensors  z, sample
  output_frames.safetensors frames [T, H*2, W*2, 3] fp32 (what numz writes)
  meta.json                 argv, args, pinned commit, torch version, device, DiT weights file, its SHA-256 and source revision

numz only accepts its own file names for `--dit_model`, so the converted file must carry the name `seedvr2_ema_3b_fp16.safetensors`
inside its own `--model-dir`; numz's checksum/re-download step is bypassed. The DiT weights are an ARGUMENT (`--dit-file`, a numz-format fp16 safetensors inside `--model-dir`, next to `ema_vae_fp16.safetensors`):
the golden is only as good as the checkpoint it names, so `--source-revision` (e.g. the ByteDance-Seed/SeedVR2-3B revision the file was
converted from) is recorded in meta.json together with the file's SHA-256. `pth_to_fp16_safetensors` below makes such a file from the
official `.pth` (fp32 -> fp16, same key names, no other change).

    python seedvr2_dit_capture.py --ref <numz checkout at 4490bd1> --model-dir <dir> --dit-file <name.safetensors> \\
        --input-frames <old golden>/input_frames.safetensors --out <golden folder> --source-revision <rev>
    python seedvr2_dit_capture.py --make-fp16 <seedvr2_ema_3b.pth> --out <name.safetensors>
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile, time
import numpy as np
import torch
from safetensors.torch import load_file, save_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def pth_to_fp16_safetensors(pth, out):
    state = torch.load(pth, map_location="cpu", mmap=True, weights_only=True)
    save_file({k: v.to(torch.float16).contiguous() for k, v in state.items()}, out, metadata={"format": "pt"})


def placeholder_video(frames_fp16, path):
    """A 21-frame video of the right size: numz opens it for its properties (fps, frame count, size); the pixels are never used,
    `_read_frames_from_cap` is replaced by the recorded frames."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=gray:s={frames_fp16.shape[2]}x{frames_fp16.shape[1]}:r=24", "-frames:v", str(frames_fp16.shape[0]),
                    "-c:v", "ffv1", path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref")
    ap.add_argument("--model-dir")
    ap.add_argument("--dit-file")
    ap.add_argument("--input-frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-revision", default="")
    ap.add_argument("--make-fp16", help="convert this official .pth to a fp16 safetensors at --out and stop")
    a = ap.parse_args()
    if a.make_fp16:
        pth_to_fp16_safetensors(a.make_fp16, a.out)
        print(json.dumps({"file": a.out, "sha256": sha256(a.out)}))
        return

    a.ref, a.model_dir, a.out, a.input_frames = (os.path.abspath(x) for x in (a.ref, a.model_dir, a.out, a.input_frames))
    os.makedirs(a.out, exist_ok=True)
    frames = load_file(a.input_frames)["frames"]
    video = os.path.join(tempfile.mkdtemp(), "input.mkv")
    placeholder_video(frames, video)

    sys.path.insert(0, a.ref)
    os.chdir(a.ref)
    rec = {"blocks": {}, "call": {}, "enc": {}, "dec": {}}

    from src.models.dit_3b import nadit as nadit3
    orig_dit_forward = nadit3.NaDiT.forward

    def dit_forward(self, vid, txt, vid_shape, txt_shape, timestep, *args, **kw):
        first = "out" not in rec["call"]
        if first:
            rec["call"].update(vid=vid.detach().clone(), txt=txt.detach().clone(), vid_shape=vid_shape.detach().clone(),
                               txt_shape=txt_shape.detach().clone(), timestep=torch.as_tensor(timestep).detach().clone().float().reshape(-1))
            hooks = [self.vid_in.register_forward_hook(lambda m, i, o: rec["blocks"].__setitem__("vid_in.0", o[0].detach().clone())),
                     self.emb_in.register_forward_hook(lambda m, i, o: rec["blocks"].__setitem__("emb_in.0", o.detach().clone()))]
            if isinstance(self.txt_in, torch.nn.Module):
                hooks.append(self.txt_in.register_forward_hook(lambda m, i, o: rec["blocks"].__setitem__("txt_in.0", o.detach().clone())))
            for n, b in enumerate(self.blocks):
                def hook(m, i, o, n=n):
                    rec["blocks"][f"block{n}.0"] = o[0].detach().clone()
                    rec["blocks"][f"block{n}.1"] = o[1].detach().clone()
                hooks.append(b.register_forward_hook(hook))
        t0 = time.time()
        out = orig_dit_forward(self, vid, txt, vid_shape, txt_shape, timestep, *args, **kw)
        if first:
            for h in hooks:
                h.remove()
            rec["call"]["out"] = out.vid_sample.detach().clone()
            rec["dit_s"] = time.time() - t0
        return out
    nadit3.NaDiT.forward = dit_forward

    from src.models.video_vae_v3.modules import attn_video_vae as av
    orig_enc, orig_dec = av.VideoAutoencoderKLWrapper.encode, av.VideoAutoencoderKLWrapper.decode

    def enc(self, x, *args, **kw):
        r = orig_enc(self, x, *args, **kw)
        if "x" not in rec["enc"]:
            rec["enc"].update(x=x.detach().clone(), latent_raw=r.latent.detach().clone())
        return r

    def dec(self, z, *args, **kw):
        r = orig_dec(self, z, *args, **kw)
        if "z" not in rec["dec"]:
            rec["dec"].update(z=z.detach().clone(), sample=r.sample.detach().clone())
        return r
    av.VideoAutoencoderKLWrapper.encode, av.VideoAutoencoderKLWrapper.decode = enc, dec

    import inference_cli as cli
    pending = [frames.float().contiguous()]     # the recorded frames, [T, H, W, 3] float32 in [0, 1], handed over once

    def read_recorded(cap, max_frames):
        return pending.pop() if pending else None
    cli._read_frames_from_cap = read_recorded
    # numz validates the weights file against ITS published SHA-256 and silently replaces any other file by a download; the file
    # named by --dit-file is used as is, and its SHA-256 goes into meta.json instead.
    cli.download_weight = lambda **kw: True
    orig_save = cli.save_frames_to_video

    def save(frames_out, *args, **kw):
        rec["output"] = frames_out.detach().cpu().float().clone()
        return orig_save(frames_out, *args, **kw)
    cli.save_frames_to_video = save

    argv = ["inference_cli.py", video, "--dit_model", a.dit_file, "--model_dir", a.model_dir, "--resolution", "480",
            "--batch_size", "21", "--seed", "42", "--vae_encode_tiled", "--vae_decode_tiled",
            "--output", os.path.join(tempfile.mkdtemp(), "out.mp4")]
    sys.argv = argv
    t0 = time.time()
    cli.main()
    total = time.time() - t0

    def put(name, d):
        save_file({k: v.contiguous() for k, v in d.items()}, os.path.join(a.out, name))
    put("input_frames.safetensors", {"frames": frames.contiguous()})
    put("vae_encode_1.safetensors", rec["enc"])
    put("dit_call1.safetensors", rec["call"])
    put("dit_blocks1.safetensors", rec["blocks"])
    put("vae_decode_1.safetensors", rec["dec"])
    put("output_frames.safetensors", {"frames": rec["output"]})
    meta = {"pinned_commit": subprocess.run(["git", "-C", a.ref, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "argv": argv[:1] + ["<input: placeholder video, frames from input_frames.safetensors>"] + argv[2:-2],
            "frames": int(frames.shape[0]), "in_size": [int(frames.shape[2]), int(frames.shape[1])], "tiled": True,
            "torch": torch.__version__, "device": "mps" if torch.backends.mps.is_available() else "cpu", "dtype": "bfloat16",
            "dit_file": a.dit_file, "dit_sha256": sha256(os.path.join(a.model_dir, a.dit_file)),
            "dit_source_revision": a.source_revision, "vae_file": "ema_vae_fp16.safetensors",
            "vae_sha256": sha256(os.path.join(a.model_dir, "ema_vae_fp16.safetensors")),
            "dit_call_s": round(rec.get("dit_s", 0), 2), "total_s": round(total, 1),
            "out_shape": list(rec["output"].shape)}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
