#!/usr/bin/env python3
"""K0 support: prove the K-VAE decode is unchanged by lowering CONV_CHUNK_ELEMENTS (reference's own time-chunking path).

Encodes a real crop of the clip (fp32 CPU), decodes the latents natively and with a lowered threshold, and reports
max/mean abs difference and how many convolutions chunked. Usage:
  python kandinsky6_chunk_equiv.py --latent-frames 3 --thresholds 100000000 30000000
"""
import argparse, json, subprocess, sys, time
import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import kandinsky6_capture as cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-frames", type=int, required=True)
    ap.add_argument("--thresholds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    cap.assert_pins()
    torch.set_num_threads(cap.THREADS)
    torch.use_deterministic_algorithms(True)
    from diffusers import Kandinsky6SRVAE
    from diffusers.models.autoencoders import autoencoder_kandinsky6_sr as vmod

    nf = 1 + 4 * (a.latent_frames - 1) if a.latent_frames > 1 else 1
    # 16x24 latents = 256x384 px; real content: centre crop of the clip
    frames = cap.load_frames(nf, (112, 235, 256, 384))
    vae = Kandinsky6SRVAE.from_pretrained(str(cap.MODEL_DIR / "vae"), torch_dtype=torch.float32).eval()
    x = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    x = (x + 1) * (127.5 / 128) - 1
    with torch.no_grad():
        z = vae.encode(x, return_dict=False)[0].mode() * vae.config.scaling_factor
    print(f"latents {tuple(z.shape)} from {nf} frames", flush=True)

    counts = {"chunked": 0, "windowed": 0, "total": 0}
    orig = vmod.Kandinsky6SRSafeConv3d.forward
    def counting(self, x):
        counts["total"] += 1
        if x.numel() > vmod.CONV_CHUNK_ELEMENTS:
            k = self.kernel_size[0]
            n = -(-x.numel() // vmod.CONV_CHUNK_ELEMENTS)
            chunks = torch.chunk(x, n, dim=2)
            if k > 1 and any(c.size(2) < k for c in chunks):
                counts["windowed"] += 1
            else:
                counts["chunked"] += 1
        return orig(self, x)
    vmod.Kandinsky6SRSafeConv3d.forward = counting

    def dec(thr):
        vmod.CONV_CHUNK_ELEMENTS = thr
        for k in counts: counts[k] = 0
        t = time.time()
        with torch.no_grad():
            o = vae.decode(z / vae.config.scaling_factor, return_dict=False)[0]
        return o, dict(counts), time.time() - t

    native, nc, nt = dec(2 * 10**9)
    print(f"native: out {tuple(native.shape)} counts={nc} {nt:.0f}s", flush=True)
    ok = True
    res = []
    for thr in a.thresholds:
        o, c, t = dec(thr)
        d = (o - native).abs()
        r = dict(threshold=thr, max_abs=d.max().item(), mean_abs=d.mean().item(), bit_identical=bool(torch.equal(o, native)),
                 counts=c, seconds=round(t))
        print(json.dumps(r), flush=True)
        res.append(r)
        ok &= r["max_abs"] <= 1e-6 and c["chunked"] + c["windowed"] > 0
    print("RESULT", json.dumps(dict(latent_frames=a.latent_frames, latent_shape=list(z.shape), native_counts=nc, runs=res, accepted=bool(ok))))
    sys.exit(0 if ok else 1)


main()
