#!/usr/bin/env python3
"""K0 support: prove K-VAE encode/decode is unchanged by lowering SEGMENT_FRAMES (reference's own memory knob).

fp32 CPU, real clip crop 256x384 (16x24 latents). Compares default SEGMENT_FRAMES=16 against 8 and 4 for
(a) decode of 6 latent frames, (b) encode of 21 frames, (c) encode of 25 frames + decode of 7 latent frames.
"""
import json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
import kandinsky6_capture as cap


def main():
    cap.assert_pins()
    torch.set_num_threads(cap.THREADS)
    torch.use_deterministic_algorithms(True)
    from diffusers import Kandinsky6SRVAE
    from diffusers.models.autoencoders import autoencoder_kandinsky6_sr as vmod
    vae = Kandinsky6SRVAE.from_pretrained(str(cap.MODEL_DIR / "vae"), torch_dtype=torch.float32).eval()

    def prep(n):
        f = cap.load_frames(n, (112, 235, 256, 384))
        x = torch.from_numpy(f).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        return (x + 1) * (127.5 / 128) - 1

    def enc(x, seg):
        vmod.SEGMENT_FRAMES = seg
        with torch.no_grad():
            return vae.encode(x, return_dict=False)[0].parameters

    def dec(z, seg):
        vmod.SEGMENT_FRAMES = seg
        with torch.no_grad():
            return vae.decode(z, return_dict=False)[0]

    def cmp(name, ref, o, seg):
        d = (ref - o).abs()
        r = dict(check=name, segment_frames=seg, shape=list(o.shape), max_abs=d.max().item(), mean_abs=d.mean().item(),
                 bit_identical=bool(torch.equal(ref, o)))
        print(json.dumps(r), flush=True)
        return r

    out = []
    x21, x25 = prep(21), prep(25)
    m21 = enc(x21, 16)                       # default: segments [17, 4]
    z6 = m21[:, :64]                         # mean (mode) latents, 6 latent frames
    for seg in (8, 4):
        out.append(cmp("(b) encode 21f moments", m21, enc(x21, seg), seg))
    ref_a = dec(z6, 16)                      # default: decode segments [4+1, 1]
    for seg in (8, 4):
        out.append(cmp("(a) decode 6 latent frames", ref_a, dec(z6, seg), seg))
    m25 = enc(x25, 16)                       # default: [17, 8]
    z7 = m25[:, :64]
    for seg in (8, 4):
        out.append(cmp("(c) encode 25f moments", m25, enc(x25, seg), seg))
    ref_c = dec(z7, 16)
    for seg in (8, 4):
        out.append(cmp("(c) decode 7 latent frames", ref_c, dec(z7, seg), seg))
    ok = all(r["max_abs"] <= 1e-6 for r in out)
    print("RESULT", json.dumps(dict(accepted=ok, runs=out)))
    sys.exit(0 if ok else 1)

main()
