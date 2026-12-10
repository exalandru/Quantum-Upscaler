#!/usr/bin/env python3
"""Exact fp32 CPU reference for the SeedVR2 DiT parity tests.

Runs the official numz/ByteDance SeedVR2 PyTorch DiT code (`src/models/dit_3b` or `dit_7b`, unmodified, checked out at
`--ref`) in float32 on the CPU, on the inputs recorded in an existing golden (`dit_call1.safetensors`), and records the
input and output of the embedding stage (vid, txt, emb separately), the output of every block and the final output.

Weights (`--weights`):
  * a q8 / q6 / q4 `dit.safetensors` of the model store: every MLX-affine quantised Linear is dequantised in float32
    (`q * scale + bias` per group of `--group-size` input columns, little-endian packed unsigned `bits`-bit values), every other
    tensor is read as stored. This is the "twin" of the quantised engine file: the same bytes, exact arithmetic.
  * the official checkpoint (`seedvr2_ema_3b.pth`, or any `.safetensors` with the model's key names), read as float32.

Output: one safetensors file of float32 tensors:
  embed.vid [N, dim], embed.txt [L, dim], embed.emb [1, 6*dim], block{i}.vid, block{i}.txt, out [N*4, 16]
plus `meta.json` next to it (reference commit, torch version, weights file and its SHA-256, thread count).

    python seedvr2_dit_exact.py --ref <numz checkout> --model 3b --weights <file> --golden <dit_small_3b dir> --out <file.safetensors>
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def dequantise(state, bits, group_size):
    """Replaces every `<name>.weight` that has `<name>.scales` / `<name>.biases` by its float32 dequantisation."""
    out = {}
    per_word = 32 // bits
    mask = (1 << bits) - 1
    for k, v in state.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        base = k[: -len(".weight")] if k.endswith(".weight") else None
        if base is not None and base + ".scales" in state:
            packed = v.numpy().astype(np.uint32)                       # [out, in * bits / 32]
            shifts = (np.arange(per_word, dtype=np.uint32) * bits)
            q = (packed[:, :, None] >> shifts[None, None, :]) & mask   # [out, words, per_word]
            q = q.reshape(packed.shape[0], -1).astype(np.float32)      # [out, in]
            n_out, n_in = q.shape
            scales = state[base + ".scales"].float().numpy()           # [out, in / group]
            biases = state[base + ".biases"].float().numpy()
            w = q.reshape(n_out, n_in // group_size, group_size) * scales[:, :, None] + biases[:, :, None]
            out[k] = torch.from_numpy(w.reshape(n_out, n_in).astype(np.float32))
        else:
            out[k] = v.float()
    return out


def load_state(path, bits, group_size):
    if path.endswith(".pth"):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        return {k: v.float() for k, v in state.items()}
    state = load_file(path)
    if any(k.endswith(".scales") for k in state):
        return dequantise(state, bits, group_size)
    return {k: v.float() for k, v in state.items()}


def build_model(ref, model):
    sys.path.insert(0, ref)
    from omegaconf import OmegaConf
    from src.common.config import create_object
    cfg = OmegaConf.load(os.path.join(ref, "configs_3b" if model == "3b" else "configs_7b", "main.yaml"))
    m = create_object(cfg.dit.model)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--model", default="3b", choices=["3b", "7b"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--golden", required=True, help="golden folder holding dit_call1.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="float32 sensitivity experiment: multiply every weight by (1 + EPS * u), u uniform in [-1, 1] (fixed seed)")
    a = ap.parse_args()

    t0 = time.time()
    torch.set_grad_enabled(False)
    state = load_state(a.weights, a.bits, a.group_size)
    quantised = not a.weights.endswith(".pth") and any(k.endswith(".scales") for k in safe_open(a.weights, "pt").keys())
    model = build_model(a.ref, a.model).float().eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state mismatch: missing {list(missing)[:5]} unexpected {list(unexpected)[:5]}")
    del state
    if a.perturb > 0:
        g = torch.Generator().manual_seed(1234)
        for p in model.parameters():
            p.mul_(1 + a.perturb * (2 * torch.rand(p.shape, generator=g) - 1))
    print(f"model ready {time.time() - t0:.0f}s", flush=True)

    call = load_file(os.path.join(a.golden, "dit_call1.safetensors"))
    vid = call["vid"].float()
    txt = call["txt"].float()
    vid_shape = call["vid_shape"].long()
    txt_shape = call["txt_shape"].long()
    timestep = call["timestep"].float()

    rec = {}
    model.vid_in.register_forward_hook(lambda m, i, o: rec.__setitem__("embed.vid", o[0].detach().clone()))
    model.emb_in.register_forward_hook(lambda m, i, o: rec.__setitem__("embed.emb", o.detach().clone()))
    # the text projection is `txt_in` (Linear); its output is the block input
    model.txt_in.register_forward_hook(lambda m, i, o: rec.__setitem__("embed.txt", o.detach().clone()))
    for n, b in enumerate(model.blocks):
        def hook(m, i, o, n=n):
            rec[f"block{n}.vid"] = o[0].detach().clone()
            rec[f"block{n}.txt"] = o[1].detach().clone()
        b.register_forward_hook(hook)

    r = model(vid=vid, txt=txt, vid_shape=vid_shape, txt_shape=txt_shape, timestep=timestep)
    rec["out"] = r.vid_sample.detach().clone()
    print(f"forward done {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file({k: v.contiguous() for k, v in rec.items()}, a.out)
    commit = os.popen(f"git -C '{a.ref}' rev-parse HEAD").read().strip()
    meta = {"reference_commit": commit, "model": a.model, "torch": torch.__version__, "dtype": "float32", "device": "cpu",
            "threads": torch.get_num_threads(), "weights": os.path.basename(a.weights), "weights_sha256": sha256(a.weights),
            "bits": a.bits if quantised else None, "group_size": a.group_size,
            "perturb": a.perturb, "golden": os.path.basename(os.path.normpath(a.golden)), "tensors": len(rec)}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
