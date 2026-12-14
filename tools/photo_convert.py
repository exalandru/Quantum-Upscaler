#!/usr/bin/env python3
"""Convert the photo upscaler checkpoints to the engine's weight format (src/engine/MODEL-FORMAT.md).

Per model: verifies the sha256 of the source checkpoint, loads it (torch.load(weights_only=True) for .pth, safetensors otherwise),
takes the state dict (`params_ema` if present, else `params`, else the flat dict), casts every tensor to fp16 once from the official
fp32 values (integer index buffers are fp16-exact: the largest relative-position index is below 2048), and writes

    <out>/<model>/model.safetensors    sorted tensors, header metadata (source file, source sha256, licence, architecture)
    <out>/<model>/CONVERT.json         the same facts plus the sha256 and size of the output

Tensor names (BatchNorm `num_batches_tracked` counters dropped: no role in inference) and the torch layouts ([out, in, kh, kw] convolutions) are the upstream ones: the engine's DRCT / DAT / HAT / SwinIR
loaders read them as they are (the same file layout as `qu-engine convert drct`, so `drct-l-realwebphoto-v4` loads wherever
`drct-l-4x-nomos2` does). The loaders check the key set and every shape; this script checks the tensor count and the architecture
hyper-parameters the checkpoint implies.

usage: photo_convert.py <model> --src <checkpoint> [--out <dir>] (default $QUANTUM_DEV_DATA/QU/weights/photo) [--list]
Nothing is installed or downloaded; run it with any python that has torch and safetensors.
"""
import argparse
import hashlib
import json
import os
import sys

MODELS = {
    "drct-l-realwebphoto-v4": dict(
        family="drct", file="4xRealWebPhoto_v4_drct-l.pth", sha256="ebbac92d14989f5c859cd516c81c3e4020d7f94422ed28aed23746adf5f5a18d",
        licence="CC-BY-4.0", attribution="Philip Hofmann (Phhofm), 4xRealWebPhoto_v4_drct-l (https://github.com/Phhofm/models); DRCT: Chih-Chung Hsu et al. (ming053l/DRCT, MIT)",
        url="https://github.com/Phhofm/models/releases/download/4xRealWebPhoto_v4_drct-l/4xRealWebPhoto_v4_drct-l.pth",
        revision="Phhofm/models release 4xRealWebPhoto_v4_drct-l (asset 4xRealWebPhoto_v4_drct-l.pth); architecture ming053l/DRCT c0a8b51e69241cf7f8ae598053235ff498517935",
        tensors=1000, embed_dim=180, scale=4),
    "dat2-realwebphoto-v4": dict(
        family="dat", file="4xRealWebPhoto_v4_dat2.safetensors", sha256="819047acf43073f63ea7289ed94d6991ba8446a3bdf38e274fadfcbaa2b7381d",
        licence="CC-BY-4.0", attribution="Philip Hofmann (Phhofm), 4xRealWebPhoto_v4_dat2 (https://github.com/Phhofm/models); DAT: Zheng Chen et al. (zhengchen1999/DAT, Apache-2.0)",
        url="https://github.com/Phhofm/models/releases/download/4xRealWebPhoto_v4_dat2/4xRealWebPhoto_v4_dat2.safetensors",
        revision="Phhofm/models release 4xRealWebPhoto_v4_dat2 (asset 4xRealWebPhoto_v4_dat2.safetensors); architecture zhengchen1999/DAT 1645c64fad7c94d94abd090bd1319eec1f26f7cc",
        tensors=2008, embed_dim=180, scale=4, drop_suffix="num_batches_tracked"),
    "hat-l-nomos8k-otf": dict(
        family="hat", file="4xNomos8kHAT-L_otf.safetensors", sha256="80fbb305d7bdcdc00ef0281f2180d2d7fdb2b573c7c159755957b4f32c7bd0bf",
        licence="CC-BY-4.0", attribution="Philip Hofmann (Phhofm), 4xNomos8kHAT-L_otf (https://github.com/Phhofm/models); HAT: Xiangyu Chen et al. (XPixelGroup/HAT, Apache-2.0)",
        url="https://github.com/Phhofm/models/releases/download/4xNomos8kHAT-L_otf/4xNomos8kHAT-L_otf.safetensors",
        revision="Phhofm/models release 4xNomos8kHAT-L_otf (asset 4xNomos8kHAT-L_otf.safetensors); architecture XPixelGroup/HAT 1638a9a822581657811867bf670717f8371fc3e5",
        tensors=1710, embed_dim=180, scale=4),
    "swinir-l-real-gan-x4": dict(
        family="swinir", file="003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth", sha256="99adfa91350a84c99e946c1eb3d8fce34bc28f57d807b09dc8fe40a316328c0a",
        licence="Apache-2.0", attribution="Jingyun Liang et al., SwinIR (https://github.com/JingyunLiang/SwinIR), real-world SR GAN model, large",
        url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
        revision="SwinIR release v0.0 (asset 003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth, key params_ema); repo main 6545850fbf8df298df73d81f3e8cba638787c8bd",
        tensors=859, embed_dim=240, scale=4),
}

LICENCE_URL = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0.txt",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_of(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path), "(flat safetensors)"
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if isinstance(sd, dict) and key in sd:
            return sd[key], key
    return sd, "(flat)"


def check_drct(sd, spec):
    if len(sd) != spec["tensors"]:
        raise SystemExit(f"expected {spec['tensors']} tensors, found {len(sd)}")
    if sd["conv_first.weight"].shape[0] != spec["embed_dim"]:
        raise SystemExit("embed dim differs")
    if sd["upsample.2.weight"].shape[0] != 4 * 64:
        raise SystemExit("not a x4 pixel-shuffle head")


def check_dat(sd, spec):
    if len(sd) != spec["tensors"]:
        raise SystemExit(f"expected {spec['tensors']} tensors, found {len(sd)}")
    if sd["conv_first.weight"].shape[0] != spec["embed_dim"] or sd["upsample.2.weight"].shape[0] != 4 * 64:
        raise SystemExit("not a 180-dim x4 pixel-shuffle DAT")
    if sd["layers.0.blocks.0.attn.attns.0.rpe_biases"].shape != (945, 2):
        raise SystemExit("not the 8x32 window configuration (DAT-2)")


def check_hat(sd, spec):
    if len(sd) != spec["tensors"]:
        raise SystemExit(f"expected {spec['tensors']} tensors, found {len(sd)}")
    if sd["conv_first.weight"].shape[0] != spec["embed_dim"] or sd["upsample.2.weight"].shape[0] != 4 * 64:
        raise SystemExit("not a 180-dim x4 pixel-shuffle HAT")
    if sd["relative_position_index_OCA"].shape != (256, 576) or sd["relative_position_index_SA"].shape != (256, 256):
        raise SystemExit("not window 16 / overlap 0.5 (HAT-L)")


def check_swinir(sd, spec):
    if len(sd) != spec["tensors"]:
        raise SystemExit(f"expected {spec['tensors']} tensors, found {len(sd)}")
    if sd["conv_first.weight"].shape[0] != spec["embed_dim"] or "conv_up2.weight" not in sd or sd["layers.0.conv.0.weight"].shape[0] != 60:
        raise SystemExit("not SwinIR-L (embed 240, nearest+conv x4, 3conv)")
    if "layers.9.conv.0.weight" in sd or "layers.8.conv.0.weight" not in sd:
        raise SystemExit("not nine residual groups")


CHECKS = {"drct": check_drct, "dat": check_dat, "hat": check_hat, "swinir": check_swinir}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--src", required=True, help="the official checkpoint file")
    ap.add_argument("--out", default=None, help="default: $QUANTUM_DEV_DATA/QU/weights/photo")
    a = ap.parse_args()
    if a.out is None:
        if not os.environ.get("QUANTUM_DEV_DATA"):
            sys.exit("set QUANTUM_DEV_DATA (the folder that holds QU/...) or pass --out")
        a.out = os.path.join(os.environ["QUANTUM_DEV_DATA"], "QU", "weights/photo")
    spec = MODELS[a.model]
    src_sha = sha256_file(a.src)
    if src_sha != spec["sha256"]:
        sys.exit(f"{a.src}: sha256 {src_sha} is not the pinned {spec['sha256']}")
    import torch
    from safetensors.torch import save_file
    sd, key = state_dict_of(a.src)
    # BatchNorm's batch counters play no part in inference; the engine's loader has no use for them
    sd = {k: v for k, v in sd.items() if not k.endswith(spec.get("drop_suffix", "\0"))}
    CHECKS[spec["family"]](sd, spec)
    tensors = {k: v.detach().to(torch.float16).contiguous() for k, v in sorted(sd.items())}
    folder = os.path.join(a.out, a.model)
    os.makedirs(folder, exist_ok=True)
    dst = os.path.join(folder, "model.safetensors")
    meta = {"source_file": spec["file"], "source_sha256": src_sha, "source_url": spec["url"], "state_dict_key": key,
            "licence": spec["licence"], "licence_url": LICENCE_URL[spec["licence"]], "revision": spec["revision"],
            "attribution": spec["attribution"], "family": spec["family"], "dtype": "fp16", "layout": "upstream names, torch layouts", "dropped": spec.get("drop_suffix", "")}
    save_file(tensors, dst + ".partial", metadata=meta)
    os.replace(dst + ".partial", dst)
    info = dict(meta, model=a.model, tensors=len(tensors), params=sum(t.numel() for t in tensors.values()),
                output_sha256=sha256_file(dst), output_bytes=os.path.getsize(dst), torch=torch.__version__)
    with open(os.path.join(folder, "CONVERT.json"), "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(f"{a.model}: {len(tensors)} tensors, {info['output_bytes']} B, sha256 {info['output_sha256']} -> {dst}")


if __name__ == "__main__":
    main()
