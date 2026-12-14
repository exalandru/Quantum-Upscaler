#!/usr/bin/env python3
"""Convert the anime / illustration upscaler checkpoints to the engine's weight format (src/engine/MODEL-FORMAT.md).

Per model: verifies the sha256 of the source checkpoint, loads it with torch.load(weights_only=True), takes the state dict
(`params_ema` if present, else `params`, else the flat dict), renames keys to the upstream names the engine reads, moves conv
weights from torch's [out, in, kh, kw] to MLX's [out, kh, kw, in] (ConvTranspose weights [in, out, kh, kw] -> [out, kh, kw, in]),
casts every tensor to fp16 once from the official fp32 values, and writes

    <out>/<model>/model.safetensors    sorted tensors, header metadata (source file, source sha256, licence, architecture)
    <out>/<model>/CONVERT.json         the same facts plus the sha256 and size of the output

Families (see MODELS): srvgg (SRVGGNetCompact: body.N), rrdb (RRDBNet: conv_first, body.N.rdbK.convJ, conv_body, conv_up1/2,
conv_hr, conv_last; the old ESRGAN layout `model.N...` of 4xHFA2k is remapped), cugan (UpCunet2x/3x/4x, 11 checkpoints).

usage: anime_convert.py <model> --src <checkpoint.pth> [--out <dir>] (default $QUANTUM_DEV_DATA/QU/weights/anime) [--list]
Nothing is installed or downloaded; run it with any python that has torch and safetensors.
"""
import argparse
import hashlib
import json
import os
import re
import sys

MODELS = {
    "realesr-animevideov3": dict(
        family="srvgg", file="realesr-animevideov3.pth", sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        licence="BSD-3-Clause", attribution="Xintao Wang et al., Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN)",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", num_conv=16, scale=4),
    "2xHFA2kCompact": dict(
        family="srvgg", file="2xHFA2kCompact.pth", sha256="78da2d5c636f868f7741d5c736b34cdfc9fae3f2f104bc9dc655b963def784dc",
        licence="CC-BY-4.0", attribution="Phhofm (model), musl (HFA2k dataset) - https://github.com/Phhofm/models/tree/main/2xHFA2kCompact",
        url="https://github.com/Phhofm/models/raw/main/2xHFA2kCompact/2xHFA2kCompact.pth", num_conv=16, scale=2),
    "RealESRGAN_x4plus_anime_6B": dict(
        family="rrdb", file="RealESRGAN_x4plus_anime_6B.pth", sha256="f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        licence="BSD-3-Clause", attribution="Xintao Wang et al., Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN)",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", num_block=6, scale=4),
    "4xHFA2k": dict(
        family="rrdb", file="4xHFA2k.pth", sha256="35dfd9f6e9d2d264f0e79c6a054798a5e71b1c752bd8b668786c01ebd62fe2b0",
        licence="CC-BY-4.0", attribution="Phhofm (model), musl (HFA2k dataset) - https://github.com/Phhofm/models/tree/main/4xHFA2k",
        url="https://github.com/Phhofm/models/raw/main/4xHFA2k/4xHFA2k.pth", num_block=23, scale=4),
    "RealESRGAN_x4plus": dict(
        family="rrdb", file="RealESRGAN_x4plus.pth", sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        licence="BSD-3-Clause", attribution="Xintao Wang et al., Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN)",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", num_block=23, scale=4),
}

# Real-CUGAN (bilibili/ailab, MIT): the 11 checkpoints of updated_weights.zip (zip sha256 99a8ce2e4a6ce0548668879f148b3db3e143201d3df42c825a4143490396da53,
# https://github.com/bilibili/ailab/releases/download/Real-CUGAN/updated_weights.zip). Model name = realcugan-<file without "-latest" and ".pth">.
CUGAN_SHA256 = {
    "up2x-latest-conservative.pth": "6cfe3b23687915d08ba96010f25198d9cfe8a683aa4131f1acf7eaa58ee1de93",
    "up2x-latest-denoise1x.pth": "2e783c39da6a6394fbc250fdd069c55eaedc43971c4f2405322f18949ce38573",
    "up2x-latest-denoise2x.pth": "8188b3faef4258cf748c59360cbc8086ebedf4a63eb9d5d6637d45f819d32496",
    "up2x-latest-denoise3x.pth": "0a14739f3f5fcbd74ec3ce2806d13a47916c916b20afe4a39d95f6df4ca6abd8",
    "up2x-latest-no-denoise.pth": "f491f9ecf6964ead9f3a36bf03e83527f32c6a341b683f7378ac6c1e2a5f0d16",
    "up3x-latest-conservative.pth": "f6ea5fd20380413beb2701182483fd80c2e86f3b3f08053eb3df4975184aefe3",
    "up3x-latest-denoise3x.pth": "39f1e6e90d50e5528a63f4ba1866bad23365a737cbea22a80769b2ec4c1c3285",
    "up3x-latest-no-denoise.pth": "763f0a87e70d744673f1a41db5396d5f334d22de97fff68ffc40deb91404a584",
    "up4x-latest-conservative.pth": "a8c8185def699b0883662a02df0ef2e6db3b0275170b6cc0d28089b64b273427",
    "up4x-latest-denoise3x.pth": "42bd8fcdae37c12c5b25ed59625266bfa65780071a8d38192d83756cb85e98dd",
    "up4x-latest-no-denoise.pth": "aaf3ef78a488cce5d3842154925eb70ff8423b8298e2cd189ec66eb7f6f66fae",
}
for _file, _sha in CUGAN_SHA256.items():
    MODELS["realcugan-" + _file[:-4].replace("-latest", "")] = dict(
        family="cugan", file=_file, sha256=_sha, licence="MIT", scale=int(_file[2]),
        attribution="bilibili, Real-CUGAN (https://github.com/bilibili/ailab/tree/main/Real-CUGAN)",
        url="https://github.com/bilibili/ailab/releases/download/Real-CUGAN/updated_weights.zip")

# Community models (OpenModelDB, https://openmodeldb.info), converted whatever their licence: the licence of each is recorded exactly (SPDX id of
# OpenModelDB's `license` field, confirmed against the author's own page where one exists) and travels with the converted weights, which are
# published under that same licence. NC / NC-SA models are NOT free for commercial use; NC-SA also requires the converted weights to be shared under
# NC-SA.
MODELS.update({
    "2x-AnimeJaNai-HD-V3-Compact": dict(
        family="srvgg", file="2x_AnimeJaNai_HD_V3_Compact.pth", sha256="af7307eee19e5982a8014dd0e4650d3bde2e25aa78d2105a4bdfd947636e4c8f",
        licence="CC-BY-NC-SA-4.0", attribution="the-database (AnimeJaNai HD V3, https://github.com/the-database/mpv-upscale-2x_animejanai)",
        url="https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip", num_conv=16, scale=2),
    "2x-AnimeJaNai-HD-V3-UltraCompact": dict(
        family="srvgg", file="2x_AnimeJaNai_HD_V3_UltraCompact.pth", sha256="7c74ae2f919a31b96a08afc7dee37f1d1bae8b80844b7cc24ee82d43efd64110",
        licence="CC-BY-NC-SA-4.0", attribution="the-database (AnimeJaNai HD V3, https://github.com/the-database/mpv-upscale-2x_animejanai)",
        url="https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip", num_conv=8, scale=2),
    "4x-AnimeSharp": dict(
        family="rrdb", file="4x-AnimeSharp.pth", sha256="e7a7de2dafd7331c1992862bbbcd9e9712a9f9f8e6303f0aaa59b4341d359bab",
        licence="CC-BY-NC-SA-4.0", attribution="Kim2091 (4x-AnimeSharp, aka 4x-TextSharpV1; interpolation of 4x-UltraSharp and 4x-TextSharp-v0.5)",
        url="https://huggingface.co/Kim2091/AnimeSharp/resolve/main/4x-AnimeSharp.pth", num_block=23, scale=4),
    "4x-IllustrationJaNai-V1-ESRGAN": dict(
        family="rrdb", file="4x_IllustrationJaNai_V1_ESRGAN_135k.pth", sha256="c67e76c4b5f0474d5116e5f3885202d1bee68187e1389f82bb90baace24152f8",
        licence="CC-BY-NC-SA-4.0", attribution="the-database (IllustrationJaNai V1, https://github.com/the-database/MangaJaNai)",
        url="https://github.com/the-database/MangaJaNai/releases/download/1.0.0/IllustrationJaNai_V1_ModelsOnly.zip", num_block=23, scale=4),
    "2x-AniScale-2-Compact": dict(
        family="srvgg", file="2x_AniScale2S_Compact_i8_60K.pth", sha256="916ddf99eac77008834a8aeb3dc74b64b17eee02932c18bca93cfa093106e85d",
        licence="CC-BY-NC-4.0", attribution="Sirosky (AniScale 2, https://github.com/Sirosky/Upscale-Hub)",
        url="https://github.com/Sirosky/Upscale-Hub/releases/download/AniScale2/2x_AniScale2S_Compact_i8_60K.pth", num_conv=16, scale=2),
    "2x-Ani4Kv2-Compact": dict(
        family="srvgg", file="2x_Ani4Kv2_G6i2_Compact_107500.pth", sha256="fe99290e9e4f95424219566dbe159184a123587622cc00bc632b1eecbd07d7a4",
        licence="CC-BY-NC-4.0", attribution="Sirosky (Ani4K v2, https://github.com/Sirosky/Upscale-Hub)",
        url="https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth", num_conv=16, scale=2),
})

# Where the licence text of each model is, and the revision of the source it comes from (recorded in the output; PUBLISH-FACTS.md lists them).
LICENCE_URL = {
    "BSD-3-Clause": "https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE",
    "MIT": "https://github.com/bilibili/ailab/blob/main/Real-CUGAN/LICENSE",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode",
}
REVISION = {
    "realesr-animevideov3": "Real-ESRGAN release v0.2.5.0 (repo master a4abfb2979a7bbff3f69f58f58ae324608821e27)",
    "RealESRGAN_x4plus_anime_6B": "Real-ESRGAN release v0.2.2.4 (repo master a4abfb2979a7bbff3f69f58f58ae324608821e27)",
    "RealESRGAN_x4plus": "Real-ESRGAN release v0.1.0 (repo master a4abfb2979a7bbff3f69f58f58ae324608821e27)",
    "2xHFA2kCompact": "Phhofm/models main 43a9792f0b7fda901216fbcceb925af9885eafbd",
    "4xHFA2k": "Phhofm/models main 43a9792f0b7fda901216fbcceb925af9885eafbd",
    "2x-AnimeJaNai-HD-V3-Compact": "mpv-upscale-2x_animejanai release 3.0.0, 2x_AnimeJaNai_HD_V3_ModelsOnly.zip sha256 50eefb2b657a19934f33ca002ab8f701b5c960566bd54b23f658bdeb19d7788f",
    "2x-AnimeJaNai-HD-V3-UltraCompact": "mpv-upscale-2x_animejanai release 3.0.0, 2x_AnimeJaNai_HD_V3_ModelsOnly.zip sha256 50eefb2b657a19934f33ca002ab8f701b5c960566bd54b23f658bdeb19d7788f",
    "4x-AnimeSharp": "Hugging Face Kim2091/AnimeSharp commit 7696d95ced82b0c1f2a41f6ac73336133f0a90e1",
    "4x-IllustrationJaNai-V1-ESRGAN": "MangaJaNai release 1.0.0, IllustrationJaNai_V1_ModelsOnly.zip sha256 6f5496f5ded597474290403de73d7a46c3f8ed328261db2e6ff830a415a6f60b",
    "2x-AniScale-2-Compact": "Sirosky/Upscale-Hub release AniScale2",
    "2x-Ani4Kv2-Compact": "Sirosky/Upscale-Hub release Ani4K-v2",
}
for _name, _spec in MODELS.items():
    _spec["licence_url"] = LICENCE_URL[_spec["licence"]]
    _spec["revision"] = REVISION.get(_name, "bilibili/ailab release Real-CUGAN, updated_weights.zip sha256 99a8ce2e4a6ce0548668879f148b3db3e143201d3df42c825a4143490396da53 (repo main 2799af78ef105b414cc4b796c67c8511acdcdf6f)")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_of(path):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if isinstance(sd, dict) and key in sd:
            return sd[key], key
    return sd, "(flat)"


def remap_old_esrgan(sd):
    """Old ESRGAN layout (model.0, model.1.sub.N.RDBk.convJ.0, model.<3|6|8|10>) -> RRDBNet names (the mapping spandrel inverts)."""
    out = {}
    nb = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"model\.1\.sub\.(\d+)\.RDB", k)))
    fixed = {"model.0": "conv_first", f"model.1.sub.{nb}": "conv_body", "model.3": "conv_up1", "model.6": "conv_up2",
             "model.8": "conv_hr", "model.10": "conv_last"}
    for k, v in sd.items():
        m = re.fullmatch(r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0\.(weight|bias)", k)
        if m:
            out[f"body.{m.group(1)}.rdb{m.group(2)}.conv{m.group(3)}.{m.group(4)}"] = v
            continue
        m = re.fullmatch(r"(model\.[\d.sub]+?)\.(weight|bias)", k)
        if m and m.group(1) in fixed:
            out[f"{fixed[m.group(1)]}.{m.group(2)}"] = v
            continue
        raise SystemExit(f"old ESRGAN layout: unexpected key {k}")
    return out


def convert_srvgg(sd, spec):
    out = {}
    for k, v in sd.items():
        if v.ndim == 4:
            out[k] = v.permute(0, 2, 3, 1)
        else:
            out[k] = v
    n_conv = sum(1 for v in sd.values() if v.ndim == 4) - 2
    if n_conv != spec["num_conv"]:
        raise SystemExit(f"expected {spec['num_conv']} body convs, found {n_conv}")
    last = max(int(k.split(".")[1]) for k in sd)
    if sd[f"body.{last}.weight"].shape[0] != 3 * spec["scale"] ** 2:
        raise SystemExit("last conv does not match the scale")
    return out


def convert_rrdb(sd, spec):
    if "conv_first.weight" not in sd:
        sd = remap_old_esrgan(sd)
    nb = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"body\.(\d+)\.rdb", k)))
    if nb != spec["num_block"]:
        raise SystemExit(f"expected {spec['num_block']} RRDB blocks, found {nb}")
    expect = 2 * (1 + 15 * nb + 5)
    if len(sd) != expect:
        raise SystemExit(f"expected {expect} tensors, found {len(sd)}")
    return {k: (v.permute(0, 2, 3, 1) if v.ndim == 4 else v) for k, v in sd.items()}


def convert_cugan(sd, spec):
    """UpCunet (Real-CUGAN): Conv2d [out, in, kh, kw] -> [out, kh, kw, in]; the ConvTranspose2d layers (unet1.conv2_up, unet1.conv_bottom,
    unet2.conv3_up, unet2.conv4_up; torch [in, out, kh, kw]) -> [out, kh, kw, in], the layout MLX's conv_transpose2d reads."""
    transposed = {"unet1.conv2_up", "unet1.conv_bottom", "unet2.conv3_up", "unet2.conv4_up"}
    if "pro" in sd:
        raise SystemExit("a 'pro' checkpoint (shifted value range) is not supported")
    scale = 4 if "conv_final.weight" in sd else (3 if sd["unet1.conv_bottom.weight"].shape[-1] == 5 else 2)
    if scale != spec["scale"]:
        raise SystemExit(f"checkpoint is an up{scale}x net, expected up{spec['scale']}x")
    if len(sd) != (62 if scale == 4 else 60):
        raise SystemExit(f"unexpected tensor count {len(sd)}")
    out = {}
    for k, v in sd.items():
        if v.ndim == 4:
            out[k] = v.permute(1, 2, 3, 0) if k.rsplit(".", 1)[0] in transposed else v.permute(0, 2, 3, 1)
        else:
            out[k] = v
    return out


FAMILIES = {"srvgg": convert_srvgg, "rrdb": convert_rrdb, "cugan": convert_cugan}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--src", required=True, help="the official checkpoint file")
    ap.add_argument("--out", default=None, help="default: $QUANTUM_DEV_DATA/QU/weights/anime")
    a = ap.parse_args()
    if a.out is None:
        if not os.environ.get("QUANTUM_DEV_DATA"):
            sys.exit("set QUANTUM_DEV_DATA (the folder that holds QU/...) or pass --out")
        a.out = os.path.join(os.environ["QUANTUM_DEV_DATA"], "QU", "weights/anime")
    spec = MODELS[a.model]
    src_sha = sha256_file(a.src)
    if src_sha != spec["sha256"]:
        sys.exit(f"{a.src}: sha256 {src_sha} is not the pinned {spec['sha256']}")
    import torch
    from safetensors.torch import save_file
    sd, key = state_dict_of(a.src)
    conv = FAMILIES[spec["family"]](sd, spec)
    tensors = {k: v.detach().to(torch.float16).contiguous() for k, v in sorted(conv.items())}
    folder = os.path.join(a.out, a.model)
    os.makedirs(folder, exist_ok=True)
    dst = os.path.join(folder, "model.safetensors")
    meta = {"source_file": spec["file"], "source_sha256": src_sha, "source_url": spec["url"], "state_dict_key": key,
            "licence": spec["licence"], "licence_url": spec["licence_url"], "revision": spec["revision"], "attribution": spec["attribution"], "family": spec["family"], "dtype": "fp16",
            "layout": "conv weights [out, kh, kw, in]"}
    save_file(tensors, dst + ".partial", metadata=meta)
    os.replace(dst + ".partial", dst)
    info = dict(meta, model=a.model, tensors=len(tensors), params=sum(t.numel() for t in tensors.values()),
                output_sha256=sha256_file(dst), output_bytes=os.path.getsize(dst), torch=torch.__version__)
    with open(os.path.join(folder, "CONVERT.json"), "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(f"{a.model}: {len(tensors)} tensors, {info['output_bytes']} B, sha256 {info['output_sha256']} -> {dst}")


if __name__ == "__main__":
    main()
