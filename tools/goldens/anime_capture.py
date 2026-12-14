#!/usr/bin/env python3
"""Golden capture for the anime / illustration upscalers, from the OFFICIAL reference code, fp32 on CPU.

Reference code (unmodified files, pinned by sha256, fetched with --fetch into --ref):
  srvgg_arch.py     xinntao/Real-ESRGAN realesrgan/archs/srvgg_arch.py   (BSD-3-Clause)  SRVGGNetCompact
  rrdbnet_arch.py   XPixelGroup/BasicSR basicsr/archs/rrdbnet_arch.py     (Apache-2.0)    RRDBNet
  arch_util.py      XPixelGroup/BasicSR basicsr/archs/arch_util.py
  utils.py          xinntao/Real-ESRGAN realesrgan/utils.py               RealESRGANer.pre_process / tile_process / post_process
  upcunet_v3.py     bilibili/ailab Real-CUGAN/upcunet_v3.py (MIT)          UpCunet2x/3x/4x and RealWaifuUpScaler (Real-CUGAN: the tile_mode / cache_mode 0 code path of UpCunet2x/3x/4x.forward)
The files are loaded as they are. The packages they import but never use for inference (basicsr.ops.dcn, distutils.version,
basicsr.utils.registry / download_util / get_root_logger) are replaced by empty stand-ins, nothing else is patched.

Test pictures: crops of Pepper&Carrot pages by David Revoy, CC-BY 4.0 (https://www.peppercarrot.com/en/license/index.html), made into
low-resolution inputs by the anime study (4x bicubic to 320 px, `lr_imgc`; 2x track 640 px, `lr2xc`): three small whole-image
fixtures and one picture larger than one tile, run through the official RealESRGANer.tile_process.

Output per model, in <out>/<model>/ (the QU_GOLDENS layout, safetensors in NHWC float32, MLX layout):
  <case>.safetensors   `in` and `out` and every stage tensor (`conv<k>`, `shuffle` for srvgg; `conv_first`, `block<i>`, `conv_body`,
                       `conv_up1`, `conv_up2`, `conv_hr`, `conv_last` for rrdb), `out` = the official network output (unclamped), run with the stored fp16 weights held in fp32
  f64_<fixture>        the same network and input in float64 (sensitivity run, values stored as float32)
  meta.json            cases, tile settings, sha256 of every reference file and of the checkpoint, torch version, cross-check

usage: anime_capture.py <model> --src <checkpoint.pth> --ref <dir> --inputs <study input dir> [--out <dir>] (default $QUANTUM_DEV_DATA/QU/goldens/anime) [--fetch]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import anime_convert  # noqa: E402  (the converter's MODELS table: checkpoint pins and the old-ESRGAN key remap)

REFS = {
    "srvgg_arch.py": ("https://raw.githubusercontent.com/xinntao/Real-ESRGAN/master/realesrgan/archs/srvgg_arch.py", "7419a75e789ca09295266563d74a6d7c08d6c24502af6b0a919b1811d0a0be59"),
    "rrdbnet_arch.py": ("https://raw.githubusercontent.com/XPixelGroup/BasicSR/master/basicsr/archs/rrdbnet_arch.py", "6aa8eb3f77e918b90eeff4ebfaf8745abe0c40eb8fcc03abbc1928693d70ab58"),
    "arch_util.py": ("https://raw.githubusercontent.com/XPixelGroup/BasicSR/master/basicsr/archs/arch_util.py", "be2cec6482fba5455cc1f03ff40da84a89e27feadf886018a4fa7b97b8a1bb55"),
    "utils.py": ("https://raw.githubusercontent.com/xinntao/Real-ESRGAN/master/realesrgan/utils.py", "185df0ef68f96891bdbb99280aac5b8b62fd4e4baac74bad37f53cf408668db1"),
    "upcunet_v3.py": ("https://raw.githubusercontent.com/bilibili/ailab/main/Real-CUGAN/upcunet_v3.py", "ef6c4e433bcac37b75ffba0a4044987ddd3ecfe7765a74a3c93887954e45562b"),
}

# whole-image fixtures: (case, study input, crop x, y), size per family; the tiled case: study input, tile, tile_pad, crop size
FIXTURES = [("fix1_flat", "lr_imgc/01.png", 96, 80), ("fix2_texture", "lr_imgc/02.png", 120, 60), ("fix3_faces", "lr_imgc/03.png", 40, 100)]
SIZE = {"srvgg": (64, 48), "rrdb": (48, 32)}
TILED = {"srvgg": dict(src="lr2xc_03.png", tile=320, pad=32, w=400, h=336), "rrdb": dict(src="lr2xc_03.png", tile=192, pad=24, w=250, h=210)}


# Real-CUGAN: fixtures whole-picture (tile_mode 0; the third one has an odd size so the pad-to-multiple path is exercised) and one
# picture run in the official tiled mode (tile_mode 2: the SE means are the mean of the per-tile means, cache_mode 0)
CUGAN_FIXTURES = [("fix1_flat", "lr_imgc/01.png", 96, 80, 64, 48), ("fix2_texture", "lr_imgc/02.png", 120, 60, 64, 48), ("fix3_faces", "lr_imgc/03.png", 40, 100, 61, 45)]
CUGAN_TILED = dict(src="lr2xc_03.png", w=317, h=283, tile_mode=2)
CUGAN_TAPS = ["unet1.conv1", "unet1.conv2", "unet1.conv_bottom", "unet2.conv1", "unet2.conv2", "unet2.conv3", "unet2.conv4",
              "unet2.conv5", "unet2.conv_bottom"]


def capture_cugan(a, spec):
    import copy
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from safetensors.torch import save_file
    sha = REFS["upcunet_v3.py"][1]
    if sha256_file(os.path.join(a.ref, "upcunet_v3.py")) != sha:
        sys.exit("upcunet_v3.py: not the pinned reference file (use --fetch)")
    sp = importlib.util.spec_from_file_location("upcunet_v3", os.path.join(a.ref, "upcunet_v3.py"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules["upcunet_v3"] = mod
    sp.loader.exec_module(mod)
    s = spec["scale"]
    unit, pre = {2: (2, 18), 3: (4, 14), 4: (2, 19)}[s]
    sd = torch.load(a.src, map_location="cpu", weights_only=True)
    sd = {k: v.float().half().float() for k, v in sd.items()}    # the stored fp16 values held in fp32 (see the srvgg / rrdb notes)
    model = getattr(mod, f"UpCunet{s}x")()
    model.load_state_dict(sd, strict=True)
    model = model.float().eval()
    orig = torch.load(a.src, map_location="cpu", weights_only=True)
    model_orig = getattr(mod, f"UpCunet{s}x")()
    model_orig.load_state_dict(orig, strict=True)
    model_orig = model_orig.float().eval()

    taps, lists = {}, {"u1": [], "u2": [], "cf": []}
    def get(name):
        m = model
        for part in name.split("."):
            m = getattr(m, part)
        return m
    for name in CUGAN_TAPS:
        get(name).register_forward_hook(lambda _m, _i, o, name=name: taps.__setitem__(name, nhwc(o.clone())))
    # raw outputs of the last layers, in call order (one entry per tile in the tiled mode)
    model.unet1.conv_bottom.register_forward_hook(lambda _m, _i, o: lists["u1"].append(o.detach().clone()))
    model.unet2.conv_bottom.register_forward_hook(lambda _m, _i, o: lists["u2"].append(o.detach().clone()))
    if s == 4:
        def final_hook(_m, _i, o):
            lists["cf"].append(o.detach().clone())
            taps["conv_final"] = nhwc(o.clone())
        model.conv_final.register_forward_hook(final_hook)

    def assemble_tile(u1, u2, cf):
        """The float tile the official code turns into uint8: (unet1 output cropped by 20) + unet2 output [-> conv_final -> crop 1 -> PixelShuffle(2)]."""
        x = u2 + F.pad(u1, (-20, -20, -20, -20))
        if s == 4:
            x = model.ps(F.pad(cf, (-1, -1, -1, -1)))
        return x

    def png(path, x, y, cw, ch):
        im = Image.open(os.path.join(a.inputs, path)).convert("RGB").crop((x, y, x + cw, y + ch))
        return torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous()

    folder = os.path.join(a.out, a.model)
    os.makedirs(folder, exist_ok=True)
    cases = []
    m64 = copy.deepcopy(model).double()
    for name, path, x, y, w, h in CUGAN_FIXTURES:
        inp = png(path, x, y, w, h)
        for l in lists.values(): l.clear()
        taps.clear()
        with torch.no_grad():
            res = model(inp, 0, 0, 1, False)
        out = assemble_tile(lists["u1"][0], lists["u2"][0], lists["cf"][0] if s == 4 else None)
        out = out[:, :, :h * s, :w * s]
        if s == 4:
            out = out + F.interpolate(inp, scale_factor=4, mode="nearest")
        u8 = (out * 255).round().clamp(0, 255).byte()
        mism = int((u8 != res).sum())
        if mism: sys.exit(f"{name}: float glue differs from the official uint8 output in {mism} values")
        t = dict(taps); t["in"] = nhwc(inp); t["out"] = nhwc(out); t["out_u8"] = nhwc(res.float())
        save_file(t, os.path.join(folder, f"{name}.safetensors"))
        for l in lists.values(): l.clear()
        taps.clear()
        with torch.no_grad():
            m64(inp.double(), 0, 0, 1, False)
        # (the float64 net's hooks were copied with deepcopy and fire into the same dicts)
        o64 = assemble_tile(lists["u1"][0], lists["u2"][0], lists["cf"][0] if s == 4 else None)[:, :, :h * s, :w * s]
        if s == 4:
            o64 = o64 + F.interpolate(inp.double(), scale_factor=4, mode="nearest")
        t64 = dict(taps); t64["in"] = nhwc(inp); t64["out"] = nhwc(o64)
        save_file(t64, os.path.join(folder, f"f64_{name}.safetensors"))
        cases.append(dict(case=name, kind="whole", tile_mode=0, source=path, crop=[x, y, w, h], stages=sorted(t)))
        print(name, tuple(out.shape), "float glue == official uint8", flush=True)

    # the tiled mode: forward(x, tile_mode=2, cache_mode=0, alpha=1, pro=False), exactly as RealWaifuUpScaler calls it
    T = CUGAN_TILED
    inp = png(T["src"], 0, 0, T["w"], T["h"])
    h0, w0 = inp.shape[2:]
    for l in lists.values(): l.clear()
    taps.clear()
    with torch.no_grad():
        res = model(inp, T["tile_mode"], 0, 1, False)
    tm = min(min(h0, w0) // 128, T["tile_mode"])
    t2 = tm * unit
    crop = (((h0 - 1) // t2 * t2 + t2) // tm, ((w0 - 1) // t2 * t2 + t2) // tm)
    ph = ((h0 - 1) // crop[0] + 1) * crop[0]
    pw = ((w0 - 1) // crop[1] + 1) * crop[1]
    full = torch.zeros((1, 3, ph * s, pw * s))
    tile = 0
    for i in range(0, ph, crop[0]):
        for j in range(0, pw, crop[1]):
            x = assemble_tile(lists["u1"][tile], lists["u2"][tile], lists["cf"][tile] if s == 4 else None)
            if s == 4:
                x00c = inp[:, :, i:i + crop[0], j:j + crop[1]]
                x[:, :, :x00c.shape[2] * 4, :x00c.shape[3] * 4] += F.interpolate(x00c, scale_factor=4, mode="nearest")
            full[:, :, i * s:i * s + crop[0] * s, j * s:j * s + crop[1] * s] = x
            tile += 1
    assert tile == len(lists["u1"])
    out = full[:, :, :h0 * s, :w0 * s]
    mism = int(((out * 255).round().clamp(0, 255).byte() != res).sum())
    if mism: sys.exit(f"tiled: float glue differs from the official uint8 output in {mism} values")
    save_file({"in": nhwc(inp), "out": nhwc(out), "out_u8": nhwc(res.float())}, os.path.join(folder, "tiled.safetensors"))
    cases.append(dict(case="tiled", kind="tile_mode", tile_mode=T["tile_mode"], cache_mode=0, alpha=1, tiles=tile, crop_size=list(crop),
                      source=T["src"], crop=[0, 0, w0, h0], stages=["in", "out", "out_u8"]))
    print("tiled", tuple(out.shape), tile, "tiles; float glue == official uint8", flush=True)
    with torch.no_grad():
        for l in lists.values(): l.clear()
        taps.clear()
        whole = model_orig(png(CUGAN_FIXTURES[0][1], CUGAN_FIXTURES[0][2], CUGAN_FIXTURES[0][3], 64, 48), 0, 0, 1, False)
        w16 = model(png(CUGAN_FIXTURES[0][1], CUGAN_FIXTURES[0][2], CUGAN_FIXTURES[0][3], 64, 48), 0, 0, 1, False)
    rounding_u8 = int((whole.int() - w16.int()).abs().max())
    meta = dict(model=a.model, family="cugan", scale=s, checkpoint_sha256=spec["sha256"], torch=torch.__version__,
                reference={n: dict(url=u, sha256=h) for n, (u, h) in REFS.items()}, dtype="float32", device="cpu",
                layout="NHWC float32 safetensors", cases=cases, weights="the stored fp16 values (anime_convert.py) held in fp32",
                call="UpCunet%dx.forward(x, tile_mode, cache_mode=0, alpha=1, pro=False) as RealWaifuUpScaler.__call__ calls it" % s,
                fp16_weight_rounding_output_max_u8=rounding_u8,
                fixtures_credit="Pepper&Carrot, David Revoy, CC-BY 4.0 (peppercarrot.com), via the anime study's lr_imgc / lr2xc inputs")
    json.dump(meta, open(os.path.join(folder, "meta.json"), "w"), indent=1, sort_keys=True)


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch(ref):
    import urllib.request
    os.makedirs(ref, exist_ok=True)
    for name, (url, sha) in REFS.items():
        p = os.path.join(ref, name)
        if not os.path.exists(p):
            urllib.request.urlretrieve(url, p)
        if sha256_file(p) != sha:
            sys.exit(f"{p}: sha256 differs from the pinned reference file")


def load_reference(ref):
    """Imports the official files by path; returns (SRVGGNetCompact, RRDBNet, RealESRGANer)."""
    for name, (_, sha) in REFS.items():
        if sha256_file(os.path.join(ref, name)) != sha:
            sys.exit(f"{name}: not the pinned reference file (use --fetch)")
    from packaging.version import Version

    class LooseVersion:  # distutils.version stand-in, used only by arch_util's module-level version test
        def __init__(self, v): self.v = Version(v.split("+")[0])
        def __ge__(self, o): return self.v >= o.v
        def __lt__(self, o): return self.v < o.v

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Registry:
        def register(self, *a, **k):
            return lambda cls: cls

    stub("distutils"); stub("distutils.version", LooseVersion=LooseVersion)
    stub("basicsr"); stub("basicsr.ops"); stub("basicsr.ops.dcn", ModulatedDeformConvPack=object, modulated_deform_conv=None)
    stub("basicsr.utils", get_root_logger=lambda *a, **k: None)
    stub("basicsr.utils.registry", ARCH_REGISTRY=Registry())
    stub("basicsr.utils.download_util", load_file_from_url=None)
    archs = stub("basicsr.archs"); archs.__path__ = []

    def load(modname, fname):
        spec = importlib.util.spec_from_file_location(modname, os.path.join(ref, fname))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod

    load("basicsr.archs.arch_util", "arch_util.py")
    rr = load("basicsr.archs.rrdbnet_arch", "rrdbnet_arch.py")
    sv = load("realesrgan_srvgg_arch", "srvgg_arch.py")
    ut = load("realesrgan_utils", "utils.py")
    return sv.SRVGGNetCompact, rr.RRDBNet, ut.RealESRGANer


def nhwc(t):
    return t.detach().permute(0, 2, 3, 1).contiguous().float().cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(anime_convert.MODELS))
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", default=None, help="default: $QUANTUM_DEV_DATA/QU/goldens/anime")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        if not os.environ.get("QUANTUM_DEV_DATA"):
            sys.exit("set QUANTUM_DEV_DATA (the folder that holds QU/...) or pass --out")
        a.out = os.path.join(os.environ["QUANTUM_DEV_DATA"], "QU", "goldens/anime")
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    spec = anime_convert.MODELS[a.model]
    fam = spec["family"]
    if anime_convert.sha256_file(a.src) != spec["sha256"]:
        sys.exit("checkpoint sha256 is not the pinned one")
    if a.fetch:
        fetch(a.ref)
    if fam == "cugan":
        return capture_cugan(a, spec)
    SRVGG, RRDB, Upsampler = load_reference(a.ref)

    sd, key = anime_convert.state_dict_of(a.src)
    if fam == "rrdb" and "conv_first.weight" not in sd:
        sd = anime_convert.remap_old_esrgan(sd)
    scale = spec["scale"]

    def build():
        if fam == "srvgg":
            return SRVGG(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=spec["num_conv"], upscale=scale, act_type="prelu")
        return RRDB(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=spec["num_block"], num_grow_ch=32, scale=scale)

    # The engine stores fp16 weights (anime_convert.py), so the reference runs the official network with exactly those values held in
    # fp32: parity then measures the port, not the fp16 rounding of the stored weights (that rounding is measured below and recorded).
    sd_original = sd
    sd = {k: v.float().half().float() for k, v in sd_original.items()}
    model = build()
    model.load_state_dict(sd, strict=True)
    model = model.float().eval()
    model_original = build()
    model_original.load_state_dict(sd_original, strict=True)
    model_original = model_original.float().eval()

    # stage taps (forward hooks; activation outputs are cloned when the hook fires, ReLU may be in place)
    taps = {}
    def tap(name):
        def h(_m, _i, o): taps[name] = nhwc(o.clone())
        return h
    if fam == "srvgg":
        nc = spec["num_conv"]
        for k in range(nc + 2):
            model.body[(2 * k + 1) if k <= nc else (2 * k)].register_forward_hook(tap(f"conv{k}"))
        model.upsampler.register_forward_hook(tap("shuffle"))
    else:
        model.conv_first.register_forward_hook(tap("conv_first"))
        for i, b in enumerate(model.body):
            b.register_forward_hook(tap(f"block{i}"))
        for n in ("conv_body", "conv_up1", "conv_up2", "conv_hr", "conv_last"):
            getattr(model, n).register_forward_hook(tap(n))

    folder = os.path.join(a.out, a.model)
    os.makedirs(folder, exist_ok=True)
    cases = []
    w, h = SIZE[fam]

    def png(path, x, y, cw, ch):
        im = Image.open(os.path.join(a.inputs, path)).convert("RGB").crop((x, y, x + cw, y + ch))
        return torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous()

    import copy
    m64 = copy.deepcopy(model).double()    # sensitivity runs: the same fixtures through the official network in float64
    for name, path, x, y in FIXTURES:
        inp = png(path, x, y, w, h)
        taps.clear()
        with torch.no_grad():
            out = model(inp)
        t = dict(taps); t["in"] = nhwc(inp); t["out"] = nhwc(out)
        save_file(t, os.path.join(folder, f"{name}.safetensors"))
        taps.clear()
        with torch.no_grad():
            out64 = m64(inp.double())
        t64 = dict(taps); t64["in"] = nhwc(inp); t64["out"] = nhwc(out64)   # float64 values stored as float32
        save_file(t64, os.path.join(folder, f"f64_{name}.safetensors"))
        cases.append(dict(case=name, kind="whole", source=path, crop=[x, y, w, h], stages=sorted(t)))
        print(name, tuple(out.shape), flush=True)

    # the picture larger than one tile: the official tile_process (windows clipped to the picture, tile_pad halo), as RealESRGANer runs it
    T = TILED[fam]
    inp = png(T["src"], 0, 0, T["w"], T["h"])
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"{a.model}-ref.pth")
    torch.save({"params_ema": sd}, tmp)
    up = Upsampler(scale=scale, model_path=tmp, model=build(), tile=T["tile"], tile_pad=T["pad"], pre_pad=0, half=False,
                   device=torch.device("cpu"))
    os.remove(tmp)
    up.pre_process(inp[0].permute(1, 2, 0).numpy())
    with torch.no_grad():
        up.tile_process()
    tiled = up.post_process()
    save_file({"in": nhwc(inp), "out": nhwc(tiled)}, os.path.join(folder, "tiled.safetensors"))
    cases.append(dict(case="tiled", kind="tile_process", source=T["src"], crop=[0, 0, T["w"], T["h"]], tile=T["tile"], tile_pad=T["pad"], stages=["in", "out"]))
    # the same picture through the whole network: how far official tiling is from whole-image (halo against receptive field)
    with torch.no_grad():
        whole = model(inp)
    tile_vs_whole = float((tiled - whole).abs().max() / whole.abs().max())
    print("tiled", tuple(tiled.shape), "tile_process vs whole-image max rel", tile_vs_whole, flush=True)

    x0 = png(FIXTURES[0][1], FIXTURES[0][2], FIXTURES[0][3], w, h)
    with torch.no_grad():
        rounding = float((model_original(x0) - model(x0)).abs().max())

    cross = None
    if fam == "rrdb" and key == "(flat)":   # the old layout: also run an independent loader (spandrel) on the original file
        try:
            from spandrel import ModelLoader
            m2 = ModelLoader().load_from_file(a.src).model.float().eval()
            x = png(FIXTURES[0][1], FIXTURES[0][2], FIXTURES[0][3], w, h)
            with torch.no_grad():
                cross = float((m2(x) - model_original(x)).abs().max())
        except Exception as e:  # recorded, never hidden
            cross = f"spandrel cross-check failed: {e}"

    meta = dict(model=a.model, family=fam, scale=scale, checkpoint_sha256=spec["sha256"], state_dict_key=key, torch=torch.__version__,
                reference={n: dict(url=u, sha256=s) for n, (u, s) in REFS.items()},
                dtype="float32", device="cpu", layout="NHWC float32 safetensors", cases=cases,
                tile_process_vs_whole_max_rel=tile_vs_whole, fp16_weight_rounding_output_max_abs=rounding,
                weights="the stored fp16 values (anime_convert.py) held in fp32", spandrel_cross_check_max_abs=cross,
                fixtures_credit="Pepper&Carrot, David Revoy, CC-BY 4.0 (peppercarrot.com), via the anime study's lr_imgc / lr2xc inputs")
    json.dump(meta, open(os.path.join(folder, "meta.json"), "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
