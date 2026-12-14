#!/usr/bin/env python3
"""Golden capture for the photo upscalers (DRCT-L RealWebPhoto, DAT-2, HAT-L, SwinIR-L), from the OFFICIAL reference code, fp32 on CPU.

Reference code (unmodified files, pinned by sha256, fetched with --fetch into --ref; see REFS):
  DRCT_arch.py      ming053l/DRCT drct/archs/DRCT_arch.py                         (MIT)       the network
  drct_model.py     ming053l/DRCT drct/models/drct_model.py                                   DRCTModel.pre_process / process / tile_process / post_process
  arch_util.py      XPixelGroup/BasicSR basicsr/archs/arch_util.py                            the helpers the arch files import (to_2tuple, trunc_normal_)
The files are loaded as they are, and the official model class's own methods run the pictures. The packages they import but never use
for inference (basicsr registries, the SRModel base class, metrics) are replaced by empty stand-ins, nothing else is patched.
spandrel is used only as a cross-check.

Test pictures: crops of the img-sr study's low-resolution inputs (`clean_lynx_LR`, `jpeg_shop_LR`, `noisy_night_LR`,
`text_arch_shop_LR`): 4x bicubic reductions (the jpeg one JPEG q30) of Wikimedia Commons pictures released as CC0. Three small whole-picture fixtures (one with an odd size, which takes the official reflect
padding) and one picture larger than one tile, run through the official tile_process.

Output per model, in <out>/<model>/ (the QU_GOLDENS layout, safetensors in NHWC float32, MLX layout):
  <case>.safetensors   `in`, `out` (the official output after the official padding and cropping, unclamped), `padded_input` and every
                       stage tensor the family taps; tiled.safetensors also holds `out_whole` (the same picture through the whole network)
  f64_<case>           the same network and input in float64 (sensitivity run, values stored as float32)
  meta.json            cases, tile settings, sha256 of every reference file and of the checkpoint, torch version, cross-checks

usage: photo_capture.py <model> --src <checkpoint> --ref <dir> --inputs <img-sr/in dir> [--out <dir>] (default $QUANTUM_DEV_DATA/QU/goldens/photo) [--fetch]
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import photo_convert  # noqa: E402  (the converter's MODELS table: checkpoint pins)

DRCT_COMMIT = "c0a8b51e69241cf7f8ae598053235ff498517935"
DAT_COMMIT = "1645c64fad7c94d94abd090bd1319eec1f26f7cc"
HAT_COMMIT = "1638a9a822581657811867bf670717f8371fc3e5"
SWINIR_COMMIT = "6545850fbf8df298df73d81f3e8cba638787c8bd"
REFS = {
    "DRCT_arch.py": (f"https://raw.githubusercontent.com/ming053l/DRCT/{DRCT_COMMIT}/drct/archs/DRCT_arch.py",
                     "d70fee3763fab71fc8af44f0a476ebd847de1b10d4da110323df803904de18ca"),
    "drct_model.py": (f"https://raw.githubusercontent.com/ming053l/DRCT/{DRCT_COMMIT}/drct/models/drct_model.py",
                      "ca86143ab36daa42f2da22e3d43df79e57880396cf971de7014da2531c280389"),
    "arch_util.py": ("https://raw.githubusercontent.com/XPixelGroup/BasicSR/master/basicsr/archs/arch_util.py",
                     "be2cec6482fba5455cc1f03ff40da84a89e27feadf886018a4fa7b97b8a1bb55"),
    "dat_arch.py": (f"https://raw.githubusercontent.com/zhengchen1999/DAT/{DAT_COMMIT}/basicsr/archs/dat_arch.py",
                    "a32bd7195bc81938904bb7ed7dbe6a681c66fa7bd70bc37eeac7590f64cbebfd"),
    "dat_model.py": (f"https://raw.githubusercontent.com/zhengchen1999/DAT/{DAT_COMMIT}/basicsr/models/dat_model.py",
                     "8a28532a3e110a49c5923bc3434900e41c3ee042a947bd50e285d589676bdb95"),
    "hat_arch.py": (f"https://raw.githubusercontent.com/XPixelGroup/HAT/{HAT_COMMIT}/hat/archs/hat_arch.py",
                    "81d8cecf491975246c9ebb20480898c656f59de020f38b05daa68741e426117f"),
    "hat_model.py": (f"https://raw.githubusercontent.com/XPixelGroup/HAT/{HAT_COMMIT}/hat/models/hat_model.py",
                     "6e66abf3c3a6a697bfef038c7c3043b46c8c382d559f0196c67177cadbdeaae1"),
    "network_swinir.py": (f"https://raw.githubusercontent.com/JingyunLiang/SwinIR/{SWINIR_COMMIT}/models/network_swinir.py",
                          "9e143898679ebeebc5d2fc94ad1b89c38aa4a4d43da4e0fcba0f93e476994913"),
    "main_test_swinir.py": (f"https://raw.githubusercontent.com/JingyunLiang/SwinIR/{SWINIR_COMMIT}/main_test_swinir.py",
                            "812671208d948a7a36241aeb2cd7371dfb19cac9cd976c7bc296fd786ebfca2e"),
}
# the reference files each family needs (arch_util.py is shared)
FAMILY_FILES = {"drct": ["DRCT_arch.py", "drct_model.py", "arch_util.py"], "dat": ["dat_arch.py", "dat_model.py", "arch_util.py"],
                "hat": ["hat_arch.py", "hat_model.py", "arch_util.py"], "swinir": ["network_swinir.py", "main_test_swinir.py"]}

# whole-picture fixtures: (case, study input, crop x, y, w, h); the second has an odd size (the official reflect padding runs)
FIXTURES = [("fix1_lynx", "clean_lynx_LR.png", 96, 64, 64, 48),
            ("fix2_jpeg", "jpeg_shop_LR.png", 40, 60, 53, 37),
            ("fix3_night", "noisy_night_LR.png", 100, 120, 64, 48)]
# the picture larger than one tile, through the family's official tiling: DRCT tile_process (tile_size and tile_pad are multiples of every
# window grid); DAT `use_chop` (partitions of about 200 px with a 16 px shave, so the picture must exceed 200 px to be partitioned)
TILED = {"drct": dict(src="text_arch_shop_LR.png", x=20, y=10, w=150, h=120, tile_size=64, tile_pad=32),
         "dat": dict(src="text_arch_shop_LR.png", x=2, y=10, w=250, h=222),
         "hat": dict(src="text_arch_shop_LR.png", x=20, y=10, w=150, h=120, tile_size=64, tile_pad=32),
         # SwinIR main_test_swinir.py `--tile 64 --tile_overlap 32`
         "swinir": dict(src="text_arch_shop_LR.png", x=20, y=10, w=150, h=120, tile_size=64, tile_overlap=32)}

# model -> official architecture constructor arguments (the hyper-parameters spandrel detects from the checkpoint)
ARCH = {
    "drct-l-realwebphoto-v4": dict(family="drct", window=16, scale=4, args=dict(
        img_size=64, patch_size=1, in_chans=3, embed_dim=180, depths=(6,) * 12, num_heads=(6,) * 12, window_size=16,
        compress_ratio=3, squeeze_factor=30, conv_scale=0.01, overlap_ratio=0.5, mlp_ratio=2., qkv_bias=True, qk_scale=None,
        drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, ape=False, patch_norm=True, use_checkpoint=False, upscale=4,
        img_range=1., upsampler="pixelshuffle", resi_connection="1conv", gc=32)),
    "dat2-realwebphoto-v4": dict(family="dat", window=1, scale=4, args=dict(
        img_size=64, in_chans=3, embed_dim=180, split_size=[8, 32], depth=[6] * 6, num_heads=[6] * 6, expansion_factor=2.,
        qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, upscale=4, img_range=1.,
        resi_connection="1conv", upsampler="pixelshuffle")),
    # HAT-L (options/test/HAT-L_SRx4_ImageNet-pretrain.yml of the pinned HAT commit; the key shapes of the checkpoint agree: cab 180 -> 60, squeeze 30, mlp 360)
    "hat-l-nomos8k-otf": dict(family="hat", window=16, scale=4, args=dict(
        img_size=64, patch_size=1, in_chans=3, embed_dim=180, depths=(6,) * 12, num_heads=(6,) * 12, window_size=16,
        compress_ratio=3, squeeze_factor=30, conv_scale=0.01, overlap_ratio=0.5, mlp_ratio=2., qkv_bias=True, qk_scale=None,
        drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, ape=False, patch_norm=True, use_checkpoint=False, upscale=4,
        img_range=1., upsampler="pixelshuffle", resi_connection="1conv")),
    # 003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth: `define_model` of main_test_swinir.py, task real_sr with --large_model
    "swinir-l-real-gan-x4": dict(family="swinir", window=8, scale=4, args=dict(
        upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6] * 9, embed_dim=240, num_heads=[8] * 9,
        mlp_ratio=2, upsampler="nearest+conv", resi_connection="3conv")),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(ref, family):
    import urllib.request
    os.makedirs(ref, exist_ok=True)
    for name in FAMILY_FILES[family]:
        url, sha = REFS[name]
        p = os.path.join(ref, name)
        if not os.path.exists(p):
            urllib.request.urlretrieve(url, p)
        if sha256_file(p) != sha:
            sys.exit(f"{p}: sha256 differs from the pinned reference file")


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def load_module(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference(ref, family):
    """Imports the official files of `family` by path; returns (arch class, official model class)."""
    for name in FAMILY_FILES[family]:
        if sha256_file(os.path.join(ref, name)) != REFS[name][1]:
            sys.exit(f"{name}: not the pinned reference file (use --fetch)")
    from packaging.version import Version

    class LooseVersion:  # distutils.version stand-in, used only by arch_util's module-level version test
        def __init__(self, v): self.v = Version(v.split("+")[0])
        def __ge__(self, o): return self.v >= o.v
        def __lt__(self, o): return self.v < o.v

    class Registry:
        def register(self, *a, **k):
            return lambda cls: cls

    class SRModel:  # the BasicSR training base class: only subclassed by the official model file
        pass

    stub("distutils"); stub("distutils.version", LooseVersion=LooseVersion)
    stub("basicsr"); stub("basicsr.ops"); stub("basicsr.ops.dcn", ModulatedDeformConvPack=object, modulated_deform_conv=None)
    stub("basicsr.utils", get_root_logger=lambda *a, **k: None, imwrite=None, tensor2img=None)
    stub("basicsr.utils.registry", ARCH_REGISTRY=Registry(), MODEL_REGISTRY=Registry())
    stub("basicsr.utils.download_util", load_file_from_url=None)
    stub("basicsr.models"); stub("basicsr.models.sr_model", SRModel=SRModel)
    stub("basicsr.metrics", calculate_metric=None)
    archs = stub("basicsr.archs"); archs.__path__ = []
    load_module("basicsr.archs.arch_util", os.path.join(ref, "arch_util.py"))
    if family == "drct":
        arch = load_module("basicsr.archs.DRCT_arch", os.path.join(ref, "DRCT_arch.py"))
        model = load_module("drct_model", os.path.join(ref, "drct_model.py"))
        return arch.DRCT, model.DRCTModel
    if family == "swinir":
        arch = load_module("network_swinir", os.path.join(ref, "network_swinir.py"))
        for name in ("cv2", "requests"):   # imported by main_test_swinir.py for image files and downloads; not used for inference
            try:
                __import__(name)
            except ImportError:
                stub(name)
        stub("models"); stub("models.network_swinir", SwinIR=arch.SwinIR)
        stub("utils"); stub("utils.util_calculate_psnr_ssim")
        sys.modules["utils"].util_calculate_psnr_ssim = sys.modules["utils.util_calculate_psnr_ssim"]
        main = load_module("main_test_swinir", os.path.join(ref, "main_test_swinir.py"))
        return arch.SwinIR, main
    if family == "hat":
        arch = load_module("basicsr.archs.hat_arch", os.path.join(ref, "hat_arch.py"))
        model = load_module("hat_model", os.path.join(ref, "hat_model.py"))
        return arch.HAT, model.HATModel
    if family == "dat":
        arch = load_module("basicsr.archs.dat_arch", os.path.join(ref, "dat_arch.py"))
        model = load_module("dat_model", os.path.join(ref, "dat_model.py"))
        return arch.DAT, model.DATModel
    sys.exit(f"unknown family {family}")


def nhwc(t):
    return t.detach().permute(0, 2, 3, 1).contiguous().float().cpu()


def tokens_to_nhwc(t, h, w):
    return t.detach().reshape(t.shape[0], h, w, t.shape[-1]).contiguous().float().cpu()


class Harness:
    """One official network run through the official model class (pre_process, process / tile_process, post_process) with tap hooks."""

    def __init__(self, family, net, model_class, window, scale):
        self.family, self.net, self.model_class, self.window, self.scale = family, net, model_class, window, scale
        self.taps = {}
        self.hw = (0, 0)

    def hook(self, module, name, tokens=False):
        def grab(t):
            return tokens_to_nhwc(t, *self.hw) if tokens else nhwc(t)
        module.register_forward_hook(lambda _m, _i, o: self.taps.__setitem__(name, grab(o.clone())))

    def install_taps(self):
        n = self.net
        if self.family == "drct":
            n.register_forward_pre_hook(lambda _m, i: setattr(self, "hw", (i[0].shape[2], i[0].shape[3])))
            self.hook(n.conv_first, "conv_first")
            for i, l in enumerate(n.layers):
                self.hook(l, f"rdg{i:02d}", tokens=True)
            for j in range(1, 6):
                self.hook(getattr(n.layers[0], f"swin{j}"), f"rdg00_swin{j}", tokens=True)
            self.hook(n.patch_unembed, "norm_unembed")
            self.hook(n.conv_before_upsample, "before_upsample")
            n.conv_before_upsample.register_forward_pre_hook(lambda _m, i: self.taps.__setitem__("after_body", nhwc(i[0].clone())))
            self.hook(n.upsample, "upsample")
        elif self.family == "hat":
            n.register_forward_pre_hook(lambda _m, i: setattr(self, "hw", (i[0].shape[2], i[0].shape[3])))
            self.hook(n.conv_first, "conv_first")
            self.hook(n.patch_embed, "patch_embed", tokens=True)
            for i, l in enumerate(n.layers):
                self.hook(l, f"rhag{i:02d}", tokens=True)
            for j, b in enumerate(n.layers[0].residual_group.blocks):
                self.hook(b, f"rhag00_b{j}", tokens=True)
                self.hook(b.conv_block, f"rhag00_b{j}_cab")
            self.hook(n.layers[0].residual_group.overlap_attn, "rhag00_oca", tokens=True)
            self.hook(n.layers[0].conv, "rhag00_conv")
            self.hook(n.norm, "norm", tokens=True)
            self.hook(n.conv_before_upsample, "before_upsample")
            n.conv_before_upsample.register_forward_pre_hook(lambda _m, i: self.taps.__setitem__("after_body", nhwc(i[0].clone())))
            self.hook(n.upsample, "upsample")
        elif self.family == "swinir":
            n.register_forward_pre_hook(lambda _m, i: setattr(self, "hw", (i[0].shape[2], i[0].shape[3])))
            self.hook(n.conv_first, "conv_first")
            self.hook(n.patch_embed, "patch_embed", tokens=True)
            for i, l in enumerate(n.layers):
                self.hook(l, f"rstb{i:02d}", tokens=True)
            for j, b in enumerate(n.layers[0].residual_group.blocks):
                self.hook(b, f"rstb00_b{j}", tokens=True)
            self.hook(n.layers[0].conv, "rstb00_conv")
            self.hook(n.norm, "norm", tokens=True)
            n.conv_before_upsample.register_forward_hook(lambda _m, _i, o: self.taps.__setitem__("before_upsample", nhwc(o.clone())))
            n.conv_after_body.register_forward_pre_hook(lambda _m, i: self.taps.__setitem__("norm_unembed", nhwc(i[0].clone())))
            self.hook(n.conv_after_body, "conv_after_body")
            self.hook(n.conv_up1, "conv_up1")
            self.hook(n.conv_up2, "conv_up2")
            self.hook(n.conv_hr, "conv_hr")
            self.hook(n.conv_last, "conv_last")
        elif self.family == "dat":
            n.register_forward_pre_hook(lambda _m, i: setattr(self, "hw", (i[0].shape[2], i[0].shape[3])))
            self.hook(n.conv_first, "conv_first")
            self.hook(n.before_RG, "before_rg", tokens=True)
            for i, l in enumerate(n.layers):
                self.hook(l, f"rg{i:02d}", tokens=True)
            for j, b in enumerate(n.layers[0].blocks):
                self.hook(b, f"rg00_b{j}", tokens=True)
                self.hook(b.attn, f"rg00_b{j}_attn", tokens=True)
                self.hook(b.ffn, f"rg00_b{j}_ffn", tokens=True)
            self.hook(n.norm, "norm", tokens=True)
            self.hook(n.conv_before_upsample, "before_upsample")
            n.conv_before_upsample.register_forward_pre_hook(lambda _m, i: self.taps.__setitem__("after_body", nhwc(i[0].clone())))
            self.hook(n.upsample, "upsample")

    def swinir(self, x, net, tile):
        """The inference block of main_test_swinir.py `main()` (padding with a mirrored copy, one window more when the size is already a
        multiple), the file's own `test()` and the final crop. `self.model_class` is the imported main_test_swinir module."""
        import types
        import torch
        net.eval()
        window_size = self.window
        args = types.SimpleNamespace(tile=tile[0] if tile else None, tile_overlap=tile[1] if tile else 32, scale=self.scale)
        with torch.no_grad():
            _, _, h_old, w_old = x.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            img_lq = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h_old + h_pad, :]
            img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, :w_old + w_pad]
            output = self.model_class.test(img_lq, net, args, window_size)
            output = output[..., :h_old * args.scale, :w_old * args.scale]
        return output, img_lq

    def official(self, x, net=None, tile=None):
        """The official model object on `x` ([1,3,H,W]): returns (output, padded input). `tile` is the family's official tiling setting."""
        if self.family == "swinir":   # main_test_swinir.py: the padding lines of main() and the module's own test() (whole or tiled)
            return self.swinir(x, net or self.net, tile)
        m = self.model_class.__new__(self.model_class)
        if self.family == "dat":   # DATModel.test(): the whole picture, or the official `use_chop` partitions (tile = True)
            m.opt = {"scale": self.scale, "val": {"use_chop": bool(tile)}}
            m.net_g = net or self.net
            m.lq = x
            m.test()
            return m.output, x
        m.opt = {"scale": self.scale, "network_g": {"window_size": self.window}}
        if tile:
            m.opt["tile"] = {"tile_size": tile[0], "tile_pad": tile[1]}
        m.net_g = net or self.net
        m.net_g.eval()
        m.lq = x
        m.pre_process()
        padded = m.img
        if tile:
            m.tile_process()
        else:
            m.process()
        m.post_process()
        return m.output, padded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(ARCH))
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", default=None, help="default: $QUANTUM_DEV_DATA/QU/goldens/photo")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        if not os.environ.get("QUANTUM_DEV_DATA"):
            sys.exit("set QUANTUM_DEV_DATA (the folder that holds QU/...) or pass --out")
        a.out = os.path.join(os.environ["QUANTUM_DEV_DATA"], "QU", "goldens/photo")
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // 2))
    spec = photo_convert.MODELS[a.model]
    arch = ARCH[a.model]
    if photo_convert.sha256_file(a.src) != spec["sha256"]:
        sys.exit("checkpoint sha256 is not the pinned one")
    if a.fetch:
        fetch(a.ref, ARCH[a.model]["family"])
    family = arch["family"]
    arch_class, model_class = load_reference(a.ref, family)
    sd, key = photo_convert.state_dict_of(a.src)

    # The engine stores fp16 weights (photo_convert.py), so the reference runs the official network with exactly those values held in
    # fp32: parity then measures the port, not the fp16 rounding of the stored weights (that rounding is recorded below).
    def stored(d):
        return {k: (v.half().float() if v.is_floating_point() else v) for k, v in d.items()}
    net = arch_class(**arch["args"]).float().eval()
    net.load_state_dict(stored(sd), strict=True)
    net_original = arch_class(**arch["args"]).float().eval()
    net_original.load_state_dict(sd, strict=True)

    h = Harness(family, net, model_class, arch["window"], arch["scale"])
    h.install_taps()
    folder = os.path.join(a.out, a.model)
    os.makedirs(folder, exist_ok=True)

    def png(path, x, y, cw, ch):
        im = Image.open(os.path.join(a.inputs, path)).convert("RGB").crop((x, y, x + cw, y + ch))
        return torch.from_numpy(np.asarray(im).astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous()

    cases = []
    net64 = copy.deepcopy(net).double()
    h64 = Harness(family, net64, model_class, arch["window"], arch["scale"])
    for name, path, x, y, w, ht in FIXTURES:
        inp = png(path, x, y, w, ht)
        h.taps.clear()
        out, padded = h.official(inp)
        t = dict(h.taps); t["in"] = nhwc(inp); t["padded_input"] = nhwc(padded); t["out"] = nhwc(out)
        save_file(t, os.path.join(folder, f"{name}.safetensors"))
        # The float64 copy is a deepcopy of the hooked network: its hooks are the same closures, so they fill `h.taps` again (as float32
        # copies of the float64 activations); the dict is cleared first so only this run's taps are saved.
        h.taps.clear()
        out64, _ = h64.official(inp.double())
        t64 = dict(h.taps); t64["in"] = nhwc(inp); t64["out"] = nhwc(out64)
        assert set(t64) == set(t) - {"padded_input"}, "float64 run did not tap the same stages"
        save_file(t64, os.path.join(folder, f"f64_{name}.safetensors"))   # float64 values stored as float32
        cases.append(dict(case=name, kind="whole", source=path, crop=[x, y, w, ht], stages=sorted(t)))
        print(name, tuple(out.shape), flush=True)

    T = TILED[family]
    inp = png(T["src"], T["x"], T["y"], T["w"], T["h"])
    tile = (T["tile_size"], T["tile_pad"]) if "tile_pad" in T else (T["tile_size"], T["tile_overlap"]) if "tile_overlap" in T else True
    h.taps.clear()
    tiled, _ = h.official(inp, tile=tile)
    whole, _ = h.official(inp)
    tile_vs_whole = float((tiled - whole).abs().max() / whole.abs().max())
    save_file({"in": nhwc(inp), "out": nhwc(tiled), "out_whole": nhwc(whole)}, os.path.join(folder, "tiled.safetensors"))
    tiled64, _ = h64.official(inp.double(), tile=tile)
    save_file({"in": nhwc(inp), "out": nhwc(tiled64)}, os.path.join(folder, "f64_tiled.safetensors"))
    cases.append(dict(case="tiled", kind="tile_process" if "tile_pad" in T else "tile_overlap" if "tile_overlap" in T else "use_chop", source=T["src"], crop=[T["x"], T["y"], T["w"], T["h"]],
                      stages=["in", "out", "out_whole"], **{k: T[k] for k in ("tile_size", "tile_pad", "tile_overlap") if k in T}))
    print("tiled", tuple(tiled.shape), "official tiling vs whole-image max rel", tile_vs_whole, flush=True)

    x0 = png(*FIXTURES[0][1:])
    rounding = float((h.official(x0, net_original.eval())[0] - h.official(x0)[0]).abs().max())
    cross = None
    try:   # an independent loader (spandrel) on the original file; recorded, never hidden
        from spandrel import ModelLoader
        m2 = ModelLoader().load_from_file(a.src).model.float().eval()
        with torch.no_grad():
            ref_out = net_original(x0) if family == "swinir" else h.official(x0, net_original)[0]   # SwinIR: main() pads differently from spandrel
            cross = float((m2(x0) - ref_out).abs().max())
    except Exception as e:
        cross = f"spandrel cross-check failed: {e}"
    meta = dict(model=a.model, family=family, scale=arch["scale"], checkpoint_sha256=spec["sha256"], state_dict_key=key, torch=torch.__version__,
                reference={n: dict(url=u, sha256=s) for n, (u, s) in REFS.items()},
                dtype="float32", device="cpu", layout="NHWC float32 safetensors", cases=cases,
                tile_process_vs_whole_max_rel=tile_vs_whole, fp16_weight_rounding_output_max_abs=rounding,
                weights="the stored fp16 values (photo_convert.py) held in fp32", spandrel_cross_check_max_abs=cross,
                fixtures_credit="Wikimedia Commons pictures released as CC0 (Wilfredo Rodriguez, Malcolmxl5), 4x bicubic reductions")
    json.dump(meta, open(os.path.join(folder, "meta.json"), "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
