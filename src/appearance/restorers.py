"""Off-the-shelf face/photo restorers used as a pre-step before pasting the photo on SMIRK's mesh.

    GFPGAN v1.4 (TencentARC), CodeFormer (sczhou, fidelity w=0.5 default), Real-ESRGAN x4plus (xinntao).

Self-contained: needs the CodeFormer and GFPGAN source trees (no pip install of basicsr / gfpgan) and the five
weight files in one folder. Every output is the full photo at 768 x 768 (FaceScape-C's clean size), so the
photo can be pasted through the same SMIRK camera as the original:
  - GFPGAN / CodeFormer: the photo is first resized to 768 (bicubic) if smaller, the face is aligned with the
    5-point landmarks we already have (DECA's RetinaFace points on this photo, scaled), restored at 512 and
    pasted back with the parsing mask; detection is used only when no landmarks are given.
  - Real-ESRGAN: x4 on the photo at its own size, then resized to 768.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np

SIZE = 768
WEIGHTS = ("GFPGANv1.4.pth", "codeformer.pth", "RealESRGAN_x4plus.pth", "detection_Resnet50_Final.pth",
           "parsing_parsenet.pth")


def _find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not under {root}")
    return hits[0]


class Restorers:
    def __init__(self, vendor, weights, work, device=None):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        vendor, work = Path(vendor), Path(work)
        cf = _find(vendor, "codeformer_arch.py").parents[2]          # CodeFormer repo root
        gf = _find(vendor, "gfpganv1_clean_arch.py").parent          # GFPGAN gfpgan/archs
        ver = cf / "basicsr" / "version.py"
        if not ver.exists():
            ver.write_text("__version__ = '1.3.2'\n__gitsha__ = 'unknown'\n")
        pkg = work / "gfparch"                                       # GFPGAN arch files as a tiny package
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("")
        for f in ("gfpganv1_clean_arch.py", "stylegan2_clean_arch.py"):
            shutil.copy(gf / f, pkg / f)
        for p in (str(cf), str(work)):
            if p not in sys.path:
                sys.path.insert(0, p)
        wdir = work / "weights" / "facelib"                          # facelib looks here before downloading
        wdir.mkdir(parents=True, exist_ok=True)
        for n in ("detection_Resnet50_Final.pth", "parsing_parsenet.pth"):
            if not (wdir / n).exists():
                os.symlink(_find(weights, n), wdir / n)
        os.chdir(work)
        import types
        try:                                       # Python >= 3.12 has no distutils; arch_util only needs LooseVersion
            import distutils.version  # noqa: F401
        except ImportError:
            from packaging.version import Version
            dv = types.ModuleType("distutils.version")
            dv.LooseVersion = lambda v: Version(str(v).split("+")[0])
            sys.modules.setdefault("distutils", types.ModuleType("distutils")).version = dv
            sys.modules["distutils.version"] = dv
        if "basicsr" not in sys.modules:          # skip basicsr/__init__ (it imports training code: lpips, ...)
            stub = types.ModuleType("basicsr")
            stub.__path__ = [str(cf / "basicsr")]
            sys.modules["basicsr"] = stub

        from basicsr.archs.codeformer_arch import CodeFormer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from basicsr.utils.realesrgan_utils import RealESRGANer
        from facelib.utils.face_restoration_helper import FaceRestoreHelper
        from gfparch.gfpganv1_clean_arch import GFPGANv1Clean

        load = lambda n: torch.load(_find(weights, n), map_location="cpu", weights_only=False)  # noqa: E731
        self.gfpgan = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                                    fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                                    narrow=1, sft_half=True)
        self.gfpgan.load_state_dict(load("GFPGANv1.4.pth")["params_ema"], strict=True)
        self.codeformer = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                     connect_list=["32", "64", "128", "256"])
        self.codeformer.load_state_dict(load("codeformer.pth")["params_ema"], strict=True)
        for net in (self.gfpgan, self.codeformer):
            net.eval().to(self.device)
        rrdb = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        self.esrgan = RealESRGANer(scale=4, model_path=str(_find(weights, "RealESRGAN_x4plus.pth")), model=rrdb,
                                   tile=400, tile_pad=10, pre_pad=0, half=self.device.type == "cuda",
                                   device=self.device)
        self.helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                        save_ext="png", use_parse=True, device=self.device)

    def _face(self, net, img768, lm5, **kw):
        """Align, restore and paste back one face; img768 BGR uint8. Returns (image, used_detector)."""
        import torch
        from basicsr.utils import img2tensor, tensor2img
        from torchvision.transforms.functional import normalize
        h = self.helper
        h.clean_all()
        h.read_image(img768)
        detected = lm5 is None
        if detected:
            n = h.get_face_landmarks_5(only_center_face=True, resize=640, eye_dist_threshold=5)
            if n == 0:
                return img768.copy(), None
        else:
            h.all_landmarks_5 = [np.asarray(lm5, np.float32)]
        h.align_warp_face()
        face = h.cropped_faces[0]
        t = img2tensor(face / 255.0, bgr2rgb=True, float32=True)
        normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        with torch.no_grad():
            out = net(t[None].to(self.device), **kw)[0]
        rest = tensor2img(out.squeeze(0).float().cpu(), rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
        h.add_restored_face(rest, face)
        h.get_inverse_affine(None)
        res = h.paste_faces_to_input_image(upsample_img=img768)
        return np.clip(res, 0, 255).astype(np.uint8), detected

    def run(self, img_bgr, lm5=None, methods=("gfpgan", "codeformer", "esrgan")):
        """dict name -> (768x768 BGR uint8, info). lm5: 5x2 RetinaFace points in img_bgr's pixels, or None."""
        import cv2
        hgt, wid = img_bgr.shape[:2]
        s = SIZE / wid
        up = img_bgr if wid == SIZE else cv2.resize(img_bgr, (SIZE, round(hgt * s)), interpolation=cv2.INTER_CUBIC)
        lm = None if lm5 is None else np.asarray(lm5, np.float32) * s
        out = {}
        if "gfpgan" in methods:
            out["gfpgan"] = self._face(self.gfpgan, up, lm, return_rgb=False, weight=0.5)
        if "codeformer" in methods:
            out["codeformer"] = self._face(self.codeformer, up, lm, w=0.5, adain=True)
        if "esrgan" in methods:
            sr, _ = self.esrgan.enhance(img_bgr, outscale=s)
            if sr.shape[:2] != up.shape[:2]:
                sr = cv2.resize(sr, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_AREA)
            out["esrgan"] = (sr, False)
        return out
