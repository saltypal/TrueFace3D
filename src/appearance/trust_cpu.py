"""TRUST (BalanceAlb) albedo on CPU, without its renderer or CUDA.

TRUST's albedo needs only two of its networks (lib/model.py::TRUST.encoding):
    scale = E_scene_light(scene image)                      (3 numbers: scene light colour/intensity)
    tex   = E_albedo(concat(scale broadcast to 224x224, face crop))   (54 BalanceAlb coefficients)
    albedo UV = mean/255 + tex_dir/255 @ tex   (512 x 512, stored BGR, same FLAME UV layout as DECA)
Geometry comes from DECA (TRUST reuses DECA's encoder), so the albedo is scored on DECA's mesh.

TRUST's ResNet constructors call torchvision resnet50(pretrained=True), which downloads ImageNet weights that the
TRUST checkpoint then overwrites. We build them untrained instead (no download) and load the checkpoint strictly.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..kaggle import paths

TRUST = paths.third_party_root() / "TRUST"
WEIGHTS = TRUST / "data" / "TRUST_models_BalanceAlb_version"
BALANCE_ALB = paths.third_party_root().parent / "checkpoints" / "BalanceAlb_model.npz"


@lru_cache(maxsize=1)
def _networks():
    import torch
    import torchvision
    if str(TRUST) not in sys.path:
        sys.path.insert(0, str(TRUST))
    original = torchvision.models.resnet50
    torchvision.models.resnet50 = lambda pretrained=False, **kw: original(weights=None)
    try:
        from lib.nets.enc_net import Resnet50Encoder, Resnet50Encoder_v2
        scene, albedo = Resnet50Encoder(outsize=3), Resnet50Encoder_v2(outsize=54)
    finally:
        torchvision.models.resnet50 = original
    for net, name in ((scene, "E_scene_light"), (albedo, "E_albedo")):
        state = torch.load(WEIGHTS / f"{name}_BalanceAlb.tar", map_location="cpu", weights_only=False)[name]
        net.load_state_dict(state, strict=True)
        net.eval()
    torch.set_num_threads(2)
    return scene, albedo


@lru_cache(maxsize=1)
def _balance_alb():
    z = np.load(BALANCE_ALB)
    return z["mean"].reshape(-1).astype(np.float32) / 255.0, z["tex_dir"].reshape(-1, 54).astype(np.float32) / 255.0


def scene_image(image):
    """TRUST's scene input as in our trust_worker: the centre square of the photo, 224 px, RGB 0..1."""
    import cv2
    h, w = image.shape[:2]
    s = min(h, w)
    sq = image[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def face_crop(image, image_to_crop):
    """224 px face crop through a DECA-style similarity transform (image -> crop), RGB 0..1."""
    import cv2
    m = np.asarray(image_to_crop, np.float64)[:2]
    return cv2.warpAffine(image, m, (224, 224), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0


def trust_albedo(image, image_to_crop):
    """(512, 512, 3) RGB albedo map in FLAME UV and the 54 codes, from a photo and DECA's crop transform."""
    import torch
    scene_net, albedo_net = _networks()
    t = lambda a: torch.from_numpy(a.transpose(2, 0, 1).copy())[None]  # noqa: E731
    face = t(face_crop(image, image_to_crop))
    with torch.no_grad():
        scale = scene_net(t(scene_image(image)))
        cond = torch.cat([scale[:, :, None, None].expand(-1, -1, 224, 224), face], 1)
        tex = albedo_net(cond)[0].numpy().astype(np.float32)
    mean, basis = _balance_alb()
    amap = (mean + basis @ tex).reshape(512, 512, 3)[..., ::-1]
    return np.clip(amap, 0, 1), tex, scale[0].numpy()
