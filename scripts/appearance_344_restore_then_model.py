"""Person 344 only: does restoring a heavily damaged photo first help the appearance methods?

For every 344 photo (4 expressions x 3 cameras) on the clean photo and the 14 heavy (level 3) damages, with
SMIRK's mesh kept fixed (from stage 1), each method is run on the original photo and on its GFPGAN / CodeFormer /
Real-ESRGAN restored copy:
  paste      the photo read through SMIRK's camera onto the mesh
  deca       DECA albedo (DECA's coarse encoder on the photo -> 50 colour numbers -> albedo map)
  trust      TRUST albedo (BalanceAlb, CPU)
  detail     DECA detail (wrinkle) map
  ours       our training-free fix: pasted photo + noise check + de-haze, TRUST (original photo) fills hidden
             points; scored on the photo's points ("ours") and on the whole face ("ours_face")
Colour: ΔE2000 after one gain vs the FaceScape TU colour. Wrinkles: Pearson r vs the raw scan (own person / others).

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full TRUEFACE3D_THIRD_PARTY=/mnt/DataBunker/TrueFace3D/third_party \
        .venv-linux/bin/python scripts/appearance_344_restore_then_model.py [--workers 3]
Writes /mnt/DataBunker/appearance_full/restore344/{maps/<source>/*.npz, colour.csv, wrinkle.csv}. Resumable.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
A = Path("/mnt/DataBunker/appearance_full")
OUT = A / "restore344"
RESTORED = A / "restored"
SOURCES = ("original", "gfpgan", "codeformer", "esrgan")


def conditions():
    from src.robustness.profiles import PROFILES
    return ["clean"] + sorted(f"{k}_s3" for k in PROFILES)


@lru_cache(maxsize=1)
def deca_encoder():
    import torch
    from src.kaggle import paths
    deca = paths.third_party_root() / "DECA"
    sys.path.insert(0, str(deca))
    from decalib.models.encoders import ResnetEncoder
    torch.set_num_threads(1)
    e = ResnetEncoder(outsize=236)
    e.load_state_dict(torch.load(deca / "data" / "deca_model.tar", map_location="cpu", weights_only=False)["E_flame"])
    return e.eval()


def deca_tex(image, image_to_crop):
    import torch
    from src.appearance import trust_cpu
    crop = trust_cpu.face_crop(image, image_to_crop)
    with torch.no_grad():
        return deca_encoder()(torch.from_numpy(crop.transpose(2, 0, 1).copy())[None])[0].numpy()[100:150]


def image_for(source, condition, image_id):
    from src.appearance import smirk_bench as sb
    from src.facescape.dataset import FaceScapeC
    if source == "original":
        sid, ex, view = image_id.split("_")
        return FaceScapeC.find().cases(subject=int(sid), expression=int(ex), view=view, condition=condition)[0].image()
    return sb.restored_image(RESTORED, source, condition, image_id)


def one(job):
    """One photo: all four sources. Returns colour rows; writes per-source npz (for wrinkle scoring)."""
    import torch
    torch.set_num_threads(1)
    from src.appearance import smirk_bench as sb, score_vertex as sv, trust_cpu
    condition, image_id = job
    z = dict(np.load(A / "stage1" / f"{image_id}__{condition}.npz", allow_pickle=False))
    if "uv" not in z:
        return []
    deca = sb.fit_folder(sb.K11, "deca", condition, image_id)
    if deca is None:
        return []
    codes = dict(np.load(deca / "native" / "native_fit.npz", allow_pickle=False))
    gt, uv, near = z["gt"].astype(np.float64), z["uv"], z["near"]
    rows = []
    adj = sb.face_adjacency(ROOT)
    trust0 = None                     # our method fills from TRUST run on the original photo
    for src in SOURCES:
        out = OUT / "maps" / src / f"{image_id}__{condition}.npz"
        if out.is_file():
            r = dict(np.load(out, allow_pickle=False))
        else:
            img = image_for(src, condition, image_id)
            if img is None:
                continue
            paste = sv.tu_texture.sample_bilinear(img, z["img_px"].astype(np.float64) * img.shape[1]) / 255.0
            dmap = sv.deca_albedo_map(deca_tex(img, codes["image_to_crop"]))
            tmap = trust_cpu.trust_albedo(img, codes["image_to_crop"])[0]
            r = {"paste": paste.astype(np.float32), "deca": sv.sample_uv(dmap, uv).astype(np.float32),
                 "trust": sv.sample_uv(tmap, uv).astype(np.float32),
                 "wr_deca_map": sb.detail_map("deca", img, codes).astype(np.float16), "uv": uv, "near": near}
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **r)
        if src == "original":
            trust0 = r["trust"].astype(np.float64)
        tv = near & (trust0.sum(1) > 1e-3)
        ours, ours_ok, _ = sb.final_colour(r["paste"].astype(np.float64), z["photo_valid"], trust0, tv, adj, haze=True)
        r = {**r, "ours": ours, "ours_face": ours}
        for m, valid in (("paste", z["photo_valid"]), ("deca", near), ("trust", near), ("ours", z["photo_valid"]),
                         ("ours_face", ours_ok & near)):
            col = np.nan_to_num(np.asarray(r[m], np.float64))
            v = valid & (col.sum(1) > 1e-3) & np.isfinite(gt).all(1)
            met, _ = sv.colour_metrics(col, gt, v)
            rows.append({"image_id": image_id, "condition": condition, "source": src, "method": m, **met})
    return rows


def main():
    import pandas as pd
    from src.appearance import smirk_bench as sb
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    ids = [f"344_{e:02d}_{v}" for e in (1, 2, 3, 19) for v in ("front", "left45", "right45")]
    jobs = [(c, i) for c in conditions() for i in ids if (A / "stage1" / f"{i}__{c}.npz").is_file()]
    print(len(jobs), "photos", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for n, part in enumerate(pool.map(one, jobs, chunksize=2)):
            rows += part
            if n % 20 == 0:
                print(n, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "colour.csv", index=False)
    wr = []
    for src in SOURCES:
        for p in sorted((OUT / "maps" / src).glob("*.npz")):
            wr.append({"source": src, **sb.wrinkle_scores(p, ROOT)})
    pd.DataFrame(wr).to_csv(OUT / "wrinkle.csv", index=False)
    print("done", len(rows), "colour rows", len(wr), "wrinkle rows", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
