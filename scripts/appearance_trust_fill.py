"""Restorer (none / GFPGAN / CodeFormer / Real-ESRGAN) -> pasted photo -> noise gate + de-haze, with TRUST albedo
(instead of DECA) as the blend target and the fill for hidden vertices. Studio lighting is kept (no de-lighting).

Scored like the benchmark: '@photo' on the photo's own vertices, 'full' on every vertex near the mesh.
usage: appearance_trust_fill.py [--glob '*'] [--workers 3]
"""
import argparse, os, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.appearance import smirk_bench as sb, score_vertex as sv, tu_texture as tt

ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
S1 = Path("/mnt/DataBunker/appearance_full/stage1")
RESTORED = Path("/mnt/DataBunker/appearance_full/restored")
OUT = Path("/mnt/DataBunker/appearance_full/trust_fill")


def one(npz):
    dst = OUT / "rows" / f"{npz.stem}.csv"
    if dst.is_file():
        return 0
    z = dict(np.load(npz, allow_pickle=False))
    if "photo" not in z or "trust_albedo" not in z or "deca_albedo" not in z:
        return 0
    image_id, cond = npz.stem.split("__")
    gt = z["gt"].astype(np.float64)
    adj = sb.face_adjacency(ROOT)
    pv, near = z["photo_valid"], z["near"]
    srcs = {"photo": z["photo"].astype(np.float64)}
    for m in sb.RESTORERS:
        img = sb.restored_image(RESTORED, m, cond, image_id)
        if img is not None:
            srcs[m] = tt.sample_bilinear(img, z["img_px"].astype(np.float64) * img.shape[1]) / 255.0
    rows = []
    for fill in ("deca", "trust"):
        alb, av = z[f"{fill}_albedo"].astype(np.float64), z[f"{fill}_albedo_valid"]
        for k, col in srcs.items():
            c, ok, nz = sb.final_colour(col, pv, alb, av, adj, haze=True)
            for cover, valid in (("photo", pv), ("full", ok & near)):
                v = valid & np.isfinite(gt).all(1)
                if v.sum() < 50:
                    continue
                m, _ = sv.colour_metrics(c, gt, v)
                rows.append({"image_id": image_id, "condition": cond, "mesh": str(z["mesh"]), "restorer": k,
                             "fill": fill, "cover": cover, "noise": nz, "de_gain": m["de_gain"],
                             "ita_err_gain": m["ita_err_gain"], "n": int(v.sum())})
    dst.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dst, index=False)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="*")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    files = sorted(S1.glob(f"{a.glob}__*.npz"))
    with Pool(a.workers) as p:
        n = sum(p.imap_unordered(one, files, chunksize=8))
    parts = [pd.read_csv(x) for x in sorted((OUT / "rows").glob("*.csv")) if x.stat().st_size > 1]
    pd.concat(parts).to_csv(OUT / "scores.csv", index=False)
    print("new rows", n, "files", len(parts))
