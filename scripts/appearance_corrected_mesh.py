"""Colour through the corrected SMIRK mesh (geometry corrector, smirk_corr_cw4_dk) vs the original SMIRK mesh.

The corrector changes FLAME shape/expression only; SMIRK's camera stays. For each damaged photo that has both a
corrected mesh and an original stage-1 file with SMIRK's mesh: read the photo's colour through the corrected
mesh + original camera, apply the proposed colour (noise gate + de-haze), and score it against the TU texture
with the same metrics as the benchmark. Clean photos are not corrected (the corrector keeps them) and reuse the
original. Resumable: rows go to one csv per photo under --out/rows.

usage: appearance_corrected_mesh.py [--glob '325_*'] [--workers 3] [--out DIR]
"""
import argparse, os, sys, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.appearance import smirk_bench as sb, score_vertex as sv

ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
S1 = Path("/mnt/DataBunker/appearance_full/stage1")
CORR = Path(os.environ.get("TF3D_CORR_FITS", "/mnt/DataBunker/benchmark_local/smirk_corr_cw4_dk/fits"))
OUT = Path("/mnt/DataBunker/appearance_full/corrected_mesh")


def score(pred, gt, valid):
    v = valid & np.isfinite(gt).all(1)
    if v.sum() < 50:
        return None
    m, _ = sv.colour_metrics(pred.astype(np.float64), gt, v)
    return {k: m[k] for k in ("de_gain", "ita_err_gain", "de_raw")} | {"n": int(v.sum())} if "de_raw" in m else \
        {k: m[k] for k in ("de_gain", "ita_err_gain")} | {"n": int(v.sum())}


def one(npz):
    from src.facescape.dataset import FaceScapeC
    image_id, cond = npz.stem.split("__")
    dst = OUT / "rows" / f"{npz.stem}.csv"
    if dst.is_file() or cond == "clean":
        return 0
    z = dict(np.load(npz, allow_pickle=False))
    if str(z["mesh"]) != "smirk" or "deca_albedo" not in z:
        return 0
    cf = sb.fit_folder(CORR, "smirk", cond, image_id) if False else CORR / "smirk" / cond / image_id
    of = sb.fit_folder(sb.SMIRK, "smirk", cond, image_id)
    deca = sb.fit_folder(sb.K11, "deca", cond, image_id)
    if of is None or deca is None or not (cf / "native" / "posed.obj").is_file():
        return 0
    if json.loads((cf / "record.json").read_text()).get("fit_status") != "success":
        return 0
    ds = FaceScapeC.find()
    sid, ex, view = image_id.split("_")
    case = ds.cases(subject=int(sid), expression=int(ex), view=view, condition=cond)[0]
    image = case.image()
    v, f, lmk, _ = sv.fs_score.prediction("smirk", cf, "posed")
    oz = dict(np.load(of / "native" / "native_fit.npz", allow_pickle=False))
    dz = dict(np.load(deca / "native" / "native_fit.npz", allow_pickle=False))
    maps = {"deca_albedo": sv.deca_albedo_map(dz["tex"])}
    o = sv.flame_vertex_colours(case, ROOT, v, f, lmk, oz["cam"], oz["image_to_crop"], maps, image=image)
    gt = z["gt"].astype(np.float64)
    adj = sb.face_adjacency(ROOT)
    rows = []
    base = {"image_id": image_id, "condition": cond}
    for tag, ph, pv, alb, av, mm in (
            ("orig", z["photo"], z["photo_valid"], z["deca_albedo"], z["deca_albedo_valid"], float(z["mesh_mm"])),
            ("corr", o["texture"], o["texture_valid"], o["deca_albedo"], o["deca_albedo_valid"],
             float(o["geometry"]["mean_mm"]))):
        ph, alb = ph.astype(np.float64), alb.astype(np.float64)
        fin, _, nz = sb.final_colour(ph, pv, alb, av, adj, haze=True)
        for src, pred in (("photo", ph), ("proposed", fin)):
            s = score(pred, gt, pv)
            if s:
                rows.append({**base, "mesh": tag, "source": src, "mesh_mm": mm, **s})
    dst.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dst, index=False)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="*")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    files = sorted(S1.glob(f"{a.glob}__*.npz"))
    with Pool(a.workers) as p:
        n = sum(p.imap_unordered(one, files, chunksize=4))
    parts = [pd.read_csv(x) for x in sorted((OUT / "rows").glob("*.csv")) if x.stat().st_size > 1]
    pd.concat(parts).to_csv(OUT / "scores.csv", index=False)
    print("new rows", n, "total files", len(parts))
