"""Small appearance benchmark: one person, every degradation, every colour source we have (CPU, local).

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full TRUEFACE3D_THIRD_PARTY=/mnt/DataBunker/TrueFace3D/third_party \
    python scripts/appearance_one_person.py --subject 344 --expressions 1 3 --view front --workers 3 \
        --out /mnt/DataBunker/appearance_bench/344

Colour sources per photo, all scored per GT face vertex against the FaceScape TU texture (src/appearance/score_vertex):
  photo_on_gt     photo on the true scan with the calibrated camera (no model; best case for pasted pixels)
  deca_albedo     DECA's 50-code BFM albedo                     (on DECA's mesh)
  trust_albedo    TRUST BalanceAlb albedo, CPU                   (on DECA's mesh, as TRUST does)
  deca_texture    photo pasted through DECA's mesh and camera
  emoca_albedo    EMOCA's 50-code BFM albedo                    (on EMOCA's mesh)
  emoca_texture   photo pasted through EMOCA's mesh and camera
  smirk_texture   photo pasted through SMIRK's mesh and camera  (SMIRK has no albedo)
  vits_texture    ViT-S crop read through RealDenseFace's C map, at SMIRK's UV per vertex (its own mesh is often flat)
MICA has no camera, pose or colour of its own, so it has nothing to score.
Writes per-photo .npz (per-vertex colours) and scores.csv (accuracy + drift vs the same source on the clean photo).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

K11 = "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"
ROOTS = {"deca": [K11], "emoca": [K11], "smirk": ["/mnt/DataBunker/benchmark_local/k10_smirk/fits"],
         "vits": [f"/mnt/DataBunker/kaggle_outputs/{r}/fits" for r in
                  ("tf3d-k10-vits-e1-2/k10_vits_e1-2", "tf3d-k10-vits-e3-19/k10_vits_e3-19",
                   "tf3d-k13-vits-e1-2/k13_vits_e1-2", "tf3d-k13-vits-e3-19/k13_vits_e3-19")]}
SOURCES = ["photo_on_gt", "deca_albedo", "trust_albedo", "deca_texture", "emoca_albedo", "emoca_texture",
           "smirk_texture", "vits_texture"]


def fit_folder(model, condition, image_id):
    for root in ROOTS[model]:
        folder = Path(root) / model / condition / image_id
        rec = folder / "record.json"
        if rec.is_file():
            ok = json.loads(rec.read_text()).get("fit_status") == "success"
            need = folder / ("fit/priors.npz" if model == "vits" else "native/native_fit.npz")
            return folder if ok and need.is_file() else None
    return None


def run_one(job):
    import torch
    torch.set_num_threads(2)
    from src.appearance import score_vertex as sv, trust_cpu, tu_texture as tt
    from src.facescape.dataset import FaceScapeC
    subject, expression, view, condition, out_dir = job
    t0 = time.time()
    ds = FaceScapeC.find()
    root = str(ds.root)
    case = ds.cases(subject=subject, expression=expression, view=view, condition=condition)[0]
    image = case.image()
    gt_all = tt.gt_vertex_colors(case, root)
    face = np.flatnonzero(sv.fs_score.face_mask_vertices(root))
    gt = gt_all[face]
    cols, geo = {}, {}

    photo, vis = sv.photo_on_gt(case)
    cols["photo_on_gt"] = (photo[face], vis[face])

    for model in ("deca", "emoca", "smirk"):
        folder = fit_folder(model, condition, case.image_id)
        if folder is None:
            continue
        v, f, lmk, _ = sv.fs_score.prediction("deca", folder, "posed")
        z = dict(np.load(folder / "native" / "native_fit.npz", allow_pickle=False))
        maps = {}
        if "tex" in z:
            maps["albedo"] = sv.deca_albedo_map(z["tex"])
        if model == "deca":
            maps["trust"] = trust_cpu.trust_albedo(image, z["image_to_crop"])[0]
        o = sv.flame_vertex_colours(case, root, v, f, lmk, z["cam"], z["image_to_crop"], maps, image=image)
        assert np.array_equal(o["face"], face)
        geo[model] = o["geometry"]["mean_mm"]
        for k in maps:
            name = "trust_albedo" if k == "trust" else f"{model}_albedo"
            cols[name] = (o[k], o[k + "_valid"])
        cols[f"{model}_texture"] = (o["texture"], o["texture_valid"])
        if model == "smirk":
            vits = fit_folder("vits", condition, case.image_id)
            if vits is not None:
                cols["vits_texture"] = (sv.vits_vertex_colours(vits, o["uv"]), o["texture_valid"])

    rows = []
    for name, (pred, valid) in cols.items():
        m, _ = sv.colour_metrics(pred, gt, valid)
        mesh = name.split("_")[0] if name != "trust_albedo" else "deca"
        rows.append({"image_id": case.image_id, "expression": expression, "condition": condition, "source": name,
                     "mesh_mean_mm": geo.get(mesh, np.nan) if name != "photo_on_gt" else 0.0, **m})
    np.savez_compressed(Path(out_dir) / f"{case.image_id}__{condition}.npz",
                        **{f"{k}__colour": c.astype(np.float16) for k, (c, _) in cols.items()},
                        **{f"{k}__valid": v for k, (_, v) in cols.items()})
    return rows, f"{case.image_id} {condition} {time.time() - t0:.0f}s sources={len(cols)}"


def drift_table(out_dir, rows):
    """Add de_vs_clean: ΔE of each source on the degraded photo vs the same source on the clean photo."""
    from src.appearance import score_vertex as sv
    cache = {}

    def load(image_id, condition):
        key = (image_id, condition)
        if key not in cache:
            p = Path(out_dir) / f"{image_id}__{condition}.npz"
            cache[key] = dict(np.load(p)) if p.is_file() else {}
        return cache[key]

    for r in rows:
        if r["condition"] == "clean":
            continue
        a, b = load(r["image_id"], "clean"), load(r["image_id"], r["condition"])
        s = r["source"]
        if f"{s}__colour" in a and f"{s}__colour" in b:
            r.update(sv.drift(a[f"{s}__colour"].astype(float), a[f"{s}__valid"],
                              b[f"{s}__colour"].astype(float), b[f"{s}__valid"]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=344)
    ap.add_argument("--expressions", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--view", default="front")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--out", default="/mnt/DataBunker/appearance_bench/344")
    a = ap.parse_args(argv)
    import pandas as pd
    from src.facescape.dataset import FaceScapeC
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = FaceScapeC.find()
    conds = a.conditions or ["clean"] + sorted({r["condition"] for r in ds.degraded_rows
                                                 if int(r["subject"]) == a.subject})
    jobs = [(a.subject, e, a.view, c, str(out)) for e in a.expressions for c in conds]
    print(f"{len(jobs)} photos, {a.workers} workers, dataset {ds.root}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (part, msg) in enumerate(pool.map(run_one, jobs), 1):
            rows.extend(part)
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    rows = drift_table(out, rows)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print("wrote", out / "scores.csv", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
