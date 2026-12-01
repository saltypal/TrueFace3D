"""Per-vertex scan-error maps for one subject's benchmark fits (all expressions, views, degradations), cached.

    .venv-linux/bin/python prepared_for_demo/builders/precompute_errors.py --models deca mica emoca smirk vits --subject 344

Writes /mnt/DataBunker/demo_cache/errors_<model>_<subject>_<protocol>.npz: one float16 array (11,783 face vertices)
per "<condition>|<image_id>", plus the mean. The model notebooks draw error maps from this cache.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
CACHE = Path(os.environ.get("TRUEFACE3D_DEMO_CACHE", "/mnt/DataBunker/demo_cache"))


def _one(args):
    model, condition, image_id, protocol = args
    import demo_tools as d
    from src.facescape import score as sc
    folder = d.fit_folder(model, condition, image_id)
    if folder is None:
        return condition, image_id, None, "no fit"
    import json
    rec = json.loads((folder / "record.json").read_text())
    if rec.get("fit_status") != "success":
        return condition, image_id, None, f"fit {rec.get('fit_status')}: {(rec.get('message') or '')[:80]}"
    subject, expression, view = image_id.split("_")
    c = d.case(subject, expression, view, condition)
    gt = c.gt_vertices_tu()
    ref, ref_lmk = gt[d.face_mask()], gt[d.topology()["landmarks68"][sc.IBUG7]]
    try:
        v, f, lmk, _ = sc.prediction(model, folder, protocol)
        dist, _, _ = sc.align_and_measure(v, f, lmk, ref, ref_lmk)
    except Exception as e:  # noqa: BLE001
        return condition, image_id, None, f"score failed: {type(e).__name__}: {e}"[:120]
    return condition, image_id, dist.astype(np.float16), "ok"


def run(model, subject, protocol="posed", workers=6):
    import demo_tools as d
    rows = [r for r in d.dataset().clean_rows + d.dataset().degraded_rows
            if int(r["subject"]) == int(subject) and int(r["expression"]) in (1, 2, 3, 19)]
    jobs = [(model, r["condition"], r["image_id"], protocol) for r in rows]
    out, notes = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for cond, iid, dist, note in pool.map(_one, jobs, chunksize=4):
            if dist is not None:
                out[f"{cond}|{iid}"] = dist
            else:
                notes[f"{cond}|{iid}"] = note
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"errors_{model}_{subject}_{protocol}.npz"
    np.savez_compressed(path, **out, __notes__=np.array([f"{k}\t{v}" for k, v in notes.items()]))
    print(f"[cache] {model} {subject}: {len(out)} maps, {len(notes)} missing -> {path}", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["deca", "emoca", "mica", "smirk", "vits"])
    ap.add_argument("--subject", type=int, default=344)
    ap.add_argument("--protocol", default="posed")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for m in a.models:
        run(m, a.subject, a.protocol, a.workers)
