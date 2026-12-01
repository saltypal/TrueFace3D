"""Stage 1 of the SMIRK appearance benchmark over every FaceScape-C test photo (6 people x 4 expressions x
3 views x 43 conditions = 3,096), front views first. Resumable (skips photos already written).

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full TRUEFACE3D_THIRD_PARTY=/mnt/DataBunker/TrueFace3D/third_party \
        .venv-linux/bin/python scripts/appearance_smirk_stage1.py --workers 2 --out /mnt/DataBunker/appearance_full/stage1
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")


def jobs(views=("front", "left45", "right45")):
    out = []
    for name in ("manifest_clean.csv", "manifest_degraded.csv"):
        for r in csv.DictReader(open(Path(ROOT) / name)):
            if r["split"] == "test" and r["expression"] in ("1", "2", "3", "19") and r["view"] in views:
                out.append((views.index(r["view"]), r["image_id"], r["condition"] or "clean"))
    return [(c, i) for _, i, c in sorted(set(out))]


def one(job, out):
    import torch
    torch.set_num_threads(1)
    from src.appearance import smirk_bench as sb
    try:
        return sb.stage1(job[0], job[1], ROOT, out)
    except Exception as e:  # keep going; the failure is reported in the log
        return f"{job[1]} {job[0]} ERROR {e!r}"[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="/mnt/DataBunker/appearance_full/stage1")
    ap.add_argument("--views", nargs="+", default=["front", "left45", "right45"])
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    js = jobs(tuple(a.views))
    ids = {i: k for k, i in enumerate(sorted({j[1] for j in js}))}      # shard by photo id (keeps a photo's 43 together)
    js = [j for j in js if ids[j[1]] % a.shard[1] == a.shard[0]]
    print(len(js), "photos", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, msg in enumerate(pool.map(one, js, [a.out] * len(js), chunksize=4), 1):
            print(f"[{k}/{len(js)} {time.time() - t0:.0f}s] {msg}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
