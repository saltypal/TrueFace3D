"""Stage 2 of the SMIRK appearance benchmark: colour score rows (every source, with and without the lighting
fix, plus restored photos when --restored is given) and drift vs the same source on the clean photo.

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/python scripts/appearance_smirk_stage2.py \
        --stage1 /mnt/DataBunker/appearance_full/stage1 --restored /mnt/DataBunker/appearance_full/restored \
        --out /mnt/DataBunker/appearance_full/scores_colour.csv [--match 344_]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RESTORED = None
_CLEAN = {}


def clean_cols(path):
    from src.appearance import smirk_bench as sb
    key = str(path)
    if key not in _CLEAN:
        _CLEAN.clear()                      # jobs are sorted by photo: keep only the current clean photo
        _CLEAN[key] = sb.stage2(path, RESTORED)[2]
    return _CLEAN[key]


def one(path):
    from src.appearance import smirk_bench as sb
    from src.appearance import score_vertex as sv
    try:
        rows, wr, cols = sb.stage2(path, RESTORED)
    except Exception as e:
        return [], {"image_id": Path(path).stem, "error": repr(e)[:200]}
    image_id, cond = Path(path).stem.split("__")
    if cond != "clean":
        clean = Path(path).with_name(f"{image_id}__clean.npz")
        if clean.is_file():
            ccols = clean_cols(clean)
            for r in rows:
                s = r["source"]
                if s in ccols:
                    r.update(sv.drift(ccols[s][0].astype(float), ccols[s][1], cols[s][0].astype(float), cols[s][1]))
    return rows, wr


def main():
    global RESTORED
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="/mnt/DataBunker/appearance_full/stage1")
    ap.add_argument("--restored", default=None)
    ap.add_argument("--out", default="/mnt/DataBunker/appearance_full/scores_colour.csv")
    ap.add_argument("--match", default="")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    RESTORED = a.restored
    import pandas as pd
    paths = sorted(str(p) for p in Path(a.stage1).glob(f"{a.match}*.npz"))
    print(len(paths), "photos", flush=True)
    rows, wrs = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for r, w in pool.map(one, paths, chunksize=43):
            rows += r
            wrs.append(w)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(wrs).to_csv(a.out.replace(".csv", "_wrinkle_raw.csv"), index=False)
    print("wrote", a.out, len(rows), "rows", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
