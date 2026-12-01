"""Wrinkle scores for every stage-1 photo (DECA / EMOCA detail vs the raw FaceScape scans), plus the positive
control (the same person's scan detail across expressions vs other people's).

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/python scripts/appearance_smirk_wrinkles.py
Writes /mnt/DataBunker/appearance_full/scores_wrinkle.csv and scores_wrinkle_control.csv.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
OUT = Path("/mnt/DataBunker/appearance_full")


def chunk(paths):
    from src.appearance import smirk_bench as sb
    return [sb.wrinkle_scores(p, ROOT) for p in paths]


def control():
    from src.appearance import smirk_bench as sb
    rows = []
    for hp in (False, True):
        for s in sb.SUBJECTS:
            for e1, e2 in ((1, 2), (1, 3), (1, 19), (2, 3), (2, 19), (3, 19)):
                a, oa = sb.gt_displacement(ROOT, s, e1, hp)
                b, ob = sb.gt_displacement(ROOT, s, e2, hp)
                m = oa & ob
                others = []
                for o in sb.SUBJECTS:
                    if o != s:
                        c, oc = sb.gt_displacement(ROOT, o, e2, hp)
                        others.append(sb.pearson(a[m & oc], c[m & oc]))
                rows.append({"band": "highpass" if hp else "raw", "subject": s, "exp_a": e1, "exp_b": e2,
                             "r_same_person": sb.pearson(a[m], b[m]), "r_other_people": sum(others) / len(others)})
    return rows


def main():
    import pandas as pd
    paths = sorted(str(p) for p in (OUT / "stage1").glob("*.npz"))
    old = pd.read_csv(OUT / "scores_wrinkle.csv") if (OUT / "scores_wrinkle.csv").is_file() else pd.DataFrame()
    done = set(old.image_id + "__" + old.condition) if len(old) else set()
    paths = [p for p in paths if Path(p).stem not in done]          # resumable: score only new photos
    print(len(paths), "new photos", flush=True)
    groups = {}
    for p in paths:                      # one chunk per person+expression: the neighbour cache is reused
        groups.setdefault(Path(p).stem.split("_front")[0].split("_left")[0].split("_right")[0], []).append(p)
    rows = old.to_dict("records") if len(old) else []
    with ProcessPoolExecutor(2) as pool:
        for part in pool.map(chunk, groups.values()):
            rows += part
    pd.DataFrame(rows).to_csv(OUT / "scores_wrinkle.csv", index=False)
    pd.DataFrame(control()).to_csv(OUT / "scores_wrinkle_control.csv", index=False)
    print("wrote", len(rows), "rows", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
