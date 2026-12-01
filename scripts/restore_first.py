"""Restore first, then reconstruct: does an image restorer in front of SMIRK help, against the real scan?

Subject 344, SMIRK's five worst damage types (R1, C05, C08, R2, C01) at 3 strengths, plus the clean photo as a
control. For each photo: restore it (GFPGAN v1.4, CodeFormer w=0.5, Real-ESRGAN x4; src/appearance/restorers.py,
face found by RetinaFace on the damaged photo itself, never from the clean one), fit SMIRK, run the damage-aware
code corrector, and score every mesh against the TU scan exactly like the benchmark (src/facescape/score.py).

    .venv-linux/bin/python scripts/restore_first.py restore|fit|correct|score [--views front]
Everything lives in /mnt/DataBunker/restore_first (never in git).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
MAIN = Path("/mnt/DataBunker/TrueFace3D")
PY = MAIN / ".venv-linux/bin/python"
DATA = Path("/mnt/DataBunker/restore_first")
FSC = Path("/mnt/DataBunker/facescape_c_full")
SUBJECT = 344
EXPR = {1: "1_neutral", 2: "2_smile", 3: "3_mouth_stretch", 19: "19_brow_raiser"}
DAMAGES = ["R1", "C05", "C08", "R2", "C01"]
CONDS = ["clean"] + [f"{p}_s{s}" for p in DAMAGES for s in (1, 2, 3)]
METHODS = ["gfpgan", "codeformer"]       # Real-ESRGAN x4: 155 s per photo on CPU (about 8 h here), left out


def photos(views):
    out = []
    for e, folder in EXPR.items():
        for v in views:
            base = FSC / "subjects" / str(SUBJECT) / folder / v
            for c in CONDS:
                src = base / ("clean.png" if c == "clean" else f"degraded/{c}.png")
                if not src.exists():
                    hits = sorted(base.glob("*.png")) if c == "clean" else []
                    src = hits[0] if hits else src
                out.append((f"{SUBJECT}_{e:02d}_{v}", c, src))
    return out


def restore(views):
    from src.appearance.restorers import Restorers
    jobs = [j for j in photos(views) if not all((DATA / "images" / m / j[0] / f"{j[1]}.png").exists() for m in METHODS)]
    print(len(jobs), "photos to restore", flush=True)
    if not jobs:
        return
    cwd = os.getcwd()
    R = Restorers("/mnt/DataBunker/appearance_full/vendor", "/mnt/DataBunker/model_assets/restorers", DATA / "work",
                  device="cpu")
    os.chdir(cwd)
    info = json.loads((DATA / "restore_info.json").read_text()) if (DATA / "restore_info.json").exists() else {}
    for i, (img_id, c, src) in enumerate(jobs, 1):
        out = R.run(cv2.imread(str(src)), methods=tuple(METHODS))
        for m, (im, detected) in out.items():
            p = DATA / "images" / m / img_id / f"{c}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), im)
            info[f"{m}/{img_id}/{c}"] = None if m == "esrgan" else bool(detected is not None)
        if i % 10 == 0 or i == len(jobs):
            print(f"restored {i}/{len(jobs)}", flush=True)
            (DATA / "restore_info.json").write_text(json.dumps(info))
    (DATA / "restore_info.json").write_text(json.dumps(info))


def fit(views):
    jobs = []
    for m in METHODS:
        for img_id, c, _ in photos(views):
            d = DATA / m / "fits/smirk" / c / img_id
            if (d / "baseline_result.json").exists():
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            jobs.append([str(DATA / "images" / m / img_id / f"{c}.png"), str(d)])
    print(len(jobs), "SMIRK fits to run", flush=True)
    if jobs:
        (DATA / "smirk_batch.json").write_text(json.dumps(jobs))
        subprocess.run([str(PY), "-m", "src.geometry.baseline_worker", "smirk", "--batch", str(DATA / "smirk_batch.json")],
                       cwd=MAIN, check=False, env={"OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    for m in METHODS:                      # record.json: what the scorer reads (failed fits are scored as failed)
        for img_id, c, _ in photos(views):
            d = DATA / m / "fits/smirk" / c / img_id
            if d.exists():
                res = json.loads((d / "baseline_result.json").read_text()) if (d / "baseline_result.json").exists() else {}
                (d / "record.json").write_text(json.dumps({"model": "smirk", "image_id": img_id, "condition": c,
                                                           "restorer": m, "fit_status": res.get("fit_status", "failed")}))
    for m in METHODS:
        ok = sum(json.loads((DATA / m / "fits/smirk" / c / i / "baseline_result.json").read_text()).get("fit_status") == "success"
                 for i, c, _ in photos(views) if (DATA / m / "fits/smirk" / c / i / "baseline_result.json").exists())
        print(f"{m}: SMIRK found a face on {ok} of {len(photos(views))}", flush=True)


def correct(views):
    import shutil
    import pandas as pd
    import torch
    from src.correction.deca_code_corrector import OUT, Corrector, Flame, code_of, damage_features, quality_features
    from src.correction.deca_corrected_fits import similarity_apply, write_obj
    from src.facescape.quality import no_reference
    from src.facescape.score import _obj
    ck = torch.load(OUT / "smirk_corrector_cw4_dk.pt", map_location="cpu", weights_only=False)
    stats = [np.asarray(s, np.float32) for s in ck["quality_stats"]]
    flame = Flame(300)
    for m in METHODS:
        rows = []
        for img_id, c, _ in photos(views):
            f = DATA / m / "fits/smirk" / c / img_id / "native/native_fit.npz"
            if f.exists():
                q = no_reference(cv2.imread(str(DATA / "images" / m / img_id / f"{c}.png")))
                rows.append({"image_id": img_id, "condition": c, **q, "code": code_of("smirk", np.load(f)).astype(np.float32)})
        df = pd.DataFrame(rows)
        x = torch.from_numpy(np.stack(df.code.to_numpy()))
        qf = torch.from_numpy(np.concatenate([quality_features(df, stats)[0], damage_features(df)], 1))
        net = Corrector(n_code=353, n_q=qf.shape[1]); net.load_state_dict(ck["state"]); net.eval()
        neutral = lambda t: torch.cat([t[:, :300], torch.zeros_like(t[:, 300:])], 1)
        with torch.no_grad():
            y = net(x, qf)
            vo, vn, no, nn_ = (flame(t).numpy().astype(np.float64) for t in (x, y, neutral(x), neutral(y)))
        for k, (img_id, c) in enumerate(zip(df.image_id, df.condition)):     # same delta transfer as deca_corrected_fits
            src, dst = DATA / m / "fits/smirk" / c / img_id, DATA / f"{m}_corr" / "fits/smirk" / c / img_id
            (dst / "native").mkdir(parents=True, exist_ok=True)
            pv, pf = _obj(src / "native/posed.obj"); nv, nf = _obj(src / "neutral.obj")
            write_obj(dst / "native/posed.obj", pv + similarity_apply(vo[k], pv, vn[k]) - similarity_apply(vo[k], pv, vo[k]), pf)
            write_obj(dst / "neutral.obj", nv + similarity_apply(no[k], nv, nn_[k]) - similarity_apply(no[k], nv, no[k]), nf)
            shutil.copy(src / "native/landmarks68.npy", dst / "native/landmarks68.npy")
            for name in ("record.json", "neutral_landmarks.npy"):
                if (src / name).exists():
                    shutil.copy(src / name, dst / name)
        print(f"{m}: {len(df)} corrected bundles", flush=True)


def score(views):
    from src.facescape.score import score_folder
    for m in METHODS + [f"{m}_corr" for m in METHODS]:
        out = DATA / m / "scores.csv"
        if out.exists():
            continue
        t = score_folder(DATA / m / "fits", out, protocols=("posed",), workers=2, progress_every=100)
        print(m, "scored", len(t), int((t.score_status == "success").sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["restore", "fit", "correct", "score"])
    ap.add_argument("--views", nargs="+", default=["front", "left45", "right45"])
    a = ap.parse_args()
    globals()[a.stage](a.views)
