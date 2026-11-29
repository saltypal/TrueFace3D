"""Score a folder of benchmark fits against the FaceScape TU scans (CPU) and write scores.csv + fits.csv.

    .venv-linux/bin/python scripts/score_fits.py /mnt/DataBunker/kaggle_outputs/tf3d-k13-vits-e1-2/k13_vits_e1-2
    .venv-linux/bin/python scripts/score_fits.py <out_dir> --subjects 325 339 340 --models deca emoca mica
"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--subjects", nargs="+", type=int)
ap.add_argument("--models", nargs="+")
ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()
import pandas as pd
from src.kaggle import facescape_jobs as fj
from src.facescape.score import score_folder
recs = pd.DataFrame(fj.read_records(a.out)).drop(columns=["files"], errors="ignore")
recs.to_csv(a.out / "fits.csv", index=False)
print("[fits]", recs.groupby(["model", "fit_status"]).size().to_dict(), flush=True)
t = score_folder(a.out / "fits", a.out / "scores.csv", workers=a.workers, subjects=a.subjects, models=a.models)
ok = t[t.score_status == "success"]
print(ok.groupby(["model", "protocol"])[["mean_mm", "median_mm"]].mean().round(3).to_string(), flush=True)
