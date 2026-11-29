"""Build the prior-corrector dataset from ViT-S priors (train: K12, 32 people; test: benchmark fits, 6 people).

    .venv-linux/bin/python -m src.correction.build_dataset --out /mnt/DataBunker/corrector_data --workers 3

Per sample (photo x condition): per-vertex features in the face-box frame (to_features: u, v, depth, two
log-variances; float16, 5023 x 5), the face box, image-quality measures of the input photo (blind: computed from the
photo only), and flags:
- bad_box: the detector box is far smaller than a face can be in these crops (< 45 % of the image width); the model
  then reconstructs the wrong region, so such samples are dropped from training and reported as failures;
- flat (test only): the RealDenseFace FLAME solve diverged and the saved mesh has zero depth.
Writes train.npz / test.npz (arrays) and train.csv / test.csv (one row per sample).
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .prior_corrector import to_features

K12 = Path("/mnt/DataBunker/kaggle_outputs/tf3d-k12-vits-train-priors/k12_vits_train_priors/priors/vits")
TEST_RUNS = [Path("/mnt/DataBunker/kaggle_outputs") / p for p in (
    "tf3d-k10-vits-e1-2/k10_vits_e1-2", "tf3d-k10-vits-e3-19/k10_vits_e3-19",
    "tf3d-k13-vits-e1-2/k13_vits_e1-2", "tf3d-k13-vits-e3-19/k13_vits_e3-19")]
DATA = Path("/mnt/DataBunker/facescape_c_full")
KEYS = ("vertex_coord", "vertex_coord_log_var", "vertex_depth", "vertex_depth_log_var", "face_bbox")
QUALITY = ("log_width", "log_sharpness", "brightness", "contrast", "noise", "blockiness", "clipped", "dark")


def image_paths():
    paths = {}
    for name in ("manifest_clean.csv", "manifest_degraded.csv"):
        with open(DATA / name, newline="") as f:
            for r in csv.DictReader(f):
                paths[(r["image_id"], r.get("condition") or "clean")] = DATA / r["path"]
    return paths


def quality(path):
    """Blind image-quality measures of the whole input photo (what a deployed corrector could compute)."""
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    h, w = g.shape
    d = np.abs(np.diff(g, axis=1))
    edge = d[:, 7::8].mean() if w > 16 else 0.0
    block = float(edge / (d.mean() + 1e-6))
    return [np.log(w), np.log(lap.var() + 1e-3), g.mean() / 255, g.std() / 255,
            float(np.median(np.abs(hp))) / 255, block, float((g > 250).mean()), float((g < 10).mean())]


def load(job):
    prior_path, mesh_path, image_path = job
    try:
        with np.load(prior_path) as z:
            p = {k: np.asarray(z[k], np.float32) for k in KEYS}
            size_hw = np.asarray(z["input_size_hw"]).reshape(-1)
    except Exception as exc:                                   # unreadable file: skip, report
        return None, f"{prior_path}: {exc}"
    feat, logw = to_features(p)
    box = p["face_bbox"].reshape(-1)[:4]
    bad_box = bool((box[2] - box[0]) / max(float(size_hw[1]), 1.0) < 0.45)
    flat = False
    if mesh_path is not None:
        with np.load(mesh_path) as m:
            flat = bool(np.ptp(m["vertices"][:, 2]) < 1e-6)
    q = quality(image_path) if image_path is not None and Path(image_path).is_file() else [np.nan] * len(QUALITY)
    return (feat.astype(np.float16), box, logw, bad_box, flat, q), None


def jobs_train(paths):
    for f in sorted(K12.glob("*/*/priors.npz")):
        cond, img = f.parts[-3], f.parts[-2]
        yield ("train", cond, img, "k12"), (str(f), None, str(paths.get((img, cond), "")))


def jobs_test(paths):
    for run in TEST_RUNS:
        for f in sorted((run / "fits" / "vits").glob("*/*/fit/priors.npz")):
            cond, img = f.parts[-4], f.parts[-3]
            yield ("test", cond, img, run.name), (str(f), str(f.parent / "face.npz"), str(paths.get((img, cond), "")))


def build(split_jobs, out, workers):
    meta, jobs = zip(*split_jobs)
    feats, rows, errors = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, ((split, cond, img, run), (res, err)) in enumerate(zip(meta, pool.map(load, jobs, chunksize=8))):
            if res is None:
                errors.append(err); continue
            feat, box, logw, bad_box, flat, q = res
            feats.append(feat)
            rows.append({"split": split, "condition": cond, "image_id": img, "subject": int(img[:3]), "run": run,
                         "box_x0": box[0], "box_y0": box[1], "box_x1": box[2], "box_y1": box[3], "log_box": logw,
                         "bad_box": bad_box, "flat": flat, **dict(zip(QUALITY, q))})
            if (i + 1) % 1000 == 0:
                print(f"[{split}] {i + 1}/{len(jobs)}", flush=True)
    split = meta[0][0]
    np.save(out / f"{split}_features.npy", np.stack(feats))
    with open(out / f"{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"[{split}] {len(rows)} samples, {len(errors)} unreadable", flush=True)
    for e in errors[:5]:
        print("  ", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/mnt/DataBunker/corrector_data"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", choices=("train", "test", "both"), default="both")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = image_paths()
    if a.split in ("test", "both"):
        build(list(jobs_test(paths)), a.out, a.workers)
    if a.split in ("train", "both"):
        build(list(jobs_train(paths)), a.out, a.workers)


if __name__ == "__main__":
    main()
