"""Kaggle GPU notebooks: GFPGAN / CodeFormer / Real-ESRGAN on every FaceScape-C test photo (front/left/right,
4 expressions, clean + 42 degradations), split by person over two notebooks on account A.

    .venv-linux/bin/python scripts/make_restorer_notebooks.py [--push]

Inputs: satyapaladugu/face1-data (photos + manifests), satyapaladugu/tf3d-restorers (5 weight files, restorers.py,
CodeFormer + GFPGAN source as vendor.tgz, landmarks5.json = DECA's RetinaFace points per photo from K11).
Output: restored_<tag>.zip with restored/<method>/<condition>/<image_id>.jpg (768 px, JPEG q95) + restore_log.csv.
Each T4 runs its own process on half the photos. The notebook asserts a smoke photo before the full run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

STAGING = Path("/mnt/DataBunker/appearance_full/kaggle_nb")
ALL = [325, 339, 340, 344, 350, 352]
VIEWS3 = ["front", "left45", "right45"]
JOBS = {"tf3d-k20-restore-a": dict(subjects=[325, 339, 340], cpu=False, views=VIEWS3, shard=(0, 1)),
        "tf3d-k20-restore-b": dict(subjects=[344, 350, 352], cpu=False, views=VIEWS3, shard=(0, 1)),
        **{f"tf3d-k21-restore-cpu{i}": dict(subjects=ALL, cpu=True, views=["front"], shard=(i, 3)) for i in range(3)},
        **{f"tf3d-k21-restore-side{i}": dict(subjects=ALL, cpu=True, views=["left45", "right45"], shard=(i, 4), account="b")
           for i in range(4)}}
JOBS["tf3d-k23-esrgan"] = dict(subjects=ALL, cpu=False, views=VIEWS3, shard=(0, 1), methods=["esrgan"])
USERS = {"a": "satyapaladugu", "b": "satyapaladuguplus"}

CODE = r'''
RESTORERS_SRC = __RESTORERS__
import os, sys, json, time, csv, tarfile, shutil, subprocess
from pathlib import Path
SUBJECTS = __SUBJECTS__
TAG = "__TAG__"
CPU = __CPU__
VIEWS = __VIEWS__
SHARD = __SHARD__
METHODS = __METHODS__
T0 = time.time()
inp = Path("/kaggle/input")
W = next(p.parent for p in inp.rglob("landmarks5.json"))
DATA = next(p.parent for p in inp.rglob("manifest_degraded.csv"))
subj = [p for p in inp.rglob("subjects") if p.is_dir() and (p / "325").is_dir()]
if subj:
    IMG = subj[0].parent
else:
    tars = list(inp.rglob("photos.tar"))
    assert tars, "no photos"
    with tarfile.open(tars[0]) as t:
        t.extractall("/tmp/data")
    IMG = Path("/tmp/data")
print("images", IMG, flush=True)
print("weights", W, "| data", DATA, flush=True)
print(subprocess.run("nvidia-smi -L || true", shell=True, capture_output=True, text=True).stdout, flush=True)
VENDOR = Path("/tmp/vendor"); VENDOR.mkdir(exist_ok=True)
with tarfile.open(W / "vendor.tgz") as t:
    t.extractall(VENDOR)
Path("/tmp/restorers.py").write_text(RESTORERS_SRC)
jobs = []
for name in ("manifest_clean.csv", "manifest_degraded.csv"):
    for r in csv.DictReader(open(DATA / name)):
        if r["split"] == "test" and int(r["subject"]) in SUBJECTS and r["expression"] in ("1", "2", "3", "19") and r["view"] in VIEWS:
            jobs.append((r.get("condition") or "clean", r["image_id"], r["path"]))
jobs = sorted(set(jobs))
assert len(jobs) == 43 * 4 * len(VIEWS) * len(SUBJECTS), len(jobs)   # 43 conditions x 4 expressions
jobs = jobs[SHARD[0]::SHARD[1]]
print(len(jobs), "photos", flush=True)
json.dump({"jobs": jobs, "W": str(W), "DATA": str(IMG), "VENDOR": str(VENDOR), "cpu": CPU, "methods": METHODS}, open("/tmp/jobs.json", "w"))

WORKER = r"""
import sys, json, time, csv
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/tmp")
from restorers import Restorers
rank, n, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cfg = json.load(open("/tmp/jobs.json"))
W, DATA = Path(cfg["W"]), Path(cfg["DATA"])
LM = json.load(open(W / "landmarks5.json"))
R = Restorers(cfg["VENDOR"], W, f"/tmp/work{rank}", device="cpu" if cfg["cpu"] else f"cuda:{rank}")
METHODS = tuple(cfg["methods"])
if cfg["cpu"]:
    import torch; torch.set_num_threads(4)
OUT = Path("/kaggle/working/restored")
jobs = [j for j in cfg["jobs"] if j[0] == "C04_s2"][:1] if mode == "smoke" else cfg["jobs"][rank::n]
rows, T0 = [], time.time()
for k, (cond, img_id, path) in enumerate(jobs):
    t = time.time()
    img = cv2.imread(str(DATA / path))
    lm = LM.get(f"{cond}/{img_id}")
    try:
        out = R.run(img, lm, METHODS)
        if mode == "smoke":
            base = cv2.resize(img, (768, 768))
            for m, (o, det) in out.items():
                assert o.shape == (768, 768, 3), m
                assert np.abs(o.astype(int) - base).mean() > 0.5, m
            print("smoke ok", img_id, cond, f"{time.time() - t:.1f}s", flush=True)
            break
        for m, (im, det) in out.items():
            d = OUT / m / cond; d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{img_id}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        st = {m: ("detector" if det else ("no_face" if det is None else "landmarks")) for m, (im, det) in out.items()}
        rows.append([cond, img_id, img.shape[1], lm is not None, st.get("gfpgan", ""), st.get("codeformer", ""), round(time.time() - t, 2), ""])
    except Exception as e:
        if mode == "smoke":
            raise
        rows.append([cond, img_id, img.shape[1], lm is not None, "", "", round(time.time() - t, 2), repr(e)[:200]])
    if k % 100 == 0:
        print(f"[gpu{rank}] {k}/{len(jobs)} {time.time() - T0:.0f}s", flush=True)
if mode != "smoke":
    with open(f"/tmp/log{rank}.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
"""
Path("/tmp/worker.py").write_text(WORKER)
subprocess.run([sys.executable, "/tmp/worker.py", "0", "1", "smoke"], check=True)
import torch
n = 1 if CPU else torch.cuda.device_count()
ps = [subprocess.Popen([sys.executable, "/tmp/worker.py", str(i), str(n), "full"]) for i in range(n)]
codes = [p.wait() for p in ps]
assert codes == [0] * n, codes
rows = []
for i in range(n):
    rows += list(csv.reader(open(f"/tmp/log{i}.csv")))
with open("/kaggle/working/restore_log.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["condition", "image_id", "input_width", "had_landmarks", "gfpgan", "codeformer", "seconds", "error"]); w.writerows(rows)
errors = [r for r in rows if r[-1]]
print(len(rows), "done,", len(errors), "errors", errors[:3], f"{time.time() - T0:.0f}s", flush=True)
assert len(rows) == len(jobs) and len(errors) < 0.02 * len(jobs)
shutil.make_archive(f"/kaggle/working/restored_{TAG}", "zip", "/kaggle/working", "restored")
shutil.rmtree("/kaggle/working/restored")
print("zip ok", os.path.getsize(f"/kaggle/working/restored_{TAG}.zip") / 1e6, "MB", flush=True)
'''


def notebook(code):
    return {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": code.strip().splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    ap2 = a
    for slug, cfg in JOBS.items():
        if ap2.only and slug not in ap2.only:
            continue
        subjects = cfg["subjects"]
        d = STAGING / slug
        d.mkdir(parents=True, exist_ok=True)
        src = (Path(__file__).resolve().parents[1] / "src/appearance/restorers.py").read_text()
        code = (CODE.replace("__RESTORERS__", repr(src)).replace("__SUBJECTS__", repr(subjects))
                .replace("__CPU__", repr(cfg["cpu"])).replace("__VIEWS__", repr(cfg["views"])).replace("__SHARD__", repr(cfg["shard"]))
                .replace("__METHODS__", repr(cfg.get("methods", ["gfpgan", "codeformer"] if cfg["cpu"] else ["gfpgan", "codeformer", "esrgan"])))).replace("__TAG__", slug.split("-")[-1])
        (d / f"{slug}.ipynb").write_text(json.dumps(notebook(code), indent=1))
        user = USERS[cfg.get("account", "a")]
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": not cfg["cpu"], "enable_internet": True,
                "dataset_sources": [f"{user}/tf3d-test-photos", f"{user}/tf3d-restorers"],
                "competition_sources": [], "kernel_sources": [], **({} if cfg["cpu"] else {"machine_shape": "NvidiaTeslaT4"}),
                "docker_image_pinning_type": "original"}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print("staged", d)
        if a.push:
            subprocess.run([f"kaggle-{cfg.get('account', 'a')}", "kernels", "push", "-p", str(d)], check=False)


if __name__ == "__main__":
    main()
