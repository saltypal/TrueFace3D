"""Kaggle CPU scoring: split a set of finished fits into shards, one notebook per shard, and push them.

    .venv-linux/bin/python scripts/make_scoring_notebooks.py --account a --tag vits --shards 5 \
        --zips k13_vits_e1-2.zip k13_vits_e3-19.zip k10_vits_scorepack.zip --models vits \
        --kernels satyapaladugu/tf3d-k13-vits-e1-2 satyapaladugu/tf3d-k13-vits-e3-19 \
        --datasets satyapaladugu/tf3d-vits-k10-scorepack [--push]

Each notebook clones branch facescape-c (exact fast scorer, src/fast_closest.py), extracts only the files the
scorer reads for its shard from the attached zips (or links them when Kaggle unpacked the archive), scores one fit as
a smoke test, then scores the shard on every CPU core and writes scores_<tag>_s<i>_<run>.csv to /kaggle/working.
Fetch the results with: kaggle-<acc> kernels output <user>/<slug> -p <dir> --file-pattern '.*\\.csv$'
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING = Path("/mnt/DataBunker/kaggle_staging_score")
USERS = {"a": "satyapaladugu", "b": "satyapaladuguplus"}

TEMPLATE = r'''
import os, sys, time, json, zipfile, hashlib, subprocess
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
CFG = json.loads(r"""__CFG__""")
if CFG.get("regions"):
    os.environ["TRUEFACE3D_REGIONS"] = "1"   # adds REALY-style region columns (src/facescape/regions.py)
T0 = time.time()
subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "facescape-c",
                "https://github.com/saltypal/TrueFace3D.git", "/tmp/TrueFace3D"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "trimesh", "rtree"], check=True)
sys.path.insert(0, "/tmp/TrueFace3D"); os.chdir("/tmp/TrueFace3D")
print("commit", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
      "| cpus", os.cpu_count(), "| setup %.0fs" % (time.time() - T0), flush=True)

NEED = {"record.json", "face.npz", "posed_landmarks.npy", "neutral_landmarks.npy", "posed.obj", "neutral.obj",
        "landmarks68.npy", "posed_landmarks7.npy"}

def mine(cond, img):
    if CFG["subjects"] and int(img.split("_")[0]) not in CFG["subjects"]:
        return False
    if CFG.get("split", 1) > 1 and int(hashlib.sha1(f"{cond}/{img}".encode()).hexdigest(), 16) % CFG["split"] != CFG["part"]:
        return False
    return int(hashlib.md5(f"{cond}/{img}".encode()).hexdigest(), 16) % CFG["shards"] == CFG["shard"]

roots = {}                       # run name -> folder containing fits/
for p in Path("/kaggle/input").rglob("*.zip"):
    if p.name not in CFG["zips"]:
        continue
    with zipfile.ZipFile(p) as z:
        n = 0
        for m in z.namelist():
            parts = m.split("/")
            if len(parts) < 6 or parts[1] != "fits" or parts[2] not in CFG["models"] or parts[-1] not in NEED:
                continue
            if not mine(parts[3], parts[4]):
                continue
            z.extract(m, "/tmp/fits"); n += 1
            roots[parts[0]] = Path("/tmp/fits")
        print(f"[extract] {p.name}: {n} files", flush=True)
# archives Kaggle unpacked itself: link the shard's fit folders
for fits in Path("/kaggle/input").glob("**/fits"):
    run = fits.parent.name
    if (run + ".zip" not in CFG["zips"] and run not in CFG.get("runs", [])) or run in roots:
        continue
    k = 0
    for rec in fits.glob("*/*/*/record.json"):
        model, cond, img = rec.parts[-4:-1]
        if model in CFG["models"] and mine(cond, img):
            dst = Path("/tmp/fits") / run / "fits" / model / cond / img
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(rec.parent); k += 1
    if k:
        roots[run] = Path("/tmp/fits")
    print(f"[link] {run}: {k} fits", flush=True)
runs = sorted(d.name for d in Path("/tmp/fits").iterdir()) if Path("/tmp/fits").is_dir() else []
print("runs:", runs, "| prepared %.0fs" % (time.time() - T0), flush=True)
assert runs, "no fits found for this shard: check the attached sources"
'''

SMOKE = r'''
from src.facescape import score as sc
from src.facescape.dataset import FaceScapeC
ds = FaceScapeC.find(); print("dataset", ds.root)
first = next(Path("/tmp/fits", runs[0], "fits").glob("*/*/*/record.json"))
rec = json.loads(first.read_text()); t = time.time()
row = sc.score_record(ds, first.parents[3], rec, "posed")
print("smoke:", row.get("score_status"), row.get("mean_mm"), "%.1fs" % (time.time() - t), flush=True)
assert row["score_status"] in ("success", "fit_unavailable"), row
'''

RUN = r'''
from src.facescape.score import score_folder
if CFG.get("skip_flat"):                     # ViT-S: a flat mesh (FLAME fit diverged) is invalid; do not score it
    import numpy as _np, shutil as _sh
    n_flat = 0
    for run in runs:
        for fz in Path("/tmp/fits", run, "fits").glob("vits/*/*/fit/face.npz"):
            if _np.ptp(_np.load(fz)["vertices"][:, 2]) < 1e-6:
                _sh.rmtree(fz.parents[1], ignore_errors=True); n_flat += 1
    print(f"[skip] {n_flat} flat ViT-S fits removed before scoring", flush=True)
for run in runs:
    if run in CFG.get("skip_runs", []):
        print("[skip] run already scored:", run, flush=True); continue
    out = Path(f"/kaggle/working/scores_{CFG['tag']}_s{CFG['shard']}{CFG.get('suffix', '')}_{run}.csv")
    t = time.time()
    table = score_folder(Path("/tmp/fits", run, "fits"), out, workers=os.cpu_count(), progress_every=100,
                         models=CFG["models"])
    ok = table[table.score_status == "success"]
    print(f"[done] {run}: {len(table)} rows, {len(ok)} scored, {time.time() - t:.0f}s -> {out.name}", flush=True)
print("total %.0fs" % (time.time() - T0))
'''

CACHE_RUN = r'''
import json as _json, zipfile as _zip
from concurrent.futures import ProcessPoolExecutor
from src.facescape.viewer_items import build_cache_item
OUTC = Path("/kaggle/working/cache")
jobs = []
for run in runs:
    for rec in Path("/tmp/fits", run, "fits").glob("*/*/*/record.json"):
        model, cond, img = rec.parts[-4:-1]
        r = json.loads(rec.read_text())
        if r.get("fit_status") == "success":
            jobs.append((model, str(rec.parent), img, cond, str(OUTC)))
        else:
            p = OUTC / model / img / f"{cond}.missing"; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("no mesh: face not found")
print(len(jobs), "meshes to build", flush=True)
t = time.time(); done = {"ok": 0, "missing": 0}
with ProcessPoolExecutor(os.cpu_count()) as pool:
    for i, res in enumerate(pool.map(build_cache_item, jobs, chunksize=4), 1):
        done[res] += 1
        if i % 100 == 0 or i == len(jobs): print(f"[cache] {i}/{len(jobs)} {done} {time.time() - t:.0f}s", flush=True)
with _zip.ZipFile(f"/kaggle/working/cache_{CFG['tag']}_s{CFG['shard']}.zip", "w", _zip.ZIP_DEFLATED) as z:
    for f in OUTC.rglob("*"):
        if f.is_file(): z.write(f, str(f.relative_to(OUTC)))
print("zipped; total %.0fs" % (time.time() - T0))
'''


def notebook(cfg):
    import nbformat as nbf
    nb = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell(f"# Scoring shard {cfg['shard']}/{cfg['shards']} · {cfg['tag']}\nExact fast scorer "
                                 "(src/fast_closest.py) on Kaggle CPU; writes small CSVs."),
        nbf.v4.new_code_cell(TEMPLATE.strip().replace("__CFG__", json.dumps(cfg))),
        nbf.v4.new_code_cell(SMOKE.strip()),
        nbf.v4.new_code_cell((CACHE_RUN if cfg.get("cache") else RUN).strip()),
    ])
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def main():
    import nbformat as nbf
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", choices=USERS, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shards", type=int, default=5)
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--subjects", nargs="*", type=int, default=[])
    ap.add_argument("--kernels", nargs="*", default=[])
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--runs", nargs="*", default=[], help="run folder names to accept when Kaggle unpacked a zip")
    ap.add_argument("--regions", action="store_true", help="also score REALY-style face regions")
    ap.add_argument("--cache", action="store_true", help="build explorer meshes instead of scoring")
    ap.add_argument("--skip-flat", action="store_true", help="drop flat (invalid) ViT-S fits before scoring")
    ap.add_argument("--only", nargs="*", type=int, default=None, help="stage only these shard numbers")
    ap.add_argument("--split", type=int, default=1, help="split each staged shard into this many parts")
    ap.add_argument("--skip-runs", nargs="*", default=[], help="run names already scored (skipped)")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    user = USERS[a.account]
    for i, j in [(i, j) for i in range(a.shards) if a.only is None or i in a.only for j in range(a.split)]:
        suffix = f"p{j}" if a.split > 1 else ""
        cfg = {"tag": a.tag, "shard": i, "shards": a.shards, "zips": a.zips, "models": a.models, "subjects": a.subjects,
               "runs": a.runs, "regions": a.regions, "cache": a.cache,
               "skip_flat": a.skip_flat, "split": a.split, "part": j, "suffix": suffix, "skip_runs": a.skip_runs}
        slug = f"tf3d-k18-cache-{a.tag}-s{i}" if a.cache else f"tf3d-k16-score-{a.tag}-s{i}{suffix}"
        folder = STAGING / slug
        folder.mkdir(parents=True, exist_ok=True)
        nbf.write(notebook(cfg), folder / f"{slug}.ipynb")
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [f"{user}/face1-full", *a.datasets], "kernel_sources": a.kernels,
                "competition_sources": []}
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print("staged", folder)
        if a.push:
            subprocess.run([f"kaggle-{a.account}", "kernels", "push", "-p", str(folder)])


if __name__ == "__main__":
    main()
