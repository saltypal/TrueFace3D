"""Kaggle CPU notebooks for stage 1 of the SMIRK appearance benchmark on the side views (left45 / right45:
2,064 photos, 4 shards of 516). The laptop does the 1,032 front views.

    .venv-linux/bin/python scripts/make_stage1_notebooks.py [--only SLUG ...] [--push]

Input dataset <user>/tf3d-stage1-pack: pack.tar (fc/ = FaceScape-C test subset, tex/ = TU textures, fits/ = SMIRK +
K11 DECA/EMOCA fits for the side views, tp/ = DECA / TRUST code+weights, EMOCA v2 detail weights) and code.tar
(src/ and scripts/appearance_smirk_stage1.py from the working tree). Output: stage1_<shard>.zip of the per-photo npz.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

STAGING = Path("/mnt/DataBunker/appearance_full/kaggle_nb")
USERS = {"a": "satyapaladugu", "b": "satyapaladuguplus"}
JOBS = {f"tf3d-k22-stage1-s{i}": dict(shard=i, n=4, account="a" if i < 2 else "b") for i in range(4)}

CODE = r'''
import os, sys, time, tarfile, subprocess, shutil
from pathlib import Path
SHARD, N = __SHARD__, __N__
T0 = time.time()
inp = Path("/kaggle/input")
def locate(marker, tarname):
    """Kaggle unpacks attached archives; fall back to extracting the tar if it did not."""
    hits = [p for p in inp.rglob(marker)]
    if hits:
        return hits[0].parents[len(Path(marker).parts) - 1]
    tars = list(inp.rglob(tarname))
    assert tars, (marker, tarname)
    dst = Path("/tmp") / tarname.replace(".tar", "")
    with tarfile.open(tars[0]) as t:
        t.extractall(dst)
    return dst
P = locate("fc/topology.npz", "pack.tar")
CODE_DIR = locate("src/appearance/smirk_bench.py", "code.tar")
print("pack", P, "| code", CODE_DIR, f"{time.time() - T0:.0f}s", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "trimesh", "rtree"], check=True)
env = dict(os.environ, FACESCAPE_C=str(P / "fc"), FACESCAPE_TU_TEXTURES=str(P / "tex"),
           TRUEFACE3D_THIRD_PARTY=str(P / "tp" / "third_party"), TF3D_SMIRK_FITS=str(P / "fits"),
           TF3D_K11_FITS=str(P / "fits"), TF3D_EMOCA_DETAIL=str(P / "tp" / "emoca_v2_detail.pt"),
           OMP_NUM_THREADS="1", PYTHONPATH=str(CODE_DIR))
OUT = Path("/kaggle/working/stage1"); OUT.mkdir(parents=True, exist_ok=True)
# smoke: one photo must give an npz with a pasted photo and DECA wrinkle map
os.makedirs("/tmp/smoke", exist_ok=True)
smoke = subprocess.run([sys.executable, "-c", f"""
import sys; sys.path.insert(0, '{CODE_DIR}')
from src.appearance import smirk_bench as sb
print(sb.stage1('clean', '344_19_left45', '{P / "fc"}', '/tmp/smoke'))
import numpy as np; z = np.load('/tmp/smoke/344_19_left45__clean.npz'); print(sorted(z.files)); assert 'photo' in z and 'wr_deca_map' in z
"""], env=dict(env), capture_output=True, text=True)
print(smoke.stdout[-2000:], smoke.stderr[-4000:], flush=True)
assert smoke.returncode == 0, "smoke failed"
r = subprocess.run([sys.executable, str(CODE_DIR / "scripts" / "appearance_smirk_stage1.py"), "--workers", str(os.cpu_count()),
                    "--views", "left45", "right45", "--shard", str(SHARD), str(N), "--out", str(OUT)],
                   env=env, capture_output=True, text=True)
lines = [l for l in r.stdout.splitlines() if l.startswith("[") or "photos" in l]
print("\n".join(lines[:3] + lines[-5:]), "\nerrors:", sum("ERROR" in l for l in lines), r.stderr[-2000:], flush=True)
n = len(list(OUT.glob("*.npz")))
print(n, "npz", f"{time.time() - T0:.0f}s", flush=True)
assert n > 450, n
shutil.make_archive(f"/kaggle/working/stage1_{SHARD}", "zip", "/kaggle/working", "stage1")
shutil.rmtree(OUT)
print("zip ok", os.path.getsize(f"/kaggle/working/stage1_{SHARD}.zip") / 1e6, "MB", flush=True)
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
    for slug, cfg in JOBS.items():
        if a.only and slug not in a.only:
            continue
        user = USERS[cfg["account"]]
        d = STAGING / slug
        d.mkdir(parents=True, exist_ok=True)
        code = CODE.replace("__SHARD__", str(cfg["shard"])).replace("__N__", str(cfg["n"]))
        compile(code, slug, "exec")
        (d / f"{slug}.ipynb").write_text(json.dumps(notebook(code), indent=1))
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [f"{user}/tf3d-stage1-pack"], "competition_sources": [], "kernel_sources": [],
                "docker_image_pinning_type": "original"}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print("staged", d)
        if a.push:
            subprocess.run([f"kaggle-{cfg['account']}", "kernels", "push", "-p", str(d)], check=False)


if __name__ == "__main__":
    main()
