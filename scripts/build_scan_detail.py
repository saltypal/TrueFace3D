"""Wrinkle ground truth from FaceScape's raw multi-view scans: at the dense face points of smirk_bench.wrinkle_points
(TU triangles x 4 barycentric points, same order for every person), the signed distance from the TU mesh to the raw
scan along the TU normal (outward positive, mm), after rigid ICP (TU -> scan via Rt_scale_dict, then 15 ICP steps).
The FaceScape dpmap was not used: at 340/19 it did not correlate with this offset (r ~ 0), so its encoding is unknown.

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/python scripts/build_scan_detail.py
Writes /mnt/DataBunker/appearance_full/scan_detail/<sid>_<exp>.npz (offset, hp = offset - mean of 64 neighbours, ok).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
OUT = Path("/mnt/DataBunker/appearance_full/scan_detail")
MV = Path("/mnt/DataBunker/appearance_full/mview")
ZIPS = {range(321, 341): Path.home() / "Downloads/fsmview_trainset_shape_321-340.zip",
        range(341, 360): Path.home() / "Downloads/fsmview_trainset_shape_341-359.zip"}
RT = Path.home() / "Downloads/facescape_repo/toolkit/predef/Rt_scale_dict.json"


def one(sid, ex):
    import trimesh
    from scipy.spatial import cKDTree
    from src.appearance import smirk_bench as sb, tu_texture as tt
    out = OUT / f"{sid}_{ex}.npz"
    if out.is_file():
        return
    name = sb.EXPR_NAMES[ex]
    ply = MV / "fsmview_trainset" / str(sid) / f"{name}.ply"
    if not ply.is_file():
        z = next(v for k, v in ZIPS.items() if sid in k)
        subprocess.run(["unzip", "-o", "-q", str(z), f"fsmview_trainset/{sid}/{name}.ply", "-d", str(MV)], check=True)
    m = trimesh.load(str(ply), process=False)
    s, rt = json.loads(RT.read_text())[str(sid)][str(ex)]
    rt = np.asarray(rt)
    V = (s * np.asarray(m.vertices)) @ rt[:3, :3].T + rt[:3, 3]
    tree = cKDTree(V)
    pts, _, _, vid, bw = sb.wrinkle_points(ROOT, sid, ex)
    topo = np.load(Path(ROOT) / "topology.npz")
    gt = np.load(Path(ROOT) / "subjects" / str(sid) / "gt" / f"{name}.npz")["vertices"]
    vn = tt.vertex_normals(gt, topo["faces"])
    n = np.einsum("pk,pkd->pd", bw, vn[vid])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    P, N = pts.copy(), n.copy()
    for _ in range(15):
        d, i = tree.query(P)
        ok = d < np.percentile(d, 80)
        a, b = P[ok], V[i[ok]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, wt = np.linalg.svd((a - ca).T @ (b - cb))
        r = wt.T @ np.diag([1, 1, np.sign(np.linalg.det(wt.T @ u.T))]) @ u.T
        P, N = (P - ca) @ r.T + cb, N @ r.T
    d, i = tree.query(P, k=4)
    off = ((V[i].mean(1) - P) * N).sum(1)
    ok = d[:, 0] < 1.5
    _, nb = cKDTree(P).query(P, k=64)
    hp = off - np.where(ok[nb], off[nb], 0).sum(1) / np.maximum(ok[nb].sum(1), 1)
    np.savez_compressed(out, offset=off.astype(np.float32), hp=hp.astype(np.float32), ok=ok,
                        icp_median_mm=float(np.median(d[:, 0])))
    ply.unlink()
    print(sid, ex, "ok", int(ok.sum()), "median", round(float(np.median(d[:, 0])), 3), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for sid in (325, 339, 340, 344, 350, 352):
        for ex in (1, 2, 3, 19):
            one(sid, ex)
