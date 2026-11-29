"""Build the explorer's mesh for one fit: aligned to the scan like the benchmark, cut to the face, coloured by error.

Portable (no demo_tools, no textures), so the cache can be built on Kaggle:

    v, f, colors, mean_mm = model_mesh(ds, "deca", fit_folder, "344_03_front", "C07_s3")
    write_ply(path, v, f, colors)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import score as sc


def heat(values, vmax=5.0, cmap="turbo"):
    import matplotlib
    return matplotlib.colormaps[cmap](np.clip(np.asarray(values) / vmax, 0, 1))[:, :3]


def face_region(vertices, faces, mask):
    keep = mask[faces].all(1)
    used = np.unique(faces[keep])
    remap = -np.ones(len(vertices), int)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces[keep]], used


def model_mesh(ds, model, folder, image_id, condition, vmax=5.0):
    """(vertices, faces, colors, mean_mm) for a fit folder; raises when the fit has no usable mesh."""
    import trimesh
    from ..fast_closest import closest_point
    subject, expression, view = image_id.split("_")
    case = ds.cases(subject=int(subject), expression=int(expression), view=view, condition=condition)[0]
    gt = case.gt_vertices_tu()
    mask = sc.face_mask_vertices(str(ds.root))
    ref = gt[mask]
    ref_lmk = gt[ds.topology["landmarks68"][sc.IBUG7]]
    v, f, lmk, _ = sc.prediction(model, Path(folder), "posed")
    if model == "vits" and np.ptp(np.asarray(v)[:, 2]) < 1e-6:
        raise ValueError("ViT-S fit invalid: flat mesh (FLAME fit diverged)")
    dist, _, t = sc.align_and_measure(v, f, lmk, ref, ref_lmk)
    va = trimesh.transform_points(np.asarray(v, float), t)
    f = np.asarray(f)
    scan_faces = ds.topology["faces"]
    _, d, tri = closest_point(gt, scan_faces, va)
    over_face = mask[scan_faces[tri]].all(1) & (d < 15)
    va, f, used = face_region(va, f, over_face)
    return va, f, heat(d[used], vmax), float(dist.mean())


def write_ply(path, vertices, faces, colors=None):
    v = np.asarray(vertices, "<f4")
    f = np.asarray(faces, "<i4")
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}",
            "property float x", "property float y", "property float z"]
    if colors is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head += [f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        if colors is None:
            fh.write(v.tobytes())
        else:
            c = (np.clip(np.asarray(colors, float), 0, 1) * 255).round().astype("u1")
            rec = np.empty(len(v), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"], rec["c"] = v, c
            fh.write(rec.tobytes())
        rec = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, f
        fh.write(rec.tobytes())


def build_cache_item(job):
    """Worker for the Kaggle cache build: job = (model, fit_folder, image_id, condition, out_root). Writes
    <out_root>/<model>/<image_id>/<condition>.ply (+ .json with mean_mm), or .missing with the reason."""
    import json
    from .dataset import FaceScapeC
    model, folder, img, cond, out_root = job
    path = Path(out_root) / model / img / f"{cond}.ply"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        v, f, c, mean = model_mesh(FaceScapeC.find(), model, folder, img, cond)
        write_ply(path, v, f, c)
        path.with_suffix(".json").write_text(json.dumps({"mean_mm": mean}))
        return "ok"
    except Exception as exc:
        path.with_suffix(".missing").write_text(f"{type(exc).__name__}: {exc}")
        return "missing"
