"""Helpers for results_1: score tables, face regions, static mesh renders and 3D-viewer scenes.

Only subject 344 (publishable) is ever rendered with photos.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data_tools as d

MODELS = ["deca", "emoca", "mica", "smirk"]          # FLAME regressors (same mesh layout)
ALL = MODELS + ["hrn"]                               # + HRN (BFM layout): scan scores only, no own-clean comparison
LOCAL = Path("/mnt/DataBunker/benchmark_local")
KAGGLE = Path("/mnt/DataBunker/kaggle_outputs")
CACHE = Path("/mnt/DataBunker/demo_cache")
REGION_GROUPS = {"cheeks & jaw": range(0, 17), "brows & forehead": range(17, 27), "nose": range(27, 36),
                 "eyes": range(36, 48), "mouth": range(48, 68)}


# ------------------------------------------------------------------ scores
def load_scores():
    """All scored photos of the four FLAME regressors, one row per (model, photo, condition, protocol)."""
    parts = [pd.read_csv(LOCAL / "k10" / "scores.csv"), pd.read_csv(LOCAL / "k10_smirk" / "scores.csv")]
    parts += [pd.read_csv(p) for p in sorted((KAGGLE / "k16_scores").glob("tf3d-k16-score-k11new-s*/scores_*.csv"))]
    parts += [pd.read_csv(p) for p in sorted((KAGGLE / "k16_scores").glob("tf3d-k16-score-reghrn-s*/scores_*.csv"))]
    t = pd.concat(parts, ignore_index=True)
    t = t[t.model.isin(ALL)].drop_duplicates(["model", "image_id", "condition", "protocol"], keep="first")
    t["subject"] = t.image_id.str[:3].astype(int)
    t["expression"] = t.image_id.str.split("_").str[1].astype(int)
    t["view"] = t.image_id.str.split("_").str[2]
    t["profile"] = np.where(t.condition == "clean", "clean", t.condition.str[:3].str.rstrip("_"))
    t["severity"] = np.where(t.condition == "clean", 0, t.condition.str[-1:].replace("n", "0")).astype(int)
    return t


def load_vits():
    """ViT-S (RealDenseFace) scores with validity: 'flat' (the FLAME solve diverged, mesh has no depth) and 'bad_box'
    (the detector returned a box far smaller than a face) are invalid fits, i.e. no usable mesh.
    325/339/340: Kaggle K16 scores; 344/350/352: local scores of the non-flat K10 fits."""
    parts = [pd.read_csv(p) for p in sorted((KAGGLE / "k16_scores").glob("tf3d-k16-score-vits-s*/scores_*.csv"))]
    if (LOCAL / "k10_vits_nonflat" / "scores.csv").is_file():
        parts.append(pd.read_csv(LOCAL / "k10_vits_nonflat" / "scores.csv"))
    t = pd.concat(parts, ignore_index=True).drop_duplicates(["image_id", "condition", "protocol"])
    flags = pd.read_csv("/mnt/DataBunker/corrector_data/test.csv")[["image_id", "condition", "flat", "bad_box"]]
    t = t.merge(flags, on=["image_id", "condition"], how="left")
    t["valid"] = ~(t.flat.fillna(False).astype(bool) | t.bad_box.fillna(False).astype(bool))
    t.loc[~t.valid & (t.score_status == "success"), "score_status"] = "invalid_fit"
    t["subject"] = t.image_id.str[:3].astype(int)
    t["view"] = t.image_id.str.split("_").str[2]
    t["expression"] = t.image_id.str.split("_").str[1].astype(int)
    t["profile"] = np.where(t.condition == "clean", "clean", t.condition.str[:3].str.rstrip("_"))
    t["severity"] = np.where(t.condition == "clean", 0, t.condition.str[-1:].replace("n", "0")).astype(int)
    return t


def load_fits():
    """Fit status per (model, photo, condition): local K10 for 344/350/352, K11 for the other three, SMIRK local."""
    k10 = pd.read_csv(LOCAL / "k10" / "fits.csv")
    k11 = pd.read_csv(KAGGLE / "tf3d-k11-deca-emoca-mica" / "k11_deca_emoca_mica" / "fits.csv")
    k11 = k11[~k11.image_id.str[:3].isin(set(k10.image_id.str[:3]))]
    sm = pd.read_csv(LOCAL / "k10_smirk" / "fits.csv")
    hrn = pd.read_csv(KAGGLE / "tf3d-k15-hrn" / "k15_hrn" / "fits.csv")
    f = pd.concat([k10, k11, sm, hrn], ignore_index=True)
    f = f[f.model.isin(ALL)][["model", "image_id", "condition", "fit_status"]]
    f["subject"] = f.image_id.str[:3].astype(int)
    return f


CORRECTED = {m: LOCAL / f"{m}_corr_cw4" for m in ("deca", "smirk")}   # FLAME-code corrector outputs (src/correction)
CORRECTED_DK = {"smirk": LOCAL / "smirk_corr_cw4_dk"}   # same corrector, told the damage type and severity (--damage-known)


def load_corrected(model, damage_known=False):
    """Scan scores of the model's meshes after the code corrector (same photos, same scorer), posed protocol."""
    t = pd.read_csv((CORRECTED_DK if damage_known else CORRECTED)[model] / "scores.csv")
    t = t[(t.protocol == "posed") & (t.score_status == "success")].copy()
    t["subject"] = t.image_id.str[:3].astype(int)
    t["profile"] = np.where(t.condition == "clean", "clean", t.condition.str[:3].str.rstrip("_"))
    t["severity"] = np.where(t.condition == "clean", 0, t.condition.str[-1:].replace("n", "0")).astype(int)
    return t


def paired(posed, models=MODELS):
    """Rows on the common set: photos (image, condition) that every model scored, and whose clean version every
    model scored too. Adds clean_mm and delta_mm (degraded minus clean of the same photo and model)."""
    ok = posed[posed.score_status == "success"]
    n = ok.groupby(["image_id", "condition"]).model.nunique()
    common = n[n == len(models)].index
    ok = ok.set_index(["image_id", "condition"]).loc[common].reset_index()
    clean = ok[ok.condition == "clean"].set_index(["model", "image_id"]).mean_mm
    ok["clean_mm"] = ok.set_index(["model", "image_id"]).index.map(clean)
    ok = ok.dropna(subset=["clean_mm"])
    ok["delta_mm"] = ok.mean_mm - ok.clean_mm
    return ok


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


# ------------------------------------------------------------------ regions
def face_regions():
    """Region label for each of the 11,783 scored face points: nearest of the 68 landmarks (on subject 344's
    neutral scan), grouped into 5 regions. Returns (labels array of str, face points xyz)."""
    gt = d.case(344, 1, "front").gt_vertices_tu()
    pts = gt[d.face_mask()]
    lmk = gt[d.topology()["landmarks68"]]
    nearest = np.argmin(((pts[:, None] - lmk[None]) ** 2).sum(-1), 1)
    names = np.empty(68, object)
    for name, ids in REGION_GROUPS.items():
        names[list(ids)] = name
    return names[nearest].astype(str), pts


def region_table(model, labels, subject=344):
    """Per (condition, image) mean error in each region from the cached per-point error maps."""
    z = np.load(CACHE / f"errors_{model}_{subject}_posed.npz")
    rows = []
    for key in z.files:
        if key.startswith("__"):
            continue
        cond, img = key.split("|")
        e = z[key].astype(np.float32)
        rows.append({"model": model, "condition": cond, "image_id": img, "all": float(e.mean()),
                     **{r: float(e[labels == r].mean()) for r in REGION_GROUPS}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ renders
def render(ax, item, title="", light=(0.3, 0.4, 1.0)):
    """Fast static render (orthographic, front view, painter's order, Lambert shading) of a viewer item."""
    from matplotlib.collections import PolyCollection
    ax.set_axis_off(); ax.set_title(title, fontsize=7)
    if item is None:
        ax.text(0.5, 0.5, "no valid mesh\n(face not found,\nor ViT-S flat)", ha="center", va="center", fontsize=7, color="gray",
                transform=ax.transAxes)
        return
    v, f = np.asarray(item["vertices"], float), np.asarray(item["faces"])
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = n[:, 2] > 0
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = np.clip(n[keep] @ l, 0, 1) * 0.75 + 0.25
    cols = item.get("colors")
    base = np.full((len(f), 3), 0.8) if cols is None else np.asarray(cols)[f].mean(1)
    rgb = np.clip(base[keep] * shade[:, None], 0, 1)
    order = np.argsort(tri[keep][:, :, 2].mean(1))
    ax.add_collection(PolyCollection(tri[keep][order][:, :, :2], facecolors=rgb[order], edgecolors="none"))
    ax.set_xlim(v[:, 0].min(), v[:, 0].max()); ax.set_ylim(v[:, 1].min(), v[:, 1].max()); ax.set_aspect("equal")


_INVALID = None


def vits_invalid(condition, image_id):
    """True when the ViT-S fit is flat (solver diverged) or used a wrong, tiny face box."""
    global _INVALID
    if _INVALID is None:
        t = pd.read_csv("/mnt/DataBunker/corrector_data/test.csv")
        _INVALID = set(zip(t.condition[t.flat | t.bad_box], t.image_id[t.flat | t.bad_box]))
    return (condition, image_id) in _INVALID


def _predict(args):
    model, condition, image_id = args
    if model == "vits" and vits_invalid(condition, image_id):
        return args, None
    try:
        return args, d.prediction_item(model, condition, image_id)
    except Exception as exc:                   # no fit / failed fit: the face was not found
        return args, None


def predictions(models, conditions, image_id, workers=3):
    """{(model, condition): viewer item or None}, computed in parallel (each aligns like the benchmark)."""
    jobs = [(m, c, image_id) for m in models for c in conditions]
    with ProcessPoolExecutor(workers) as pool:
        return {(m, c): item for (m, c, _), item in pool.map(_predict, jobs, chunksize=2)}


# ------------------------------------------------------------------ cached meshes (built on Kaggle, K18)
VIEW_CACHE = Path(__file__).resolve().parent / "viewer" / "cache"


def read_ply(path):
    """Read the binary PLY written by viewer_items.write_ply: (vertices, faces, colors or None)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii").splitlines()
    nv = int(next(l for l in head if l.startswith("element vertex")).split()[-1])
    nf = int(next(l for l in head if l.startswith("element face")).split()[-1])
    has_c = any("red" in l for l in head)
    vt = np.dtype([("p", "<f4", 3), ("c", "u1", 3)]) if has_c else np.dtype([("p", "<f4", 3)])
    vb = np.frombuffer(raw, vt, nv, end)
    fb = np.frombuffer(raw, np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf, end + nv * vt.itemsize)
    return vb["p"].astype(float), fb["i"].astype(int), (vb["c"] / 255.0 if has_c else None)


def cached_item(model, image_id, condition):
    """The explorer's cached mesh as a render item, or None (not cached, no face found, or invalid ViT-S fit)."""
    import json
    p = VIEW_CACHE / model / image_id / ("gt.ply" if model == "gt" else f"{condition}.ply")
    if not p.is_file():
        return None
    v, f, c = read_ply(p)
    meta = p.with_suffix(".json")
    mean = json.loads(meta.read_text())["mean_mm"] if meta.is_file() else None
    return {"vertices": v, "faces": f, "colors": c, "mean_mm": mean}


def cache_status(models, image_id, conditions):
    """How many of the wanted meshes are in the cache: {model: (cached, missing-with-reason, not built)}."""
    out = {}
    for m in models:
        d = VIEW_CACHE / m / image_id
        out[m] = (sum((d / f"{c}.ply").is_file() for c in conditions),
                  sum((d / f"{c}.missing").is_file() for c in conditions),
                  sum(not (d / f"{c}.ply").is_file() and not (d / f"{c}.missing").is_file() for c in conditions))
    return pd.DataFrame(out, index=["cached", "no mesh", "not built"]).T


def plotly_meshes(items, titles, height=420):
    """Side-by-side interactive 3D meshes inside the notebook (no server needed). items: render items or None."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=len(items), specs=[[{"type": "scene"}] * len(items)], subplot_titles=titles,
                        horizontal_spacing=0.01)
    for k, it in enumerate(items, 1):
        if it is None:
            continue
        v, f = it["vertices"], it["faces"]
        col = it.get("colors")
        kw = {"vertexcolor": [f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in col]} if col is not None else {"color": "#c9b8a8"}
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], flatshading=False,
                                lighting=dict(ambient=0.45, diffuse=0.7, specular=0.1), hoverinfo="skip", **kw), 1, k)
        fig.layout[f"scene{k if k > 1 else ''}"].update(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                                        zaxis_visible=False, camera=dict(eye=dict(x=0, y=0, z=1.6), up=dict(x=0, y=1, z=0)))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
    return fig
