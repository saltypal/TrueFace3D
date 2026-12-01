"""Plotting helpers for the presentation notebooks (prepared_for_demo/presentation/0*.ipynb).

Everything here only reads files that already exist (fits, caches, the dataset); nothing is downloaded or trained.
Only subjects 340 and 344 are ever drawn with photos (FaceScape publishable list).
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_tools as d  # noqa: E402
import results_tools as rt  # noqa: E402

TF = Path("/mnt/DataBunker/TrueFace3D")
DECA = TF / "third_party" / "DECA"
HRN = TF / "third_party" / "HRN"
RAW = Path("/mnt/DataBunker/facescape_raw")
FIG = HERE / "presentation" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ORDER = ["deca", "emoca", "mica", "hrn", "smirk"]           # by year of release
YEAR = {"deca": 2021, "emoca": 2022, "mica": 2022, "hrn": 2023, "smirk": 2024}
VENUE = {"deca": "SIGGRAPH 2021", "emoca": "CVPR 2022", "mica": "ECCV 2022", "hrn": "CVPR 2023", "smirk": "CVPR 2024"}
NAMES = {"deca": "DECA", "emoca": "EMOCA v2", "mica": "MICA", "hrn": "HRN", "smirk": "SMIRK", "gt": "Ground truth"}
COL = {"deca": "#4c72b0", "emoca": "#dd8452", "mica": "#55a868", "hrn": "#937860", "smirk": "#c44e52"}
FIT = {"deca": rt.LOCAL / "k10/fits/deca", "emoca": rt.LOCAL / "k10/fits/emoca", "mica": rt.LOCAL / "k10/fits/mica",
       "smirk": rt.LOCAL / "k10_smirk/fits/smirk", "hrn": rt.KAGGLE / "tf3d-k15-hrn/k15_hrn/fits/hrn"}
TEST_EXPR = {1: "neutral", 2: "smile", 3: "mouth stretch", 19: "brow raiser"}
VIEWS = {"front": "front (0°)", "left45": "left 45°", "right45": "right 45°"}
RCOL = {"forehead": "#f39c34", "nose": "#e8534a", "mouth": "#b46ee0", "cheeks": "#4cc38a", "eyes": "#4f8df5"}


def style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 10, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})


def fit_dir(model, condition="clean", image_id="344_01_front"):
    return FIT[model] / condition / image_id


def native(model, condition="clean", image_id="344_01_front"):
    return dict(np.load(fit_dir(model, condition, image_id) / "native" / "native_fit.npz", allow_pickle=True))


def photo(s=344, e=1, v="front", cond="clean"):
    return d.case(s, e, v, cond).image()


def save(fig, name):
    p = FIG / f"{name}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    return p


# ------------------------------------------------------------------ mesh rendering
def rot(yaw=0.0, pitch=0.0):
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Ry


def render(ax, v, f, colors=None, yaw=0.0, pitch=0.0, title="", base=(0.82, 0.78, 0.74), light=(0.3, 0.4, 1.0),
           fontsize=10):
    """Orthographic Lambert render (painter's order). v: (n,3) with +y up and +z towards the viewer."""
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=fontsize)
    if v is None:
        ax.text(0.5, 0.5, "no mesh\n(face not found)", ha="center", va="center", color="gray", transform=ax.transAxes)
        return
    v = (np.asarray(v, float) - np.asarray(v, float).mean(0)) @ rot(yaw, pitch).T
    f = np.asarray(f)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = n[:, 2] > 0
    l = np.asarray(light, float); l /= np.linalg.norm(l)
    shade = np.clip(n[keep] @ l, 0, 1) * 0.7 + 0.3
    c = np.tile(base, (len(f), 1)) if colors is None else np.asarray(colors, float)[f].mean(1)
    rgb = np.clip(c[keep] * shade[:, None], 0, 1)
    order = np.argsort(tri[keep][:, :, 2].mean(1))
    ax.add_collection(PolyCollection(tri[keep][order][:, :, :2], facecolors=rgb[order], edgecolors=rgb[order], linewidths=0.25))
    pad = 0.03 * np.ptp(v[:, :2], 0).max()
    ax.set_xlim(v[:, 0].min() - pad, v[:, 0].max() + pad); ax.set_ylim(v[:, 1].min() - pad, v[:, 1].max() + pad)
    ax.set_aspect("equal")


def colorbar(fig, ax_or_axes, vmax=5.0, label="error (mm)", cmap="turbo", **kw):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    return fig.colorbar(sm, ax=ax_or_axes, label=label, **kw)


def heat(x, vmax=5.0, cmap="turbo"):
    return plt.get_cmap(cmap)(np.clip(np.asarray(x) / vmax, 0, 1))[:, :3]


def cached(model, image_id="344_01_front", cond="clean"):
    """Scan-aligned, face-cropped mesh coloured by its error to the scan (the explorer cache), or None."""
    return rt.cached_item(model, image_id, cond)


def drift(model, image_id, cond):
    """Per-vertex distance (mm) of the damaged mesh to the same model's clean mesh (explorer .drift file)."""
    p = rt.VIEW_CACHE / model / image_id / f"{cond}.drift"
    if p.is_file():
        return np.frombuffer(p.read_bytes(), np.float32)
    a, b = cached(model, image_id, cond), cached(model, image_id, "clean")
    if a is None or b is None:
        return None
    from scipy.spatial import cKDTree
    return cKDTree(b["vertices"]).query(a["vertices"])[0].astype(np.float32)


# ------------------------------------------------------------------ FLAME
@functools.lru_cache(maxsize=2)
def flame(n_shape=300):
    import torch  # noqa: F401
    from types import SimpleNamespace
    sys.path.insert(0, str(DECA))
    from decalib.models.FLAME import FLAME
    cfg = SimpleNamespace(flame_model_path=str(DECA / "data" / "generic_model.pkl"), n_shape=n_shape, n_exp=50,
                          flame_lmk_embedding_path=str(DECA / "data" / "landmark_embedding.npy"))
    m = FLAME(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def flame_decode(shape=None, exp=None, pose=None, n_shape=300):
    """FLAME vertices (metres) and 68 3D landmarks. shape: up to n_shape numbers, exp: 50, pose: 6 (global 3 + jaw 3)."""
    import torch
    m = flame(n_shape)
    s = np.zeros(n_shape, np.float32); e = np.zeros(50, np.float32); p = np.zeros(6, np.float32)
    if shape is not None: s[:len(shape)] = shape
    if exp is not None: e[:len(exp)] = exp[:50]
    if pose is not None: p[:len(pose)] = pose
    with torch.no_grad():
        v, _, l3 = m(torch.tensor(s)[None], torch.tensor(e)[None], torch.tensor(p)[None])
    return v[0].numpy(), l3[0].numpy()


@functools.lru_cache(maxsize=1)
def flame_faces():
    return flame(100).faces_tensor.numpy()


@functools.lru_cache(maxsize=1)
def flame_uv():
    """Per-vertex UV of FLAME (from DECA's head_template.obj; a vertex on a seam keeps its first UV), and UV faces."""
    vt, fv, ft = [], [], []
    for line in (DECA / "data" / "head_template.obj").read_text().splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            a = [x.split("/") for x in line.split()[1:4]]
            fv.append([int(x[0]) - 1 for x in a]); ft.append([int(x[1]) - 1 for x in a])
    vt, fv, ft = np.array(vt), np.array(fv), np.array(ft)
    uv = np.zeros((fv.max() + 1, 2))
    uv[fv.ravel()] = vt[ft.ravel()]
    return uv, vt, ft


def orth_project(v, cam):
    """DECA/SMIRK scaled-orthographic camera -> pixel coords in the 224 crop."""
    xy = cam[0] * (v[:, :2] + cam[1:3])
    return np.stack([(xy[:, 0] + 1) * 112, (1 - xy[:, 1]) * 112], 1)


def sample_image(img, px):
    h, w = img.shape[:2]
    x = np.clip(np.round(px[:, 0]).astype(int), 0, w - 1); y = np.clip(np.round(px[:, 1]).astype(int), 0, h - 1)
    c = img[y, x, :3].astype(float)
    return c / 255.0 if c.max() > 1.5 else c


def uv_splat(uv, values, size=256, mask_faces=None):
    """Paint per-vertex values into a UV image by linear interpolation over the UV triangles."""
    from matplotlib.tri import Triangulation, LinearTriInterpolator
    gx, gy = np.meshgrid(np.linspace(0, 1, size), np.linspace(1, 0, size))
    vals = np.atleast_2d(np.asarray(values, float).T).T
    out = np.zeros((size, size, vals.shape[1]))
    tri = Triangulation(uv[:, 0], uv[:, 1], mask_faces)
    for k in range(vals.shape[1]):
        out[..., k] = np.ma.filled(LinearTriInterpolator(tri, vals[:, k])(gx, gy), np.nan)
    return out.squeeze()


def deca_albedo(tex):
    """DECA texture code (50) -> 512x512 UV albedo (FLAME albedo model built from BFM)."""
    z = np.load(DECA / "data" / "FLAME_albedo_from_BFM.npz")
    a = z["MU"] + z["PC"][:, :len(tex)] @ np.asarray(tex)
    return np.clip(a.reshape(512, 512, 3)[..., ::-1], 0, 1)   # stored BGR


SH_C = np.array([1 / np.sqrt(4 * np.pi), (2 * np.pi / 3) * np.sqrt(3 / (4 * np.pi)), (2 * np.pi / 3) * np.sqrt(3 / (4 * np.pi)),
                 (2 * np.pi / 3) * np.sqrt(3 / (4 * np.pi)), (np.pi / 4) * 3 * np.sqrt(5 / (12 * np.pi)),
                 (np.pi / 4) * 3 * np.sqrt(5 / (12 * np.pi)), (np.pi / 4) * 3 * np.sqrt(5 / (12 * np.pi)),
                 (np.pi / 4) * 1.5 * np.sqrt(5 / (12 * np.pi)), (np.pi / 4) * 0.5 * np.sqrt(5 / (4 * np.pi))])


def sh_shading(normals, light27):
    n = np.asarray(normals)
    basis = np.stack([np.ones(len(n)), n[:, 0], n[:, 1], n[:, 2], n[:, 0] * n[:, 1], n[:, 0] * n[:, 2], n[:, 1] * n[:, 2],
                      n[:, 0] ** 2 - n[:, 1] ** 2, 3 * n[:, 2] ** 2 - 1], 1) * SH_C
    return basis @ np.asarray(light27).reshape(9, 3)


def sh_sphere(light27, size=160):
    """Image of a white sphere lit by 9 spherical-harmonic coefficients per colour channel (DECA's light model)."""
    y, x = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    inside = x ** 2 + y ** 2 < 1
    z = np.sqrt(np.clip(1 - x ** 2 - y ** 2, 0, 1))
    n = np.stack([x[inside], y[inside], z[inside]], 1)
    img = np.ones((size, size, 3))
    s = sh_shading(n, light27)
    g = s.mean(1)
    g = np.clip(0.1 + 0.9 * (g - g.min()) / max(np.ptp(g), 1e-6), 0, 1)        # brightness, stretched to show the direction
    img[inside] = g[:, None]
    return img


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ BFM (HRN coarse layer)
@functools.lru_cache(maxsize=1)
def bfm():
    from scipy.io import loadmat
    m = loadmat(HRN / "assets/3dmm_assets/BFM/BFM_model_front.mat")
    return {k: m[k] for k in ("meanshape", "idBase", "exBase", "tri", "meantex", "texBase")}


def bfm_decode(id80=None, exp64=None):
    b = bfm()
    s = b["meanshape"].ravel().astype(float).copy()
    if id80 is not None: s += b["idBase"] @ id80
    if exp64 is not None: s += b["exBase"] @ exp64
    v = s.reshape(-1, 3)
    return v - v.mean(0), b["tri"].astype(int) - 1


def hrn_split(c):
    return {"identity": c[:80], "expression": c[80:144], "texture": c[144:224], "rotation": c[224:227],
            "lighting": c[227:254], "translation": c[254:257]}


def load_obj(path):
    import trimesh
    m = trimesh.load(str(path), process=False, force="mesh")
    return np.asarray(m.vertices, float), np.asarray(m.faces)


# ------------------------------------------------------------------ charts
def code_bars(ax, values, label, color="#4c72b0", ylim=None):
    v = np.asarray(values).ravel()
    ax.bar(range(len(v)), v, color=color, width=0.85)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{label}  ({len(v)} numbers)", fontsize=9, loc="left")
    ax.set_xticks([]); ax.tick_params(labelsize=7)
    if ylim: ax.set_ylim(*ylim)


def pipeline(steps, title, name, color="#4c72b0", sub=None):
    """Draw a left-to-right pipeline: steps = [(heading, body), ...]. Saved as figures/<name>.png."""
    n = len(steps)
    fig, ax = plt.subplots(figsize=(2.55 * n, 2.5))
    ax.set_xlim(0, n); ax.set_ylim(0, 1); ax.axis("off")
    for i, (h, b) in enumerate(steps):
        box = FancyBboxPatch((i + 0.06, 0.12), 0.80, 0.70, boxstyle="round,pad=0.02,rounding_size=0.06",
                             fc=color if i in (0, n - 1) else "white", ec=color, lw=2, alpha=0.95)
        ax.add_patch(box)
        tc = "white" if i in (0, n - 1) else "#222"
        ax.text(i + 0.46, 0.70, h, ha="center", va="center", fontsize=10, fontweight="bold", color=tc, wrap=True)
        ax.text(i + 0.46, 0.40, b, ha="center", va="center", fontsize=8, color=tc, linespacing=1.3)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((i + 0.87, 0.47), (i + 1.05, 0.47), arrowstyle="-|>", mutation_scale=16, color="#555", lw=1.6))
    ax.set_title(title, fontsize=13, loc="left")
    if sub:
        ax.text(0, 0.0, sub, fontsize=8.5, color="#555", transform=ax.transAxes)
    save(fig, name)
    return fig


def region_masks():
    from src.facescape.regions import region_masks as rm
    return rm()


# ------------------------------------------------------------------ corrected meshes (SMIRK corrector)
CORR = {"smirk": rt.LOCAL / "smirk_corr_cw4/fits/smirk"}


def aligned_item(model, folder, image_id, condition, vmax=5.0):
    """Like demo_tools.prediction_item but for any fit folder (e.g. a corrected bundle): aligned to the scan as the
    benchmark does, cropped to the scored face region, coloured by distance to the scan. None if no fit."""
    from src.facescape import score as sc
    from src.fast_closest import closest_point
    import trimesh
    folder = Path(folder)
    if not (folder / "native" / "posed.obj").is_file() and not (folder / "record.json").is_file():
        return None
    s, e, v = image_id.split("_")
    c = d.case(s, e, v, condition)
    gt = c.gt_vertices_tu(); topo = d.topology(); mask = d.face_mask()
    pv, pf, lmk, _ = sc.prediction(model, folder, "posed")
    dist, _, t = sc.align_and_measure(pv, pf, lmk, gt[mask], gt[topo["landmarks68"][sc.IBUG7]])
    va = trimesh.transform_points(np.asarray(pv, float), t)
    _, dd, tri = closest_point(gt, topo["faces"], va)
    over = mask[topo["faces"][tri]].all(1) & (dd < 15)
    va, f, used = d.face_region(va, np.asarray(pf), over)
    return {"vertices": va, "faces": f, "colors": heat(dd[used], vmax), "mean_mm": float(dist.mean())}


# ------------------------------------------------------------------ per-model damage report (graphs only, v2 notebooks)
REGIONS = ["forehead", "nose", "mouth", "cheeks", "eyes"]
COL["vits"] = "#8172b3"; NAMES["vits"] = "ViT-S (RealDenseFace)"; YEAR["vits"] = 2025


@functools.lru_cache(maxsize=1)
def bench():
    """Every posed score (5 models + ViT-S), region scores, movement vs own clean mesh, fit failures."""
    import glob
    import pandas as pd
    from src.robustness.profiles import PROFILES
    S = rt.load_scores(); P = S[S.protocol == "posed"]
    V = rt.load_vits(); V = V[V.protocol == "posed"]
    P = pd.concat([P, V[[c for c in P.columns if c in V.columns]]], ignore_index=True)
    R = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(rt.KAGGLE / "k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv")))], ignore_index=True)
    R = R[(R.protocol == "posed") & (R.score_status == "success")].drop_duplicates(["model", "image_id", "condition"])
    bad = set(zip(V.image_id[~V.valid], V.condition[~V.valid]))
    R = R[~((R.model == "vits").to_numpy() & np.array([(i, c) in bad for i, c in zip(R.image_id, R.condition)], bool))]
    SC = pd.read_csv(rt.LOCAL / "self_compare.csv"); SC = SC[SC.status == "ok"]
    F = rt.load_fits()
    fail = F.groupby("model").fit_status.apply(lambda x: 100 * (x != "success").mean()).to_dict()
    fail["vits"] = 100 * (V.score_status != "success").mean()       # no mesh, flat mesh or wrong box
    return dict(P=P, R=R, SC=SC, fail=fail, PN={p: PROFILES[p].name.replace("_", " ") for p in PROFILES}, PROF=list(PROFILES))


def own_pairs(m):
    """This model's damaged photos with the same photo's clean score (its own pairs, not the 5-model common set)."""
    B = bench(); ok = B["P"][(B["P"].model == m) & (B["P"].score_status == "success")].copy()
    clean = ok[ok.condition == "clean"].set_index("image_id").mean_mm
    ok["clean_mm"] = ok.image_id.map(clean); ok = ok.dropna(subset=["clean_mm"])
    ok["delta_mm"] = ok.mean_mm - ok.clean_mm
    ok["profile"] = np.where(ok.condition == "clean", "clean", ok.condition.str.split("_").str[0])
    ok["severity"] = np.where(ok.condition == "clean", 0, ok.condition.str[-1]).astype(int)
    return ok


def damage_report(m):
    """Three figures + a summary for one model: how its scan error changes under damage and where it lands."""
    import pandas as pd
    from IPython.display import Markdown, display
    B = bench(); PN, PROF = B["PN"], B["PROF"]; c = COL[m]; name = NAMES[m]
    T = own_pairs(m); D = T[T.condition != "clean"]; Cl = T[T.condition == "clean"]
    clean_mu = Cl.mean_mm.mean()
    shades = [plt.matplotlib.colors.to_rgba(c, a) for a in (0.35, 0.65, 1.0)]

    # 1 · the error, version by version, and its distribution
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1.6, 1.2]))
    G = D.groupby(["profile", "severity"]).mean_mm.mean()
    x = np.arange(len(PROF))
    for k in (1, 2, 3):
        yk = [G.get((p, k), np.nan) for p in PROF]
        ax[0].bar(x + (k - 2) * 0.27, yk, 0.27, color=shades[k - 1], label=f"severity {k}")
        for i, v in enumerate(yk):
            if not np.isfinite(v): ax[0].text(i + (k - 2) * 0.27, clean_mu, "no mesh", rotation=90, ha="center", va="bottom", fontsize=7, color="#c0392b")
    ax[0].axhline(clean_mu, color="k", ls="--", lw=1.2); ax[0].text(len(PROF) - .5, clean_mu, f" clean {clean_mu:.2f} mm", va="bottom", ha="right")
    ax[0].set_xticks(x, PROF); ax[0].set_ylabel("mean scan error (mm)"); ax[0].legend(fontsize=8, ncol=3, loc="upper left")
    lo = min(G.min(), clean_mu); ax[0].set_ylim(lo * 0.92, G.max() * 1.04)
    ax[0].set_title(f"{name}: scan error on every damaged version (all test photos)")
    s344 = T[T.image_id.str.startswith("344")].groupby("condition").mean_mm.mean()
    conds = ["clean"] + [f"{p}_s{k}" for p in PROF for k in (1, 2, 3)]
    y = s344.reindex(conds).to_numpy()
    ax[1].plot(range(len(conds)), y, "-o", ms=3, color=c); ax[1].axhline(y[0], color="k", ls="--", lw=1)
    for i in range(1, len(conds), 3): ax[1].axvspan(i - .5, i + 2.5, color="#f2f2f2" if (i // 3) % 2 else "white", zorder=0)
    ax[1].set_xticks(range(2, len(conds), 3), PROF, fontsize=8, rotation=90); ax[1].set_ylabel("scan error (mm)")
    ax[1].set_title("subject 344 (her 12 photos): error per version")
    bins = np.linspace(0, np.percentile(T.mean_mm, 99.5), 50)
    ax[2].hist(D.mean_mm, bins=bins, color=c, alpha=.55, label=f"damaged ({len(D):,})", density=True)
    ax[2].hist(Cl.mean_mm, bins=bins, histtype="step", lw=2.2, color="k", label=f"clean ({len(Cl)})", density=True)
    ax[2].axvline(clean_mu, color="k", lw=1); ax[2].axvline(D.mean_mm.mean(), color=c, lw=2)
    ax[2].set_xlabel("scan error (mm)"); ax[2].set_ylabel("share of photos"); ax[2].legend(fontsize=8)
    ax[2].set_title("distribution: clean vs damaged")
    plt.tight_layout(); save(fig, f"m_{m}_error"); plt.show()

    # 2 · which damage hurts most, and how it grows
    inc = D.groupby("profile").delta_mm.mean().reindex(PROF).sort_values()
    top = list(inc.index[::-1][:3])
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1.2, 1.2]))
    ax[0].barh([f"{p} {PN[p]}" for p in inc.index], inc.values, color=["#c0392b" if p in top else c for p in inc.index])
    ax[0].axvline(0, color="k", lw=.6); ax[0].set_xlabel("extra scan error vs the same clean photo (mm)")
    ax[0].set_title("damage-induced increase, per damage (red = the 3 worst)")
    for p in top:
        g = D[D.profile == p].groupby("severity").delta_mm.mean()
        ax[1].plot([0, 1, 2, 3], [0] + [g.get(k, np.nan) for k in (1, 2, 3)], "-o", lw=2, label=f"{p} {PN[p]}")
    ax[1].plot([0, 1, 2, 3], [0] + [D[D.severity == k].delta_mm.mean() for k in (1, 2, 3)], "k--", label="all damages")
    ax[1].set_xticks([0, 1, 2, 3], ["clean", "s1", "s2", "s3"]); ax[1].legend(fontsize=8); ax[1].set_ylabel("increase (mm)")
    ax[1].set_title("growth with strength: the 3 worst damages"); ax[1].axhline(0, color="k", lw=.5)
    b = np.linspace(-1, 2, 61)
    ax[2].hist(D.delta_mm.clip(-1, 2), bins=b, color=c, alpha=.8); ax[2].axvline(0, color="k", lw=.8)
    worse = 100 * (D.delta_mm > 0).mean(); big = 100 * (D.delta_mm > 0.5).mean()
    ax[2].set_yscale("log"); ax[2].set_xlabel("increase (mm), every damaged photo"); ax[2].set_ylabel("photos (log)")
    ax[2].set_title(f"{worse:.0f}% of damaged photos get worse, {big:.1f}% by > 0.5 mm")
    plt.tight_layout(); save(fig, f"m_{m}_damages"); plt.show()

    # 3 · where on the face
    R = B["R"][B["R"].model == m]
    have_reg = len(R) > 0
    mv = B["SC"][B["SC"].model == m]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
    if have_reg:
        cr = R[R.condition == "clean"].set_index("image_id")
        dr = R[R.condition != "clean"]
        reg_inc = pd.Series({r: (dr[f"g_{r}"].to_numpy() - cr[f"g_{r}"].reindex(dr.image_id).to_numpy()) for r in REGIONS}).map(np.nanmean)
        ax[0].bar(REGIONS, reg_inc.values, color=[RCOL[r] for r in REGIONS], edgecolor=["k" if r == reg_inc.idxmax() else "none" for r in REGIONS], lw=2)
        for i, v in enumerate(reg_inc.values): ax[0].text(i, v, f"{v:+.3f}", ha="center", va="bottom")
        ax[0].set_ylabel("increase vs clean (mm)"); ax[0].set_title("where the extra scan error lands (REALY regions + eyes)")
        ax[0].axhline(0, color="k", lw=.5)
    else:
        ax[0].text(.5, .5, "no region scores", ha="center"); ax[0].axis("off"); reg_inc = None
    if len(mv):
        mr = mv[[f"s_{r}" for r in REGIONS]].mean(); mr.index = REGIONS
        ax[1].bar(REGIONS, mr.values, color=[RCOL[r] for r in REGIONS])
        for i, v in enumerate(mr.values): ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom")
        ax[1].set_ylabel("mm"); ax[1].set_title("average movement per region vs its own clean mesh, all damages")
    else:
        ax[1].text(.5, .5, "movement vs own clean mesh: FLAME models only\n(HRN uses another mesh layout)", ha="center", va="center"); ax[1].axis("off")
    plt.tight_layout(); save(fig, f"m_{m}_regions"); plt.show()

    lines = [f"**{name} under damage, in numbers** (its own clean/damaged pairs; the 5-model comparison on one common photo set is in the benchmark notebook)",
             "", "| | |", "|---|---|",
             f"| clean scan error | **{clean_mu:.2f} mm** over {len(Cl)} clean photos |",
             f"| damaged scan error | {D.mean_mm.mean():.2f} mm over {len(D):,} damaged photos |",
             f"| average damage-induced increase | **{D.delta_mm.mean():+.3f} mm** ({100 * D.delta_mm.mean() / clean_mu:.1f}% of clean) |",
             f"| photos with no usable mesh | {B['fail'].get(m, float('nan')):.1f}% |",
             f"| worst damages | " + ", ".join(f"{p} {PN[p]} ({inc[p]:+.3f})" for p in top) + " |",
             f"| mildest damages | " + ", ".join(f"{p} {PN[p]}" for p in inc.index[:3]) + " |"]
    if reg_inc is not None:
        lines.append(f"| region hit hardest | **{reg_inc.idxmax()}** ({reg_inc.max():+.3f} mm) |")
    display(Markdown("\n".join(lines)))


def damage_brief(m):
    """Compact damage result for one model: per-damage increase + region increase in one figure, and one line."""
    import pandas as pd
    from IPython.display import Markdown, display
    B = bench(); PN, PROF = B["PN"], B["PROF"]; c = COL[m]; name = NAMES[m]
    T = own_pairs(m); D = T[T.condition != "clean"]; clean_mu = T[T.condition == "clean"].mean_mm.mean()
    inc = D.groupby("profile").delta_mm.mean().reindex(PROF).sort_values(); top = list(inc.index[::-1][:3])
    R = B["R"][B["R"].model == m]
    fig, ax = plt.subplots(1, 2, figsize=(15, 3.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax[0].barh([f"{p} {PN[p]}" for p in inc.index], inc.values, color=["#c0392b" if p in top else c for p in inc.index])
    ax[0].axvline(0, color="k", lw=.6); ax[0].set_xlabel("extra scan error vs the same clean photo (mm)"); ax[0].tick_params(axis="y", labelsize=8)
    ax[0].set_title(f"{name}: which damage hurts (red = 3 worst)")
    reg = None
    if len(R):
        cr = R[R.condition == "clean"].set_index("image_id"); dr = R[R.condition != "clean"]
        reg = pd.Series({r: np.nanmean(dr[f"g_{r}"].to_numpy() - cr[f"g_{r}"].reindex(dr.image_id).to_numpy()) for r in REGIONS})
        ax[1].bar(REGIONS, reg.values, color=[RCOL[r] for r in REGIONS])
        for i, v in enumerate(reg.values): ax[1].text(i, v, f"{v:+.2f}", ha="center", va="bottom", fontsize=9)
        ax[1].axhline(0, color="k", lw=.5); ax[1].set_title("where the extra error lands")
    plt.suptitle(f"{name} · clean {clean_mu:.2f} mm · average increase {D.delta_mm.mean():+.3f} mm · no mesh {B['fail'].get(m, float('nan')):.1f}%",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(); save(fig, f"b_{m}"); plt.show()
    worse = 100 * (D.delta_mm > 0.5).mean()
    display(Markdown(f"**In short:** {name} gets **{D.delta_mm.mean():+.3f} mm** worse on average ({100 * D.delta_mm.mean() / clean_mu:.1f}% of its clean error); "
                     f"worst under **{', '.join(top)}**" + (f", mostly on the **{reg.idxmax()}**" if reg is not None else "") +
                     f"; {worse:.1f}% of damaged photos get more than 0.5 mm worse."))


# ------------------------------------------------------------------ illustrated pipelines (real artifacts, v2 notebooks)
def _net_icon(ax, encoders, color):
    """Draw 1-3 encoders as CNN-style trapezoids (wide input → narrow code), stacked vertically."""
    from matplotlib.patches import Polygon
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(encoders); h = 0.9 / n
    for k, (name, sub) in enumerate(encoders):
        y0 = 0.95 - (k + 1) * h; cy = y0 + h / 2; H = h * 0.62
        ax.add_patch(Polygon([(0.08, cy - H / 2), (0.92, cy - H / 5), (0.92, cy + H / 5), (0.08, cy + H / 2)],
                             closed=True, fc=color, ec="k", alpha=0.85, lw=1.2))
        for x in np.linspace(0.2, 0.8, 6):           # layer lines
            hh = H / 2 - (H / 2 - H / 5) * (x - 0.08) / 0.84
            ax.plot([x, x], [cy - hh, cy + hh], color="white", lw=1, alpha=0.7)
        ax.text(0.5, cy, name, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(0.5, cy - H / 2 - 0.02, sub, ha="center", va="top", fontsize=7.5, color="#333")


def _codes(fig, rect, groups):
    """Mini bar charts stacked in rect=(x, y, w, h): groups = [(label, values, colour)]."""
    x, y, w, h = rect; n = len(groups); gh = h / n
    for k, (lab, val, c) in enumerate(groups):
        a = fig.add_axes([x, y + h - (k + 1) * gh + gh * 0.18, w, gh * 0.62])
        v = np.asarray(val, float).ravel()
        a.bar(range(len(v)), v, color=c, width=0.9); a.axhline(0, color="k", lw=0.4)
        a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
        a.set_title(f"{lab} ({len(v)})", fontsize=7.5, loc="left", pad=1)


def illustrate(m, image_id="344_01_front"):
    """One strip of real artifacts for model m: photo + detection → crop → network → codes → mesh → error vs scan."""
    from matplotlib.patches import FancyArrowPatch
    z = native(m); fd = fit_dir(m); ph = photo(); c = COL[m]
    it = cached(m, image_id)
    F_ = flame_faces() if m != "hrn" else None
    panels = []                                    # (kind, weight, title, payload)
    if m in ("deca", "emoca"):
        b = z["detected_box"]
        panels += [("photo", 1.0, "1 · photo + face box", ("box", b)), ("img", 0.9, "2 · crop 224×224", plt.imread(fd / "native/crop.png"))]
        enc = [("ResNet-50", "one encoder → all codes")] if m == "deca" else [("DECA encoder", "shape, pose, camera, light"), ("Expression enc.", "2nd ResNet-50 → 50 expr.")]
        panels += [("net", 1.0, "3 · encoder" + ("s" if m == "emoca" else ""), enc)]
        g = [("shape β", z["shape"], "#4c72b0"), ("expression ψ", z["exp"], "#dd8452"), ("pose θ", z["pose"], "#55a868"),
             ("camera", z["cam"], "#8172b3"), ("texture", z["tex"], "#937860"), ("light", z["light"], "#da8bc3")]
        panels += [("codes", 1.2, "4 · codes (236)", g)]
        v = flame_decode(z["shape"], z["exp"], np.r_[0, 0, 0, z["pose"][3:]], n_shape=100)[0]
    elif m == "mica":
        inp = z["arcface_input"].transpose(1, 2, 0); inp = (inp - inp.min()) / np.ptp(inp)
        if inp[..., 0].mean() < inp[..., 2].mean(): inp = inp[..., ::-1]
        ident = np.load(fd / "native/identity.npy")
        panels += [("photo", 1.0, "1 · photo + 5 keypoints", ("pts", z["detected_landmarks"])), ("img", 0.9, "2 · aligned 112×112", inp),
                   ("net", 1.0, "3 · face recognition", [("ArcFace", "ResNet-100, frozen")]),
                   ("grid", 0.9, "4 · identity code (512)", z["arcface"].reshape(16, 32)),
                   ("net", 0.8, "5 · mapping", [("MLP", "512 → 300")]),
                   ("codes", 1.0, "6 · FLAME shape", [("shape β", ident, c), ("expression: always 0", np.zeros(50), "#bbb")])]
        v = flame_decode(ident, n_shape=300)[0]
    elif m == "smirk":
        panels += [("photo", 1.0, "1 · photo + 478 MediaPipe points", ("pts", z["mediapipe_landmarks"])),
                   ("img", 0.9, "2 · crop 224×224", plt.imread(fd / "native/crop.png")),
                   ("net", 1.0, "3 · three encoders", [("Pose enc.", "MobileNet-v3 → pose, cam"), ("Shape enc.", "→ 300 shape"), ("Expr. enc.", "→ expr, jaw, eyelids")]),
                   ("codes", 1.2, "4 · codes (361)", [("shape β", z["shape_params"], "#4c72b0"), ("expression ψ", z["expression_params"], "#dd8452"),
                                                     ("jaw", z["jaw_params"], "#55a868"), ("eyelids", z["eyelid_params"], "#c44e52"),
                                                     ("head pose", z["pose_params"], "#8172b3"), ("camera", z["cam"], "#937860")])]
        v = flame_decode(z["shape_params"], z["expression_params"], np.r_[0, 0, 0, z["jaw_params"]], n_shape=300)[0]
    elif m == "hrn":
        parts = hrn_split(z["coeffs"])
        vc, fb = bfm_decode(parts["identity"], parts["expression"])
        dm = z["deformation_map"].transpose(1, 2, 0); dm = (dm - dm.min()) / np.ptp(dm)
        panels += [("photo", 1.0, "1 · photo (68 landmarks →\naligned 224 face)", ("none", None)),
                   ("net", 1.0, "2 · coarse encoder", [("ResNet-50", "→ 257 BFM coefficients")]),
                   ("codes", 1.1, "3 · BFM codes (257)", [(k, v_, col) for (k, v_), col in zip(parts.items(), ["#4c72b0", "#dd8452", "#937860", "#55a868", "#da8bc3", "#8172b3"])]),
                   ("mesh", 1.0, "4 · coarse BFM face", (vc, fb)),
                   ("img", 0.9, "5 · mid U-Net: 64×64\nUV deformation", dm),
                   ("gray", 0.9, "6 · high U-Net: 256×256\nUV displacement", z["displacement_map"][0])]
        v = None
    if v is not None:
        panels += [("mesh", 1.0, "5 · FLAME mesh" if m != "mica" else "7 · neutral FLAME mesh", (v * 1000, F_))]
    if it is not None:
        panels += [("err", 1.0, f"error vs real scan\n{it['mean_mm']:.2f} mm mean", it)]
    W = sum(p[1] for p in panels); gap = 0.022
    fig = plt.figure(figsize=(2.7 * W + 1, 4.6)); x = 0.01; avail = 0.98 - gap * (len(panels) - 1); boxes = []
    for kind, w, title, pay in panels:
        ww = avail * w / W; rect = [x, 0.06, ww, 0.72]; boxes.append(rect)
        if kind == "codes":
            _codes(fig, rect, pay)
        else:
            a = fig.add_axes(rect)
            if kind == "photo":
                a.imshow(ph)
                if pay[0] == "box":
                    bb = pay[1]; a.add_patch(plt.Rectangle(bb[:2], bb[2] - bb[0], bb[3] - bb[1], fill=False, ec="#00e5ff", lw=2))
                elif pay[0] == "pts":
                    p = np.asarray(pay[1]).reshape(-1, 2); a.scatter(*p.T, s=4 if len(p) > 100 else 18, c="#00e5ff")
                a.axis("off")
            elif kind == "img":
                a.imshow(pay); a.axis("off")
            elif kind == "gray":
                lim = np.percentile(np.abs(pay - np.median(pay)), 99); a.imshow(pay, cmap="gray", vmin=np.median(pay) - lim, vmax=np.median(pay) + lim); a.axis("off")
            elif kind == "grid":
                a.imshow(pay, cmap="RdBu_r"); a.axis("off")
            elif kind == "net":
                _net_icon(a, pay, c)
            elif kind == "mesh":
                render(a, pay[0], pay[1])
            elif kind == "err":
                render(a, pay["vertices"], pay["faces"], colors=pay["colors"])
        fig.text(x + ww / 2, 0.84, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        x += ww + gap
    for r0, r1 in zip(boxes[:-1], boxes[1:]):
        fig.patches.append(FancyArrowPatch((r0[0] + r0[2] - 0.004, 0.42), (r1[0] + 0.004, 0.42), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=18, color="#444", lw=1.8))
    fig.text(0.01, 0.97, f"{NAMES[m]} ({YEAR[m]}): what actually happens to this photo", fontsize=14, fontweight="bold", va="top", color=c)
    save(fig, f"ill_{m}"); plt.show()
