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
