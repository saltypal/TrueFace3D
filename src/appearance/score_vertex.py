"""Per-vertex appearance score against the FaceScape TU colour (Stage 2, step 1).

Every GT face vertex (TU topology, inside facial_mask_v10) has a true colour: the TU 4K texture at its UV
(`tu_texture.gt_vertex_colors`). A method's colour for the same vertex is found by reusing the geometry
scorer's alignment:

    1. similarity-align the method's mesh to the GT scan (`score.align_and_measure`, landmarks + ICP);
    2. closest point on the aligned method surface for each GT face vertex -> triangle + barycentric;
    3. barycentric -> the method's UV -> sample its UV map (albedo or texture), or
       barycentric -> the method's own (unaligned) vertices -> its camera -> sample the input photo.

So any method with a mesh and a UV map (or a camera) is compared per GT vertex, with no new registration.
Vertices farther than `max_mm` from the method surface are left out (the colour would belong elsewhere).

Colour metrics on the valid vertices (all in sRGB 0..1, CIELAB D65):
- de_raw:  mean CIEDE2000 as predicted;
- de_gain: after one least-squares gain in linear RGB (albedo scale is unknown, like mesh scale);
- de_wb:   after one gain per channel (also removes a white-balance cast);
- ITA:     individual typology angle from median L*, b* (skin-tone class), and its absolute error.

Sources scored here:
- `photo_on_gt(case)`     the photo sampled at the projected GT vertices (what the pixels contain; upper bound
                          of any photo-projected texture, needs no fit);
- `deca_vertex_colours()` DECA's albedo (decoded from its 50 BFM texture codes, no network) and DECA's
                          photo texture (photo sampled through DECA's mesh and orthographic camera).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..facescape import score as fs_score
from ..fast_closest import closest_point
from ..kaggle import paths
from . import tu_texture

DECA_DATA = paths.third_party_root() / "DECA" / "data"   # set TRUEFACE3D_THIRD_PARTY when run from a worktree


# ---------------------------------------------------------------- geometry: GT vertex -> method surface

def barycentric(p, a, b, c):
    """(N, 3) barycentric weights of points p on triangles (a, b, c) (points are on the triangles)."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-30, 1e-30, d00 * d11 - d01 * d01)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w = np.stack([1 - w1 - w2, w1, w2], 1)
    return np.clip(w, 0, 1) / np.clip(w, 0, 1).sum(1, keepdims=True)


def apply(t, v):
    return v @ t[:3, :3].T + t[:3, 3]


def correspond(pred_v, pred_f, transform, gt_points):
    """For each GT point: (triangle id, barycentric (N, 3), distance mm) on the aligned prediction."""
    aligned = apply(transform, np.asarray(pred_v, np.float64))
    closest, dist, tri = closest_point(aligned, pred_f, gt_points)
    f = np.asarray(pred_f)[tri]
    bary = barycentric(closest, aligned[f[:, 0]], aligned[f[:, 1]], aligned[f[:, 2]])
    return tri, bary, dist


def align_prediction(case, ds_root, pred_v, pred_f, pred_lmk):
    """Similarity transform prediction -> GT (TU mm), as in the geometry scorer, plus the face-vertex ids."""
    root = str(ds_root)
    topo = np.load(Path(root) / "topology.npz")
    face = np.flatnonzero(fs_score.face_mask_vertices(root))
    gt = case.gt_vertices_tu()
    ref_lmk = gt[topo["landmarks68"][fs_score.IBUG7]]
    dist, lmk_mm, t = fs_score.align_and_measure(pred_v, pred_f, pred_lmk, gt[face], ref_lmk)
    return t, face, {"mean_mm": float(dist.mean()), "landmark7_mm": lmk_mm}


def sample_uv(image, uv):
    """Bilinear sample of a UV map (H, W, 3; uint8 or float 0..1) at (N, 2) UVs (v up). Returns 0..1."""
    img = np.asarray(image)
    scale = 255.0 if img.dtype == np.uint8 else 1.0
    return tu_texture.sample_bilinear(img, tu_texture.uv_to_pixel(uv, img.shape[:2])) / scale


# ---------------------------------------------------------------- colour metrics

def srgb_to_linear(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def fit_gain(pred, gt, per_channel=False):
    """Least-squares gain(s) g minimising |g * pred - gt| in linear RGB."""
    p, q = srgb_to_linear(pred), srgb_to_linear(gt)
    if per_channel:
        return (p * q).sum(0) / np.maximum((p * p).sum(0), 1e-12)
    return np.full(3, (p * q).sum() / max(float((p * p).sum()), 1e-12))


def apply_gain(pred, g):
    return linear_to_srgb(srgb_to_linear(pred) * g)


def lab(rgb):
    from skimage.color import rgb2lab
    return rgb2lab(np.clip(rgb, 0, 1)[None])[0]


def delta_e(a, b):
    from skimage.color import deltaE_ciede2000
    return deltaE_ciede2000(lab(a), lab(b))


def ita(rgb):
    L = lab(rgb)
    return float(np.degrees(np.arctan2(np.median(L[:, 0]) - 50.0, np.median(L[:, 2]))))


def colour_metrics(pred, gt, valid):
    """Summary metrics on the valid vertices, plus per-vertex ΔE arrays (NaN where invalid)."""
    valid = np.asarray(valid, bool) & np.isfinite(pred).all(1) & np.isfinite(gt).all(1)
    n = int(valid.sum())
    out = {"n_valid": n}
    per_vertex = {k: np.full(len(gt), np.nan) for k in ("de_raw", "de_gain", "de_wb")}
    if n < 50:
        return out, per_vertex
    p, q = pred[valid], gt[valid]
    g1, g3 = fit_gain(p, q), fit_gain(p, q, per_channel=True)
    for key, pp in (("de_raw", p), ("de_gain", apply_gain(p, g1)), ("de_wb", apply_gain(p, g3))):
        d = delta_e(pp, q)
        per_vertex[key][valid] = d
        out[key] = float(d.mean())
        out[key + "_median"] = float(np.median(d))
    lp, lq = lab(p), lab(q)
    out.update(gain=float(g1[0]), gain_r=float(g3[0]), gain_g=float(g3[1]), gain_b=float(g3[2]),
               ita_gt=ita(q), ita_pred=ita(p), L_gt=float(np.median(lq[:, 0])), L_pred=float(np.median(lp[:, 0])),
               a_gt=float(np.median(lq[:, 1])), a_pred=float(np.median(lp[:, 1])),
               b_gt=float(np.median(lq[:, 2])), b_pred=float(np.median(lp[:, 2])))
    out["ita_err"] = abs(out["ita_pred"] - out["ita_gt"])
    # skin tone after the same brightness gain as de_gain: ITA on raw colours mostly measures exposure
    out["ita_pred_gain"] = ita(apply_gain(p, g1))
    out["ita_err_gain"] = abs(out["ita_pred_gain"] - out["ita_gt"])
    return out, per_vertex


def drift(clean, clean_valid, degraded, degraded_valid):
    """Mode 2: mean ΔE2000 of the same method, degraded vs clean, on vertices valid in both."""
    both = np.asarray(clean_valid, bool) & np.asarray(degraded_valid, bool)
    if both.sum() < 50:
        return {"n_both": int(both.sum())}
    d = delta_e(degraded[both], clean[both])
    return {"n_both": int(both.sum()), "de_vs_clean": float(d.mean()), "de_vs_clean_median": float(np.median(d))}


# ---------------------------------------------------------------- sources

@lru_cache(maxsize=4)
def _check_refined(root):
    """Photo-on-scan colour needs the ICP-refined cameras (build stage_refine). On 344_03_front the unrefined
    camera (/mnt/DataBunker/facescape_c, refined 0) gives ΔE 5.8 against 3.4 with the refined one
    (/mnt/DataBunker/facescape_c_full): set FACESCAPE_C to the refined folder. Same photos in both."""
    import json
    import warnings
    try:
        info = json.loads((Path(root) / "build_info.json").read_text())
        refined = int(info.get("stage_refine", {}).get("refined", -1))
    except (OSError, ValueError, AttributeError):
        return
    if refined == 0:
        warnings.warn(f"{root}: cameras not ICP-refined; photo-on-scan colours will be misregistered "
                      "(use FACESCAPE_C=/mnt/DataBunker/facescape_c_full)", stacklevel=3)


def photo_on_gt(case, faces=None):
    """The (clean or degraded) photo at each projected GT vertex and its visibility: (N, 3), (N,).

    Visibility is geometric, so it is computed in the clean crop's camera (768 px); a 2 px z-buffer on a
    51 px degraded image would merge most vertices into a few cells and drop them. Colours are sampled in the
    degraded image through its own intrinsics (`K_image`)."""
    from ..facescape.geometry import project
    _check_refined(str(case.root))
    faces = np.asarray(faces) if faces is not None else np.load(Path(case.root) / "topology.npz")["faces"]
    image = case.image()
    pts = case.gt_vertices_camera()
    clean_hw = (int(case.camera.get("height", 768)), int(case.camera.get("width", 768)))
    vis = tu_texture.visible_vertices(pts, faces, project(pts, np.asarray(case.camera["K"])), clean_hw)
    return tu_texture.sample_bilinear(image, case.project(pts)) / 255.0, vis


@lru_cache(maxsize=1)
def _deca_albedo_space():
    z = np.load(DECA_DATA / "FLAME_albedo_from_BFM.npz")
    return z["MU"].astype(np.float32), z["PC"][:, :50].astype(np.float32)


def deca_albedo_map(tex):
    """DECA's albedo UV map (512, 512, 3) RGB 0..1 from its 50 texture codes, as decalib FLAMETex does
    (mean + basis @ code; the stored channel order is BGR). DECA then resizes to 256 px (nearest); we sample
    the 512 px map directly."""
    mu, pc = _deca_albedo_space()
    flat = mu + pc @ np.asarray(tex, np.float32)
    return np.clip(flat.reshape(512, 512, 3)[..., ::-1], 0, 1)


@lru_cache(maxsize=1)
def flame_uv():
    """FLAME head template: vertex faces (F, 3), UV coords (T, 2), UV faces (F, 3) from DECA's head_template.obj."""
    vt, f, ft = [], [], []
    for line in (DECA_DATA / "head_template.obj").read_text().splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            parts = [p.split("/") for p in line.split()[1:4]]
            f.append([int(p[0]) - 1 for p in parts])
            ft.append([int(p[1]) - 1 for p in parts])
    return np.asarray(f), np.asarray(vt), np.asarray(ft)


def _vertex_normals(v, f):
    return tu_texture.vertex_normals(v, f)


def deca_crop_projection(posed_v, faces, cam):
    """DECA scaled-orthographic camera: FLAME vertices -> 224 px crop pixels, depth toward camera, facing mask."""
    s, tx, ty = (float(c) for c in cam)
    x = s * (posed_v[:, 0] + tx)
    y = -s * (posed_v[:, 1] + ty)               # DECA flips y (and z) after projection
    px = np.stack([(x + 1) * 112.0, (y + 1) * 112.0], 1)
    normals = _vertex_normals(posed_v, faces)
    return px, posed_v[:, 2], normals[:, 2]


def ortho_visible(px, depth_toward_cam, facing_z, faces, size, min_cos=0.2, grid=2, tol=0.004):
    """Orthographic z-buffer visibility on a `grid`-pixel lattice (depth in mesh units, larger = nearer)."""
    inside = (px[:, 0] >= 0) & (px[:, 0] <= size - 1) & (px[:, 1] >= 0) & (px[:, 1] <= size - 1)
    cand = inside & (facing_z > min_cos)
    cells = np.floor(px[:, 1] / grid).astype(int) * (size // grid + 2) + np.floor(px[:, 0] / grid).astype(int)
    cells = np.clip(cells, 0, None)
    zmax = np.full(cells.max() + 1, -np.inf)
    np.maximum.at(zmax, cells[cand], depth_toward_cam[cand])
    return cand & (depth_toward_cam >= zmax[cells] - tol)


def deca_fit(folder):
    """Posed mesh, faces, IBUG-7 landmarks and native codes of a stored DECA/EMOCA fit folder."""
    folder = Path(folder)
    v, f, lmk, _ = fs_score.prediction("deca", folder, "posed")
    codes = dict(np.load(folder / "native" / "native_fit.npz", allow_pickle=False))
    return v, f, lmk, codes


def flame_vertex_colours(case, ds_root, v, f, lmk, cam, image_to_crop, albedo_maps=None, image=None, max_mm=5.0):
    """Per GT face vertex, for any FLAME fit with a DECA-style scaled-orthographic camera (DECA, EMOCA, SMIRK):
    the photo read through the fit's own mesh and camera ("texture") and each given FLAME-UV albedo map.

    albedo_maps: {name: (512, 512, 3) RGB 0..1}. Returns a dict of (N_face, ...) arrays and the alignment."""
    tf, uv, ftuv = flame_uv()
    if not np.array_equal(tf, f):
        raise ValueError("mesh faces differ from FLAME head_template.obj")
    t, face, geo = align_prediction(case, ds_root, v, f, lmk)
    gt = case.gt_vertices_tu()[face]
    tri, bary, dist = correspond(v, f, t, gt)
    near = dist <= max_mm
    vert_uv = np.einsum("nk,nkd->nd", bary, uv[ftuv[tri]])

    out = {"face": face, "dist_mm": dist, "near": near, "uv": vert_uv, "transform": t, "geometry": geo}
    for name, amap in (albedo_maps or {}).items():
        col = sample_uv(amap, vert_uv)
        out[name] = col
        out[name + "_valid"] = near & (col.sum(1) > 1e-3)      # BFM / BalanceAlb albedo cover the face only

    image = case.image() if image is None else image
    px_v, depth, facing = deca_crop_projection(v, f, cam)
    vis_v = ortho_visible(px_v, depth, facing, f, 224)
    crop_px = np.einsum("nk,nkd->nd", bary, px_v[f[tri]])
    inv = np.linalg.inv(np.asarray(image_to_crop, np.float64))
    img_px = np.c_[crop_px, np.ones(len(crop_px))] @ inv.T
    img_px = img_px[:, :2] / img_px[:, 2:3]
    out["texture"] = tu_texture.sample_bilinear(image, img_px) / 255.0
    out["texture_valid"] = near & vis_v[f[tri]].all(1)
    out["img_px"] = img_px                                   # where each GT vertex reads the photo (photo pixels)
    vn = _vertex_normals(v, f)
    n = np.einsum("nk,nkd->nd", bary, vn[f[tri]])
    out["normals"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)   # fit's surface normal
    out["tri"], out["bary"] = tri, bary
    return out


def deca_vertex_colours(case, ds_root, folder, image=None, max_mm=5.0):
    """Per GT face vertex: DECA albedo colour, DECA photo-texture colour, validity masks and the alignment.

    `image` is the photo DECA saw (default: the case image). Returns a dict of (N_face, ...) arrays."""
    v, f, lmk, codes = deca_fit(folder)
    out = flame_vertex_colours(case, ds_root, v, f, lmk, codes["cam"], codes["image_to_crop"],
                               {"albedo": deca_albedo_map(codes["tex"])}, image=image, max_mm=max_mm)
    out.update(tex_code=codes["tex"], light=codes["light"])
    return out


# ---------------------------------------------------------------- RealDenseFace ViT-S: photo through its C map

C_MAP_ROW_IS_V = True   # uv_correspondence row index grows with v (checked on 344: far lower ITA error than 1 - v)


def vits_vertex_colours(folder, vert_uv):
    """RealDenseFace ViT-S colour per GT vertex: the ViT-S 512 px crop read through its own UV->image
    correspondence map C at each vertex's FLAME UV. C is predicted by the network before the FLAME solver, so it
    is usable even when the solver returns a flat mesh (39 % of FaceScape fits). The FLAME UV of each GT vertex
    (and its visibility) must come from a well-aligned FLAME fit of the same photo (we use SMIRK's)."""
    with np.load(Path(folder) / "fit" / "priors.npz") as p:
        cmap, crop = p["uv_correspondence"].astype(np.float64), p["crop_rgb"]
    n = cmap.shape[0] - 1
    rows = vert_uv[:, 1] * n if C_MAP_ROW_IS_V else (1 - vert_uv[:, 1]) * n
    c = tu_texture.sample_bilinear(cmap, np.stack([vert_uv[:, 0] * n, rows], 1))      # crop coords 0..1
    return tu_texture.sample_bilinear(crop, c * (crop.shape[0] - 1)) / 255.0


# ---------------------------------------------------------------- one-photo score

def score_deca_case(case, ds_root, folder, max_mm=5.0):
    """Rows (one per source) for one photo: DECA albedo, DECA texture, photo-on-GT; plus per-vertex arrays."""
    gt_all = tu_texture.gt_vertex_colors(case, ds_root)
    dc = deca_vertex_colours(case, ds_root, folder, max_mm=max_mm)
    face = dc["face"]
    gt = gt_all[face]
    photo, vis = photo_on_gt(case)
    sources = {"deca_albedo": (dc["albedo"], dc["albedo_valid"]),
               "deca_texture": (dc["texture"], dc["texture_valid"]),
               "photo_on_gt": (photo[face], vis[face])}
    rows, per_vertex = [], {}
    for name, (pred, valid) in sources.items():
        m, pv = colour_metrics(pred, gt, valid)
        rows.append({"image_id": case.image_id, "condition": case.condition, "source": name,
                     "n_face": len(face), **m, **({"mesh_mean_mm": dc["geometry"]["mean_mm"]}
                                                   if name.startswith("deca") else {})})
        per_vertex[name] = {"colour": pred, "valid": valid, **pv}
    return rows, {"gt": gt, "face": face, "deca": dc, "sources": per_vertex}
