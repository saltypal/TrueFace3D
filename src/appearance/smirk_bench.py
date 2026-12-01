"""Appearance benchmark on SMIRK's mesh: colour sources, a lighting fix and wrinkles, per FaceScape-C test photo.

Stage 1 (`stage1`, needs no restorer output) writes one npz per photo with, per GT face vertex:
  - the alignment of SMIRK's posed mesh to the scan (FLAME UV, photo pixel, surface normal, visibility);
    where SMIRK found no face, DECA's mesh (K11) stands in and `mesh` says so;
  - colours: photo_on_gt (calibrated camera on the true scan), photo (pasted through SMIRK's camera),
    deca_albedo, trust_albedo (TRUST BalanceAlb on DECA's crop);
  - wrinkles: DECA and EMOCA v2 detail displacement read at dense points on the scan's face and the FaceScape
    displacement map (dpmap) at the same points; scored as Pearson r (scale free: the two maps use different units).
Stage 2 (`stage2`) samples the restored photos (GFPGAN / CodeFormer / Real-ESRGAN, from Kaggle) at the same
photo pixels, applies the lighting fix to every pasted source and writes the colour score rows.

Lighting fix (`delight`): in linear RGB, fit per channel 9 spherical-harmonic lighting coefficients so that
DECA albedo x SH(normal) ~ pasted photo over visible vertices, divide the photo by that shading (this also removes
the colour cast, since each channel has its own light), and use DECA's albedo where the photo is hidden, clipped
or in deep shadow. No training.
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import score_vertex as sv
from . import tu_texture as tt
from ..kaggle import paths

SMIRK = os.environ.get("TF3D_SMIRK_FITS", "/mnt/DataBunker/benchmark_local/k10_smirk/fits")
K11 = os.environ.get("TF3D_K11_FITS", "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits")
DPMAP = Path("/mnt/DataBunker/facescape_raw/tu")
EMOCA_DETAIL = Path(os.environ.get("TF3D_EMOCA_DETAIL", "/mnt/DataBunker/appearance_full/emoca/emoca_v2_detail.pt"))
EXPR_NAMES = {1: "1_neutral", 2: "2_smile", 3: "3_mouth_stretch", 19: "19_brow_raiser"}
RESTORERS = ("gfpgan", "codeformer", "esrgan")


def fit_folder(root, model, condition, image_id):
    folder = Path(root) / model / condition / image_id
    rec = folder / "record.json"
    if not rec.is_file() or json.loads(rec.read_text()).get("fit_status") != "success":
        return None
    return folder if (folder / "native" / "native_fit.npz").is_file() else None


# ---------------------------------------------------------------- detail (wrinkle) networks, CPU

@lru_cache(maxsize=1)
def detail_nets():
    import sys
    import torch
    deca = paths.third_party_root() / "DECA"
    if str(deca) not in sys.path:
        sys.path.insert(0, str(deca))
    from decalib.models.decoders import Generator
    from decalib.models.encoders import ResnetEncoder
    nets = {}
    ck = torch.load(deca / "data" / "deca_model.tar", map_location="cpu", weights_only=False)
    em = torch.load(EMOCA_DETAIL, map_location="cpu", weights_only=False) if EMOCA_DETAIL.is_file() else None
    for name, src in (("deca", ck), ("emoca", em)):
        if src is None:
            continue
        e, d = ResnetEncoder(outsize=128), Generator(latent_dim=181, out_channels=1, out_scale=0.01,
                                                      sample_mode="bilinear")
        e.load_state_dict(src["E_detail"], strict=True)
        d.load_state_dict(src["D_detail"], strict=True)
        nets[name] = (e.eval(), d.eval())
    import cv2
    mask = cv2.imread(str(deca / "data" / "uv_face_eye_mask.png"), 0)
    nets["mask"] = cv2.resize(mask, (256, 256)).astype(np.float32) / 255.0
    return nets


def detail_map(model, image, codes):
    """(256, 256) displacement in FLAME UV (row = v as in DECA's uv maps), face/eye-masked, in DECA's units."""
    import torch
    from .trust_cpu import face_crop
    nets = detail_nets()
    enc, dec = nets[model]
    crop = face_crop(image, codes["image_to_crop"])
    with torch.no_grad():
        code = enc(torch.from_numpy(crop.transpose(2, 0, 1).copy())[None])
        cond = torch.cat([torch.from_numpy(codes["pose"][3:6].astype(np.float32))[None],
                          torch.from_numpy(codes["exp"].astype(np.float32))[None], code], 1)
        z = dec(cond)[0, 0].numpy()
    return z * nets["mask"]


# ---------------------------------------------------------------- dense wrinkle points on the scan (per expression)

@lru_cache(maxsize=32)
def wrinkle_points(root, subject, expression, per_tri=4):
    """Dense points on the scan's face (TU triangles inside the face mask), their TU UV, the FaceScape displacement
    at each (dpmap band-limited to 1024 px, centred) and a forehead flag (above the brows)."""
    import cv2
    topo = np.load(Path(root) / "topology.npz")
    faces, uvs, fuv = topo["faces"], topo["uvs"], topo["face_uvs"]
    gt = np.load(Path(root) / "subjects" / str(subject) / "gt" / f"{EXPR_NAMES[expression]}.npz")["vertices"]
    mask = sv.fs_score.face_mask_vertices(root)
    keep = mask[faces].all(1)
    f, fu = faces[keep], fuv[keep]
    b = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])[:per_tri]
    pts = np.einsum("bk,tkd->tbd", b, gt[f]).reshape(-1, 3)
    uv = np.einsum("bk,tkd->tbd", b, uvs[fu]).reshape(-1, 2)
    dpath = DPMAP / str(subject) / "dpmap" / f"{EXPR_NAMES[expression]}.png"
    if dpath.is_file():   # FaceScape dpmap (not used for scoring: its encoding did not match the raw scans)
        dp = cv2.resize(cv2.imread(str(dpath), -1).astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA)
        val = tt.sample_bilinear(dp[..., None], tt.uv_to_pixel(uv, dp.shape[:2]))[:, 0]
        val = val - np.median(val)
    else:
        val = np.zeros(len(uv))
    lm = topo["landmarks68"]
    up = gt[lm[19:25]].mean(0) - gt[lm[8]]
    up /= np.linalg.norm(up)
    brow = (gt[lm[17:27]] @ up).max()
    forehead = pts @ up > brow + 3.0
    vid = np.repeat(f, len(b), axis=0)                    # (P, 3) scan vertex ids of each point's triangle
    bw = np.tile(b, (len(f), 1))                          # (P, 3) barycentric weights
    return pts, val, forehead, vid, bw


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


# ---------------------------------------------------------------- lighting fix

def sh9(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], 1)


def delight(col, valid, normals, albedo, albedo_valid, mode="light", ridge=1e-3, shadow=0.25, clip=0.985):
    """Remove the photo's lighting. Returns (sRGB colour for every vertex, valid mask, info).

    In linear RGB, over visible unclipped vertices, fit  photo_c = albedo_c * SH(n) . L_c + o_c  (o_c: veil/haze
    offset, 9 SH light coefficients per channel), then corrected_c = (photo_c - o_c) / (SH(n) . L_c).
      mode="light": a separate light per channel, so the photo's colour cast is replaced by DECA albedo's colour.
      mode="shade": one grey light (fitted on luminance), so only shading and the veil are removed and the
                    photo keeps its own colour.
      mode="veil":  only the fitted offset o_c is removed (haze / flare veil); shading and colour stay as photographed.
    Note: FaceScape's TU texture keeps the studio shading, so removing shading moves away from the target.
    Vertices the photo cannot give (hidden, clipped, deep shadow) take DECA's albedo (the gain-matched metrics
    compare colour up to one brightness gain)."""
    col = np.clip(np.nan_to_num(col), 0, 1)
    alb_s = np.clip(np.nan_to_num(albedo), 0, 1)
    lin, alb = sv.srgb_to_linear(col), sv.srgb_to_linear(alb_s)
    usable = valid & albedo_valid & (col.max(1) < clip) & (col.min(1) > 0.005)
    out, ok = alb.copy(), albedo_valid.copy()
    if usable.sum() < 200:
        return sv.linear_to_srgb(out), ok, {}
    B = sh9(normals)
    w = np.array([0.2126, 0.7152, 0.0722])
    targets = [lin @ w] if mode == "shade" else [lin[:, c] for c in range(3)]
    albs = [alb @ w] if mode == "shade" else [alb[:, c] for c in range(3)]
    shade, off = np.zeros((len(col), len(targets))), np.zeros(len(targets))
    for c, (y, a) in enumerate(zip(targets, albs)):
        X = np.c_[a[usable, None] * B[usable], np.ones(usable.sum())]
        reg = ridge * len(X) * np.eye(10)
        reg[9, 9] = 0
        coef = np.linalg.solve(X.T @ X + reg, X.T @ y[usable])
        shade[:, c], off[c] = B @ coef[:9], coef[9]
    if mode == "shade":
        off = np.repeat(off, 3)
        shade = np.repeat(shade, 3, 1)
        # keep the photo's colour but put it on the albedo's brightness scale (luminance gain)
    med = np.median(shade[usable], 0)
    good = valid & (col.max(1) < clip) & (shade > shadow * med).all(1)
    corr = np.maximum(lin - off, 0) if mode == "veil" else (lin - off) / np.maximum(shade, 1e-6)
    out[good] = corr[good]
    ok = albedo_valid | good
    return sv.linear_to_srgb(np.clip(out, 0, 1)), ok, {"offset": off, "photo_share": float(good[ok].mean())}


# ---------------------------------------------------------------- final colour: noise-gated photo / albedo

@lru_cache(maxsize=1)
def face_adjacency(root):
    """Sparse adjacency of the scan's face vertices (one-ring), in face-vertex order."""
    import scipy.sparse as sp
    topo = np.load(Path(root) / "topology.npz")
    mask = sv.fs_score.face_mask_vertices(root)
    face = np.flatnonzero(mask)
    idx = -np.ones(len(mask), int)
    idx[face] = np.arange(len(face))
    f = idx[topo["faces"][mask[topo["faces"]].all(1)]]
    i = np.r_[f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]]
    j = np.r_[f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]]
    a = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(face), len(face)))
    a.data[:] = 1
    return a


def smooth_on_mesh(lin, valid, adj, rings=3):
    x, w = np.where(valid[:, None], lin, 0), valid.astype(float)
    for _ in range(rings):
        x, w = adj @ x + x, adj @ w + w
    return x / np.maximum(w, 1e-9)[:, None]


def noise_score(col, valid, adj):
    """Photo noise without ground truth: median |photo - 3-ring mesh average| / median brightness (linear)."""
    lin = sv.srgb_to_linear(np.clip(np.nan_to_num(col), 0, 1))
    s = smooth_on_mesh(lin, valid, adj)
    return float(np.median(np.abs(lin - s)[valid].mean(1)) / max(np.median(lin[valid].mean(1)), 1e-6))


NOISE_SMOOTH, NOISE_ALBEDO = 0.05, 0.15   # set from the per-condition noise of the first person (325), not from GT
HAZE_RATIO, HAZE_TARGET = 0.66, 0.80      # photo/albedo skin saturation: haze < 0.66, clean ~0.8 (person 325 only)


def saturation_ratio(col, valid, albedo, albedo_valid):
    """Median skin chroma of the pasted photo over that of DECA's albedo (photo only, no ground truth)."""
    v = valid & albedo_valid
    if v.sum() < 200:
        return np.nan
    ch = lambda c: np.median(np.hypot(*sv.lab(np.clip(c[v], 0, 1))[:, 1:].T))  # noqa: E731
    return float(ch(col) / max(ch(albedo), 1e-6))


def dehaze(col, valid, ratio):
    """Scale the photo's chroma (CIELAB a*, b*) back to the clean photo/albedo ratio when haze washed it out."""
    from skimage.color import lab2rgb
    if not np.isfinite(ratio) or ratio >= HAZE_RATIO:
        return col
    lab = sv.lab(np.clip(np.nan_to_num(col), 0, 1))
    lab[:, 1:] *= HAZE_TARGET / max(ratio, 0.2)
    out = col.copy()
    out[valid] = lab2rgb(lab[valid][None])[0]
    return out


def final_colour(col, valid, albedo, albedo_valid, adj, rings=3, haze=False):
    """The proposed colour: the pasted photo; smoothed over the mesh when noisy; blended toward DECA's albedo
    (scaled to the photo's brightness) as noise grows from NOISE_SMOOTH to NOISE_ALBEDO; albedo where hidden.
    haze=True first restores the chroma of a washed-out photo (dehaze)."""
    if haze:
        col = dehaze(np.clip(np.nan_to_num(col), 0, 1), valid, saturation_ratio(col, valid, albedo, albedo_valid))
    lin = sv.srgb_to_linear(np.clip(np.nan_to_num(col), 0, 1))
    alb = sv.srgb_to_linear(np.clip(np.nan_to_num(albedo), 0, 1))
    if valid.sum() < 200:
        return sv.linear_to_srgb(alb), albedo_valid, np.nan
    nz = noise_score(col, valid, adj)
    both = valid & albedo_valid
    g = float((lin[both] * alb[both]).sum() / max((alb[both] ** 2).sum(), 1e-9)) if both.sum() > 50 else 1.0
    alb = np.clip(alb * g, 0, 1)
    ph = smooth_on_mesh(lin, valid, adj, rings) if nz > NOISE_SMOOTH else lin
    w = float(np.clip((NOISE_ALBEDO - nz) / (NOISE_ALBEDO - NOISE_SMOOTH), 0, 1)) if nz > NOISE_SMOOTH else 1.0
    out = np.where(valid[:, None], w * ph + (1 - w) * alb, alb)
    return sv.linear_to_srgb(np.clip(out, 0, 1)), valid | albedo_valid, nz


# ---------------------------------------------------------------- stage 1

def stage1(condition, image_id, root, out_dir):
    from ..facescape.dataset import FaceScapeC
    from . import trust_cpu
    t0 = time.time()
    out = Path(out_dir) / f"{image_id}__{condition}.npz"
    if out.is_file():
        return f"{image_id} {condition} cached"
    ds = FaceScapeC.find()
    sid, ex, view = image_id.split("_")
    case = ds.cases(subject=int(sid), expression=int(ex), view=view, condition=condition)[0]
    image = case.image()
    face = np.flatnonzero(sv.fs_score.face_mask_vertices(root))
    gt = tt.gt_vertex_colors(case, root)[face]
    rec = {"gt": gt.astype(np.float32)}
    photo, vis = sv.photo_on_gt(case)
    rec["photo_on_gt"], rec["photo_on_gt_valid"] = photo[face], vis[face]

    smirk = fit_folder(SMIRK, "smirk", condition, image_id)
    deca = fit_folder(K11, "deca", condition, image_id)
    emoca = fit_folder(K11, "emoca", condition, image_id)
    mesh_folder, mesh = (smirk, "smirk") if smirk else (deca, "deca")
    rec["mesh"] = np.array(mesh if mesh_folder else "none")
    if mesh_folder is None:
        np.savez_compressed(out, **rec)
        return f"{image_id} {condition} no mesh"
    v, f, lmk, _ = sv.fs_score.prediction("deca", mesh_folder, "posed")
    z = dict(np.load(mesh_folder / "native" / "native_fit.npz", allow_pickle=False))
    dz = dict(np.load(deca / "native" / "native_fit.npz", allow_pickle=False)) if deca else None
    maps = {}
    if dz is not None:
        maps["deca_albedo"] = sv.deca_albedo_map(dz["tex"])
    maps["trust_albedo"] = trust_cpu.trust_albedo(image, (dz or z)["image_to_crop"])[0]
    o = sv.flame_vertex_colours(case, root, v, f, lmk, z["cam"], z["image_to_crop"], maps, image=image)
    assert np.array_equal(o["face"], face)
    rec.update(mesh_mm=o["geometry"]["mean_mm"], uv=o["uv"].astype(np.float32), near=o["near"],
               normals=o["normals"].astype(np.float32), img_px=(o["img_px"] / image.shape[1]).astype(np.float32),
               photo=o["texture"].astype(np.float32), photo_valid=o["texture_valid"])
    for k in maps:
        rec[k], rec[k + "_valid"] = o[k].astype(np.float32), o[k + "_valid"]

    # wrinkles: dense scan points -> SMIRK surface -> FLAME UV -> detail map
    pts, gt_dp, forehead, vid, bw = wrinkle_points(str(root), int(sid), int(ex))
    full_uv = np.full((len(sv.fs_score.face_mask_vertices(root)), 2), np.nan)
    full_uv[face] = o["uv"]
    full_near = np.zeros(len(full_uv), bool)
    full_near[face] = o["near"]
    puv = np.einsum("pk,pkd->pd", bw, full_uv[vid])       # FLAME UV interpolated from the matched scan vertices
    near = full_near[vid].all(1) & np.isfinite(puv).all(1)
    puv = np.nan_to_num(puv)
    rec["wr_n"] = int(near.sum())
    for name, folder in (("deca", deca), ("emoca", emoca)):
        if folder is None or name not in detail_nets():
            continue
        codes = dict(np.load(folder / "native" / "native_fit.npz", allow_pickle=False))
        dmap = detail_map(name, image, codes)
        pred = tt.sample_bilinear(dmap[..., None], np.stack([puv[:, 0] * 255, (1 - puv[:, 1]) * 255], 1))[:, 0]
        m = near & (np.abs(pred) > 0)
        rec[f"wr_{name}_pred"] = pred.astype(np.float32)
        rec[f"wr_{name}_map"] = dmap.astype(np.float16)
        rec[f"wr_{name}_r"] = pearson(pred[m], gt_dp[m]) if m.sum() > 500 else np.nan
        fm = m & forehead
        rec[f"wr_{name}_r_forehead"] = pearson(pred[fm], gt_dp[fm]) if fm.sum() > 300 else np.nan
    rec["wr_mask"] = near
    np.savez_compressed(out, **rec)
    return f"{image_id} {condition} {mesh} {time.time() - t0:.0f}s"


# ---------------------------------------------------------------- stage 2

def restored_image(restored_root, method, condition, image_id):
    import cv2
    p = Path(restored_root) / method / condition / f"{image_id}.jpg"
    if not p.is_file():
        return None
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def stage2(npz_path, restored_root=None):
    """Score rows for one photo: every colour source, with and without the lighting fix."""
    z = dict(np.load(npz_path, allow_pickle=False))
    image_id, condition = Path(npz_path).stem.split("__")
    gt = z["gt"].astype(np.float64)
    base = {"image_id": image_id, "condition": condition, "mesh": str(z["mesh"])}
    rows, cols = [], {}
    cols["photo_on_gt"] = (z["photo_on_gt"], z["photo_on_gt_valid"])
    if "photo" in z:
        cols["photo"] = (z["photo"], z["photo_valid"])
        for k in ("deca_albedo", "trust_albedo"):
            if k in z:
                cols[k] = (z[k], z[k + "_valid"])
        if restored_root is not None:
            for m in RESTORERS:
                img = restored_image(restored_root, m, condition, image_id)
                if img is not None:
                    px = z["img_px"].astype(np.float64) * img.shape[1]
                    cols[m] = (tt.sample_bilinear(img, px) / 255.0, z["photo_valid"])
        if "deca_albedo" in z:
            adj = face_adjacency(os.environ.get("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full"))
            for k in ["photo", *[m for m in RESTORERS if m in cols]]:
                c, ok, nz = final_colour(cols[k][0], cols[k][1], z["deca_albedo"], z["deca_albedo_valid"], adj)
                cols[f"{k}+final"] = (c, ok & z["near"])
                cols[f"{k}+final@photo"] = (c, cols[k][1])       # same colour, photo's own vertices only
                base[f"noise_{k}"] = nz
                if k == "photo":
                    c, ok, _ = final_colour(cols[k][0], cols[k][1], z["deca_albedo"], z["deca_albedo_valid"], adj, haze=True)
                    cols["photo+final+haze"] = (c, ok & z["near"])
                    cols["photo+final+haze@photo"] = (c, cols[k][1])
                    base["sat_ratio"] = saturation_ratio(cols[k][0], cols[k][1], z["deca_albedo"], z["deca_albedo_valid"])
            # auto: the pasted photo while it is clean; a restorer's photo once the photo's own noise score passes
            # NOISE_SMOOTH (restorers shift skin colour on clean photos but remove low-light / sensor noise)
            for m in ("gfpgan", "codeformer"):
                if m in cols and np.isfinite(base.get("noise_photo", np.nan)):
                    src = m if base["noise_photo"] > NOISE_SMOOTH else "photo"
                    c, ok, _ = final_colour(cols[src][0], cols[src][1], z["deca_albedo"], z["deca_albedo_valid"], adj)
                    cols[f"auto_{m}+final"] = (c, ok & z["near"])
                    cols[f"auto_{m}+final@photo"] = (c, cols[src][1])
    # skin tone from TRUST: the proposed colour with its median chroma (CIELAB a*, b*) moved to TRUST albedo's
    # (global shift, keeps local colour detail) or with TRUST's per-vertex chroma (photo luminance only)
    if "photo+final+haze" in cols and "trust_albedo" in cols:
        from skimage.color import lab2rgb
        c, ok = cols["photo+final+haze"]
        t, tv = cols["trust_albedo"]
        both = ok & tv & cols["photo"][1]
        if both.sum() > 200:
            lc, lt = sv.lab(np.clip(np.nan_to_num(c), 0, 1)), sv.lab(np.clip(np.nan_to_num(t), 0, 1))
            shift = lc.copy()
            shift[:, 1:] += np.median(lt[both, 1:], 0) - np.median(lc[both, 1:], 0)
            swap = lc.copy()
            swap[:, 1:] = lt[:, 1:]
            for tag, lab_ in (("trusttone", shift), ("trustchroma", swap)):
                rgb = np.clip(lab2rgb(lab_[None])[0], 0, 1)
                cols[f"photo+final+haze+{tag}@photo"] = (rgb, cols["photo"][1] & (tv if tag == "trustchroma" else True))
    for name, (pred, valid) in cols.items():
        valid = valid & np.isfinite(gt).all(1)
        if valid.sum() < 50:
            continue
        m, _ = sv.colour_metrics(pred.astype(np.float64), gt, valid)
        rows.append({**base, "source": name, **m})
    wr = {**base}
    for k in ("wr_deca_r", "wr_deca_r_forehead", "wr_emoca_r", "wr_emoca_r_forehead", "wr_n", "mesh_mm"):
        if k in z:
            wr[k] = float(z[k])
    return rows, wr, {k: v for k, v in cols.items()}


# ---------------------------------------------------------------- wrinkle scores (from stage-1 files)

SUBJECTS = (325, 339, 340, 344, 350, 352)


SCAN_DETAIL = Path("/mnt/DataBunker/appearance_full/scan_detail")


@lru_cache(maxsize=64)
def gt_displacement(root, subject, expression, highpass):
    """Raw-scan offset from the TU mesh at the dense points (scripts/build_scan_detail.py; same point set for every
    person, outward positive, mm); highpass = minus the mean of the 64 nearest points (wrinkle band)."""
    z = np.load(SCAN_DETAIL / f"{subject}_{expression}.npz")
    return (z["hp"] if highpass else z["offset"]).astype(np.float64), z["ok"]


@lru_cache(maxsize=8)
def point_neighbours(root, subject, expression, k=64):
    from scipy.spatial import cKDTree
    pts = wrinkle_points(root, subject, expression)[0]
    return cKDTree(pts).query(pts, k=k)[1]


def wrinkle_scores(npz_path, root):
    """Pearson r between predicted detail (DECA / EMOCA displacement, outward positive) and the raw scan's offset,
    at dense face points: own person vs the mean over the other five people with the same expression
    (r_own - r_other = person-specific agreement), raw and high-passed (wrinkle band), face and forehead."""
    import cv2
    z = np.load(npz_path, allow_pickle=False)
    image_id, condition = Path(npz_path).stem.split("__")
    sid, ex, view = image_id.split("_")
    sid, ex = int(sid), int(ex)
    out = {"image_id": image_id, "condition": condition, "view": view, "expression": ex, "subject": sid}
    if "uv" not in z or not (SCAN_DETAIL / f"{sid}_{ex}.npz").is_file():
        return out
    pts, _, forehead, vid, bw = wrinkle_points(root, sid, ex)
    mask = sv.fs_score.face_mask_vertices(root)
    face = np.flatnonzero(mask)
    full_uv = np.full((len(mask), 2), np.nan)
    full_uv[face] = z["uv"]
    full_near = np.zeros(len(mask), bool)
    full_near[face] = z["near"]
    puv = np.einsum("pk,pkd->pd", bw, full_uv[vid])
    near = full_near[vid].all(1) & np.isfinite(puv).all(1)
    xy = np.stack([np.nan_to_num(puv[:, 0]) * 255, (1 - np.nan_to_num(puv[:, 1])) * 255], 1)
    for name in ("deca", "emoca"):
        if f"wr_{name}_map" not in z:
            continue
        dmap = z[f"wr_{name}_map"].astype(np.float32)
        inside = np.abs(tt.sample_bilinear(dmap[..., None], xy)[:, 0]) > 0
        for hp in (False, True):
            pred = tt.sample_bilinear(dmap[..., None], xy)[:, 0]
            for region, sel0 in (("face", near & inside), ("forehead", near & inside & forehead)):
                own, ok = gt_displacement(root, sid, ex, hp)
                sel = sel0 & ok
                if sel.sum() < 300:
                    continue
                if hp:   # same 64-neighbour high-pass on the prediction
                    predh = pred - pred[point_neighbours(root, sid, ex)].mean(1)
                else:
                    predh = pred
                tag = f"{name}_{'hp' if hp else 'raw'}_{region}"
                out[f"{tag}_own"] = pearson(predh[sel], own[sel])
                others = []
                for o in SUBJECTS:
                    if o != sid and (SCAN_DETAIL / f"{o}_{ex}.npz").is_file():
                        g, ok2 = gt_displacement(root, o, ex, hp)
                        s2 = sel & ok2
                        others.append(pearson(predh[s2], g[s2]))
                if others:
                    out[f"{tag}_other"] = float(np.mean(others))
    return out
