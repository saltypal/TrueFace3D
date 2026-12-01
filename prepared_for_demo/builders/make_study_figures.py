"""Concept figures for the study guide (presentation/STUDY_GUIDE.html). Reads existing local files only.

Run: .venv-linux/bin/python prepared_for_demo/builders/make_study_figures.py
Writes presentation/figures/study/*.png (git-ignored with the other figures).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE))
import present_tools as pt  # noqa: E402

OUT = HERE / "presentation" / "figures" / "study"
OUT.mkdir(parents=True, exist_ok=True)
FC = Path("/mnt/DataBunker/facescape_c")
RAW = Path("/mnt/DataBunker/facescape_raw/tu/344")
TOPO = np.load(FC / "topology.npz")
F = TOPO["faces"]
V = np.load(FC / "subjects/344/gt/1_neutral.npz")["vertices"]          # mm, TU layout
CAM = json.loads((FC / "subjects/344/1_neutral/front/camera.json").read_text())
K, R, T = np.array(CAM["K"]), np.array(CAM["R"]), np.array(CAM["t"])
PHOTO = np.asarray(Image.open(FC / "subjects/344/1_neutral/front/clean.png").convert("RGB"))
LM68 = TOPO["landmarks68"].astype(int)
SEVEN = [36, 39, 42, 45, 33, 48, 54]            # eye corners, nose base, mouth corners (iBUG-68 numbering)
pt.style()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=110)
    plt.close(fig)
    print("wrote", name)


def project(X):
    Xc = X @ R.T + T
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:3], Xc[:, 2]


def textured_vertex_colors(tex):
    """Per-vertex colour from the TU texture (a vertex on a UV seam keeps one of its UVs)."""
    uv = np.zeros((len(V), 2))
    uv[F.ravel()] = TOPO["uvs"][TOPO["face_uvs"].ravel()]
    h, w = tex.shape[:2]
    x = np.clip((uv[:, 0] * (w - 1)).astype(int), 0, w - 1)
    y = np.clip(((1 - uv[:, 1]) * (h - 1)).astype(int), 0, h - 1)
    return tex[y, x] / 255.0


# ---------------------------------------------------------------- 1. mesh anatomy
def fig_mesh():
    fig = plt.figure(figsize=(16, 6))
    ax = fig.add_subplot(1, 3, 1)
    pt.render(ax, V, F, title="Ground-truth TU mesh of 344 (neutral)\n26,317 vertices · 52,261 triangles · mm")
    # zoom patch around the nose tip
    tip = V[LM68[30]]
    near = np.linalg.norm(V - tip, axis=1) < 14
    fsel = F[near[F].all(1)]
    ax = fig.add_subplot(1, 3, 2)
    for tri in fsel:
        p = V[np.r_[tri, tri[0]]]
        ax.plot(p[:, 0], p[:, 1], "-", color="#4c72b0", lw=0.5)
    ax.scatter(V[near, 0], V[near, 1], s=6, color="#c44e52", zorder=3)
    ax.set_aspect("equal"); ax.set_title("Zoom on the nose tip: red dots = vertices (x,y,z)\nblue lines = edges of triangles (faces)")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax = fig.add_subplot(1, 3, 3)
    n = pt.vertex_normals(V, F)
    side = np.abs(V[:, 0] - tip[0]) < 1.0      # a vertical slice through the middle of the face
    idx = np.where(side)[0]
    idx = idx[np.argsort(V[idx, 1])]
    ax.plot(V[idx, 2], V[idx, 1], ".", ms=2, color="gray")
    for i in idx[::6]:
        ax.arrow(V[i, 2], V[i, 1], 6 * n[i, 2], 6 * n[i, 1], head_width=1.2, color="#55a868", lw=0.8)
    ax.set_aspect("equal"); ax.set_xlabel("z (mm, towards the camera →)"); ax.set_ylabel("y (mm)")
    ax.set_title("Side slice through the middle of the face\ngreen arrows = vertex normals (unit vector out of the skin)")
    save(fig, "s01_mesh_anatomy")


# ---------------------------------------------------------------- 2. UV unwrapping
def fig_uv():
    tex = Image.open(FC / "subjects/344/gt/1_neutral_texture.jpg").convert("RGB")
    full = tex.size
    tex.thumbnail((1024, 1024))
    tex = np.asarray(tex)
    fig = plt.figure(figsize=(17, 6))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(tex, extent=(0, 1, 0, 1))
    ax.set_title(f"TU texture map ({full[0]}×{full[1]} px)\nthe skin of the mesh, unwrapped flat")
    ax.set_xlabel("u"); ax.set_ylabel("v")
    ax = fig.add_subplot(1, 3, 2)
    ax.imshow(tex, extent=(0, 1, 0, 1), alpha=0.55)
    uv, fu = TOPO["uvs"], TOPO["face_uvs"]
    for tri in fu[::25]:
        p = uv[np.r_[tri, tri[0]]]
        ax.plot(p[:, 0], p[:, 1], "-", color="#1f3b73", lw=0.3)
    ax.set_title("Same map with every 25th triangle drawn at its UV coordinates\neach 3D triangle owns one 2D triangle of the image")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax = fig.add_subplot(1, 3, 3)
    pt.render(ax, V, F, colors=textured_vertex_colors(tex), light=(0, 0, 1),
              title="Mesh coloured by looking up each vertex's (u,v)\nin the texture = 'texture mapping'")
    save(fig, "s02_uv_mapping")


# ---------------------------------------------------------------- 3. displacement / normal maps
def fig_displacement():
    dp = np.asarray(Image.open(RAW / "dpmap/1_neutral.png"))
    dp = dp.astype(float)
    if dp.ndim == 3:
        dp = dp[..., 0]
    fig = plt.figure(figsize=(17, 9))
    ax = fig.add_subplot(2, 3, 1)
    sm = dp[::4, ::4]
    ax.imshow(sm, cmap="gray"); ax.set_title(f"FaceScape TU displacement map (dpmap) of 344\n{dp.shape[1]}×{dp.shape[0]} px, grey = 'no offset'")
    ax.axis("off")
    ax = fig.add_subplot(2, 3, 2)
    h, w = dp.shape
    crop = dp[int(h * 0.30):int(h * 0.42), int(w * 0.35):int(w * 0.65)]
    ax.imshow(crop, cmap="gray"); ax.axis("off")
    ax.set_title("Zoom (eyes and nose)\nfine bright/dark lines = pores, creases, wrinkles")
    ax = fig.add_subplot(2, 3, 3)
    ax.hist(dp.ravel()[::50], bins=120, color="#4c72b0"); ax.set_xlabel("16-bit value (≈32768 = zero offset)")
    ax.set_title(f"Pixel values: centred at the 'zero' level\n(dtype {np.asarray(Image.open(RAW / 'dpmap/1_neutral.png')).dtype})")
    # 1-D concept
    x = np.linspace(0, 10, 800)
    base = 0.6 * np.sin(x / 3.0)
    detail = 0.18 * np.exp(-((x - 4) / 0.25) ** 2) * -1 + 0.12 * np.sin(6 * x) * np.exp(-((x - 7.5) / 1.0) ** 2)
    ax = fig.add_subplot(2, 3, 4)
    ax.plot(x, base, color="gray", lw=2, label="smooth mesh (FLAME / TU)")
    ax.plot(x, base + detail, color="#c44e52", lw=1.5, label="mesh + displacement")
    ax.set_title("Displacement map: really MOVES each surface point\nalong its normal by d(u,v) → true wrinkle geometry")
    ax.legend(fontsize=8); ax.set_ylim(-1, 1)
    ax = fig.add_subplot(2, 3, 5)
    slope = np.gradient(base + detail, x)
    shade_true = 1 / np.sqrt(1 + slope ** 2) * (0.6 - 0.8 * slope / np.sqrt(1 + slope ** 2))
    ax.plot(x, base, color="gray", lw=2, label="geometry stays smooth")
    ax.scatter(x[::4], base[::4] - 0.7, c=shade_true[::4], cmap="gray", s=14, marker="s")
    ax.set_title("Normal map: geometry stays smooth; only the NORMAL\nused for lighting is tilted → shading looks wrinkled")
    ax.text(0.2, -0.9, "shading strip computed from the tilted normals", fontsize=8)
    ax.legend(fontsize=8); ax.set_ylim(-1, 1)
    ax = fig.add_subplot(2, 3, 6); ax.axis("off")
    ax.text(0, 1, "Displacement map vs normal map\n\n"
            "• displacement: scalar d(u,v) in mm. New position = p + d·n.\n"
            "  Changes the silhouette, the depth, the scan error.\n"
            "  DECA detail, HRN fine layer, FaceScape dpmap.\n\n"
            "• normal map: RGB = a unit vector per pixel.\n"
            "  Only changes the lighting calculation, no vertex moves.\n"
            "  Cheap (games); invisible at the silhouette;\n"
            "  zero effect on mm-to-scan error.\n\n"
            "• You can always turn a displacement map into a normal\n"
            "  map (take its gradient). Not the other way round\n"
            "  without integrating.", va="top", fontsize=10, family="monospace")
    save(fig, "s03_displacement_vs_normal")


# ---------------------------------------------------------------- 4. pinhole camera diagram
def fig_pinhole():
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    ax = axs[0]
    f = 1.0
    ax.plot([0], [0], "ko"); ax.text(0.05, -0.15, "camera centre C\n(pinhole)", fontsize=9)
    ax.plot([f, f], [-1.2, 1.2], color="#4c72b0", lw=3); ax.text(f + 0.05, 1.1, "image plane\n(z = f)", color="#4c72b0", fontsize=9)
    for X, Y, c in [(4.0, 0.9, "#c44e52"), (4.0, -0.5, "#55a868"), (6.5, 0.9, "#dd8452")]:
        ax.plot([0, X], [0, Y], "--", color=c, lw=1)
        ax.plot(X, Y, "o", color=c); ax.plot(f, f * Y / X, "s", color=c)
        ax.text(X + 0.1, Y, f"X=({Y:.1f}, Z={X:.1f})", color=c, fontsize=9)
        ax.text(f - 0.55, f * Y / X, f"y={f * Y / X:.2f}", color=c, fontsize=8)
    ax.annotate("", (f, -1.35), (0, -1.35), arrowprops=dict(arrowstyle="<->"))
    ax.text(f / 2 - 0.1, -1.5, "f", fontsize=11)
    ax.axhline(0, color="gray", lw=0.5); ax.text(6.6, 0.05, "optical axis (z)", fontsize=8, color="gray")
    ax.set_xlim(-0.6, 8); ax.set_ylim(-1.7, 1.5); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Pinhole projection (side view): y_img = f · Y / Z\nfarther (orange) → same height looks smaller")
    ax = axs[1]; ax.axis("off")
    txt = (
        "From a 3D point to a pixel (OpenCV convention, exactly what FaceScape-C stores)\n\n"
        "1. Extrinsics (where the camera is):  X_cam = R · X_world + t\n"
        "   R: 3×3 rotation, t: 3-vector (mm). World → camera coordinates.\n\n"
        "2. Perspective divide:  x = X_cam/Z_cam ,  y = Y_cam/Z_cam\n\n"
        "3. Intrinsics (the lens/sensor):  u = fx·x + cx ,  v = fy·y + cy\n"
        "       K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]\n"
        "   fx, fy: focal length in pixels; (cx, cy): principal point.\n\n"
        f"Subject 344, neutral, front camera (crop 768×768):\n"
        f"   fx = fy = {K[0, 0]:.0f} px,  cx = {K[0, 2]:.0f},  cy = {K[1, 2]:.0f}\n"
        f"   distance to face  ‖t‖ ≈ {np.linalg.norm(T):.0f} mm  (≈1.6 m)\n\n"
        "Weak perspective (scaled orthographic), used by DECA/EMOCA/SMIRK:\n"
        "   u = s · (R·X)_x + tx ,  v = s · (R·X)_y + ty      (no divide by Z)\n"
        "   one scale s for the whole face ≈ f / Z_mean. Valid when the face's\n"
        "   depth (~100 mm) ≪ distance (1,640 mm here: ratio 0.06)."
    )
    ax.text(0, 1, txt, va="top", family="monospace", fontsize=10)
    save(fig, "s04_pinhole")


# ---------------------------------------------------------------- 5. real projection of the scan into the photo
def fig_projection():
    px, z = project(V)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6))
    axs[0].imshow(PHOTO); axs[0].set_title("Clean photo 344 · neutral · front (768×768 crop)"); axs[0].axis("off")
    axs[1].imshow(PHOTO)
    s = slice(None, None, 7)
    axs[1].scatter(px[s, 0], px[s, 1], s=0.3, c=z[s], cmap="viridis", alpha=0.6)
    axs[1].set_xlim(0, 768); axs[1].set_ylim(768, 0)
    axs[1].set_title("Every 7th scan vertex projected with K, R, t\ncolour = depth Z_cam (mm): scan sits exactly on the face"); axs[1].axis("off")
    axs[2].imshow(PHOTO)
    lp = px[LM68]
    axs[2].scatter(lp[:, 0], lp[:, 1], s=10, color="yellow", edgecolor="k", lw=0.3)
    axs[2].scatter(lp[SEVEN, 0], lp[SEVEN, 1], s=55, color="red", edgecolor="w")
    for i in SEVEN:
        axs[2].text(lp[i, 0] + 6, lp[i, 1] - 6, str(i), color="w", fontsize=8, weight="bold")
    axs[2].set_title("68 landmarks (yellow) = fixed vertex indices of the TU mesh\nred = the 7 used to start the alignment"); axs[2].axis("off")
    save(fig, "s05_projection_landmarks")


# ---------------------------------------------------------------- 6. perspective vs weak perspective
def fig_perspective():
    Vc = V @ R.T + T
    rel = Vc - Vc.mean(0)
    rel = rel[rel[:, 2] < 40]                              # drop the back of the head (camera looks along +z)
    size_px = 400.0

    def compare(d):
        Xc = rel + np.array([0, 0, d]); f = size_px * d / np.ptp(rel[:, 0])
        persp = f * Xc[:, :2] / Xc[:, 2:3]
        A = Xc[:, :2]; Am, Pm = A.mean(0), persp.mean(0)  # best weak-perspective fit: one scale + shift
        s = ((A - Am) * (persp - Pm)).sum() / ((A - Am) ** 2).sum()
        ortho = s * (A - Am) + Pm
        return persp, ortho, np.linalg.norm(persp - ortho, axis=1)

    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    for ax, d in zip(axs[:3], [250, 500, 1640]):
        persp, ortho, dev = compare(d)
        ax.scatter(ortho[::7, 0], -ortho[::7, 1], s=0.3, color="#4c72b0", label="best weak perspective")
        ax.scatter(persp[::7, 0], -persp[::7, 1], s=0.3, color="#c44e52", label="true perspective")
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"camera {d / 1000:.2f} m, face ≈ 400 px wide\nmean diff {dev.mean():.1f} px, max {dev.max():.1f} px")
    axs[0].legend(markerscale=20, fontsize=8, loc="lower left")
    ds = np.linspace(150, 3000, 60)
    axs[3].plot(ds / 1000, [compare(d)[2].mean() for d in ds], color="k", label="mean")
    axs[3].plot(ds / 1000, [compare(d)[2].max() for d in ds], color="gray", ls=":", label="max")
    axs[3].axvline(1.64, color="#c44e52", ls="--"); axs[3].text(1.7, 10, "FaceScape front camera", color="#c44e52")
    axs[3].set_xlabel("camera distance (m)"); axs[3].set_ylabel("px error of best weak perspective"); axs[3].legend()
    axs[3].set_title("Selfie distance bends the face;\nat 1.6 m orthographic is close")
    save(fig, "s06_perspective_vs_weak")


# ---------------------------------------------------------------- 7. 3DMM / FLAME principal components
def fig_3dmm():
    f = pt.flame_faces()
    fig, axs = plt.subplots(2, 7, figsize=(19, 6.6))
    for row, kind in enumerate(["shape", "exp"]):
        v0, _ = pt.flame_decode(n_shape=100)
        pt.render(axs[row, 0], v0, f, title="mean face T̄" if row == 0 else "mean face T̄")
        for k in range(3):
            for j, sgn in enumerate([-2, 2]):
                c = np.zeros(100 if kind == "shape" else 50); c[k] = sgn * (1 if kind == "shape" else 1.5)
                v, _ = (pt.flame_decode(shape=c, n_shape=100) if kind == "shape" else pt.flame_decode(exp=c, n_shape=100))
                ax = axs[row, 1 + 2 * k + j]
                pt.render(ax, v, f, yaw=25 if kind == "shape" else 0,
                          title=f"{'β' if kind == 'shape' else 'ψ'}{k + 1} = {c[k]:+.0f}", base=(0.75, 0.82, 0.95) if sgn > 0 else (0.95, 0.80, 0.75))
    fig.suptitle("FLAME: top row moves the first 3 identity (shape) components, bottom row the first 3 expression components\n"
                 "everything else = 0. Every face the models output is mean + weighted sum of such patterns", y=1.02)
    save(fig, "s07_3dmm_components")


# ---------------------------------------------------------------- 8. linear blend skinning (jaw)
def fig_lbs():
    m = pt.flame(100)
    w = m.lbs_weights.numpy()                    # (5023, 5): global, neck, jaw, eyeL, eyeR
    f = pt.flame_faces()
    v0, _ = pt.flame_decode(n_shape=100)
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.8))
    pt.render(axs[0], v0, f, colors=pt.heat(w[:, 2], 1.0, "magma"), yaw=35, title="skinning weight to the JAW joint\n(bright = follows the jaw)")
    pt.render(axs[1], v0, f, colors=pt.heat(w[:, 1], 1.0, "magma"), yaw=35, title="weight to the NECK joint")
    for ax, a in zip(axs[2:], [0.0, 0.15, 0.3]):
        v, _ = pt.flame_decode(pose=[0, 0, 0, a, 0, 0], n_shape=100)
        pt.render(ax, v, f, yaw=35, title=f"jaw pose θ_jaw = {a:.2f} rad ({np.degrees(a):.0f}°)")
    fig.suptitle("Linear blend skinning: each vertex moves with a weighted mix of joint rotations "
                 "(v' = Σ_k w_k · G_k(θ) · v). FLAME has 4 joints + global: neck, jaw, 2 eyes", y=1.04)
    save(fig, "s08_lbs_jaw")


# ---------------------------------------------------------------- 9. spherical harmonics basis
def fig_sh():
    fig, axs = plt.subplots(1, 9, figsize=(18, 2.8))
    names = ["1 (ambient)", "x", "y", "z", "xy", "xz", "yz", "x²−y²", "3z²−1"]
    size = 120
    y, x = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    inside = x ** 2 + y ** 2 < 1
    z = np.sqrt(np.clip(1 - x ** 2 - y ** 2, 0, 1))
    basis = [np.ones_like(x), x, y, z, x * y, x * z, y * z, x ** 2 - y ** 2, 3 * z ** 2 - 1]
    for ax, b, nm in zip(axs, basis, names):
        img = np.where(inside, b, np.nan)
        ax.imshow(img, cmap="RdBu_r", vmin=-1.2, vmax=1.2); ax.axis("off"); ax.set_title(nm)
    fig.suptitle("The 9 spherical-harmonic basis functions (bands 0,1,2) evaluated on a sphere's normals. "
                 "Light = 9 weights × 3 colours = 27 numbers; shading(n) = Σ l_k · H_k(n)", y=1.08)
    save(fig, "s09_sh_basis")


# ---------------------------------------------------------------- 10. alignment + ICP + error distribution (2-D toy)
def fig_icp():
    rng = np.random.default_rng(0)
    t = np.linspace(-1.2, 1.2, 300)
    gt = np.c_[t, 0.6 * np.cos(2.2 * t) + 0.08 * np.sin(9 * t)]
    pred = np.c_[t, 0.6 * np.cos(2.2 * t)] + rng.normal(0, 0.01, (300, 2))
    pred[(t > 0.2) & (t < 0.6), 1] += 0.12               # a wrong bump (shape error)
    a = np.radians(18); Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    moved = (pred * 1.25) @ Rm.T + [0.5, 0.3]

    def sim(A, B):                                      # least-squares similarity B ≈ s R A + t (Umeyama)
        ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb
        U, S, Vt = np.linalg.svd(B0.T @ A0)
        D = np.eye(2); D[1, 1] = np.sign(np.linalg.det(U @ Vt))
        Rr = U @ D @ Vt; s = (S * np.diag(D)).sum() / (A0 ** 2).sum()
        return s, Rr, mb - s * ma @ Rr.T

    lm = [20, 100, 150, 200, 280]
    s, Rr, tt = sim(moved[lm], gt[lm]); step1 = s * moved @ Rr.T + tt
    cur = step1.copy()
    from scipy.spatial import cKDTree
    for _ in range(30):
        d, j = cKDTree(cur).query(gt)
        s, Rr, tt = sim(cur[j], gt); cur = s * cur @ Rr.T + tt
    d, _ = cKDTree(cur).query(gt)
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, P, ttl in [(axs[0], moved, "1 · raw prediction: wrong position,\nrotation and size (model's own frame)"),
                       (axs[1], step1, "2 · landmark alignment: similarity\n(s, R, t) fitted on 5 matching points"),
                       (axs[2], cur, "3 · ICP: repeat {closest points → refit s,R,t}\nshape never changes, only placed")]:
        ax.plot(gt[:, 0], gt[:, 1], color="k", lw=2, label="scan (truth)")
        ax.plot(P[:, 0], P[:, 1], color="#c44e52", lw=1.5, label="model")
        if ax is not axs[2]:
            ax.plot(gt[lm, 0], gt[lm, 1], "ko", ms=5); ax.plot(P[lm, 0], P[lm, 1], "o", color="#c44e52", ms=5)
        ax.set_aspect("equal"); ax.set_title(ttl); ax.set_xticks([]); ax.set_yticks([])
    axs[0].legend(fontsize=8)
    dd = d * 100
    axs[3].hist(dd, bins=40, color="#4c72b0")
    for val, nm, c in [(dd.mean(), "mean", "#c44e52"), (np.median(dd), "median", "#55a868"), (np.percentile(dd, 90), "p90", "#dd8452")]:
        axs[3].axvline(val, color=c, lw=2, label=f"{nm} {val:.2f}")
    axs[3].legend(); axs[3].set_xlabel("distance scan point → model (toy units)")
    axs[3].set_title("4 · per-point distances. Mean is pulled up by\nthe wrong bump; median ignores it; p90 = the worst 10%")
    save(fig, "s10_alignment_icp")


# ---------------------------------------------------------------- 11. colour: Lab, ΔE, ITA
def fig_colour():
    from skimage.color import rgb2lab, lab2rgb, deltaE_ciede2000, deltaE_cie76
    base_lab = np.array([62.0, 14.0, 17.0])                 # a mid skin tone
    fig = plt.figure(figsize=(18, 10))
    # (a) ΔE ladder
    ax = fig.add_subplot(2, 3, 1)
    steps = [0, 1, 2, 5, 10, 20]
    for i, de in enumerate(steps):
        lab = base_lab + np.array([0, 0, 0.0])
        # walk along b* until CIEDE2000 reaches de
        lo, hi = 0, 60
        for _ in range(40):
            mid = (lo + hi) / 2
            if deltaE_ciede2000(base_lab, base_lab + [0, mid * 0.3, mid]) < de: lo = mid
            else: hi = mid
        lab = base_lab + [0, lo * 0.3, lo]
        ax.add_patch(plt.Rectangle((i, 0.5), 0.9, 0.45, color=np.clip(lab2rgb(base_lab[None, None])[0, 0], 0, 1)))
        ax.add_patch(plt.Rectangle((i, 0.0), 0.9, 0.45, color=np.clip(lab2rgb(lab[None, None])[0, 0], 0, 1)))
        ax.text(i + 0.45, -0.15, f"ΔE={de}", ha="center")
    ax.set_xlim(-0.1, 6); ax.set_ylim(-0.3, 1); ax.axis("off")
    ax.set_title("CIEDE2000 ladder: top = reference skin, bottom = shifted\n1 ≈ just noticeable · 2–10 clearly different · >10 another colour")
    # (b) Lab axes
    ax = fig.add_subplot(2, 3, 2)
    A, B = np.meshgrid(np.linspace(-40, 60, 200), np.linspace(-40, 60, 200))
    img = lab2rgb(np.dstack([np.full_like(A, 62), A, B]))
    ax.imshow(np.clip(img, 0, 1), extent=(-40, 60, -40, 60), origin="lower")
    ax.plot(base_lab[1], base_lab[2], "ko"); ax.text(base_lab[1] + 2, base_lab[2], "skin", fontsize=10)
    ax.set_xlabel("a*  (green ← → red)"); ax.set_ylabel("b*  (blue ← → yellow)")
    ax.set_title("CIELAB at L* = 62: L* lightness, a*, b* colour.\nBuilt so equal distances ≈ equal perceived difference")
    # (c) ΔE76 vs 2000
    ax = fig.add_subplot(2, 3, 3)
    dirs = {"lighter (L*+)": [1, 0, 0], "redder (a*+)": [0, 1, 0], "yellower (b*+)": [0, 0, 1]}
    ks = np.linspace(0, 15, 30)
    for nm, dvec in dirs.items():
        d00 = [deltaE_ciede2000(base_lab, base_lab + k * np.array(dvec)) for k in ks]
        ax.plot(ks, d00, label=f"ΔE2000, {nm}")
    ax.plot(ks, ks, "k--", label="ΔE76 (plain Euclidean) — same for all")
    ax.set_xlabel("Euclidean step in Lab"); ax.set_ylabel("ΔE"); ax.legend(fontsize=8)
    ax.set_title("ΔE2000 corrects Euclidean Lab: our eyes are\nless sensitive to lightness and saturated shifts")
    # (d) the gain trick
    ax = fig.add_subplot(2, 3, 4)
    rng = np.random.default_rng(1)
    true_rgb = np.clip(lab2rgb(np.c_[rng.normal(62, 6, 400), rng.normal(14, 3, 400), rng.normal(17, 3, 400)][None])[0], 0, 1)
    pred_rgb = np.clip(true_rgb * 0.75 + rng.normal(0, 0.015, true_rgb.shape), 0, 1)
    g = (true_rgb * pred_rgb).sum() / (pred_rgb ** 2).sum()
    raw = deltaE_ciede2000(rgb2lab(true_rgb[None])[0], rgb2lab(pred_rgb[None])[0]).mean()
    gained = deltaE_ciede2000(rgb2lab(true_rgb[None])[0], rgb2lab(np.clip(g * pred_rgb, 0, 1)[None])[0]).mean()
    ax.bar(["raw (25% too dark)", f"after one gain g={g:.2f}"], [raw, gained], color=["#c44e52", "#55a868"])
    ax.set_ylabel("mean ΔE"); ax.set_title("ΔE after one brightness gain: a global exposure\ndifference is not a skin-colour error, so we divide it out")
    # (e) ITA
    ax = fig.add_subplot(2, 3, 5)
    bb = np.linspace(0, 40, 100)
    for ang, nm in [(55, "very light"), (41, "light"), (28, "intermediate"), (10, "tan"), (-30, "brown/dark")]:
        L = 50 + bb * np.tan(np.radians(ang))
        ax.plot(bb, L, label=f"ITA = {ang}° ({nm})")
    ax.plot(base_lab[2], base_lab[0], "ko", ms=8)
    ax.text(base_lab[2] + 1, base_lab[0] - 3, f"skin: ITA={np.degrees(np.arctan((base_lab[0] - 50) / base_lab[2])):.0f}°")
    ax.set_xlabel("b*"); ax.set_ylabel("L*"); ax.set_ylim(20, 100); ax.legend(fontsize=8)
    ax.set_title("ITA = atan((L* − 50) / b*): skin-tone class.\nA tone-class check for fairness, separate from ΔE")
    ax = fig.add_subplot(2, 3, 6); ax.axis("off")
    ax.text(0, 1, "Reading the appearance numbers\n\n"
            "per scan vertex: true colour (TU texture)  vs  method colour\n"
            "  → convert both to Lab → CIEDE2000 → average over face\n\n"
            "photo on TRUE scan, clean   ≈ 4.6  (best possible pasting)\n"
            "photo through SMIRK, clean  ≈ 7.4  (mesh misplacement)\n"
            "damaged photos (mean):\n"
            "   pasted photo   8.93\n   DECA albedo    9.13\n   TRUST albedo   9.05\n"
            "   ours (noise gate + de-haze)  7.93\n\n"
            "TU texture still has studio shading in it,\n"
            "so de-lighting moved colours AWAY from the target.", va="top", family="monospace", fontsize=10)
    save(fig, "s11_colour_deltaE")


# ---------------------------------------------------------------- 12. correlation for wrinkles
def fig_corr():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:96, 0:96]
    truth = np.sin(x / 3.0 + 0.3 * np.sin(y / 9)) * np.exp(-((y - 48) / 30) ** 2)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
    axs[0].imshow(truth, cmap="gray"); axs[0].set_title("'real' detail (scan − smooth)"); axs[0].axis("off")
    for ax, mix, nm in [(axs[1], 0.9, "same pattern"), (axs[2], 0.3, "weak match"), (axs[3], 0.0, "generic folds")]:
        other = np.sin(y / 4.0 + x / 30) * np.exp(-((x - 48) / 30) ** 2)
        p = mix * truth + (1 - mix) * other + rng.normal(0, 0.2, truth.shape)
        r = np.corrcoef(truth.ravel(), p.ravel())[0, 1]
        ax.imshow(p, cmap="gray"); ax.axis("off"); ax.set_title(f"prediction: {nm}\nPearson r = {r:.2f}")
    fig.suptitle("Wrinkle score = Pearson correlation of predicted vs real displacement over the face pixels "
                 "(1 = same pattern, 0 = unrelated). Same person's two scans: 0.24; DECA/EMOCA vs truth: ≈ 0", y=1.05)
    save(fig, "s12_wrinkle_correlation")


# ---------------------------------------------------------------- 13. images from appearance notebooks
def extract_appearance_images():
    import base64
    for nbname in ["08_appearance_colour.ipynb", "09_appearance_wrinkles.ipynb", "06_appearance_scoring.ipynb"]:
        nb = json.loads((HERE / "appearance" / nbname).read_text())
        k = 0
        for c in nb["cells"]:
            for o in c.get("outputs", []):
                png = o.get("data", {}).get("image/png")
                if png:
                    k += 1
                    (OUT / f"app_{nbname[:2]}_{k:02d}.png").write_bytes(base64.b64decode(png))
        print(nbname, k, "images")


if __name__ == "__main__":
    names = sys.argv[1:] or ["mesh", "uv", "displacement", "pinhole", "projection", "perspective", "3dmm", "lbs", "sh",
                             "icp", "colour", "corr", "app"]
    table = {"mesh": fig_mesh, "uv": fig_uv, "displacement": fig_displacement, "pinhole": fig_pinhole,
             "projection": fig_projection, "perspective": fig_perspective, "3dmm": fig_3dmm, "lbs": fig_lbs, "sh": fig_sh,
             "icp": fig_icp, "colour": fig_colour, "corr": fig_corr, "app": extract_appearance_images}
    for n in names:
        try:
            table[n]()
        except Exception as e:  # keep going; report
            import traceback; traceback.print_exc(); print("FAILED", n, e)
