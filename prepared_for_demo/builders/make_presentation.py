"""Build the five presentation notebooks in prepared_for_demo/presentation/.

    .venv-linux/bin/python prepared_for_demo/builders/make_presentation.py [0 1 2 3 4]

0 dataset, 1 how each model builds a mesh, 2 the damages, 3 the benchmark, 4 the SMIRK corrector.
Plots come from present_tools.py; every number is read from the score files when the notebook runs.
Only subjects 340 and 344 are shown with photos.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

OUT = HERE / "archive" / "presentation_v1"          # superseded by make_presentation_v2.py

SETUP = '''import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display, Image
import present_tools as pt
pt.style()'''


# =====================================================================================================
def nb0():
    return [
        md("""# 0 · The problem, the dataset and the models

**TrueFace3D, Stage 1 (geometry).** One photo of a face goes in, a 3D mesh of that face comes out. This is
*monocular parametric face reconstruction*: a network reads the photo and predicts a short list of numbers
(the *codes*), and a statistical face model turns those numbers into a mesh.

Our question: **real photos are often damaged** (blurred, tiny, noisy, compressed, badly lit). How much worse do
the meshes get when the photo is damaged, and can we undo part of that? To measure it honestly we need photos
**and the true 3D shape of the same face**, which is what FaceScape gives us.

| Part of the project | Notebook |
|---|---|
| The dataset and how parametric reconstruction works | **0 (this one)** |
| The five models, step by step, on one photo | 1 |
| The 14 damages we apply to the photos | 2 |
| The benchmark: how much each damage hurts each model, and where on the face | 3 |
| The SMIRK corrector: undoing part of the damage | 4 |"""),
        code(SETUP),
        code('''fig = pt.pipeline([("Photo", "one RGB image\\nof a face"), ("Network", "CNN encoder\\n(ResNet / MobileNet)"),
             ("Codes", "~150-350 numbers:\\nshape, expression,\\npose, camera, light"),
             ("Face model", "FLAME / BFM:\\nmean face +\\nweighted blendshapes"),
             ("3D mesh", "5,023 vertices\\n(FLAME)"), ("Compare", "distance to the\\nreal 3D scan (mm)")],
            "Monocular parametric face reconstruction, and how we score it", "p0_problem", color="#2a6f97")
plt.show()'''),
        md("""## 1 · FaceScape: what it is

**FaceScape** (Yang et al., *FaceScape: a Large-scale High Quality 3D Face Dataset and Detailed Riggable 3D Face
Prediction*, CVPR 2020; extended in TPAMI 2023) was captured in a studio: each person sat inside a **dome of
calibrated DSLR cameras** that all fired at once, and repeated **20 scripted expressions**. From the photos of
one shot the authors built a high-quality 3D scan by multi-view stereo, then registered it to a common mesh
layout (*TU* means *topologically uniform*: every scan has the same 26,317 vertices in the same order, so vertex *k* is the same point on every face).

What the full release contains:

| Part | Contents | Size | Used here |
|---|---|---|---|
| Information | gender and age of 847 people, publishable-ID list | 16 KB | yes |
| **Multi-View Data** | 359 people × 20 expressions × ≈60 calibrated photos + camera parameters | 689 GB (36 files) | **yes: our input photos** |
| **TU-Model** | 847 people × 20 expressions: registered meshes, 4K texture, 4K displacement map | 120 GB (9 files) | **yes: our ground truth** |
| Parametric model | bilinear face model | 15.4 GB | no |

Only **10 people** may be shown in publications (the publishable list). Two of them, **340 and 344**, are in
the part we downloaded, so those are the only faces shown in these notebooks."""),
        code('''# The capture rig: every calibrated camera of subject 344's neutral shot, from the raw Multi-View params.json
P = json.loads((pt.RAW / "mview/fsmview_trainset/344/1_neutral/params.json").read_text())
ids = sorted({int(k.split("_")[0]) for k in P if k.endswith("_K")})
C, D, U = [], [], []
for i in ids:
    Rt = np.array(P[f"{i}_Rt"]); R, t = Rt[:, :3], Rt[:, 3]
    C.append(-R.T @ t); D.append(R.T @ [0, 0, 1]); U.append(R.T @ [0, -1, 0])   # centre, viewing direction, image-up
C, D, U = map(np.array, (C, D, U))
M = np.eye(3)[None] - D[:, :, None] * D[:, None, :]                     # head centre: the point closest to all view rays
centre = np.linalg.lstsq(M.sum(0), (M @ C[:, :, None]).sum(0).ravel(), rcond=None)[0]
used = {json.loads((pt.d.dataset().root / f"subjects/344/1_neutral/{v}/camera.json").read_text())["source_view"]: v for v in pt.VIEWS}
front = [i for i, v in used.items() if v == "front"][0]
up = U.mean(0); up /= np.linalg.norm(up)
fwd = C[ids.index(front)] - centre; fwd -= up * (fwd @ up); fwd /= np.linalg.norm(fwd); side = np.cross(up, fwd)
X = (C - centre) @ np.c_[side, up, fwd]                                 # head frame: x = side, y = up, z = towards front camera
Dh = D @ np.c_[side, up, fwd]
r = np.linalg.norm(X, axis=1).mean()
colr = ["#c44e52" if i in used else "#4c72b0" for i in ids]
fig = plt.figure(figsize=(14, 6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.scatter(X[:, 0], X[:, 2], X[:, 1], s=30, c=colr, depthshade=False)
for x, dd, i in zip(X, Dh, ids):
    ax.plot([x[0], x[0] + dd[0] * r * .25], [x[2], x[2] + dd[2] * r * .25], [x[1], x[1] + dd[1] * r * .25], color="#999", lw=0.7)
    if i in used: ax.text(x[0] * 1.12, x[2] * 1.12, x[1] * 1.12, f"cam {i}: {used[i]}", color="#c44e52", fontsize=9, fontweight="bold")
u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]; hr = r * 0.07
ax.plot_surface(hr * np.cos(u) * np.sin(v), hr * np.sin(u) * np.sin(v), hr * 1.25 * np.cos(v), color="#e8b98f", alpha=0.9)
ax.set_box_aspect((1, 1, 0.8)); ax.set_axis_off(); ax.view_init(elev=18, azim=-70)
ax.set_title(f"{len(ids)} calibrated cameras around the head (red = the 3 we kept)")
ax2 = fig.add_subplot(1, 2, 2)
yaw = np.degrees(np.arctan2(X[:, 0], X[:, 2])); pitch = np.degrees(np.arcsin(X[:, 1] / np.linalg.norm(X, axis=1)))
ax2.scatter(yaw, pitch, c=colr, s=45)
for y_, p_, i in zip(yaw, pitch, ids):
    ax2.annotate(str(i) + (f" {used[i]}" if i in used else ""), (y_, p_), fontsize=7 if i not in used else 9,
                 color="#c44e52" if i in used else "#333", xytext=(3, 3), textcoords="offset points")
for a_ in (0, 45, -45): ax2.axvline(a_, color="#c44e52", lw=0.6, ls="--")
ax2.set_xlabel("angle around the head (°, 0 = front)"); ax2.set_ylabel("camera height (°)")
ax2.set_title("Unrolled: where each camera sits (dashed = the angles we wanted)")
plt.tight_layout(); pt.save(fig, "p0_rig"); plt.show()
print(f"{len(ids)} cameras; the three kept views: " + ", ".join(f"camera {i} -> {v}" for i, v in used.items()))'''),
        code('''# All raw photos of that one shot (thumbnails); the three we kept are framed in red
from PIL import Image as PImage
cols = 10; rows = int(np.ceil(len(ids) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(16, 1.9 * rows))
for ax in axes.ravel(): ax.axis("off")
for ax, i in zip(axes.ravel(), ids):
    im = PImage.open(pt.RAW / f"mview/fsmview_trainset/344/1_neutral/{i}.jpg"); im.draft("RGB", (160, 160)); im.thumbnail((160, 160))
    ax.imshow(im); ax.set_title(f"{i}" + (f" · {used[i]}" if i in used else ""), fontsize=8, color="#c44e52" if i in used else "k")
    if i in used:
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#c44e52"); s.set_linewidth(3); s.set_visible(True)
plt.suptitle("One shot of subject 344 (neutral): every camera fires at the same instant", y=1.0)
plt.tight_layout(); pt.save(fig, "p0_raw_views"); plt.show()'''),
        md("""## 2 · What we took, and why

The full Multi-View release is **689 GB**. We downloaded the two Multi-View archives for people **321–359**
(`fsmview_trainset_images_321-340.zip`, `…_341-359.zip`) and the TU-Model archive for people 301–400, then built a
compact, private dataset we call **FaceScape-C** (*C* for *corrupted*): **6.5 GB**.

Why this range:
* it contains two publishable people (340 and 344), so we can show results;
* it fits our disk and Kaggle's private-dataset limits, while still giving every photo a real 3D scan;
* 38 usable people is enough to split **by person**: the corrector never sees a test person.

How FaceScape-C was built (`python -m src.facescape.build`):
1. For each person and expression, pick the 3 cameras closest to **front (0°), left 45° and right 45°**.
2. Crop each photo to 768×768 px around the face (face ≈ 480 px), and store the camera (K, R, t in mm) so the
   ground-truth scan projects exactly onto the photo.
3. Copy the person's TU scan for that expression (vertices in mm) and the shared mesh layout (faces, UVs, 68 landmarks).
4. Make the damaged copies (notebook 2)."""),
        code('''root = pt.d.dataset().root
subj = pd.read_csv(root / "subjects.csv")
clean = pd.read_csv(root / "manifest_clean.csv"); deg = pd.read_csv(root / "manifest_degraded.csv")
size_gb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9
split = subj.split.value_counts()
display(Markdown(f"""| | |
|---|---|
| people in FaceScape-C | **{len(subj)}** (subjects {subj.subject.min()}-{subj.subject.max()}, one id missing from the archive) |
| train people (corrector) | **{split.get('train', 0)}** |
| test people (benchmark) | **{split.get('test', 0)}**: {", ".join(map(str, sorted(subj.subject[subj.split == 'test'])))} |
| excluded | {split.get('excluded', 0)} (subject {", ".join(map(str, subj.subject[subj.split == 'excluded']))}: its info record is invalid) |
| clean photos | **{len(clean):,}** = 38 people × 20 expressions × 3 views |
| damaged photos | **{len(deg):,}** (test: every damage; train: 3 random damages per photo) |
| total size on disk | **{size_gb:.1f} GB** |"""))
print("Folder layout:")
print("""facescape_c_full/
├── README.md, build_info.json        how and when it was built (git commit, seeds)
├── subjects.csv                      person, gender, age, split, publishable
├── manifest_clean.csv                one row per clean photo (path, camera, ground truth, sha256)
├── manifest_degraded.csv             one row per damaged photo (damage id, severity, seed)
├── topology.npz                      TU mesh layout: 52,261 faces, UVs, 68 landmark vertex ids
├── facial_mask_v10.png               the face region that is scored (UV mask)
└── subjects/344/
    ├── 1_neutral/ … 20_brow_lower/   20 expressions
    │   └── front/ left45/ right45/   3 views
    │       ├── clean.png             768×768 photo
    │       ├── camera.json           K, R, t (TU mm -> camera)
    │       └── degraded/C01_s1.png … R4_s3.png   (test people: 14 damages × 3 levels)
    └── gt/1_neutral.npz, 1_neutral_texture.jpg, …   TU scan (26,317 vertices, mm) + 4K texture""")'''),
        md("""## 3 · One person: subject 344

### All 20 expressions (front camera)
The four framed expressions are the ones in the benchmark: **neutral** (the standard for face-shape benchmarks such
as NoW), **smile**, **mouth stretch** (large jaw motion) and **brow raiser** (forehead wrinkles)."""),
        code('''E = pt.d.dataset().cases(subject=344, view="front", condition="clean")
E = sorted({int(c.expression): c for c in E}.values(), key=lambda c: int(c.expression))
fig, axes = plt.subplots(4, 5, figsize=(15, 12.5))
for ax, c in zip(axes.ravel(), E):
    im = c.image(); h = im.shape[0]
    ax.imshow(im[int(h * .08):int(h * .92), int(h * .12):int(h * .88)])
    test = int(c.expression) in pt.TEST_EXPR
    ax.set_title(f"{c.expression} · {c.expression_name.replace('_', ' ')}" + ("  ✓ TEST" if test else ""),
                 color="#c44e52" if test else "#333", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c44e52" if test else "#ddd"); s.set_linewidth(5 if test else 1)
plt.suptitle("Subject 344: the 20 FaceScape expressions (framed = the 4 used in the benchmark)", fontsize=14)
plt.tight_layout(); pt.save(fig, "p0_expressions"); plt.show()'''),
        md("""### The 12 photos per person in the benchmark: 4 expressions × 3 camera angles"""),
        code('''fig, axes = plt.subplots(3, 4, figsize=(14, 11))
for j, (e, en) in enumerate(pt.TEST_EXPR.items()):
    for i, (v, vn) in enumerate(pt.VIEWS.items()):
        ax = axes[i, j]; ax.imshow(pt.photo(344, e, v)); ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(f"expression {e}: {en}", fontsize=12)
        if j == 0: ax.set_ylabel(vn, fontsize=12)
plt.suptitle("Benchmark photos of one person (the same grid exists for all 6 test people → 72 photos)", fontsize=13)
plt.tight_layout(); pt.save(fig, "p0_test_grid"); plt.show()'''),
        md("""## 4 · The ground truth: a real 3D scan in a fixed layout

Every scan is a **TU mesh** (*topologically uniform*: one fixed mesh layout for every person): 26,317 vertices in millimetres, always in the same order, so vertex *k* is the same
point of the face for every person. Its colour lives in a **UV texture map**: the mesh surface is unwrapped flat
onto a square image, and each triangle knows which part of the image covers it. Only the **face region** (no ears,
neck or back of the head) is scored."""),
        code('''c = pt.d.case(344, 1, "front")
gt = c.gt_vertices_tu(); topo = pt.d.topology(); F = topo["faces"]
from src.appearance import tu_texture as tt
col = np.nan_to_num(tt.gt_vertex_colors(c), nan=0.6)
mask = pt.d.face_mask()
fig, ax = plt.subplots(1, 4, figsize=(17, 5))
pt.render(ax[0], gt, F, title="scan: shape only")
pt.render(ax[1], gt, F, colors=col, title="scan + its texture")
fc = np.where(mask[:, None], [0.85, 0.35, 0.3], [0.8, 0.8, 0.8])
pt.render(ax[2], gt, F, colors=fc, title=f"scored face region ({mask.sum():,} points, red)")
pt.render(ax[3], gt, F, yaw=60, colors=col, title="side view")
L = gt[topo["landmarks68"]] - gt.mean(0)
ax[0].scatter(L[:, 0], L[:, 1], s=8, c="#e63946", zorder=5)
plt.suptitle("Subject 344, neutral: the TU ground-truth scan (red dots on the left: the 68 landmarks)", fontsize=13)
plt.tight_layout(); pt.save(fig, "p0_scan"); plt.show()'''),
        code('''tex = plt.imread(pt.d.dataset().root / "subjects/344/gt/1_neutral_texture.jpg")
uvs, fuv = topo["uvs"], topo["face_uvs"]
fig, ax = plt.subplots(1, 3, figsize=(17, 6))
ax[0].imshow(tex); ax[0].set_title("4K texture map (UV image)")
ax[1].imshow(tex, extent=(0, 1, 0, 1)); ax[1].triplot(uvs[:, 0], uvs[:, 1], fuv[::6], lw=0.15, color="w")
ax[1].set_title("the mesh unwrapped onto it (every 6th triangle)")
proj = c.project(c.gt_vertices_camera())
ax[2].imshow(c.image()); ax[2].scatter(*proj[mask][::8].T, s=0.3, c="#00e5ff", alpha=0.5)
ax[2].scatter(*proj[topo["landmarks68"]].T, s=10, c="#e63946")
ax[2].set_title("scan projected into the photo with the stored camera")
for a in ax: a.axis("off")
plt.tight_layout(); pt.save(fig, "p0_uv"); plt.show()'''),
        md("""## 5 · How a parametric model builds a mesh (DECA on this photo)

A parametric model never predicts 5,023 vertex positions directly. It predicts **codes**, and a fixed face
model turns them into a mesh. We use **FLAME** (Li et al., SIGGRAPH Asia 2017), a head model learned from
thousands of scans:

$$ \\text{mesh} \\;=\\; \\underbrace{\\bar{T}}_{\\text{mean head}} \\;+\\; \\underbrace{\\textstyle\\sum_i \\beta_i S_i}_{\\text{identity (shape)}} \\;+\\; \\underbrace{\\textstyle\\sum_j \\psi_j E_j}_{\\text{expression}} \\quad\\text{then rotated at the neck, jaw and eyes (pose } \\theta\\text{)} $$

Each $S_i$, $E_j$ is a fixed *blendshape* (a pattern of vertex offsets). The network only predicts the weights
$\\beta, \\psi, \\theta$ plus a camera, skin colour and light. Below: the real numbers DECA predicted for subject 344,
and what each group does to the mesh."""),
        code('''z = pt.native("deca"); crop = plt.imread(pt.fit_dir("deca") / "native/crop.png")
fig = plt.figure(figsize=(16, 7.5)); gs = fig.add_gridspec(6, 3, width_ratios=[1, 2.2, 2.2])
a = fig.add_subplot(gs[:, 0]); a.imshow(crop); a.axis("off"); a.set_title("DECA's input: 224×224 crop")
groups = [("shape β (identity)", z["shape"], "#4c72b0"), ("expression ψ", z["exp"], "#dd8452"),
          ("pose θ (head 3 + jaw 3)", z["pose"], "#55a868"), ("camera (scale, x, y)", z["cam"], "#8172b3"),
          ("texture (skin colour)", z["tex"], "#937860"), ("light (9 SH × RGB)", z["light"], "#da8bc3")]
for k, (lab, val, colr) in enumerate(groups):
    pt.code_bars(fig.add_subplot(gs[k % 3 * 2:k % 3 * 2 + 2, 1 + k // 3]), val, lab, colr)
plt.suptitle(f"The {sum(len(g[1]) for g in groups)} numbers DECA reads from one photo", fontsize=13)
plt.tight_layout(); pt.save(fig, "p0_deca_codes"); plt.show()'''),
        code('''F = pt.flame_faces()
stages = [("mean head  T̄", {}), ("+ identity β", dict(shape=z["shape"])), ("+ expression ψ", dict(shape=z["shape"], exp=z["exp"])),
          ("+ jaw pose θ", dict(shape=z["shape"], exp=z["exp"], pose=np.r_[0, 0, 0, z["pose"][3:]]))]
V = [pt.flame_decode(**kw, n_shape=100)[0] * 1000 for _, kw in stages]
fig, ax = plt.subplots(2, 4, figsize=(16, 8.5))
for k, ((t, _), v) in enumerate(zip(stages, V)):
    pt.render(ax[0, k], v, F, title=t, fontsize=12)
    if k:
        moved = np.linalg.norm(V[k] - V[k - 1], axis=1)
        pt.render(ax[1, k], v, F, colors=pt.heat(moved, 6, "magma"), title=f"moved: up to {moved.max():.1f} mm", fontsize=10)
    else:
        pt.render(ax[1, k], v, F, yaw=70, title="side view")
pt.colorbar(fig, ax[1, :], vmax=6, label="vertex movement in this step (mm)", cmap="magma", shrink=0.7)
plt.suptitle("FLAME, step by step: the same 5,023 vertices, moved by each group of codes\\n(the head rotation, 3 more pose numbers, only places the head in the photo)", fontsize=13)
pt.save(fig, "p0_flame_steps"); plt.show()'''),
        md("""### The UV plane: skin colour and light are also codes

Besides shape, DECA predicts **50 texture numbers** (a statistical skin-colour model laid out in FLAME's UV map)
and **27 light numbers** (spherical-harmonic lighting: 9 per colour channel). During training DECA *renders* its
own guess (albedo × shading, seen through the predicted camera) and compares it with the photo. That self-check is
how it learned 3D without any 3D labels."""),
        code('''v_posed, lmk = pt.flame_decode(z["shape"], z["exp"], z["pose"], n_shape=100)
px = pt.orth_project(v_posed, z["cam"]); lp = pt.orth_project(lmk, z["cam"])
uv, vt, ft = pt.flame_uv()
nrm = pt.vertex_normals(v_posed, F); visible = nrm[:, 2] > 0.15
photo_col = pt.sample_image(crop, px); photo_col[~visible] = np.nan
albedo = pt.deca_albedo(z["tex"])
alb_v = albedo[np.clip(((1 - uv[:, 1]) * 511).astype(int), 0, 511), np.clip((uv[:, 0] * 511).astype(int), 0, 511)]
shade = np.clip(pt.sh_shading(nrm, z["light"]).mean(1), 0, None); shade /= np.percentile(shade, 99)
alb_v[alb_v.sum(1) < 0.05] = 0.6        # outside the face the albedo model is empty
fig, ax = plt.subplots(2, 4, figsize=(17, 9))
ax[0, 0].imshow(crop); ax[0, 0].scatter(*px[visible][::3].T, s=0.2, c="#00e5ff", alpha=0.6); ax[0, 0].scatter(*lp.T, s=9, c="#e63946")
ax[0, 0].set_xlim(0, 224); ax[0, 0].set_ylim(224, 0); ax[0, 0].set_title("mesh projected with the predicted camera")
ax[0, 1].imshow(vt[:, :1] * 0 + 1, extent=(0, 1, 0, 1), cmap="gray", vmin=0, vmax=1); ax[0, 1].triplot(vt[:, 0], vt[:, 1], ft, lw=0.2, color="#2a6f97")
ax[0, 1].set_title("FLAME's UV layout (the mesh cut open)"); ax[0, 1].set_aspect("equal")
ax[0, 2].imshow(np.nan_to_num(pt.uv_splat(uv, np.nan_to_num(photo_col, nan=1.0), 256), nan=1.0)); ax[0, 2].set_title("the photo painted into UV\\n(visible part only)")
ax[0, 3].imshow(albedo); ax[0, 3].set_title("predicted albedo (50 texture codes)")
ax[1, 0].imshow(pt.sh_sphere(z["light"])); ax[1, 0].set_title("predicted light on a white ball (27 codes)")
pt.render(ax[1, 1], v_posed * 1000, F, colors=np.c_[shade, shade, shade].clip(0, 1) * 0.9, light=(0, 0, 1), title="shading only")
pt.render(ax[1, 2], v_posed * 1000, F, colors=np.clip(alb_v * shade[:, None], 0, 1), light=(0, 0, 1), title="albedo × shading = DECA's render")
pt.render(ax[1, 3], v_posed * 1000, F, colors=np.nan_to_num(photo_col, nan=0.75), light=(0, 0, 1), title="mesh with the photo's colours")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.suptitle("Camera, UV maps and light: the other half of the codes", fontsize=13)
plt.tight_layout(); pt.save(fig, "p0_uv_light"); plt.show()'''),
        md("""### The final DECA mesh, compared with the real scan
The predicted mesh is aligned to the scan (7 landmarks, then ICP with rotation, shift and scale only) and every
scan point's distance to it is measured in millimetres (details in notebook 3)."""),
        code('''it = pt.cached("deca"); g = pt.cached("gt")
fig, ax = plt.subplots(1, 4, figsize=(17, 5.2))
ax[0].imshow(pt.photo()); ax[0].axis("off"); ax[0].set_title("input photo")
pt.render(ax[1], V[-1], F, title="DECA mesh (full FLAME head)")
gi = pt.d.gt_item(344, 1, "front", colour="texture")
pt.render(ax[2], gi["vertices"], gi["faces"], colors=gi["colors"], title="real scan (face region)")
pt.render(ax[3], it["vertices"], it["faces"], colors=it["colors"], title=f"DECA, coloured by error: mean {it['mean_mm']:.2f} mm")
pt.colorbar(fig, ax[3], vmax=5, label="distance to scan (mm)", shrink=0.8)
plt.tight_layout(); pt.save(fig, "p0_deca_final"); plt.show()'''),
        md("""## Summary

* **FaceScape** gives real studio photos of each face from ≈60 cameras plus a registered 3D scan of the same
  moment, so every photo has a true 3D answer.
* **FaceScape-C**: 38 people (32 train, 6 test), 20 expressions, 3 views (0°, ±45°), 6.5 GB.
* The **benchmark** uses the 6 test people × **4 expressions** (neutral, smile, mouth stretch, brow raiser) × **3 angles** = **72 photos**.
* A parametric model reads **codes** from the photo; **FLAME** (or BFM for HRN) turns them into a mesh. Next:
  notebook 1 does this for all five models."""),
    ]


BUILDERS = {"0": ("00_dataset_and_problem.ipynb", nb0)}


# =====================================================================================================
CARDS = {
    "deca": ("DECA", "Feng, Feng, Black, Bolkart · *Learning an Animatable Detailed 3D Face Model from In-The-Wild Images* · SIGGRAPH 2021",
             "One ResNet-50 reads a 224×224 crop and predicts **all FLAME codes at once** (shape, expression, pose, camera, "
             "skin colour, light). Trained without 3D labels: it renders its own guess and compares it with the photo.",
             [("Photo", "subject 344\nfront, clean"), ("Detect + crop", "face box\n→ 224×224"), ("Encoder", "ResNet-50"),
              ("Codes (236)", "shape 100 · exp 50\npose 6 · cam 3\ntex 50 · light 27"), ("FLAME", "blendshapes +\njaw / neck joints"), ("Mesh", "5,023 vertices")]),
    "emoca": ("EMOCA v2", "Danecek, Black, Bolkart · *EMOCA: Emotion Driven Monocular Face Capture and Animation* · CVPR 2022",
              "Keeps DECA's encoder for identity, pose and camera, and adds a **second ResNet-50 just for expression**, trained "
              "so that an emotion-recognition network sees the same emotion in the render as in the photo.",
              [("Photo", "same photo"), ("Detect + crop", "224×224\n(as DECA)"), ("DECA encoder", "shape, pose,\ncamera, light"),
               ("Expression\nencoder", "2nd ResNet-50\n→ expression 50"), ("FLAME", "DECA shape +\nEMOCA expression"), ("Mesh", "5,023 vertices")]),
    "mica": ("MICA", "Zielonka, Bolkart, Thies · *Towards Metrical Reconstruction of Human Faces* · ECCV 2022",
             "Only answers **who is this?** A face-recognition network (ArcFace) gives a 512-number identity code that ignores "
             "light, pose and expression; a small network maps it to 300 FLAME shape numbers. Trained on real 3D scans, so "
             "the shape is metrically accurate, but the face is always **neutral**.",
             [("Photo", "same photo"), ("Detect + align", "5 keypoints →\n112×112 aligned"), ("ArcFace", "face recognition\nResNet-100"),
              ("Identity (512)", "unit-length\nidentity code"), ("Mapping MLP", "→ 300 FLAME\nshape numbers"), ("Mesh", "neutral FLAME\n5,023 vertices")]),
    "hrn": ("HRN", "Lei, Chen, Zhang, Song, Zheng, Wang · *A Hierarchical Representation Network for Accurate and Detailed Face Reconstruction from In-The-Wild Images* · CVPR 2023",
            "Builds the face **coarse to fine** on a different face model (BFM, 35,709 vertices): a ResNet-50 predicts 257 "
            "BFM coefficients (coarse face), a U-Net predicts a 64×64 **deformation map** in UV space (shape the statistical "
            "model cannot express), another U-Net a 256×256 **displacement map** (wrinkles). Needs a CUDA GPU, so it ran on Kaggle.",
            [("Photo", "same photo"), ("Landmarks +\nalign", "68 points\n→ 224 face"), ("ResNet-50", "257 BFM coeffs:\nid 80 · exp 64 · tex 80\nrot 3 · light 27 · trans 3"),
             ("Coarse mesh", "BFM mean\n+ id + exp"), ("Mid: U-Net", "64×64 UV\ndeformation map"), ("High: U-Net", "256×256 UV\ndisplacement map")]),
    "smirk": ("SMIRK", "Retsinas et al. · *3D Facial Expressions through Analysis-by-Neural-Synthesis* · CVPR 2024",
              "Three small MobileNet-v3 encoders each predict one part of FLAME: **pose + camera**, **shape (300)**, and "
              "**expression (+ jaw, eyelids)**. Trained with a neural renderer that must redraw the photo from the mesh, which "
              "makes expressions faithful. The newest and fastest of the five.",
              [("Photo", "same photo"), ("MediaPipe", "478 landmarks\n→ 224 crop"), ("3 encoders", "MobileNet-v3:\npose · shape · expr"),
               ("Codes (361)", "shape 300 · exp 50\njaw 3 · eyelid 2\npose 3 · cam 3"), ("FLAME", "+ eyelid\nblendshapes"), ("Mesh", "5,023 vertices")]),
}


def model_section(m):
    name, paper, idea, steps = CARDS[m]
    out = [md(f"""---
## {pt_year(m)} · {name}
{paper}

{idea}"""),
           code(f'''fig = pt.pipeline({steps!r}, "{name} ({pt_year(m)}): from photo to mesh", "p1_{m}_pipeline", color=pt.COL["{m}"])
plt.show()''')]
    if m == "deca":
        out += [code('''z = pt.native("deca"); crop = plt.imread(pt.fit_dir("deca") / "native/crop.png"); F = pt.flame_faces()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 2.4]))
ax[0].imshow(PHOTO); b = z["detected_box"]; ax[0].add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="#00e5ff", lw=2))
ax[0].set_title("1 · face detected"); ax[1].imshow(crop); ax[1].set_title("2 · 224×224 crop (network input)")
for a in ax[:2]: a.axis("off")
ax[2].axis("off")
gs = ax[2].get_subplotspec().subgridspec(3, 2, hspace=0.6)
for k, (lab, key, c) in enumerate([("shape", "shape", "#4c72b0"), ("expression", "exp", "#dd8452"), ("pose", "pose", "#55a868"),
                                   ("camera", "cam", "#8172b3"), ("texture", "tex", "#937860"), ("light", "light", "#da8bc3")]):
    pt.code_bars(fig.add_subplot(gs[k % 3, k // 3]), z[key], lab, c)
plt.suptitle("DECA · input and the 236 predicted codes", fontsize=13); pt.save(fig, "p1_deca_codes"); plt.show()'''),
                code('''V = {k: pt.flame_decode(**kw, n_shape=100)[0] * 1000 for k, kw in
     {"mean": {}, "shape": dict(shape=z["shape"]), "posed": dict(shape=z["shape"], exp=z["exp"], pose=np.r_[0, 0, 0, z["pose"][3:]])}.items()}
DECA_V = V
fig, ax = plt.subplots(1, 5, figsize=(18, 4.6))
pt.render(ax[0], V["mean"], F, title="mean FLAME head")
pt.render(ax[1], V["shape"], F, colors=pt.heat(np.linalg.norm(V["shape"] - V["mean"], axis=1), 6, "magma"), title="+ shape (identity)")
pt.render(ax[2], V["posed"], F, colors=pt.heat(np.linalg.norm(V["posed"] - V["shape"], axis=1), 6, "magma"), title="+ expression & jaw")
pt.render(ax[3], V["posed"], F, title="DECA mesh")
pt.render(ax[4], V["posed"], F, yaw=60, title="side view")
pt.colorbar(fig, ax[1:3], vmax=6, label="moved by this step (mm)", cmap="magma", shrink=0.8, location="bottom")
plt.suptitle("DECA · the mesh built step by step", fontsize=13); pt.save(fig, "p1_deca_steps"); plt.show()''')]
    elif m == "emoca":
        out += [code('''ze = pt.native("emoca")
print("identity (shape) codes identical to DECA's:", np.allclose(ze["shape"], z["shape"]), "| pose/camera identical:", np.allclose(ze["cam"], z["cam"]))
fig, ax = plt.subplots(1, 2, figsize=(16, 3.4), gridspec_kw=dict(width_ratios=[3, 1]))
w = 0.42; k = np.arange(50)
ax[0].bar(k - w / 2, z["exp"], w, color=pt.COL["deca"], label="DECA"); ax[0].bar(k + w / 2, ze["exp"], w, color=pt.COL["emoca"], label="EMOCA")
ax[0].axhline(0, color="k", lw=.5); ax[0].legend(); ax[0].set_title("the 50 expression codes: DECA vs EMOCA's own expression encoder", loc="left")
ax[1].bar(["DECA", "EMOCA"], [np.linalg.norm(z["exp"]), np.linalg.norm(ze["exp"])], color=[pt.COL["deca"], pt.COL["emoca"]])
ax[1].set_title("expression strength (length)")
plt.tight_layout(); pt.save(fig, "p1_emoca_codes"); plt.show()'''),
                code('''Ve = pt.flame_decode(ze["shape"], ze["exp"], np.r_[0, 0, 0, ze["pose"][3:]], n_shape=100)[0] * 1000
diff = np.linalg.norm(Ve - DECA_V["posed"], axis=1)
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
pt.render(ax[0], DECA_V["shape"], F, title="shared identity (DECA's shape)")
pt.render(ax[1], Ve, F, colors=pt.heat(np.linalg.norm(Ve - DECA_V["shape"], axis=1), 6, "magma"), title="+ EMOCA expression & jaw")
pt.render(ax[2], Ve, F, colors=pt.heat(diff, 3, "viridis"), title=f"EMOCA vs DECA mesh (max {diff.max():.1f} mm)")
pt.render(ax[3], Ve, F, title="EMOCA mesh")
pt.colorbar(fig, ax[2], vmax=3, label="EMOCA − DECA (mm)", cmap="viridis", shrink=0.8)
plt.suptitle("EMOCA · same face, different expression", fontsize=13); pt.save(fig, "p1_emoca_steps"); plt.show()''')]
    elif m == "mica":
        out += [code('''zm = pt.native("mica"); ident = np.load(pt.fit_dir("mica") / "native/identity.npy")
inp = zm["arcface_input"].transpose(1, 2, 0); inp = (inp - inp.min()) / np.ptp(inp)
fig = plt.figure(figsize=(17, 4.6)); gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.3, 2.6])
a = fig.add_subplot(gs[:, 0]); a.imshow(PHOTO); a.scatter(*zm["detected_landmarks"].T, c="#00e5ff", s=30); a.set_title("1 · 5 keypoints"); a.axis("off")
a = fig.add_subplot(gs[:, 1]); a.imshow(inp[..., ::-1] if inp[..., 0].mean() < inp[..., 2].mean() else inp); a.set_title("2 · aligned 112×112 (ArcFace input)"); a.axis("off")
a = fig.add_subplot(gs[:, 2]); im = a.imshow(zm["arcface"].reshape(16, 32), cmap="RdBu_r"); a.set_title("3 · identity code: 512 numbers\\n(shown as a 16×32 grid)"); a.axis("off")
pt.code_bars(fig.add_subplot(gs[0, 3]), ident, "4 · FLAME shape from the mapping network", pt.COL["mica"])
pt.code_bars(fig.add_subplot(gs[1, 3]), np.zeros(50), "expression: always zero (MICA is identity only)", "#bbb", ylim=(-1, 1))
plt.suptitle("MICA · from a face-recognition code to a face shape", fontsize=13); pt.save(fig, "p1_mica_codes"); plt.show()'''),
                code('''Vm = pt.flame_decode(ident, n_shape=300)[0] * 1000
mv = np.linalg.norm(Vm - DECA_V["mean"], axis=1)
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
pt.render(ax[0], DECA_V["mean"], F, title="mean FLAME head")
pt.render(ax[1], Vm, F, colors=pt.heat(mv, 6, "magma"), title="+ 300 shape numbers")
pt.render(ax[2], Vm, F, title="MICA mesh (neutral)")
pt.render(ax[3], Vm, F, yaw=60, title="side view")
pt.colorbar(fig, ax[1], vmax=6, label="moved (mm)", cmap="magma", shrink=0.8)
plt.suptitle("MICA · a neutral, metrically scaled identity mesh", fontsize=13); pt.save(fig, "p1_mica_steps"); plt.show()''')]
    elif m == "hrn":
        out += [code('''zh = pt.native("hrn"); parts = pt.hrn_split(zh["coeffs"])
fig = plt.figure(figsize=(17, 5)); gs = fig.add_gridspec(3, 3, width_ratios=[1, 1.6, 1.6])
a = fig.add_subplot(gs[:, 0]); a.imshow(PHOTO); a.scatter(*zh["gt_lm"].T, s=6, c="#00e5ff"); a.set_title("1 · 68 landmarks"); a.axis("off")
cols = ["#4c72b0", "#dd8452", "#937860", "#55a868", "#da8bc3", "#8172b3"]
for k, ((lab, val), c) in enumerate(zip(parts.items(), cols)):
    pt.code_bars(fig.add_subplot(gs[k % 3, 1 + k // 3]), val, lab, c)
plt.suptitle("HRN · the 257 BFM coefficients (coarse layer)", fontsize=13); pt.save(fig, "p1_hrn_codes"); plt.show()'''),
                code('''vm, fb = pt.bfm_decode(); vi, _ = pt.bfm_decode(parts["identity"]); vc, _ = pt.bfm_decode(parts["identity"], parts["expression"])
vf, ff = pt.load_obj(pt.fit_dir("hrn") / "native/posed.obj")
# bring HRN's final mesh into the coarse mesh's frame (same 35,709-vertex layout): similarity fit
A, B = vf - vf.mean(0), vc - vc.mean(0)
U_, S_, Wt = np.linalg.svd(A.T @ B); R_ = U_ @ Wt; s_ = S_.sum() / (A ** 2).sum(); vfa = s_ * A @ R_
k = 100 / np.ptp(vc[:, 1])                            # BFM units -> rough mm (face height ~ 200 mm)
fine = np.linalg.norm(vfa - B, axis=1) * k * 2
dm = zh["deformation_map"].transpose(1, 2, 0); dm = (dm - dm.min()) / np.ptp(dm)
fig, ax = plt.subplots(1, 6, figsize=(20, 4.4))
pt.render(ax[0], vm, fb, title="BFM mean face")
pt.render(ax[1], vi, fb, colors=pt.heat(np.linalg.norm(vi - vm, axis=1) * k * 2, 6, "magma"), title="+ identity (80)")
pt.render(ax[2], vc, fb, colors=pt.heat(np.linalg.norm(vc - vi, axis=1) * k * 2, 6, "magma"), title="+ expression (64) = coarse")
ax[3].imshow(dm); ax[3].set_title("mid: 64×64 UV deformation\\n(xyz offsets as RGB)"); ax[3].axis("off")
ax[4].imshow(zh["displacement_map"][0], cmap="gray"); ax[4].set_title("high: 256×256 UV\\ndisplacement (wrinkles)"); ax[4].axis("off")
pt.render(ax[5], vfa, fb, colors=pt.heat(fine, 3, "viridis"), title="final HRN mesh\\n(colour: change vs coarse)")
plt.suptitle("HRN · coarse to fine", fontsize=13); pt.save(fig, "p1_hrn_steps"); plt.show()
nat = pt.fit_dir("hrn") / "native"
fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
for a, f_, t in zip(ax, ["hrn_texture_uv.png", "hrn_albedo_uv.png"], ["UV texture taken from the photo", "de-retouched albedo"]):
    a.imshow(plt.imread(nat / f_)); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()''')]
    elif m == "smirk":
        out += [code('''zs = pt.native("smirk"); crop_s = plt.imread(pt.fit_dir("smirk") / "native/crop.png")
fig = plt.figure(figsize=(17, 5.2)); gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.5, 1.5])
a = fig.add_subplot(gs[:, 0]); a.imshow(PHOTO); a.scatter(*zs["mediapipe_landmarks"].T, s=0.6, c="#00e5ff"); a.set_title("1 · 478 MediaPipe landmarks"); a.axis("off")
a = fig.add_subplot(gs[:, 1]); a.imshow(crop_s); a.set_title("2 · 224×224 crop"); a.axis("off")
for k, (lab, key, c) in enumerate([("shape", "shape_params", "#4c72b0"), ("expression", "expression_params", "#dd8452"),
                                   ("jaw", "jaw_params", "#55a868"), ("eyelids", "eyelid_params", "#c44e52"),
                                   ("head pose", "pose_params", "#8172b3"), ("camera", "cam", "#937860")]):
    pt.code_bars(fig.add_subplot(gs[k % 3, 2 + k // 3]), zs[key], lab, c)
plt.suptitle("SMIRK · input and the 361 predicted codes", fontsize=13); pt.save(fig, "p1_smirk_codes"); plt.show()'''),
                code('''Vs_shape = pt.flame_decode(zs["shape_params"], n_shape=300)[0] * 1000
Vs = pt.flame_decode(zs["shape_params"], zs["expression_params"], np.r_[0, 0, 0, zs["jaw_params"]], n_shape=300)[0] * 1000
fig, ax = plt.subplots(1, 5, figsize=(18, 4.6))
pt.render(ax[0], DECA_V["mean"], F, title="mean FLAME head")
pt.render(ax[1], Vs_shape, F, colors=pt.heat(np.linalg.norm(Vs_shape - DECA_V["mean"], axis=1), 6, "magma"), title="+ shape (300)")
pt.render(ax[2], Vs, F, colors=pt.heat(np.linalg.norm(Vs - Vs_shape, axis=1), 6, "magma"), title="+ expression & jaw")
pt.render(ax[3], Vs, F, title="SMIRK mesh*")
pt.render(ax[4], Vs, F, yaw=60, title="side view")
pt.colorbar(fig, ax[1:3], vmax=6, label="moved by this step (mm)", cmap="magma", shrink=0.8, location="bottom")
plt.suptitle("SMIRK · the mesh built step by step (*eyelid blendshapes are SMIRK's own and not drawn here)", fontsize=13)
pt.save(fig, "p1_smirk_steps"); plt.show()''')]
    out += [code(f'''it = pt.cached("{m}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
ax[0].imshow(PHOTO); ax[0].axis("off"); ax[0].set_title("input")
pt.render(ax[1], it["vertices"], it["faces"], title="{name}: face region, aligned to the scan")
pt.render(ax[2], it["vertices"], it["faces"], colors=it["colors"], title=f"error vs real scan: {{it['mean_mm']:.2f}} mm mean")
pt.colorbar(fig, ax[2], vmax=5, label="distance to scan (mm)", shrink=0.8)
plt.tight_layout(); pt.save(fig, "p1_{m}_final"); plt.show()''')]
    return out


def pt_year(m):
    return {"deca": 2021, "emoca": 2022, "mica": 2022, "hrn": 2023, "smirk": 2024}[m]


def nb1():
    cells = [
        md("""# 1 · Five models, one photo: how each builds a 3D face

Same input for every model: **subject 344, neutral, front camera, clean photo**. Models in order of release:

| Year | Model | Face model | What it predicts |
|---|---|---|---|
| 2021 | **DECA** | FLAME | everything at once (shape, expression, pose, camera, texture, light) |
| 2022 | **EMOCA v2** | FLAME | DECA + a dedicated expression network |
| 2022 | **MICA** | FLAME | identity only (neutral face), from a face-recognition code |
| 2023 | **HRN** | BFM | coarse BFM face + UV deformation + UV displacement |
| 2024 | **SMIRK** | FLAME | shape, expression, jaw, eyelids, pose with three small encoders |

For each model: a pipeline illustration (saved in `figures/`), the network input, the **codes** it predicted,
the mesh built from those codes step by step, and the final mesh coloured by its distance to the real scan.
All numbers are the stored outputs of the benchmark runs; nothing is re-run here."""),
        code(SETUP + '''
PHOTO = pt.photo(344, 1, "front")
plt.figure(figsize=(4, 4)); plt.imshow(PHOTO); plt.axis("off"); plt.title("the input: 344 · neutral · front · clean"); plt.show()'''),
    ]
    for m in ["deca", "emoca", "mica", "hrn", "smirk"]:
        cells += model_section(m)
    cells += [
        md("""---
## All five side by side
Each mesh is aligned to the scan exactly as in the benchmark (7 landmarks, then ICP: rotation, shift, scale only)
and cropped to the face region. Colour = distance to the real scan."""),
        code('''items = {m: pt.cached(m) for m in pt.ORDER}; g = pt.d.gt_item(344, 1, "front", colour="texture")
fig, ax = plt.subplots(1, 7, figsize=(22, 4.4))
ax[0].imshow(PHOTO); ax[0].axis("off"); ax[0].set_title("input photo", fontsize=12)
pt.render(ax[1], g["vertices"], g["faces"], colors=g["colors"], title="real scan (ground truth)", fontsize=12)
for a, m in zip(ax[2:], pt.ORDER):
    it = items[m]
    pt.render(a, it["vertices"], it["faces"], colors=it["colors"], fontsize=12,
              title=f"{pt.NAMES[m]} ({pt.YEAR[m]})\\n{it['mean_mm']:.2f} mm")
pt.colorbar(fig, ax[2:], vmax=5, label="distance to scan (mm)", shrink=0.8, pad=0.01)
pt.save(fig, "p1_all_models"); plt.show()
err = pd.Series({pt.NAMES[m]: items[m]["mean_mm"] for m in pt.ORDER})
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(err.index[::-1], err.values[::-1], color=[pt.COL[m] for m in pt.ORDER][::-1])
for i, v in enumerate(err.values[::-1]): ax.text(v + 0.02, i, f"{v:.2f} mm", va="center")
ax.set_xlabel("mean distance to the real scan (mm), this one photo"); ax.set_xlim(0, err.max() * 1.25)
plt.tight_layout(); pt.save(fig, "p1_all_models_bar"); plt.show()'''),
        md("""**Read with care:** this is one photo. Over all 72 test photos (notebook 3) the ranking is similar on clean
photos: MICA is the most accurate, SMIRK close behind on many photos, and DECA/EMOCA trail (EMOCA's stronger
expressions cost a little shape accuracy). Next: notebook 2 shows the damages we apply to the photo."""),
    ]
    return cells


BUILDERS["1"] = ("01_models_step_by_step.ipynb", nb1)



# =====================================================================================================
DAMAGE_TEXT = {
    "C01": "The face is tiny in the frame (far from the camera). The whole photo is shrunk until the face is 64, 32 or 16 px wide, then scaled back up.",
    "C02": "Out-of-focus lens: every point spreads into a small disk (pillbox blur).",
    "C03": "Camera shake or a moving head: a straight-line blur at a random angle.",
    "C04": "High-ISO sensor in dim light: photon (shot) noise, read noise and colour noise.",
    "C05": "Dim scene: under-exposed, noisy, brightened back by the camera, saved as JPEG.",
    "C06": "Harsh flash: too much gain, clipped highlights, bloom and lost contrast.",
    "C07": "Heavy JPEG compression: 8×8 blocks and colour smearing (quality 30, 15, 5).",
    "C08": "A photo re-shared through a messaging app: downscaled and re-compressed twice.",
    "C09": "A cheap webcam: low resolution, colour fringes, vignetting, noise, over-sharpening, JPEG.",
    "C10": "A phone beauty filter: skin smoothed away (edge-preserving filter), brightened, warm tint.",
    "R1": "The synthetic degradation used to train face-restoration networks (GFPGAN, CodeFormer): blur, big downsample, noise, JPEG.",
    "R2": "Real-ESRGAN's 'second-order' degradation: two random rounds of blur, resize, noise and JPEG (1/4 size).",
    "R3": "Haze (atmospheric scattering): the face fades towards a bright veil.",
    "R4": "A hard-edged cast shadow across part of the face.",
}


def nb2():
    cells = [
        md("""# 2 · The damages: 14 ways a photo goes wrong, each at 3 strengths

Every test photo gets **14 damage types × 3 severities = 42 damaged copies**, plus the clean original = **43
versions**. Only the *photo* is changed; the person, camera and true 3D scan stay the same, so any change in the
mesh is caused by the damage alone.

* **C01–C10: everyday capture problems** (designed for this project).
* **R1–R4: damage recipes from face-restoration research**, so the photos match what restoration networks are trained on.

Each damage is random but reproducible: the random seed is fixed per photo and damage (stored in the manifest).
Below: subject 344, neutral, front camera. The second row of each figure zooms into the eye region."""),
        code(SETUP + r"""
from src.robustness.profiles import PROFILES
DMG = pd.read_csv(pt.d.dataset().root / "manifest_degraded.csv")
rows = []
for pid, spec in PROFILES.items():
    rows.append({"id": pid, "name": spec.name.replace("_", " "), "what it simulates": spec.scenario,
                 "severity 1": ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in spec.severities[0].items())})
display(pd.DataFrame(rows).set_index("id"))
CLEAN = pt.photo(344, 1, "front")
def zoom(im):
    h = im.shape[0]; return im[int(h * .30):int(h * .50), int(h * .22):int(h * .78)]
def show_damage(pid):
    spec = PROFILES[pid]
    ims = [("clean", CLEAN)] + [(f"severity {k}", pt.photo(344, 1, "front", f"{pid}_s{k}")) for k in (1, 2, 3)]
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.2), gridspec_kw=dict(height_ratios=[2.6, 1]))
    for j, (t, im) in enumerate(ims):
        ax[0, j].imshow(im); ax[1, j].imshow(zoom(im), interpolation="nearest")
        par = "" if j == 0 else "\n" + ", ".join(f"{k} {v:g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in spec.severities[j - 1].items())
        ax[0, j].set_title(t + par, fontsize=9 if j else 11)
        for a in ax[:, j]: a.set_xticks([]); a.set_yticks([])
    for sp in ax[0, 0].spines.values(): sp.set_visible(True); sp.set_color("#55a868"); sp.set_linewidth(3)
    plt.suptitle(f"{pid} · {spec.name.replace('_', ' ')}", fontsize=14, fontweight="bold")
    plt.tight_layout(); pt.save(fig, f"p2_{pid}"); plt.show()"""),
    ]
    for pid, txt in DAMAGE_TEXT.items():
        head = "## Everyday capture problems\n\n" if pid == "C01" else ("## Damage recipes from face-restoration research\n\n" if pid == "R1" else "")
        cells += [md(f"{head}### {pid}\n{txt}"), code(f'show_damage("{pid}")')]
    cells += [
        md("""## All 14 at the strongest level (severity 3)"""),
        code(r"""fig, ax = plt.subplots(3, 5, figsize=(16, 10.5))
ax = ax.ravel(); ax[0].imshow(CLEAN); ax[0].set_title("clean", color="#55a868", fontsize=12)
for a, pid in zip(ax[1:], PROFILES):
    a.imshow(pt.photo(344, 1, "front", f"{pid}_s3")); a.set_title(f"{pid} · {PROFILES[pid].name.replace('_', ' ')}", fontsize=10)
for a in ax: a.axis("off")
plt.suptitle("Subject 344: every damage at severity 3", fontsize=14); plt.tight_layout(); pt.save(fig, "p2_all_s3"); plt.show()
test = DMG[DMG.split == "test"]
display(Markdown(f"**In the benchmark:** {test.image_id.nunique()} test photos × {test.condition.nunique()} damaged versions = "
                 f"**{len(test):,} damaged photos**, plus {test.image_id.nunique()} clean = **{len(test) + test.image_id.nunique():,} images per model**."))"""),
    ]
    return cells


BUILDERS["2"] = ("02_damages.ipynb", nb2)


# =====================================================================================================
def nb3():
    cells = [
        md("""# 3 · The benchmark: how much does each damage hurt each model, and where?

**In one sentence:** we give each model every test photo in 43 versions (clean + 42 damaged), measure how far
each mesh is from the person's real 3D scan, and look at how much worse the damaged versions are than the clean
one.

## How the benchmark works

**1 · Test set: 6 people, 72 photos.** FaceScape subjects 325, 339, 340, 344, 350 and 352 (only 340 and 344 are
shown). Real photos, each with a TU ground-truth scan. 4 expressions (neutral, smile, mouth stretch, brow raiser)
× 3 camera angles (front, left 45°, right 45°) → 6 × 4 × 3 = **72 photos**. None of these people is used to
train the corrector (notebook 4).

**2 · Damage: 43 versions of each photo.** 14 damage types × 3 severities + clean (notebook 2) → 72 × 43 = **3,096 images per model**.

**3 · Reconstruction.** DECA, EMOCA v2, MICA, HRN and SMIRK each reconstructed all 3,096 images (on Kaggle and
locally). Some fits fail (no face found); these are **counted, not hidden**.

**4 · Scoring against the real scan** (`src/facescape/score.py`):
1. Only the **face region** of the scan is used (11,783 points: no ears, neck or back of the head).
2. **Seven landmarks** (4 eye corners, nose base, 2 mouth corners) give a first alignment.
3. **ICP** refines it, allowing **rotation, shift and scale only**: the predicted shape itself is never changed.
4. The **error** is the distance in mm from each scan point to the model's surface; we report the mean (also median and 90th percentile).
5. Scores were computed on CPU, single-threaded, so they are exactly repeatable.

**5 · Analysis.**
* **Clean accuracy** of each model.
* **Damage-induced increase** = error on the damaged photo − error on the *same photo, clean, same model*. This removes how hard the photo is to begin with, and isolates the damage.
* **Regions:** the same error split by face region (REALY regions).

In total 5 models × 3,096 images ≈ **15,500 reconstructions and scores**. 72 photos is a small set of people; the
volume comes from the 43 versions of each photo."""),
        code(SETUP + r"""
import matplotlib, results_tools as rt
from src.facescape import score as sc
S = rt.load_scores(); P = S[S.protocol == "posed"].copy()
OK = P[P.score_status == "success"]
PAIR = rt.paired(P, rt.ALL)                         # photos every model scored, with their clean twin
M = pt.ORDER; NM = [pt.NAMES[m] for m in M]; C5 = [pt.COL[m] for m in M]
from src.robustness.profiles import PROFILES
PN = {p: PROFILES[p].name.replace("_", " ") for p in PROFILES}
print(f"{len(OK):,} successful posed scores; common paired set: {PAIR[PAIR.condition != 'clean'].groupby('model').size().iloc[0]:,} damaged photos per model")"""),
        code(r"""fig = pt.pipeline([("6 people", "325 339 340\n344 350 352\n(real scans)"), ("× 12 photos", "4 expressions\n× 3 angles\n= 72 photos"),
                   ("× 43 versions", "clean +\n14 damages\n× 3 levels"), ("× 5 models", "DECA · EMOCA\nMICA · HRN\nSMIRK"),
                   ("≈ 15,500 meshes", "each aligned\nto its scan"), ("Scores", "mean error (mm)\n+ increase vs\nclean twin")],
                  "The size of the benchmark", "p3_volume", color="#2a6f97")
plt.show()"""),
        md("""### What the score measures, on one example (DECA, subject 344, neutral, clean)
Left: the scan's face points, coloured by their distance to DECA's aligned surface. Middle: the 7 landmarks used
for the first alignment. Right: the distribution of the 11,783 distances, with the three numbers we report."""),
        code(r"""case = pt.d.case(344, 1, "front"); gt = case.gt_vertices_tu(); mask = pt.d.face_mask()
Fg = pt.d.topology()["faces"]; L7i = pt.d.topology()["landmarks68"][sc.IBUG7]
ref, ref_l = gt[mask], gt[L7i]
v, f, lmk, _ = sc.prediction("deca", pt.fit_dir("deca"), "posed")
dist, _, T = sc.align_and_measure(v, f, lmk, ref, ref_l)
vf, ff, used = pt.d.face_region(gt, Fg, mask)
dfull = np.zeros(len(gt)); dfull[mask] = dist
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1.6]))
pt.render(ax[0], vf, ff, colors=pt.heat(dfull[used], 5), title="scan points coloured by error")
pt.render(ax[1], vf, ff, title="the 7 alignment landmarks")
L7 = gt[L7i] - vf.mean(0); ax[1].scatter(L7[:, 0], L7[:, 1], s=70, c="#e63946", zorder=5, edgecolor="w")
ax[2].hist(dist, bins=80, color="#4c72b0", alpha=.8)
for val, lab, c in ((dist.mean(), "mean", "#c44e52"), (np.median(dist), "median", "#55a868"), (np.percentile(dist, 90), "90th pct", "#8172b3")):
    ax[2].axvline(val, color=c, lw=2); ax[2].text(val, ax[2].get_ylim()[1] * .85, f" {lab}\n {val:.2f} mm", color=c)
ax[2].set_xlabel("distance from scan point to DECA surface (mm)"); ax[2].set_ylabel("scan points")
pt.colorbar(fig, ax[0], vmax=5, label="mm", shrink=.8); plt.tight_layout(); pt.save(fig, "p3_metric"); plt.show()"""),
        md("""## The face regions (REALY)

We split the error by face region following **REALY** (Chai et al., *REALY: Rethinking the Evaluation of 3D Face
Reconstruction*, ECCV 2022), which scores **forehead, nose, mouth and cheeks** separately, because one number
for the whole face can hide where a model goes wrong. We add **eyes** as a fifth region. The regions are drawn
once on the shared TU mesh layout (rules in `src/facescape/regions.py`), so they cover the same anatomical area
for every person. Below they are laid over subject 344's own photos and scan."""),
        code(r"""from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
RM = pt.region_masks()
fig, ax = plt.subplots(1, 3, figsize=(17, 6))
for k, v_ in enumerate(["front", "left45"]):
    cs = pt.d.case(344, 1, v_); uv = cs.project(cs.gt_vertices_camera())
    ax[k].imshow(cs.image()); ax[k].axis("off")
    for name, mk in RM.items():
        tri = Fg[mk[Fg].all(1)]
        ax[k].add_collection(PolyCollection(uv[tri], facecolors=pt.RCOL[name], edgecolors="none", alpha=0.42))
    ax[k].set_title(f"regions on 344 · {pt.VIEWS[v_]}")
col = np.full((len(gt), 3), 0.85)
for name, mk in RM.items(): col[mk] = matplotlib.colors.to_rgb(pt.RCOL[name])
pt.render(ax[2], gt, Fg, colors=col, title="regions on the scan")
ax[2].legend([Patch(color=c) for c in pt.RCOL.values()], [f"{n} ({RM[n].sum():,} points)" for n in pt.RCOL],
             loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
plt.tight_layout(); pt.save(fig, "p3_regions"); plt.show()"""),
        md("""## Result 1 · Clean photos: how accurate is each model?"""),
        code(r"""cl = OK[OK.condition == "clean"]
fits = rt.load_fits(); fail = fits.groupby("model").fit_status.apply(lambda x: (x != "success").mean() * 100)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.3), gridspec_kw=dict(width_ratios=[1.1, 1.6, 1]))
mu = np.array([cl[cl.model == m].mean_mm.mean() for m in M]); ci = np.array([rt.bootstrap_ci(cl[cl.model == m].mean_mm) for m in M])
ax[0].bar(NM, mu, yerr=np.abs(ci.T - mu), color=C5, capsize=4)
for i, x in enumerate(mu): ax[0].text(i, x + .12, f"{x:.2f}", ha="center", fontweight="bold")
ax[0].set_ylabel("mean error, 72 clean photos (mm)"); ax[0].set_title("accuracy on clean photos (lower = better)"); ax[0].set_ylim(0, mu.max() * 1.3)
g = cl.groupby(["model", "expression"]).mean_mm.mean().unstack()
w = .16
for i, m in enumerate(M): ax[1].bar(np.arange(4) + (i - 2) * w, g.loc[m], w, color=pt.COL[m], label=pt.NAMES[m])
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([pt.TEST_EXPR[e] for e in g.columns])
ax[1].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.15), frameon=False)
ax[1].set_ylabel("mean error (mm)"); ax[1].set_title("by expression", pad=24)
ax[2].bar(NM, [fail[m] for m in M], color=C5); ax[2].set_ylabel("% of 3,096 images with no mesh"); ax[2].set_title("failed fits (face not found)")
for i, m in enumerate(M): ax[2].text(i, fail[m] + .2, f"{fail[m]:.1f}%", ha="center")
for a in ax: a.tick_params(axis="x", labelsize=8)
plt.tight_layout(); pt.save(fig, "p3_clean"); plt.show()
v = cl.groupby(["model", "view"]).mean_mm.mean().unstack()[list(pt.VIEWS)].rename(index=pt.NAMES).loc[NM]
display(v.round(2).rename(columns=pt.VIEWS).style.background_gradient(cmap="RdYlGn_r", axis=None).set_caption("clean error (mm) by camera angle"))"""),
        md("""## Result 2 · Damaged photos: how much worse does each model get?
**Damage-induced increase** = damaged error − clean error of the same photo and model, on the photos that every
model managed to reconstruct (so all models are compared on exactly the same images)."""),
        code(r"""D = PAIR[PAIR.condition != "clean"].copy()
D["profile"] = D.condition.str.split("_").str[0]; D["severity"] = D.condition.str[-1].astype(int)
H = D.groupby(["profile", "model"]).delta_mm.mean().unstack()[M].loc[list(PROFILES)]
fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
im = ax[0].imshow(H.values, cmap="Reds", aspect="auto", vmin=0)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(NM); ax[0].set_yticks(range(len(H))); ax[0].set_yticklabels([f"{p} {PN[p]}" for p in H.index])
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        x = H.values[i, j]; ax[0].text(j, i, f"{x:+.3f}", ha="center", va="center", fontsize=8, color="white" if x > H.values.max() * .6 else "k")
fig.colorbar(im, ax=ax[0], label="mean increase in error (mm)", shrink=.8)
ax[0].set_title("increase in error caused by each damage (average of its 3 levels)")
tot = D.groupby("model").delta_mm.mean()[M]; clm = list(mu)
ax[1].scatter(clm, tot.values, s=260, c=C5, edgecolor="k", zorder=3)
for x, y, n in zip(clm, tot.values, NM): ax[1].annotate(n, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=11, fontweight="bold")
ax[1].set_xlabel("error on clean photos (mm) → less accurate"); ax[1].set_ylabel("average increase under damage (mm) → less robust")
ax[1].set_title("accuracy vs robustness (best = bottom-left)")
plt.tight_layout(); pt.save(fig, "p3_damage_heatmap"); plt.show()
display(Markdown("| model | clean error | avg. increase | increase as % of clean |\n|---|---|---|---|\n" + "\n".join(
    f"| {pt.NAMES[m]} | {c:.3f} mm | {t:+.3f} mm | {100 * t / c:.1f}% |" for m, c, t in zip(M, clm, tot.values))))"""),
        code(r"""fig, axes = plt.subplots(3, 5, figsize=(18, 10), sharey=True)
G = D.groupby(["profile", "severity", "model"]).delta_mm.mean()
for a, p in zip(axes.ravel(), PROFILES):
    for m in M:
        y = [0] + [G.get((p, k, m), np.nan) for k in (1, 2, 3)]
        a.plot(range(4), y, "-o", color=pt.COL[m], lw=2, ms=4, label=pt.NAMES[m])
    a.axhline(0, color="k", lw=.5); a.set_xticks(range(4)); a.set_xticklabels(["clean", "1", "2", "3"]); a.set_title(f"{p} · {PN[p]}", fontsize=10)
axes.ravel()[-1].axis("off"); axes.ravel()[-1].legend(*axes.ravel()[0].get_legend_handles_labels(), loc="center", fontsize=12, frameon=False)
for a in axes[:, 0]: a.set_ylabel("increase (mm)")
plt.suptitle("How the error grows with damage strength (severity 1 → 3)", fontsize=14); plt.tight_layout(); pt.save(fig, "p3_severity"); plt.show()"""),
        md("""## Result 3 · Where on the face does the damage land?
The same scores split by REALY region (each region measured after the whole-face alignment)."""),
        code(r"""import glob
parts = [pd.read_csv(p) for p in sorted(glob.glob(str(rt.KAGGLE / "k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv")))]
R = pd.concat(parts, ignore_index=True); R = R[(R.protocol == "posed") & (R.score_status == "success") & R.model.isin(M)].drop_duplicates(["model", "image_id", "condition"])
REG = list(pt.RCOL)
clean_r = R[R.condition == "clean"].set_index(["model", "image_id"])[[f"g_{r}" for r in REG]]
DR = R[R.condition != "clean"].copy(); key = pd.MultiIndex.from_arrays([DR.model, DR.image_id])
for r in REG: DR[r] = DR[f"g_{r}"].to_numpy() - clean_r[f"g_{r}"].reindex(key).to_numpy()
RG = DR.groupby("model")[REG].mean().loc[M]
CR = R[R.condition == "clean"].groupby("model")[[f"g_{r}" for r in REG]].mean().loc[M]; CR.columns = REG
fig, ax = plt.subplots(1, 2, figsize=(17, 4.6))
w = .16
for i, m in enumerate(M):
    ax[0].bar(np.arange(5) + (i - 2) * w, CR.loc[m], w, color=pt.COL[m], label=pt.NAMES[m])
    ax[1].bar(np.arange(5) + (i - 2) * w, RG.loc[m], w, color=pt.COL[m])
for a, t in zip(ax, ["clean error by region (mm)", "average increase under damage, by region (mm)"]):
    a.set_xticks(range(5)); a.set_xticklabels(REG); a.set_title(t)
    for k, r in enumerate(REG): a.get_xticklabels()[k].set_color(pt.RCOL[r])
ax[0].legend(ncol=5, fontsize=8, frameon=False); ax[1].axhline(0, color="k", lw=.5)
plt.tight_layout(); pt.save(fig, "p3_regions_bar"); plt.show()"""),
        md("""## Result 4 · Seeing it on the face: how each damage moves each model's mesh

For every damage, the meshes of subject 344 (neutral, front) at the three strengths. **Colour = how far each
point of the damaged mesh moved away from the same model's mesh for the clean photo** (both aligned to the scan
as in the benchmark). Blue = unchanged, red = moved 3 mm or more. The number on each mesh is its scan error and,
in brackets, the change from that model's clean score. *No mesh* = the model found no face."""),
        code(r"""IMG = "344_01_front"
CLEAN_MM = {m: (pt.cached(m, IMG, "clean") or {}).get("mean_mm") for m in M}
def drift_figure(pid, vmax=3.0):
    fig, ax = plt.subplots(3, 6, figsize=(19, 10.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1, 1, 1]))
    for i, k in enumerate((1, 2, 3)):
        cond = f"{pid}_s{k}"
        ax[i, 0].imshow(pt.photo(344, 1, "front", cond)); ax[i, 0].set_xticks([]); ax[i, 0].set_yticks([])
        ax[i, 0].set_ylabel(f"severity {k}", fontsize=12)
        for j, m in enumerate(M):
            it = pt.cached(m, IMG, cond); dr = pt.drift(m, IMG, cond) if it is not None else None
            head = pt.NAMES[m] + "\n" if i == 0 else ""
            if it is None or dr is None or len(dr) != len(it["vertices"]):
                pt.render(ax[i, j + 1], None, None, title=head.strip()); continue
            sub = f"{it['mean_mm']:.2f} mm ({it['mean_mm'] - CLEAN_MM[m]:+.2f})" if CLEAN_MM[m] else ""
            pt.render(ax[i, j + 1], it["vertices"], it["faces"], colors=pt.heat(dr, vmax), title=head + sub, fontsize=10)
    pt.colorbar(fig, ax[:, 1:], vmax=vmax, label="movement vs the model's own clean mesh (mm)", shrink=.6, pad=.01)
    fig.suptitle(f"{pid} · {PN[pid]}", fontsize=15, fontweight="bold", x=.45)
    pt.save(fig, f"p3_drift_{pid}"); plt.show()"""),
    ]
    for pid in DAMAGE_TEXT:
        cells += [md(f"### {pid} · {DAMAGE_TEXT[pid]}"), code(f'drift_figure("{pid}")')]
    cells += [
        md("""## Summary"""),
        code(r"""top = H.mean(1).sort_values(ascending=False); rg = RG.mean().sort_values(ascending=False)
lines = [
    f"* **Most accurate on clean photos:** {NM[int(np.argmin(clm))]} ({min(clm):.2f} mm); least: {NM[int(np.argmax(clm))]} ({max(clm):.2f} mm).",
    f"* **Most robust** (smallest average increase): {pt.NAMES[tot.idxmin()]} ({tot.min():+.3f} mm); **least robust:** {pt.NAMES[tot.idxmax()]} ({tot.max():+.3f} mm), which also returns no mesh for {fail[tot.idxmax()]:.1f}% of images.",
    "* **Harshest damages** (average over models): " + ", ".join(f"{p} {PN[p]} ({top[p]:+.3f} mm)" for p in top.index[:4]) + ".",
    "* **Mildest:** " + ", ".join(f"{p} {PN[p]}" for p in top.index[-3:]) + ".",
    f"* By region, the increase is largest on the **{rg.index[0]}** and **{rg.index[1]}**.",
    "* Moving is not the same as getting worse: a mesh can move under damage while its scan error barely changes (compare the colours with the numbers in Result 4).",
]
display(Markdown("\n".join(lines)))"""),
    ]
    return cells


BUILDERS["3"] = ("03_benchmark.ipynb", nb3)


# =====================================================================================================
def nb4():
    return [
        md("""# 4 · Undoing part of the damage: the SMIRK code corrector

Notebook 3 showed that **SMIRK** is one of the most accurate models on clean photos but the **least robust**: its
error grows the most when the photo is damaged. So we try to repair it.

## The idea
SMIRK turns a photo into **353 codes** (300 shape, 50 expression, 3 jaw) and FLAME turns the codes into a mesh. When
the photo is damaged, the codes drift. The corrector is a small network that **looks at the damaged codes and at six
simple measures of photo quality, and predicts how to nudge the codes back** towards what SMIRK would have said on
the clean photo. It never sees the photo's pixels and never sees a 3D scan.

| | |
|---|---|
| **Input** | SMIRK's damaged codes (300 shape + 50 expression + 3 jaw) + 6 blind quality measures (sharpness, brightness, contrast, noise, clipped white, clipped black) |
| **Network** | MLP: 359 → 256 → 256 → 353, output **added** to the input codes (last layer starts at zero: untrained = no change) |
| **Target** | the codes SMIRK reads from the **clean** photo of the same face |
| **Loss** | distance in mm between the two decoded FLAME meshes, face regions weighted 1, rest of the head 0.1 |
| **Training data** | SMIRK on the **32 training people** (clean + 3 random damages per photo), split by person 28 / 4 for validation |
| **Test** | the 6 test people of the benchmark, never seen in training, scored with **exactly the same scan pipeline** |"""),
        code(SETUP + r"""
import results_tools as rt
from src.robustness.profiles import PROFILES
PN = {p: PROFILES[p].name.replace("_", " ") for p in PROFILES}
fig = pt.pipeline([("Damaged photo", "e.g. R1 severity 2"), ("SMIRK", "unchanged\n(frozen)"), ("Codes (353)", "shape 300\nexp 50 · jaw 3"),
                   ("Corrector MLP", "+ 6 quality\nmeasures\n→ code nudge"), ("Corrected codes", "≈ what SMIRK\nsays on the\nclean photo"), ("FLAME mesh", "scored against\nthe real scan")],
                  "The SMIRK code corrector", "p4_pipeline", color=pt.COL["smirk"])
plt.show()"""),
        md("""## Result 1 · Over all 6 test people
Original SMIRK and corrected SMIRK on the same photos (2,778 photos where SMIRK found a face)."""),
        code(r"""S = rt.load_scores(); orig = S[(S.model == "smirk") & (S.protocol == "posed") & (S.score_status == "success")]
corr = rt.load_corrected("smirk")
J = orig.merge(corr[["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("_orig", "_corr"))
cl = J[J.condition == "clean"].set_index("image_id")
J["clean_orig"] = J.image_id.map(cl.mean_mm_orig); J["clean_corr"] = J.image_id.map(cl.mean_mm_corr)
J = J.dropna(subset=["clean_orig"])
J["inc_orig"] = J.mean_mm_orig - J.clean_orig; J["inc_corr"] = J.mean_mm_corr - J.clean_orig     # both vs ORIGINAL clean
D = J[J.condition != "clean"].copy(); D["profile"] = D.condition.str.split("_").str[0]; D["severity"] = D.condition.str[-1].astype(int)
a, b = D.inc_orig.mean(), D.inc_corr.mean()
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
vals = [cl.mean_mm_orig.mean(), cl.mean_mm_corr.mean(), D.mean_mm_orig.mean(), D.mean_mm_corr.mean()]
labs = ["clean\noriginal", "clean\ncorrected", "damaged\noriginal", "damaged\ncorrected"]
bars = ax[0].bar(labs, vals, color=["#bbb", "#888", "#e8a0a0", pt.COL["smirk"]])
for r, v in zip(bars, vals): ax[0].text(r.get_x() + r.get_width() / 2, v + .01, f"{v:.4f}", ha="center")
ax[0].set_ylim(min(vals) * .95, max(vals) * 1.02); ax[0].set_ylabel("mean scan error (mm)"); ax[0].set_title("scan error")
ax[1].bar(["original SMIRK", "corrected SMIRK"], [a, b], color=["#e8a0a0", pt.COL["smirk"]])
for i, v in enumerate([a, b]): ax[1].text(i, v + .002, f"+{v:.3f} mm", ha="center", fontweight="bold")
ax[1].set_title(f"damage-induced increase: {100 * (b - a) / a:+.0f}%"); ax[1].set_ylabel("damaged − clean (mm)")
plt.tight_layout(); pt.save(fig, "p4_overall"); plt.show()
display(Markdown(f'''* Clean photos: **{vals[0]:.4f} → {vals[1]:.4f} mm** (the corrector leaves clean photos alone).
* Damaged photos: **{vals[2]:.4f} → {vals[3]:.4f} mm** ({100 * (vals[3] - vals[2]) / vals[2]:+.1f}%).
* The part of the error **caused by the damage** falls from **+{a:.3f} to +{b:.3f} mm ({100 * (b - a) / a:+.0f}%)**.
* {100 * (D.inc_corr < D.inc_orig).mean():.0f}% of damaged photos improve.'''))"""),
        md("""## Result 2 · Which damages it fixes
Bars: damage-induced increase per damage type, before (light) and after (dark). The label is the change in the
damaged photos' scan error."""),
        code(r"""g = D.groupby("profile")[["inc_orig", "inc_corr", "mean_mm_orig", "mean_mm_corr"]].mean()
g["pct"] = 100 * (g.mean_mm_corr - g.mean_mm_orig) / g.mean_mm_orig
g = g.sort_values("inc_orig")
fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
y = np.arange(len(g))
ax[0].barh(y + .2, g.inc_orig, .4, color="#e8a0a0", label="original SMIRK")
ax[0].barh(y - .2, g.inc_corr, .4, color=pt.COL["smirk"], label="corrected SMIRK")
ax[0].set_yticks(y); ax[0].set_yticklabels([f"{p} {PN[p]}" for p in g.index]); ax[0].axvline(0, color="k", lw=.5)
for i, (p, r) in enumerate(g.iterrows()):
    ax[0].text(max(r.inc_orig, r.inc_corr, 0) + .008, i, f"{r.pct:+.1f}%", va="center", color="#2a7d2a" if r.pct < -1 else ("#c44e52" if r.pct > 0 else "#555"), fontweight="bold")
ax[0].legend(loc="lower right"); ax[0].set_xlabel("damage-induced increase (mm)"); ax[0].set_title("per damage type (6 test people)")
s = D.groupby("severity")[["inc_orig", "inc_corr"]].mean()
ax[1].plot(s.index, s.inc_orig, "-o", color="#e8a0a0", lw=3, label="original"); ax[1].plot(s.index, s.inc_corr, "-o", color=pt.COL["smirk"], lw=3, label="corrected")
ax[1].fill_between(s.index, s.inc_corr, s.inc_orig, color=pt.COL["smirk"], alpha=.12)
ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("severity"); ax[1].set_ylabel("damage-induced increase (mm)"); ax[1].legend(); ax[1].set_title("the gain grows with damage strength")
plt.tight_layout(); pt.save(fig, "p4_by_damage"); plt.show()"""),
        code(r"""fig, ax = plt.subplots(figsize=(7, 6.5))
lim = np.percentile(np.r_[D.inc_orig, D.inc_corr], [1, 99.5])
better = D.inc_corr < D.inc_orig
ax.scatter(D.inc_orig[better], D.inc_corr[better], s=6, alpha=.35, color="#2a7d2a", label=f"improved ({better.mean() * 100:.0f}%)")
ax.scatter(D.inc_orig[~better], D.inc_corr[~better], s=6, alpha=.35, color="#c44e52", label=f"worse ({(~better).mean() * 100:.0f}%)")
ax.plot(lim, lim, "k--", lw=1); ax.axhline(0, color="#999", lw=.5); ax.axvline(0, color="#999", lw=.5)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("increase before correction (mm)"); ax.set_ylabel("increase after correction (mm)")
ax.set_title("every damaged photo: below the line = the corrector helped"); ax.legend(markerscale=4)
plt.tight_layout(); pt.save(fig, "p4_scatter"); plt.show()"""),
        md("""## Result 3 · Seeing it on subject 344: where the damage is high and the correction pays off
We pick the photos of subject 344 where the damage hurt SMIRK the most **and** the corrector recovered the most
(one photo per damage type, the four biggest gains). For each: the damaged photo, SMIRK on the clean photo, SMIRK on
the damaged photo, and corrected SMIRK on the damaged photo, all coloured by distance to the real scan."""),
        code(r"""D344 = D[(D.subject == 344)].copy(); D344["gain"] = D344.inc_orig - D344.inc_corr
pick = D344[D344.inc_orig > 0.1].sort_values("gain", ascending=False).drop_duplicates("profile").head(4)
display(pick[["image_id", "condition", "clean_orig", "mean_mm_orig", "mean_mm_corr", "gain"]].round(3).rename(columns={
    "clean_orig": "clean (mm)", "mean_mm_orig": "damaged (mm)", "mean_mm_corr": "corrected (mm)", "gain": "recovered (mm)"}))
for _, r in pick.iterrows():
    img, cond = r.image_id, r.condition; s_, e_, v_ = img.split("_")
    clean_it = pt.aligned_item("smirk", pt.fit_dir("smirk", "clean", img), img, "clean")
    dam_it = pt.aligned_item("smirk", pt.fit_dir("smirk", cond, img), img, cond)
    cor_it = pt.aligned_item("smirk", pt.CORR["smirk"] / cond / img, img, cond)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
    ax[0].imshow(pt.photo(int(s_), int(e_), v_, cond)); ax[0].axis("off")
    ax[0].set_title(f"{cond.split('_')[0]} {PN[cond.split('_')[0]]}, severity {cond[-1]}\n344 · {pt.TEST_EXPR[int(e_)]} · {pt.VIEWS[v_]}", fontsize=10)
    for a_, it, t in zip(ax[1:], [clean_it, dam_it, cor_it], ["SMIRK · clean photo", "SMIRK · damaged photo", "corrected SMIRK · damaged photo"]):
        pt.render(a_, it["vertices"], it["faces"], colors=it["colors"], title=f"{t}\n{it['mean_mm']:.2f} mm")
    pt.colorbar(fig, ax[1:], vmax=5, label="distance to scan (mm)", shrink=.8, pad=.01)
    pt.save(fig, f"p4_case_{cond}_{img}"); plt.show()"""),
        md("""### What the corrector does to the codes
For the first case above: SMIRK's codes on the clean photo, on the damaged photo, and after correction (first 60
shape codes and all 50 expression codes). The corrector pulls the damaged codes back towards the clean ones."""),
        code(r"""T = pd.read_pickle("/mnt/DataBunker/corrector_data/deca_codes/smirk_test.pkl").set_index(["image_id", "condition"]).code
Z = np.load("/mnt/DataBunker/corrector_data/deca_codes/smirk_test_corrected_cw4.npz", allow_pickle=True)
CZ = dict(zip(zip(Z["image_id"], Z["condition"]), Z["code"]))
r = pick.iloc[0]; c0, c1, c2 = T[(r.image_id, "clean")], T[(r.image_id, r.condition)], CZ[(r.image_id, r.condition)]
fig, ax = plt.subplots(2, 1, figsize=(16, 6))
for a_, sl, t in ((ax[0], slice(0, 60), "shape codes 1-60"), (ax[1], slice(300, 350), "expression codes 1-50")):
    k = np.arange(sl.stop - sl.start); w = .28
    a_.bar(k - w, c0[sl], w, color="#55a868", label="clean photo"); a_.bar(k, c1[sl], w, color="#e8a0a0", label="damaged photo")
    a_.bar(k + w, c2[sl], w, color=pt.COL["smirk"], label="damaged, corrected"); a_.axhline(0, color="k", lw=.5); a_.set_title(t, loc="left"); a_.set_xticks([])
ax[0].legend(ncol=3)
plt.suptitle(f"{r.image_id} · {r.condition}: code distance to clean {np.linalg.norm(c1 - c0):.2f} → {np.linalg.norm(c2 - c0):.2f}", fontsize=12)
plt.tight_layout(); pt.save(fig, "p4_codes"); plt.show()"""),
        md("""## Summary
* The corrector works on **codes only** (no pixels, no scans), is trained on **other people**, and is scored with
  the same scan pipeline as the benchmark.
* It leaves **clean photos unchanged** and removes about **70% of the error that damage adds to SMIRK**; the
  biggest gains are on the harshest damages (restoration-style R1/R2, messaging re-share C08, low resolution C01).
* Corrected SMIRK under damage is about as accurate as **MICA**, the best model of the benchmark.
* **Limit:** the target is SMIRK's *own clean-photo* mesh, so the corrector can at best bring a damaged photo back to
  what SMIRK gives for the clean photo; it cannot get closer to the real face than that. Getting closer to the
  ground truth means training against the scans, which is the next step."""),
    ]


BUILDERS["4"] = ("04_smirk_corrector.ipynb", nb4)

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(BUILDERS)):
        name, fn = BUILDERS[k]
        print(save(OUT / name, fn()))

