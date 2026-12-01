"""Generate prepared_for_demo/appearance/06_appearance_scoring.ipynb: how one photo's skin colour is scored per scan vertex.

    .venv-linux/bin/python prepared_for_demo/builders/make_06_appearance_scoring.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/appearance/06_appearance_scoring.ipynb

Stage 2, step 1. Every step of src/appearance/score_vertex.py is redone in the open on one photo of subject 344
(publishable), with a plot per step, and the final numbers are checked against the module's own one-call scorer.
Executed copies show licensed data, so they stay local (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# 06 · Appearance scoring, explained step by step

**Question:** a model looks at one photo and gives the face a colour (an *albedo* map, or a *texture* made from the
photo). How close is that colour to the person's **real** skin colour, point by point?

**The true answer.** FaceScape ships, for every person and expression, a 4K **TU texture** made in a studio from many
cameras under even light. Its mesh is the same 26,317-vertex mesh as our ground-truth scan (same vertices, same UVs),
so every scan vertex has a true colour (`src/appearance/tu_texture.py`).

**The trick that makes it cheap.** The geometry scorer already aligns each model's mesh to the scan. After that
alignment, every scan vertex has a *closest point* on the model's surface, i.e. a triangle and three barycentric
weights. Those weights tell us where that scan vertex lands in the model's own UV map (and in the photo, through
the model's camera). So we can read the model's colour **at the same physical point of the face** as the true colour,
with no new registration.

| Step | What happens |
|---|---|
| 1 | true colour per scan face vertex (TU texture at the vertex UV) |
| 2 | the model's appearance output: DECA's albedo map, decoded from its 50 texture numbers |
| 3 | align DECA's mesh to the scan (same as geometry scoring) |
| 4 | scan vertex -> closest DECA triangle -> barycentric -> DECA UV / DECA camera |
| 5 | three colour sources at every scan vertex: **photo on the scan**, **DECA albedo**, **DECA texture** |
| 6 | colour error (CIEDE2000, before/after a brightness gain; skin-tone angle ITA) and a check against the module |
| 7 | the same photo degraded: how much does each source move? |

We follow subject 344, expression 3 (*mouth stretch*), front camera, the same photo as notebook 05."""),
        code('''import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # prepared_for_demo/
import demo_tools as d                       # puts the repo on sys.path
if not (d.REPO / "third_party" / "DECA" / "data").is_dir():   # running from a worktree: use the main checkout's
    os.environ.setdefault("TRUEFACE3D_THIRD_PARTY", "/mnt/DataBunker/TrueFace3D/third_party")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.appearance import tu_texture as tt, score_vertex as sv
from src.facescape import score as sc
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 10})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

SUBJECT, EXPR, VIEW = 344, 3, "front"
IMAGE_ID = f"{SUBJECT}_{EXPR:02d}_{VIEW}"
K11 = "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits/deca"
ds = d.dataset(); root = str(ds.root)
case = d.case(SUBJECT, EXPR, VIEW)
folder = Path(K11) / "clean" / IMAGE_ID
print("photo:", IMAGE_ID, "|", case.expression_name, "| DECA fit:", folder.is_dir())'''),

        md("""## 1. The true colour at every scan vertex

Left: the input photo (what DECA sees). Middle: the TU texture, an unwrapped 4K image of the skin. Right: the scan's
face vertices seen from the front, each painted with the TU colour at its UV. Only the face region
(`facial_mask_v10`, ~11,700 vertices) is scored, as in geometry."""),
        code('''topo = d.topology(); faces_gt = topo["faces"]
face = np.flatnonzero(sc.face_mask_vertices(root))
gt_all = tt.gt_vertex_colors(case, root)
gt = gt_all[face]
P = case.gt_vertices_tu()[face]
tex = tt._texture(str(tt.texture_path(case.subject, case.expression_name, case.expression)))

def paint(ax, colours, title, valid=None):
    c = np.clip(np.nan_to_num(colours, nan=0.0), 0, 1)
    m = np.ones(len(c), bool) if valid is None else valid
    ax.set_facecolor("0.25"); ax.scatter(P[m, 0], P[m, 1], c=c[m], s=2.4, linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)

fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
ax[0].imshow(case.image()); ax[0].set_title(f"input photo {case.image().shape[1]} px"); ax[0].axis("off")
ax[1].imshow(tex); ax[1].set_title(f"TU texture {tex.shape[1]} px (true skin colour)"); ax[1].axis("off")
paint(ax[2], gt, f"true colour on {len(face):,} scan face vertices")
plt.tight_layout(); plt.show()'''),

        md("""## 2. What DECA outputs for appearance

DECA does not output colours directly. It outputs **50 numbers** (`tex`), weights of a statistical albedo model
(BFM, converted to FLAME's UV layout): `albedo = mean + basis @ tex`. Lighting is a separate set of 27 numbers
(spherical harmonics), so the albedo is meant to be *light-free* skin colour. We decode it here with NumPy only,
exactly as `decalib/models/FLAME.py::FLAMETex` does (the stored channel order is BGR).

DECA also makes a **texture** by pasting the photo onto its own mesh through its camera; that is the photo's pixels,
placed by DECA's (imperfect) geometry."""),
        code('''v, f, lmk, codes = sv.deca_fit(folder)
albedo_map = sv.deca_albedo_map(codes["tex"])
mean_map = sv.deca_albedo_map(np.zeros(50))
fig, ax = plt.subplots(1, 4, figsize=(15, 4))
ax[0].imshow(np.asarray(plt.imread(folder / "native" / "crop.png"))); ax[0].set_title("DECA's 224 px crop")
ax[1].bar(range(50), codes["tex"]); ax[1].set_title("DECA's 50 albedo numbers (tex)")
ax[2].imshow(mean_map); ax[2].set_title("albedo model mean (tex = 0)")
ax[3].imshow(albedo_map); ax[3].set_title("DECA albedo for this photo (FLAME UV)")
for a in ax[[0, 2, 3]]: a.axis("off")
plt.tight_layout(); plt.show()
print("light code (27 SH numbers), first 9:", np.round(codes["light"][:9], 3))'''),

        md("""## 3. Align DECA's mesh to the scan (the geometry step, reused)

Same call as the geometry scorer: 7 landmarks give a first similarity transform, ICP refines it. The mean
distance must equal the geometry benchmark's number for this photo (1.710 mm in `scores.csv`, notebook 05)."""),
        code('''t0 = time.time()
T, face_ids, geo = sv.align_prediction(case, root, v, f, lmk)
print(f"alignment {time.time() - t0:.1f} s | mean scan error {geo['mean_mm']:.3f} mm | 7-landmark error {geo['landmark7_mm']:.2f} mm")
assert np.array_equal(face_ids, face)
assert abs(geo["mean_mm"] - 1.710) < 0.01, "should match the geometry benchmark (notebook 05)"'''),

        md("""## 4. Scan vertex -> DECA surface -> DECA UV

For each scan face vertex: the closest point on the aligned DECA surface, its triangle and barycentric weights,
and from those the UV coordinate in DECA's map. Vertices more than 5 mm from DECA's surface are left out (the
colour there would belong to a different part of the face). The right plot shows where the scan vertices land in
DECA's UV map: it should be a clean, undistorted face patch."""),
        code('''tf_, uv_flame, ftuv = sv.flame_uv()
tri, bary, dist = sv.correspond(v, f, T, case.gt_vertices_tu()[face])
uv_on_deca = np.einsum("nk,nkd->nd", bary, uv_flame[ftuv[tri]])
near = dist <= 5.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
s_ = ax[0].scatter(P[:, 0], P[:, 1], c=dist, s=0.6, cmap="turbo", vmin=0, vmax=5); ax[0].set_aspect("equal"); ax[0].axis("off")
plt.colorbar(s_, ax=ax[0], label="distance to DECA surface (mm)"); ax[0].set_title(f"{near.mean():.1%} of vertices within 5 mm")
px = tt.uv_to_pixel(uv_on_deca, albedo_map.shape[:2])
ax[1].imshow(albedo_map); ax[1].scatter(px[::7, 0], px[::7, 1], s=0.3, c="cyan"); ax[1].axis("off")
ax[1].set_title("scan vertices landing in DECA's UV map (every 7th)")
plt.tight_layout(); plt.show()'''),

        md("""## 5. Three colours at every scan vertex

* **Photo on the scan**: project the *true* scan into the photo with the calibrated camera and read the pixel.
  Needs no model; it is the best any photo-pasted texture could do (right geometry, same pixels). Only vertices
  the camera sees count (front-facing, not hidden).
* **DECA albedo**: the decoded albedo map at the vertex's DECA UV.
* **DECA texture**: the photo read through DECA's own mesh and camera (DECA's pixels at DECA's geometry).

The TU texture is lit evenly from all sides, but it is still a *texture*, not a pure albedo: shading in creases
and some specular shine remain. So even a perfect albedo would not reach ΔE = 0. That is why we also report ΔE
after one brightness gain (the albedo's absolute scale is unknown, like the mesh's size) and after a per-channel
gain (also removes a colour cast)."""),
        code('''dc = sv.deca_vertex_colours(case, root, folder)
photo, vis = sv.photo_on_gt(case)
sources = {"photo on scan": (photo[face], vis[face]), "DECA albedo": (dc["albedo"], dc["albedo_valid"]),
           "DECA texture": (dc["texture"], dc["texture_valid"])}
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
paint(ax[0], gt, "true (TU)")
for a, (name, (col, val)) in zip(ax[1:], sources.items()):
    paint(a, col, f"{name} ({val.mean():.0%} valid)", val)
plt.tight_layout(); plt.show()'''),

        md("""## 6. Colour error per vertex, then one number per source

CIEDE2000 (ΔE): about 1 is just noticeable, 2-10 is "clearly different shade", above 10 is "a different colour".
ITA (individual typology angle) puts skin on a light-to-dark scale (>55° very light ... <-30° dark);
its error says whether the **skin tone class** is right, which matters for fairness."""),
        code('''rows, per = [], {}
for name, (col, val) in sources.items():
    m, pv = sv.colour_metrics(col, gt, val)
    rows.append({"source": name, **m}); per[name] = pv
table = pd.DataFrame(rows).set_index("source")
display(table[["n_valid", "de_raw", "de_gain", "de_wb", "gain", "ita_gt", "ita_pred", "ita_err", "L_gt", "L_pred", "b_gt", "b_pred"]].round(2))

fig, ax = plt.subplots(2, 3, figsize=(14, 8.4))
for j, name in enumerate(sources):
    for i, key in enumerate(("de_raw", "de_gain")):
        s_ = ax[i, j].scatter(P[:, 0], P[:, 1], c=per[name][key], s=1.5, cmap="magma", vmin=0, vmax=20)
        ax[i, j].set_aspect("equal"); ax[i, j].axis("off")
        ax[i, j].set_title(f"{name}: {key} (mean {np.nanmean(per[name][key]):.1f})")
plt.colorbar(s_, ax=ax, shrink=0.6, label="ΔE2000"); plt.show()

# Check: the module's one-call scorer gives the same numbers as the steps above
batch, _ = sv.score_deca_case(case, root, folder)
b = pd.DataFrame(batch).set_index("source").rename(index={"photo_on_gt": "photo on scan", "deca_albedo": "DECA albedo", "deca_texture": "DECA texture"})
diff = (b.loc[table.index, ["de_raw", "de_gain", "de_wb", "ita_err"]] - table[["de_raw", "de_gain", "de_wb", "ita_err"]]).abs().to_numpy().max()
print(f"max difference to score_vertex.score_deca_case: {diff:.2e}"); assert diff < 1e-9'''),

        md("""## 7. The same photo, degraded

The benchmark's real question: how much does each colour source move when the photo is bad? Two views:
* **accuracy**: ΔE to the true colour (does it get further from the truth?);
* **stability** (*mode 2*): ΔE of the same source, degraded vs its own clean result (does it change at all?).

A source can be very *stable* and still *inaccurate* (a model that always returns the average skin), so we need
both. Six conditions here (low resolution, sensor noise, low light, JPEG, beauty filter, shadow); the batch run
covers all 42."""),
        code('''CONDS = ["C01_s2", "C04_s2", "C05_s2", "C07_s3", "C10_s2", "R4_s2"]
NAMES = {"photo_on_gt": "photo on scan", "deca_albedo": "DECA albedo", "deca_texture": "DECA texture"}
clean_rows, clean_x = sv.score_deca_case(case, root, folder)
out, imgs = [], {}
for cond in CONDS:
    c = d.case(SUBJECT, EXPR, VIEW, cond); imgs[cond] = c.image()
    fold = Path(K11) / cond / IMAGE_ID
    if not (fold / "native" / "native_fit.npz").is_file():
        print(cond, "DECA made no mesh (face not found)"); continue
    r, x = sv.score_deca_case(c, root, fold)
    for row in r:
        a, b2 = clean_x["sources"][row["source"]], x["sources"][row["source"]]
        out.append({**row, **sv.drift(a["colour"], a["valid"], b2["colour"], b2["valid"])})
deg = pd.DataFrame(clean_rows + out).assign(source=lambda t: t.source.map(NAMES))
fig, ax = plt.subplots(1, len(CONDS), figsize=(15, 2.8))
for a, cond in zip(ax, CONDS):
    a.imshow(imgs[cond]); a.set_title(f"{cond} ({imgs[cond].shape[1]} px)"); a.axis("off")
plt.tight_layout(); plt.show()
display(deg.pivot(index="condition", columns="source", values="de_gain").round(1).rename_axis(columns="ΔE to truth after gain"))
display(deg.pivot(index="condition", columns="source", values="de_vs_clean").round(1).rename_axis(columns="ΔE degraded vs clean"))
display(deg.pivot(index="condition", columns="source", values="ita_err").round(1).rename_axis(columns="ITA error (deg)"))'''),

        md("""## What this one photo says (check against the batch run before trusting it)

* **The clean photo is the best colour source**: pasted on the true geometry it is ~3.4 ΔE from the TU texture
  (ITA error 0.1°). DECA's albedo is ~8 after a gain: plausible skin, but too yellow (b* 21 vs 16). DECA's *texture*
  (~11) is worse than the photo it is made from, because DECA's geometry puts pixels in the wrong place (brows,
  eyelids, nostrils, lips): **geometry error becomes colour error**.
* **DECA's albedo is very stable**: it moves ~1 ΔE under low resolution, noise, beauty filter or shadow, because it
  reads a 224 px crop through 50 numbers. Stable but biased.
* **Low light is where everything breaks**: photo-based colour moves ~25 ΔE and its skin tone class is lost; even
  DECA's albedo moves 7.6 ΔE and its ITA error grows from 2.7° to 12.8° (it cannot separate dark skin from dark
  light). This is the clearest target for an appearance corrector.
* **Metric caveat**: the beauty filter (C10, skin smoothing) scores ~3.3, as good as clean. Mean per-vertex ΔE does
  not see lost skin detail, so the batch report also needs a detail measure (high-frequency energy or SSIM in UV),
  which links to Stage 3 (wrinkles).
* **Registration matters**: the photo-on-scan number needs the ICP-refined cameras (`facescape_c_full`); with the
  unrefined cameras it is 5.8 instead of 3.4. `score_vertex` warns when the cameras are unrefined.
* **Cost**: ~10-15 s per photo, almost all in the ICP alignment the geometry scorer already does. For the batch run,
  save the alignment transform once per fit and reuse it."""),
    ]


if __name__ == "__main__":
    print(save(HERE / "appearance" / "06_appearance_scoring.ipynb", cells()))
