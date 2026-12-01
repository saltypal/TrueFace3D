"""Generate prepared_for_demo/archive/notebooks/01_dataset_explained.ipynb (run, then open in Jupyter / VS Code).

    .venv-linux/bin/python prepared_for_demo/builders/make_01_dataset.py
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace prepared_for_demo/archive/notebooks/01_dataset_explained.ipynb

Executed copies show FaceScape photos, so they stay local (git-ignored). Only subjects 340 and 344 are shown.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# 01 · The dataset, explained

**Goal of this notebook:** after reading it you should be able to answer, for any number in our results,
*which photo went in, what the correct 3D answer was, and how they were compared.*

We use **real photos only** (no renders). Each photo has a **ground-truth 3D scan** of the same person, captured
at the same moment, and a **calibrated camera**, so we know exactly where every point of the scan appears in the photo.

The person shown throughout is **subject 344** (pink cap). She is on FaceScape's *publishable* list, which is why
she is the face of every figure; only subjects 340 and 344 may be shown outside the team.

**How to use the 3D cells:** a cell that calls `show(...)` opens your web browser with the meshes.
Drag to rotate, right-drag to pan, scroll to zoom."""),
        code('''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))          # prepared_for_demo/
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import demo_tools as d
from src.robustness.profiles import PROFILES
DS = d.dataset()
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
print("dataset folder:", DS.root)'''),

        md("""## 1. Where it comes from

**FaceScape** (Yang et al., CVPR 2020) captured 847 people with a rig of ~60 calibrated cameras, each person making
**20 expressions**. From those photos the authors reconstructed a detailed 3D scan per expression and registered every
scan to one common mesh layout, the **TU model** ("topologically uniform": every scan has the same 26,317 vertices in the
same order, so vertex 1,000 is always the same spot on the face).

**FaceScape-C** is what we built from it (`src/facescape/build.py`): for 38 people (subjects 321-359) we picked
**3 camera views** (front, 45° left, 45° right), cropped each photo to 768×768 around the face, kept the matching
camera, and made **42 degraded copies** of every photo (14 kinds of damage × 3 strengths)."""),

        md("## 2. What is on disk"),
        code('''for p in sorted(DS.root.iterdir())[:20]:
    size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
    print(f"{p.name:28s} {'folder' if p.is_dir() else 'file':6s} {size/1e9:7.2f} GB")
print()
print("one photo's folder:", (DS.root / "subjects/344/1_neutral/front").relative_to(DS.root))
for p in sorted((DS.root / "subjects/344/1_neutral/front").iterdir())[:6]:
    print("   ", p.name)
print("    degraded/ ->", len(list((DS.root / "subjects/344/1_neutral/front/degraded").glob("*.png"))), "images")'''),
        md("""| File | What it is |
|---|---|
| `manifest_clean.csv` | one row per clean photo: person, expression, view, train/test split, file path, camera file, ground-truth file |
| `manifest_degraded.csv` | one row per degraded photo, with the damage type (`profile`) and strength (`severity`) |
| `subjects/<id>/<expression>/<view>/clean.png` | the real photo, 768×768 |
| `subjects/<id>/<expression>/<view>/degraded/C05_s2.png` | the same photo damaged (here: low light, strength 2) |
| `subjects/<id>/<expression>/<view>/camera.json` | the camera: K (lens), R and t (where the camera stands), in mm |
| `subjects/<id>/gt/<expression>.npz` | the ground-truth 3D scan: 26,317 vertices in mm |
| `topology.npz` | the shared mesh layout: triangles, texture (UV) coordinates, 68 landmark vertices |
| `facial_mask_v10.png` | which part of the head counts as "face" when scoring |
| `subjects.csv` | age, gender, split, publishable flag per person |"""),

        md("## 3. The people and the split"),
        code('''S = pd.DataFrame(DS.subjects)
print(S.groupby("split").size().rename("people").to_string())
print("\\ntest people:", sorted(S[S.split == "test"].subject.astype(int).tolist()))
S.head(8)'''),
        md("""**Why a split?** The correction network we train later must never see the test people, or it could simply
memorise their faces. So 32 people are for training and 6 (325, 339, 340, 344, 350, 352) only for testing.
One person (no multi-view scan) was excluded, which is why 39 downloaded people become 38."""),

        md("## 4. One person, 20 expressions (front camera)"),
        code('''C = pd.DataFrame(DS.clean_rows)
mine = C[(C.subject.astype(int) == 344) & (C.view == "front")].sort_values("expression", key=lambda s: s.astype(int))
fig, ax = plt.subplots(4, 5, figsize=(15, 12.5))
for a, (_, r) in zip(ax.ravel(), mine.iterrows()):
    a.imshow(plt.imread(DS.root / r.path)); a.set_title(f"{r.expression} · {r.expression_name}", fontsize=10); a.axis("off")
plt.suptitle("Subject 344, front view: the 20 FaceScape expressions", fontsize=14); plt.tight_layout(); plt.show()'''),
        md("""The **benchmark uses 4 of these**: 1 neutral, 2 smile, 3 mouth stretch, 19 brow raiser (from relaxed to the
largest motion of the mouth and forehead). The other 16 are used for training the corrector, and 16 of them per test
person are kept aside as an extra held-out set."""),

        md("## 5. Three camera views"),
        code('''fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
for a, view in zip(ax, ["left45", "front", "right45"]):
    c = d.case(344, 1, view); a.imshow(c.image()); a.set_title(view); a.axis("off")
plt.tight_layout(); plt.show()'''),

        md("""## 6. The ground-truth scan

The scan is a triangle mesh in millimetres. Open it in 3D: the left mesh is coloured with the real skin colour
(from FaceScape's 4K texture), the right one is plain so you can see the shape. Only the **face region** is shown;
that is the part we score (ears, scalp and neck are left out, as in the NoW benchmark)."""),
        code('''g = d.gt_item(344, 1, "front", "texture", region="full")
print("scan vertices:", len(g["vertices"]), "| triangles:", len(g["faces"]),
      "| size (mm):", np.ptp(g["vertices"], axis=0).round(0))
print("face-region vertices scored:", int(d.face_mask().sum()))
d.show([d.gt_item(344, 1, "front", "texture"), d.gt_item(344, 1, "front", "plain"),
        d.gt_item(344, 2, "front", "texture"), d.gt_item(344, 19, "front", "texture")],
       title="Ground-truth scans of subject 344: neutral, smile, brow raiser")'''),

        md("""## 7. How the scan lines up with the photo (the camera)

`camera.json` holds **K** (focal length and image centre, from lens calibration) and **R, t** (rotation and
translation from scan coordinates to this camera). With them, every scan vertex lands on a pixel:

`pixel = K · (R · vertex + t)` (then divide by depth)

Below, each scan vertex is drawn as a dot at its pixel, coloured with the scan's own skin colour. If the camera were
wrong, the dots would slide off the face."""),
        code('''from src.appearance import tu_texture as tt
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a, view in zip(ax, ["left45", "front", "right45"]):
    c = d.case(344, 1, view)
    pts = c.gt_vertices_camera(); px = c.project(pts)
    vis = tt.visible_vertices(pts, d.topology()["faces"], px, (768, 768)) & d.face_mask()
    col = np.nan_to_num(tt.gt_vertex_colors(c), nan=0.5)
    a.imshow(c.image(), alpha=0.35); a.scatter(px[vis, 0], px[vis, 1], c=col[vis], s=0.6)
    a.set_title(f"{view}: {vis.sum():,} visible face vertices"); a.axis("off")
plt.tight_layout(); plt.show()'''),

        md("""## 8. Landmarks: how a prediction is lined up with the scan before scoring

The mesh layout marks **68 facial landmarks** (eye corners, nose, mouth, jaw). We use **7** of them, the same 7 as the
NoW benchmark: 4 eye corners, the nose bottom and 2 mouth corners. Each model's mesh is first moved, rotated and scaled
so its 7 landmarks match the scan's, then refined with ICP (iterative closest point). Only then is distance measured."""),
        code('''c = d.case(344, 1, "front"); pts = c.gt_vertices_camera(); px = c.project(pts)
lm68 = d.topology()["landmarks68"]; seven = lm68[[36, 39, 42, 45, 33, 48, 54]]
plt.figure(figsize=(6, 6)); plt.imshow(c.image())
plt.scatter(px[lm68, 0], px[lm68, 1], s=12, c="yellow", label="68 landmarks")
plt.scatter(px[seven, 0], px[seven, 1], s=60, c="red", marker="x", label="7 used for alignment")
plt.legend(loc="lower right"); plt.axis("off"); plt.title("Landmarks of the scan, projected into the photo"); plt.show()'''),

        md("""## 9. The 42 degradations

Every clean photo gets 14 kinds of damage at 3 strengths (s1 mild, s2 medium, s3 strong). C01-C10 are common
real-world problems; R1-R4 copy the damage that face-restoration models (CodeFormer, GFPGAN, Real-ESRGAN) are trained
to undo, so restorers have a fair chance in our comparison. Low-resolution damages return a **smaller** image (they are
never scaled back up), because that is what a model would really receive."""),
        code('''rows = [{"code": s.id, "name": s.name, "what it simulates": s.scenario} for s in PROFILES.values()]
pd.DataFrame(rows)'''),
        code('''codes = list(PROFILES)
fig, ax = plt.subplots(len(codes), 4, figsize=(10, 2.55 * len(codes)))
base = d.case(344, 1, "front")
for i, code in enumerate(codes):
    ax[i, 0].imshow(base.image()); ax[i, 0].set_ylabel(f"{code}\\n{PROFILES[code].name}", fontsize=9)
    for j in (1, 2, 3):
        im = d.case(344, 1, "front", f"{code}_s{j}").image()
        ax[i, j].imshow(im); ax[i, j].set_title(f"s{j} · {im.shape[1]}×{im.shape[0]} px", fontsize=8)
    for a in ax[i]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_title("clean", fontsize=8)
plt.tight_layout(); plt.show()'''),
        md("""**How much damage is that, in numbers?** For every degraded photo we measured PSNR (how far the pixels are
from the clean photo; higher is closer), SSIM (structural similarity, 1 = identical), sharpness and noise. The table
below is the average per damage type and strength over all benchmark photos."""),
        code('''Q = pd.read_csv("/mnt/DataBunker/benchmark_local/k10_smirk/quality.csv")
Q["profile"] = Q.condition.str.split("_").str[0]; Q["severity"] = Q.condition.str.extract(r"_s(\\d)", expand=False).fillna("0")
Q.pivot_table(index="profile", columns="severity", values="psnr_db", aggfunc="mean").round(1).style.background_gradient(cmap="RdYlGn", axis=None).format("{:.1f}")'''),

        md("""## 10. How many images, in total

| Set | Arithmetic | Photos |
|---|---|---|
| Benchmark (test) | 6 people × 4 expressions × 3 views × 43 versions (clean + 42) | **3,096** per model |
| Corrector training | 32 people × 20 expressions × 3 views = 1,920 clean, + 3 random degradations each (5,760) | **7,680** |
| Extra held-out test | 6 people × 16 other expressions × 3 views = 288 clean, + 7 degradations each | **2,304** |"""),
        code('''D = pd.DataFrame(DS.degraded_rows)
print("clean photos:", len(C), " | degraded photos:", len(D))
print(D.groupby("split").size().rename("degraded photos").to_string())'''),

        md("""## 11. What a model has to do, and how we score it

1. The model gets **one photo** (clean or damaged) and outputs a **3D face mesh**.
2. The mesh is aligned to the scan (7 landmarks, then ICP, allowing a global scale).
3. For each of the 11,783 face-region scan vertices we measure the distance to the predicted surface.
4. **Scan error** = the mean of those distances, in mm (lower is better). We also keep the median and 90th percentile.
5. **Robustness** = the error on a damaged photo minus the error on the same clean photo (paired, so the person and
   expression cancel out).

Two scoring variants: **posed** compares the predicted expression with that expression's scan (MICA cannot do
expressions, so it gives its neutral face), and **neutral** compares neutral meshes on neutral photos only (fair to
every model)."""),
        code('''items = [d.gt_item(344, 1, "front", "texture")]
for cond in ["clean", "C05_s2", "R1_s2"]:
    try:
        items.append(d.prediction_item("deca", cond, "344_01_front"))
    except FileNotFoundError as e:
        print(e)
d.show(items, title="What scoring looks like: scan vs DECA on clean, low-light and restoration-damage photos",
       legend=d.ERROR_LEGEND)'''),
        md("""**Reading the colours:** blue means the predicted surface is within ~0 mm of the real scan, red means 5 mm or
more off. The number under each mesh is that photo's scan error. The same layout is used in every model notebook."""),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "01_dataset_explained.ipynb", cells()))
