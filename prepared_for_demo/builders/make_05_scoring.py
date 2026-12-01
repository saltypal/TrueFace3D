"""Generate prepared_for_demo/archive/notebooks/05_scoring_explained.ipynb: how one photo's mesh is scored against the real scan.

    .venv-linux/bin/python prepared_for_demo/builders/make_05_scoring.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/archive/notebooks/05_scoring_explained.ipynb

Every step of src/facescape/score.py is redone in the open, with a plot, and the final number is checked against
the benchmark's own scores.csv. Executed copies show subject 344 (publishable), so they stay local (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# 05 · Scoring, explained step by step

**Question this notebook answers:** a model looks at one photo and outputs a 3D face mesh. How do we turn that into
one honest number, "this mesh is *x* mm away from the real face"?

We follow **one photo** of subject 344 (expression 3, *mouth stretch*, front camera) and **one model** (DECA), and redo
every step of the benchmark scorer (`src/facescape/score.py`) in the open, with a plot at each step. At the end we
check that our number is exactly the one in the benchmark's `scores.csv`.

The recipe (the same idea as the NoW benchmark, applied to FaceScape):

| Step | What happens | Why |
|---|---|---|
| 1 | Load the **ground-truth scan** and keep only the **face region** | the scan has scalp/ears/neck; models differ there, so they are not scored |
| 2 | Load the **predicted mesh** | it is in the model's own units, position and orientation |
| 3 | **Rough alignment** from 7 landmarks (eye corners, nose, mouth corners) | puts the prediction on top of the scan |
| 4 | **Fine alignment** (ICP, up to 16 rounds) | removes what the 7 points could not fix |
| 5 | **Measure**: distance from every scan face point to the predicted *surface* | the error map; its mean is the score |
| 6 | Same photo, **degraded** | the benchmark's real question: how much worse does the same photo get? |

Scale is allowed to change in steps 3 and 4 (a *similarity* transform). The models do not know the true size
of the head from a single photo, so we do not punish them for overall size; we measure **shape**."""),
        code('''import sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))          # prepared_for_demo/
import numpy as np, pandas as pd, matplotlib.pyplot as plt, trimesh
import demo_tools as d
from src.facescape import score as sc
from src.evaluation import fit_similarity
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 10})

MODEL, SUBJECT, EXPR, VIEW = "deca", 344, 3, "front"
IMAGE_ID = f"{SUBJECT}_{EXPR:02d}_{VIEW}"
CLEAN, DEGRADED = "clean", "C07_s3"           # C07_s3 = JPEG quality 5
case = d.case(SUBJECT, EXPR, VIEW)
print("photo:", IMAGE_ID, "| expression:", case.expression_name)'''),

        md("""## 0. The input photo and the true answer

On the left is what the model sees. On the right is the **ground truth**: FaceScape's 3D scan of the same person
at the same moment, captured by a rig of ~60 calibrated cameras. It is a mesh of **26,317 vertices** in millimetres,
and every scan uses the same vertex layout (the *TU* layout), so vertex 1,000 is always the same spot on the face."""),
        code('''gt = case.gt_vertices_tu()                     # (26317, 3) mm
faces_gt = d.topology()["faces"]
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
ax[0].imshow(case.image()); ax[0].set_title(f"input photo ({case.image().shape[1]}x{case.image().shape[0]} px)"); ax[0].axis("off")
for a, (i, j, name) in zip(ax[1:], [(0, 1, "front (x, y)"), (2, 1, "side (z, y)")]):
    a.scatter(gt[:, i], gt[:, j], s=0.2, c=gt[:, 2], cmap="gray"); a.set_aspect("equal"); a.set_title(f"ground-truth scan, {name}")
    a.set_xlabel("mm"); a.set_ylabel("mm")
plt.tight_layout(); plt.show()
print(f"scan: {len(gt):,} vertices, {len(faces_gt):,} triangles, extent {np.ptp(gt, 0).round(0)} mm")'''),

        md("""## 1. Keep only the face region of the scan

The scan includes scalp, ears and neck. Those are hard to see in a front photo and models treat them very
differently, so the benchmark scores only the **face** (FaceScape's own `facial_mask_v10`). The mask is a 2D image in the
scan's texture layout; each scan vertex is in or out depending on where it falls in that image."""),
        code('''mask = sc.face_mask_vertices(str(d.dataset().root))
ref_pts = gt[mask]
ref_lmk = gt[d.topology()["landmarks68"][sc.IBUG7]]
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
ax[0].scatter(gt[~mask, 0], gt[~mask, 1], s=0.2, c="lightgray", label="not scored")
ax[0].scatter(ref_pts[:, 0], ref_pts[:, 1], s=0.2, c="tab:blue", label="scored face region")
ax[0].scatter(ref_lmk[:, 0], ref_lmk[:, 1], s=40, c="red", marker="x", label="7 landmarks")
ax[0].set_aspect("equal"); ax[0].legend(markerscale=10, fontsize=8); ax[0].set_title("front")
ax[1].scatter(gt[~mask, 2], gt[~mask, 1], s=0.2, c="lightgray"); ax[1].scatter(ref_pts[:, 2], ref_pts[:, 1], s=0.2, c="tab:blue")
ax[1].set_aspect("equal"); ax[1].set_title("side")
plt.tight_layout(); plt.show()
print(f"scored points: {mask.sum():,} of {len(gt):,} scan vertices")
print("landmarks (iBUG numbers):", sc.IBUG7, "= outer/inner eye corners L, inner/outer eye corners R, nose bottom, mouth corners")'''),

        md("""## 2. The model's prediction

DECA outputs a FLAME mesh (5,023 vertices) in its own coordinate system: its own units, position and rotation.
Plotted on the same axes as the scan it is nowhere near it, so we cannot compare yet. The 7 landmarks are found on
the prediction the same way as on the scan (they are fixed vertices / surface points of the model's mesh layout)."""),
        code('''folder = d.fit_folder(MODEL, CLEAN, IMAGE_ID)
pred_v, pred_f, pred_lmk, note = sc.prediction(MODEL, folder, "posed")
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
ax[0].scatter(pred_v[:, 0], pred_v[:, 1], s=0.3, c="tab:orange"); ax[0].scatter(pred_lmk[:, 0], pred_lmk[:, 1], s=40, c="red", marker="x")
ax[0].set_aspect("equal"); ax[0].set_title(f"{d.NAMES[MODEL]} prediction, front (model units)")
ax[1].scatter(gt[:, 0], gt[:, 1], s=0.1, c="lightgray", label="scan (mm)"); ax[1].scatter(pred_v[:, 0], pred_v[:, 1], s=0.3, c="tab:orange", label="prediction (raw)")
ax[1].set_aspect("equal"); ax[1].legend(markerscale=10, fontsize=8); ax[1].set_title("both on the same axes: not comparable yet")
plt.tight_layout(); plt.show()
print(f"prediction: {len(pred_v):,} vertices; extent {np.ptp(pred_v, 0).round(3)} (model units)")'''),

        md("""## 3. Rough alignment from 7 landmarks

We look for the **rotation + translation + one uniform scale** that moves the prediction's 7 landmarks as close as
possible to the scan's 7 landmarks (least squares; Umeyama's closed-form solution via one SVD). This needs no search
and cannot get stuck, so it is a safe start."""),
        code('''T0 = fit_similarity(np.asarray(pred_lmk, float), ref_lmk, scale=True)
v0 = trimesh.transform_points(pred_v, T0); l0 = trimesh.transform_points(np.asarray(pred_lmk, float), T0)
scale0 = np.cbrt(abs(np.linalg.det(T0[:3, :3])))
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
for a, (i, j, name) in zip(ax, [(0, 1, "front"), (2, 1, "side")]):
    a.scatter(ref_pts[:, i], ref_pts[:, j], s=0.2, c="tab:blue", alpha=0.4, label="scan face")
    a.scatter(v0[:, i], v0[:, j], s=0.2, c="tab:orange", alpha=0.4, label="prediction after step 3")
    a.scatter(ref_lmk[:, i], ref_lmk[:, j], s=50, c="blue", marker="x"); a.scatter(l0[:, i], l0[:, j], s=50, c="red", marker="+")
    a.set_aspect("equal"); a.set_title(name)
ax[0].legend(markerscale=10, fontsize=8); plt.tight_layout(); plt.show()
print(f"scale applied: x{scale0:.1f} (model units -> mm)")
print("landmark error after step 3 (mm):", np.linalg.norm(l0 - ref_lmk, axis=1).round(2), "mean", np.linalg.norm(l0 - ref_lmk, axis=1).mean().round(2))'''),

        md("""## 4. Fine alignment: ICP (iterative closest point)

Seven points are few and the detector's landmarks are a bit noisy, so we refine with the whole surface:

1. take **3,000 scan face points** (a fixed random subset, so it is repeatable and fast);
2. for each, find the **closest point on the predicted surface** (not the closest vertex: the closest point on any
   triangle, which can lie inside a triangle or on an edge);
3. solve the best similarity transform that moves those closest points onto the scan points (same SVD as step 3);
4. keep it only if the mean squared distance went down; stop when the gain is tiny, or after 16 rounds.

Step 2 is the expensive part: it is a geometric search over ~10,000 triangles for every point, every round."""),
        code('''rng = np.random.default_rng(0)
sub = ref_pts[rng.choice(len(ref_pts), min(3000, len(ref_pts)), replace=False)]
mesh = trimesh.Trimesh(pred_v.astype(np.float64), pred_f, process=False); mesh.apply_transform(T0)
T = T0.copy()
closest, dist, _ = sc.closest_surface(mesh, sub)
history = [(0, float(np.sqrt(np.mean(dist ** 2))), float(dist.mean()))]
snap = {0: mesh.vertices.copy()}
t_start = time.time()
for it in range(1, 16):
    step = fit_similarity(closest, sub, scale=True)
    cand = mesh.copy(); cand.apply_transform(step)
    c2, d2, _ = sc.closest_surface(cand, sub)
    gain = float(np.mean(dist ** 2) - np.mean(d2 ** 2))
    if gain < 0:
        print(f"round {it}: error would go up, stop"); break
    mesh, closest, dist, T = cand, c2, d2, step @ T
    history.append((it, float(np.sqrt(np.mean(dist ** 2))), float(dist.mean())))
    snap[it] = mesh.vertices.copy()
    if gain < 1e-4:
        print(f"round {it}: gain {gain:.2e} mm^2 < 1e-4, converged"); break
print(f"ICP time: {time.time() - t_start:.2f} s for {len(history)} rounds")
h = pd.DataFrame(history, columns=["round", "RMS distance (mm)", "mean distance (mm)"]); display(h.round(4))
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(h["round"], h["mean distance (mm)"], "o-", label="mean"); ax[0].plot(h["round"], h["RMS distance (mm)"], "s--", label="RMS")
ax[0].set_xlabel("ICP round"); ax[0].set_ylabel("mm (3,000 sample points)"); ax[0].set_title("error falls, then flattens"); ax[0].legend()
last = max(snap)
for a, k, name in [(ax[1], 0, "before ICP (after step 3)"), (ax[2], last, f"after ICP (round {last})")]:
    a.scatter(sub[:, 2], sub[:, 1], s=0.5, c="tab:blue", label="scan sample"); a.scatter(snap[k][:, 2], snap[k][:, 1], s=0.3, c="tab:orange", alpha=0.5, label="prediction")
    a.set_xlim(sub[:, 2].min() - 15, sub[:, 2].max() + 10); a.set_aspect("equal"); a.set_title(f"side view, {name}")
ax[1].legend(markerscale=8, fontsize=8); plt.tight_layout(); plt.show()'''),

        md("""### What "closest point on the surface" means

A zoomed side view of a thin slice of the face: each blue scan point is joined to its closest point on the
predicted surface (orange). Those segment lengths are the distances that get averaged."""),
        code('''sl = np.abs(sub[:, 0] - np.median(sub[:, 0])) < 1.5          # a 3 mm-wide vertical slice through the nose
p, q = sub[sl], closest[sl]
fig, ax = plt.subplots(figsize=(5, 6))
ax.scatter(mesh.vertices[np.abs(mesh.vertices[:, 0] - np.median(sub[:, 0])) < 1.5][:, 2],
           mesh.vertices[np.abs(mesh.vertices[:, 0] - np.median(sub[:, 0])) < 1.5][:, 1], s=4, c="tab:orange", label="prediction vertices (slice)")
ax.scatter(p[:, 2], p[:, 1], s=8, c="tab:blue", label="scan points (slice)")
for a_, b_ in zip(p, q):
    ax.plot([a_[2], b_[2]], [a_[1], b_[1]], c="k", lw=0.6)
ax.set_aspect("equal"); ax.set_xlabel("z (mm)"); ax.set_ylabel("y (mm)"); ax.legend(fontsize=8); ax.set_title("point -> closest surface point")
plt.tight_layout(); plt.show()'''),

        md("""## 5. Measure: the error map and the numbers

With the final alignment, every one of the scan's face points (not just the 3,000) gets its distance to the
predicted surface. That gives an **error map** on the real face. The benchmark reports:

* **mean_mm** (the headline score), median, std, 90th percentile;
* **landmark7_mm**: how far the 7 aligned landmarks are from the scan's;
* **scale**: the size correction that was applied."""),
        code('''_, full, _ = sc.closest_surface(mesh, ref_pts)
lmk_after = trimesh.transform_points(np.asarray(pred_lmk, float), T)
ours = {"mean_mm": full.mean(), "median_mm": np.median(full), "std_mm": full.std(), "p90_mm": np.percentile(full, 90),
        "landmark7_mm": np.linalg.norm(lmk_after - ref_lmk, axis=1).mean(), "scale": np.cbrt(abs(np.linalg.det(T[:3, :3])))}
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})
s_ = ax[0].scatter(ref_pts[:, 0], ref_pts[:, 1], c=full, s=1.2, cmap="turbo", vmin=0, vmax=5); ax[0].set_aspect("equal")
plt.colorbar(s_, ax=ax[0], label="distance to prediction (mm)"); ax[0].set_title("error map on the real face (front)")
ax[1].hist(full, bins=80, color="tab:blue"); ax[1].axvline(full.mean(), c="r", label=f"mean {full.mean():.2f} mm")
ax[1].axvline(np.median(full), c="k", ls="--", label=f"median {np.median(full):.2f} mm"); ax[1].set_xlabel("mm"); ax[1].legend(); ax[1].set_title("distribution")
xs = np.sort(full); ax[2].plot(xs, np.arange(1, len(xs) + 1) / len(xs)); ax[2].set_xlabel("mm"); ax[2].set_ylabel("share of face points closer than x")
ax[2].axvline(np.percentile(full, 90), c="gray", ls=":", label="90th percentile"); ax[2].legend(); ax[2].set_title("cumulative")
plt.tight_layout(); plt.show()

stored = pd.read_csv("/mnt/DataBunker/benchmark_local/k10/scores.csv")
row = stored[(stored.model == MODEL) & (stored.image_id == IMAGE_ID) & (stored.condition == CLEAN) & (stored.protocol == "posed")].iloc[0]
check = pd.DataFrame({"this notebook": ours, "benchmark scores.csv": {k: row[k] for k in ours}})
check["difference"] = check.iloc[:, 0] - check.iloc[:, 1]
display(check.round(6))
assert abs(ours["mean_mm"] - row.mean_mm) < 1e-6, "notebook and benchmark disagree"
print(f"OK: {len(ref_pts):,} points measured; this photo's score is {ours['mean_mm']:.3f} mm, same as the benchmark.")'''),

        md("""## 6. The same photo, degraded

The benchmark's question is not "how good is DECA" but **"how much worse does the same photo get when it is
damaged?"** So every degraded copy is scored in exactly the same way against the **same scan**, and we compare
**paired**: degraded score minus clean score, photo by photo. Here: JPEG quality 5 (`C07_s3`)."""),
        code('''def score_one(condition):
    v, f, lmk, _ = sc.prediction(MODEL, d.fit_folder(MODEL, condition, IMAGE_ID), "posed")
    dist_, lmk_err, t_ = sc.align_and_measure(v, f, lmk, ref_pts, ref_lmk)
    return dist_, d.case(SUBJECT, EXPR, VIEW, condition).image()
(dc, ic), (dd, idg) = score_one(CLEAN), score_one(DEGRADED)
fig, ax = plt.subplots(1, 5, figsize=(18, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15, 1.15, 1.25]})
ax[0].imshow(ic); ax[0].set_title("clean photo"); ax[1].imshow(idg); ax[1].set_title(f"{DEGRADED} photo")
for a in ax[:2]: a.axis("off")
for a, dist_, name in [(ax[2], dc, "clean"), (ax[3], dd, DEGRADED)]:
    a.scatter(ref_pts[:, 0], ref_pts[:, 1], c=dist_, s=0.8, cmap="turbo", vmin=0, vmax=5); a.set_aspect("equal"); a.axis("off")
    a.set_title(f"{name}: mean {dist_.mean():.2f} mm")
s_ = ax[4].scatter(ref_pts[:, 0], ref_pts[:, 1], c=dd - dc, s=0.8, cmap="coolwarm", vmin=-2, vmax=2); ax[4].set_aspect("equal"); ax[4].axis("off")
plt.colorbar(s_, ax=ax[4], label="degraded - clean (mm)"); ax[4].set_title("where it got worse (red) / better (blue)")
plt.tight_layout(); plt.show()
print(f"paired change for this photo: {dd.mean() - dc.mean():+.3f} mm ({100 * (dd.mean() / dc.mean() - 1):+.1f} %)")'''),

        md("""## 7. From one photo to the benchmark

One photo gives one number per model and condition. The benchmark repeats this for **6 people x 4 expressions x
3 views x 43 conditions = 3,096 photos per model**, keeps the photos where **every** model produced a mesh, and reports
per model the clean mean, the degraded mean, and the **paired change** (degraded minus clean of the same photo).
A model that fails to find the face produces no mesh; that is reported separately as its **failure rate**.

**Why scoring takes time.** Per photo the closest-point search runs 17 times (16 ICP rounds at 3,000 points + the
final pass at ~11,800 points), i.e. ~60,000 point-to-surface searches over ~10,000 triangles. Our scorer prunes the
triangles exactly (bounding spheres + nearest-centroid search), which gives the same result as the reference library
and takes a few seconds per photo."""),
        code('''t = time.time(); sc.align_and_measure(pred_v, pred_f, pred_lmk, ref_pts, ref_lmk); print(f"one full scoring: {time.time() - t:.2f} s")
s = stored[(stored.model == MODEL) & (stored.protocol == "posed") & (stored.score_status == "success") & (stored.image_id == IMAGE_ID)]
s = s.assign(profile=s.condition.str[:3])
fig, ax = plt.subplots(figsize=(13, 3.6))
cl = s[s.condition == "clean"].mean_mm.iloc[0]
deg = s[s.condition != "clean"].sort_values("condition")
ax.bar(deg.condition, deg.mean_mm - cl, color=np.where(deg.mean_mm - cl > 0, "tab:red", "tab:blue"))
ax.axhline(0, c="k", lw=0.8); ax.set_ylabel("change vs clean (mm)"); ax.set_title(f"{d.NAMES[MODEL]}, photo {IMAGE_ID}: paired change for each of the 42 degradations")
plt.xticks(rotation=90, fontsize=7); plt.tight_layout(); plt.show()'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "05_scoring_explained.ipynb", cells()))
