"""Presentation v2 (30-minute talk): dataset + damages, one notebook per model, one benchmark notebook.

    .venv-linux/bin/python prepared_for_demo/builders/make_presentation_v2.py [dataset models vits benchmark]

Reuses the cells of make_presentation.py (v1) where they already exist; each model notebook ends with graph-only
damage results (present_tools.damage_report). Corrector and appearance notebooks are on hold.
Only subjects 340 and 344 are shown with photos.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402
import make_presentation as mp  # noqa: E402

OUT = HERE / "presentation"
SETUP = mp.SETUP


# =====================================================================================================
def nb_dataset():
    c = mp.nb0()
    intro = md("""# 1 · The problem, the dataset and the damages

**TrueFace3D, Stage 1 (geometry).** One photo of a face goes in, a 3D mesh of that face comes out
(*monocular parametric face reconstruction*). Real photos are often damaged: blurred, tiny, noisy, compressed or
badly lit. **How much worse do the meshes get, where on the face, and can we undo part of it?**

To answer that honestly we need photos **and the true 3D shape of the same face at the same moment**. FaceScape
gives us that. We damage each photo 42 ways, run every model, and measure the mesh against the real scan in mm.

| Talk part | Notebook |
|---|---|
| Dataset, how reconstruction works, the damages | **1 (this one)** |
| The five models, each with its damage results | 2 (DECA, EMOCA, MICA, HRN, SMIRK) · 3 ViT-S |
| Benchmark: all models compared, overall and by face region | 4 |""")
    basics = [
        md(r"""## 5 · How a parametric model turns a photo into a mesh (the idea every model shares)

A network never predicts thousands of vertex positions directly. It predicts a **short list of numbers (codes)**,
and a fixed statistical face model turns them into a mesh. **FLAME** (used by DECA, EMOCA, MICA, SMIRK, ViT-S) is a
head model learned from thousands of 3D scans:

$$ \text{mesh} = \underbrace{\bar T}_{\text{mean head}} + \underbrace{\textstyle\sum_i \beta_i S_i}_{\text{identity (shape)}} + \underbrace{\textstyle\sum_j \psi_j E_j}_{\text{expression}} \quad\text{then the jaw, neck and eyes are rotated (pose } \theta\text{)} $$

* $S_i$, $E_j$ are fixed **blendshapes** (patterns of vertex offsets learned from scans); the network only predicts the weights $\beta, \psi, \theta$.
* A **camera** (scale + shift) places the mesh on the photo; **texture** and **light** codes give its colour.
* Training without 3D labels (**analysis by synthesis**): render the guessed face, compare it with the photo, adjust.
* HRN uses another face model, **BFM** (same idea, 35,709 vertices)."""),
        code(r'''fig = pt.pipeline([("Photo", "one face image"), ("Detect + crop", "face box\n→ 224×224"), ("Encoder", "CNN / ViT"),
             ("Codes", "shape · expression\npose · camera\ntexture · light"), ("Face model", "FLAME / BFM\nmean + blendshapes"),
             ("Mesh", "5,023 vertices"), ("Render", "albedo × light,\nprojected by camera"), ("Compare", "with the photo\n(training signal)")],
            "Monocular parametric reconstruction: the loop every model is built on", "v2_recon_loop", color="#2a6f97")
plt.show()'''),
        md("""### What the codes do: moving one number at a time
Top: the first three **identity** numbers (who you are). Bottom: the first three **expression** numbers. Every
mesh any model outputs is the mean head plus a weighted mix of patterns like these."""),
        code(r'''F = pt.flame_faces(); v0 = pt.flame_decode(n_shape=100)[0] * 1000
fig, ax = plt.subplots(2, 7, figsize=(19, 6.4))
for row, kind in enumerate(["shape", "exp"]):
    pt.render(ax[row, 0], v0, F, title="mean head T̄")
    for k in range(3):
        for j, s in enumerate([-2, 2]):
            c = np.zeros(100 if kind == "shape" else 50); c[k] = s * (1 if kind == "shape" else 1.5)
            v = (pt.flame_decode(shape=c, n_shape=100) if kind == "shape" else pt.flame_decode(exp=c, n_shape=100))[0] * 1000
            pt.render(ax[row, 1 + 2 * k + j], v, F, yaw=25 if kind == "shape" else 0, title=f"{'β' if kind == 'shape' else 'ψ'}{k + 1} = {c[k]:+.0f}",
                      base=(0.75, 0.82, 0.95) if s > 0 else (0.95, 0.80, 0.75))
plt.suptitle("FLAME: identity numbers (top) and expression numbers (bottom), one at a time", fontsize=13)
plt.tight_layout(); pt.save(fig, "v2_flame_components"); plt.show()'''),
        md("""### Pose is a rotation, not a blendshape
Opening the mouth is a **rotation of the jaw joint**. Each vertex follows the jaw by its *skinning weight*
(linear blend skinning): chin and lower lip follow fully, cheeks partly, the forehead not at all."""),
        code(r'''w = pt.flame(100).lbs_weights.numpy()
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
pt.render(ax[0], v0, F, colors=pt.heat(w[:, 2], 1.0, "magma"), yaw=35, title="weight to the jaw joint\n(bright = follows the jaw)")
for a, ang in zip(ax[1:], [0.0, 0.15, 0.3]):
    pt.render(a, pt.flame_decode(pose=[0, 0, 0, ang, 0, 0], n_shape=100)[0] * 1000, F, yaw=35, title=f"jaw rotation {np.degrees(ang):.0f}°")
plt.tight_layout(); pt.save(fig, "v2_flame_jaw"); plt.show()'''),
        md("""### How every mesh is scored against the real scan
1. Keep only the scan's **face region** (11,783 points). 2. **7 landmarks** (eye corners, nose base, mouth corners)
give a first alignment. 3. **ICP** refines it with **rotation, shift and one scale only**: the predicted shape is
never bent. 4. **Scan error** = mean distance (mm) from each scan point to the model's surface.
**Damage-induced increase** = error on the damaged photo − error on the same photo clean (same model)."""),
        code(r'''fig = pt.pipeline([("Model mesh", "any layout\n(FLAME / BFM)"), ("Face region", "11,783 scan\npoints"), ("7 landmarks", "first similarity\nalignment"),
             ("ICP", "rotation + shift\n+ scale only"), ("Distance", "scan point →\nmodel surface (mm)"), ("Scores", "mean · median · p90\n+ increase vs clean")],
            "How a mesh is scored", "v2_scoring", color="#55a868")
plt.show()'''),
    ]
    damages = [
        md("""## 6 · The damages: 14 types × 3 strengths = 42 damaged copies of every test photo

Only the **photo** changes; the person, the camera and the true scan stay the same, so any change in the mesh is
caused by the damage alone. Each damage is random but reproducible (seed fixed per photo, stored in the manifest).

* **C01–C10: everyday capture problems** (designed for this project).
* **R1–R4: degradation recipes from face-restoration research** (what GFPGAN / CodeFormer / Real-ESRGAN are trained on).

| ID | Damage | What happens to the photo |
|---|---|---|
""" + "\n".join(f"| {k} | {n} | {t} |" for k, (n, t) in {
            "C01": ("tiny face", mp.DAMAGE_TEXT["C01"]), "C02": ("defocus", mp.DAMAGE_TEXT["C02"]), "C03": ("motion blur", mp.DAMAGE_TEXT["C03"]),
            "C04": ("sensor noise", mp.DAMAGE_TEXT["C04"]), "C05": ("low light", mp.DAMAGE_TEXT["C05"]), "C06": ("harsh flash", mp.DAMAGE_TEXT["C06"]),
            "C07": ("JPEG", mp.DAMAGE_TEXT["C07"]), "C08": ("messaging re-share", mp.DAMAGE_TEXT["C08"]), "C09": ("cheap webcam", mp.DAMAGE_TEXT["C09"]),
            "C10": ("beauty filter", mp.DAMAGE_TEXT["C10"]), "R1": ("restoration classical", mp.DAMAGE_TEXT["R1"]),
            "R2": ("Real-ESRGAN 2nd order", mp.DAMAGE_TEXT["R2"]), "R3": ("haze", mp.DAMAGE_TEXT["R3"]), "R4": ("hard shadow", mp.DAMAGE_TEXT["R4"])}.items())),
        md("""### All 43 versions of one photo (subject 344, neutral, front)
Each block: the clean photo, then the damage at severity 1, 2 and 3 (columns). The benchmark runs every model on
all 43 versions of all 72 test photos."""),
        code(r'''from src.robustness.profiles import PROFILES
PROF = list(PROFILES); CLEAN = pt.photo(344, 1, "front")
for half in (PROF[:7], PROF[7:]):
    fig, ax = plt.subplots(3, len(half) + 1, figsize=(2.6 * (len(half) + 1), 8.2))
    for i in range(3):
        ax[i, 0].imshow(CLEAN); ax[i, 0].set_title("clean" if i == 0 else "", color="#55a868", fontsize=11)
        ax[i, 0].set_ylabel(f"severity {i + 1}", fontsize=11)
        for j, p in enumerate(half, 1):
            ax[i, j].imshow(pt.photo(344, 1, "front", f"{p}_s{i + 1}"))
            if i == 0: ax[i, j].set_title(f"{p}\n{PROFILES[p].name.replace('_', ' ')}", fontsize=10)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); pt.save(fig, f"v2_versions_{half[0]}"); plt.show()'''),
        md("### Zoom on the eyes: what the network actually loses"),
        code(r'''def zoom(im):
    h = im.shape[0]; return im[int(h * .30):int(h * .50), int(h * .22):int(h * .78)]
fig, ax = plt.subplots(3, 5, figsize=(17, 6.2)); ax = ax.ravel()
ax[0].imshow(zoom(CLEAN)); ax[0].set_title("clean", color="#55a868")
for a, p in zip(ax[1:], PROF):
    a.imshow(zoom(pt.photo(344, 1, "front", f"{p}_s3")), interpolation="nearest"); a.set_title(f"{p} · s3", fontsize=10)
for a in ax: a.axis("off")
plt.suptitle("Eye region at severity 3", fontsize=13); plt.tight_layout(); pt.save(fig, "v2_eye_zoom"); plt.show()
DMG = pd.read_csv(pt.d.dataset().root / "manifest_degraded.csv"); test = DMG[DMG.split == "test"]
display(Markdown(f"**In the benchmark:** {test.image_id.nunique()} test photos × {test.condition.nunique()} damaged versions = "
                 f"**{len(test):,} damaged photos** + {test.image_id.nunique()} clean = **{len(test) + test.image_id.nunique():,} images per model**."))'''),
        md("""## Summary
* **FaceScape**: real studio photos from ≈60 calibrated cameras + a registered 3D scan (TU mesh) of the same moment.
* **FaceScape-C**: 38 people (32 train, 6 test), 20 expressions, 3 views (0°, ±45°).
* **Benchmark**: 6 test people × 4 expressions × 3 views = **72 photos**, each in **43 versions** (clean + 14 damages × 3).
* Every model reads **codes** from the photo; a face model (FLAME / BFM) turns them into a mesh, scored in mm against the scan.
* Next: each model, how it works, and how it copes with the damages."""),
    ]
    return [intro] + c[1:15] + basics + damages


# =====================================================================================================
PRESENTER = {"deca": "project lead (DECA, DECA detail, appearance: DECA albedo and TRUST)", "emoca": "teammate 1", "mica": "teammate 1",
             "hrn": "teammate 2", "smirk": "teammate 2", "vits": "unassigned"}
NUM = {"deca": 2, "emoca": 3, "mica": 4, "hrn": 5, "smirk": 6, "vits": 7}

PRELUDE = r'''
PHOTO = pt.photo(344, 1, "front")
# DECA's codes for the same photo: the shared FLAME reference (mean head, DECA identity) used in the comparisons below
z = pt.native("deca"); F = pt.flame_faces()
DECA_V = {k: pt.flame_decode(**kw, n_shape=100)[0] * 1000 for k, kw in
          {"mean": {}, "shape": dict(shape=z["shape"]), "posed": dict(shape=z["shape"], exp=z["exp"], pose=np.r_[0, 0, 0, z["pose"][3:]])}.items()}
plt.figure(figsize=(4, 4)); plt.imshow(PHOTO); plt.axis("off"); plt.title("input: 344 · neutral · front · clean"); plt.show()'''


def damage_cells(m):
    name = pt_name(m)
    return [md(f"""## How {name} copes with damaged photos (graphs only)

All 72 test photos × 43 versions. **Scan error** = mm distance to the real scan; **increase** = damaged minus the
same photo clean, for {name}. Three views: how the error changes per damage and in distribution, which damages hurt
most, and where on the face the extra error lands."""),
            code(f'pt.damage_report("{m}")')]


def pt_name(m):
    return {"deca": "DECA", "emoca": "EMOCA v2", "mica": "MICA", "hrn": "HRN", "smirk": "SMIRK", "vits": "ViT-S"}[m]


def deca_extras():
    c0 = mp.nb0()
    detail = [md("""### DECA detail: wrinkles as a displacement map

DECA has a second branch. A **detail encoder** reads the same crop and outputs a **128-number detail code**. A
**detail decoder** takes that code **plus the expression and jaw codes** and outputs a **256×256 displacement map**
in FLAME's UV layout: for each skin point, how far to push the surface in or out along its normal. Because expression
and jaw are inputs, wrinkles change with expression ("animatable details"). The displacement is used for rendering;
our mm scores use the coarse FLAME mesh.

Left: DECA's detail map for this photo (UV). Right: the real skin detail of 344 from the raw scan compared with DECA's
and EMOCA's prediction on the same face points. The correlation over all test photos is ≈ 0: DECA draws plausible,
generic folds, not this person's wrinkles."""),
              code(r'''zs = np.load("/mnt/DataBunker/appearance_full/stage1/344_01_front__clean.npz")
fig, ax = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1, 2.2]))
dm = zs["wr_deca_map"].astype(float); lim = np.percentile(np.abs(dm), 99)
im = ax[0].imshow(dm, cmap="gray", vmin=-lim, vmax=lim); ax[0].axis("off")
ax[0].set_title("DECA displacement map (256×256, FLAME UV)\nbright = out, dark = in"); fig.colorbar(im, ax=ax[0], shrink=.75)
ax[1].imshow(plt.imread(pt.HERE / "viewer/appearance/wrinkles/344_01.png")); ax[1].axis("off")
ax[1].set_title(f"real detail vs predictions on 344 (this photo: DECA r = {float(zs['wr_deca_r']):.2f}, EMOCA r = {float(zs['wr_emoca_r']):.2f})")
plt.tight_layout(); pt.save(fig, "v2_deca_detail"); plt.show()''')]
    trust = [md("""### Skin colour: DECA albedo vs TRUST

* **DECA albedo**: the 50 texture codes decode a statistical, light-free skin colour (BFM albedo model in FLAME's UV).
  Very stable under damage, but generic (for 344 too yellow).
* **TRUST** (Feng et al., ECCV 2022, *Towards Racially Unbiased Skin Tone Estimation via Scene Disambiguation*): looks
  at the **whole scene** to estimate the light first, so a dark face is not mistaken for dark light. Built to get the
  skin **tone** right across skin types.
* Below, on the real scan's face points: the true colour (FaceScape texture), DECA's albedo, TRUST's albedo and the
  photo pasted on the mesh. Over all damaged test photos the colour error (ΔE, lower = better) is **DECA 9.13, TRUST
  9.05, pasted photo 8.93**; the appearance stage will be presented separately."""),
             code(r'''A = pt.HERE / "viewer/appearance/344_01"
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
for a, f, t in zip(ax, ["gt.png", "clean_deca.png", "clean_trust.png", "clean_photo.png"],
                   ["true skin colour (scan texture)", "DECA albedo (50 codes)", "TRUST albedo", "photo pasted on the mesh"]):
    a.imshow(plt.imread(A / f)); a.set_title(t); a.axis("off")
plt.tight_layout(); pt.save(fig, "v2_deca_trust"); plt.show()''')]
    return [c0[18], c0[19]] + detail + trust


def nb_model(m):
    name = pt_name(m)
    head = md(f"""# {NUM[m]} · {name}

**Presenter:** {PRESENTER[m]}. Same input as every model: **subject 344, neutral, front, clean**.
Order: architecture (photo → mesh) → detection, crop and the predicted **codes** → the mesh built step by step →
the final mesh against the real scan{' → DECA detail and appearance (DECA albedo, TRUST)' if m == 'deca' else ''} →
**how it copes with the damages** (graphs).""")
    sec = mp.model_section(m)                     # [title md, pipeline, codes, steps, final]
    setup = code(SETUP + (r'''
PHOTO = pt.photo(344, 1, "front")
plt.figure(figsize=(4, 4)); plt.imshow(PHOTO); plt.axis("off"); plt.title("input: 344 · neutral · front · clean"); plt.show()''' if m in ("deca", "hrn") else PRELUDE))
    body = [sec[0], code(f'pt.illustrate("{m}")')] + sec[2:-1] + (deca_extras() if m == "deca" else []) + sec[-1:]
    return [head, setup] + body + damage_cells(m)


VITS_INFO = """RealDenseFace (Li et al., 2025, github.com/LinzhouLi/RealDenseFace) works differently from the FLAME
regressors: instead of guessing ~200 codes directly, it predicts **where every one of FLAME's 5,023 vertices is in the
image and how deep it is**, with an uncertainty for each (*dense priors*). A frozen, self-supervised **DINOv3 Vision
Transformer** (ViT-S+, small, ~22 M parameters; or ViT-B, base, ~86 M) reads a 512×512 crop; two transformer decoders turn
queries laid out on FLAME's UV map into dense maps of 2D position and depth, sampled at each vertex. A separate **FLAME
solver** (CUDA least squares) then finds the shape, expression, pose and camera that best agree with those
per-vertex predictions, trusting confident vertices more.

**On FaceScape it struggles:** its solver searches camera angles of 20–60°, while FaceScape's long lens covers ≈9°.
39% of its meshes come out **flat** (the solve diverged) and are counted as *no usable mesh*; the valid ones are
distorted. So it is reported apart from the five main models and not used for conclusions. ViT-B fits exist only for
774 photos and were not scored."""


def nb_vits():
    return [
        md(f"""# 3 · ViT-S (RealDenseFace)

**Presenter:** {PRESENTER['vits']}. Same input: subject 344, neutral, front, clean.

{VITS_INFO}"""),
        code(SETUP + r'''
PHOTO = pt.photo(344, 1, "front")'''),
        code(r'''fig = pt.pipeline([("Photo", "same photo"), ("Detect + crop", "FaceBoxes\n→ 512×512"), ("DINOv3 ViT", "ViT-S+/16 (frozen)\n32×32 patch features"),
             ("2 decoders", "UV-map queries →\nposition + depth\n+ uncertainty"), ("Dense priors", "x, y, depth, conf.\nfor 5,023 vertices"),
             ("FLAME solver", "CUDA least squares\n→ shape, exp,\npose, camera"), ("Mesh", "5,023 vertices")],
            "ViT-S (RealDenseFace, 2025): from photo to mesh", "v2_vits_pipeline", color=pt.COL["vits"])
plt.show()'''),
        code(r'''folder = pt.d.fit_folder("vits", "clean", "344_01_front"); pr = np.load(folder / "fit/priors.npz")
xy = pr["vertex_coord"].reshape(-1, 2); dep = pr["vertex_depth"].ravel(); lv = pr["vertex_coord_log_var"].reshape(len(xy), -1).mean(1)
crop = pr["crop_rgb"] if "crop_rgb" in pr.files else None
fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
if crop is not None:
    cimg = np.asarray(crop); cimg = cimg.transpose(1, 2, 0) if cimg.shape[0] == 3 else cimg; cimg = (cimg - cimg.min()) / (np.ptp(cimg) + 1e-9)
    ax[0].imshow(cimg); ax[0].set_title("network input crop (512×512)")
else:
    ax[0].imshow(PHOTO); ax[0].set_title("input photo")
for a, val, t in ((ax[1], dep, "predicted depth per vertex"), (ax[2], lv, "uncertainty (log-variance) per vertex")):
    if crop is not None: a.imshow(cimg, alpha=0.35)
    s = a.scatter(*xy.T, c=val, s=0.5, cmap="viridis"); a.set_title(t); fig.colorbar(s, ax=a, shrink=0.8)
for a in ax: a.axis("off")
plt.suptitle("ViT-S dense priors: every FLAME vertex placed in the image, with depth and confidence"); pt.save(fig, "v2_vits_priors"); plt.show()'''),
        code(r'''V = pt.rt.load_vits(); V = V[V.protocol == "posed"]
state = np.select([V.score_status == "success", V.flat.fillna(False).astype(bool), V.bad_box.fillna(False).astype(bool)],
                  ["valid mesh", "flat mesh (solver diverged)", "wrong face box"], "no mesh")
t = pd.crosstab(np.where(V.condition == "clean", "clean", "damaged"), state, normalize="index").mul(100).round(1)
display(t.style.format("{:.1f}%").set_caption("ViT-S: what came out of 3,096 photos (rows sum to 100%)"))
vb = pd.read_csv("/mnt/DataBunker/kaggle_outputs/tf3d-k10-vitb-e3-19/k10_vitb_e3-19/fits.csv")
print(f"ViT-B (bigger backbone): {len(vb)} photos fitted, {(vb.fit_status == 'success').mean() * 100:.0f}% produced a mesh; not scored against the scans.")'''),
    ] + damage_cells("vits") + [md("""**Read with care:** these graphs use only ViT-S's *valid* meshes, so the photos it failed on (often the hardest)
are missing; the increase is therefore optimistic. That is why ViT-S is shown but not ranked with the five.""")]


# =====================================================================================================
def nb_benchmark():
    c3 = mp.nb3()
    intro = md("""# 4 · Benchmark: how much does damage hurt each model, and where on the face?

**Setup:** 6 test people × 4 expressions × 3 views = **72 photos**, each in **43 versions** → 3,096 images per model,
5 models ≈ 15,500 meshes, each aligned to its real scan (7 landmarks + ICP, rotation/shift/scale only).
**Scan error** = mean mm distance to the scan. **Damage-induced increase** = damaged − same photo clean, same model.
All models are compared on the **same photos** (those every model reconstructed); failures are counted, not hidden.

Order: 1 overall accuracy and robustness → 2 SMIRK, the least robust → 3 per model, which damage hurts →
4 growth with strength → 5 regions (forehead, nose, mouth, cheeks, eyes) → 6 failures → summary.
Meshes for any photo and damage: the online explorer.""")
    smirk = [md("""## 2 · SMIRK: very accurate on clean photos, but the most hurt by damage
SMIRK is in the top three on clean photos, yet its error grows the most when the photo is damaged, and it finds no
face on about 1 in 10 damaged photos. This is why our corrector targets SMIRK first (and DECA)."""),
             code(r'''worst = H.idxmax(axis=1).value_counts()
order = tot.sort_values()
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
ax[0].barh([pt.NAMES[m] for m in order.index], order.values, color=["#c0392b" if m == "smirk" else "#bbb" for m in order.index])
for i, v in enumerate(order.values): ax[0].text(v, i, f" {v:+.3f} mm", va="center")
ax[0].set_xlabel("average damage-induced increase (mm)"); ax[0].set_title("robustness: SMIRK is last")
ax[0].set_xlim(0, order.max() * 1.3)
ratio = (H["smirk"] / H.drop(columns="smirk").mean(1)).sort_values(ascending=False)
ax[1].bar(ratio.index, ratio.values, color=["#c0392b" if v > 1 else "#bbb" for v in ratio.values]); ax[1].axhline(1, color="k", lw=.8)
ax[1].set_ylabel("SMIRK increase ÷ other models' mean"); ax[1].set_title("per damage: how much more SMIRK is hurt than the others")
plt.tight_layout(); pt.save(fig, "v2_smirk_highlight"); plt.show()
display(Markdown(f"SMIRK has the **largest increase of all five models in {worst.get('smirk', 0)} of 14 damage types**; "
                 f"on average its increase is **{tot['smirk'] / tot.drop('smirk').mean():.1f}×** the other models' mean, "
                 f"and it returns no mesh for **{fail['smirk']:.1f}%** of images."))''')]
    per_model = [md("""## 3 · Per model: which damage hurts most (same photos for every model)"""),
                 code(r'''fig, axes = plt.subplots(1, 5, figsize=(20, 5.2), sharey=True, sharex=True)
for a, m in zip(axes, M):
    v = H[m]
    a.barh([f"{p} {PN[p]}" for p in v.index], v.values, color=[pt.COL[m] if x < v.nlargest(3).min() else "#c0392b" for x in v.values])
    a.axvline(0, color="k", lw=.6); a.set_title(f"{pt.NAMES[m]}\n(avg {tot[m]:+.3f} mm)", color=pt.COL[m], fontsize=12)
    a.set_xlabel("increase (mm)")
axes[0].invert_yaxis()
plt.suptitle("Damage-induced increase per damage and model (red = that model's 3 worst)", fontsize=13)
plt.tight_layout(); pt.save(fig, "v2_per_model_damage"); plt.show()
fig, ax = plt.subplots(figsize=(13, 4))
ax.violinplot([D[D.model == m].delta_mm.clip(-1, 2) for m in M], showmedians=True)
ax.set_xticks(range(1, 6), NM); ax.axhline(0, color="k", lw=.7); ax.set_ylabel("increase (mm), every damaged photo")
ax.set_title("Spread of the increase: most photos change little, a tail gets much worse")
plt.tight_layout(); pt.save(fig, "v2_violin"); plt.show()''')]
    movement = [code(r'''SC = pd.read_csv(pt.rt.LOCAL / "self_compare.csv"); SC = SC[(SC.status == "ok") & SC.model.isin(["deca", "emoca", "mica", "smirk"])]
regs = list(pt.RCOL); M4 = ["deca", "emoca", "mica", "smirk"]
mvr = SC.groupby("model")[[f"s_{r}" for r in regs]].mean().reindex(M4)
fig, ax = plt.subplots(1, 2, figsize=(17, 4.4))
w = .2
for k, m in enumerate(M4):
    ax[0].bar(np.arange(5) + (k - 1.5) * w, mvr.loc[m].to_numpy(), w, color=pt.COL[m], label=pt.NAMES[m])
ax[0].set_xticks(range(5), regs); ax[0].set_ylabel("mm"); ax[0].legend(fontsize=8)
ax[0].set_title("average movement per region vs the model's own clean mesh, all damages (FLAME models)")
im = ax[1].imshow(RG.T.values, cmap="Reds", aspect="auto", vmin=0)
ax[1].set_xticks(range(5), NM); ax[1].set_yticks(range(5), regs)
for i in range(5):
    for j in range(5): ax[1].text(j, i, f"{RG.T.values[i, j]:+.3f}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax[1], label="increase in scan error (mm)"); ax[1].set_title("increase in scan error: region × model")
plt.tight_layout(); pt.save(fig, "v2_region_movement"); plt.show()
print("Moving is not the same as getting worse: a region can move (left) without getting further from the scan (right).")''')]
    fails = [md("""## 6 · When the face is not found"""),
             code(r'''Fi = pt.rt.load_fits(); fr = Fi.assign(fail=Fi.fit_status != "success")
fr["profile"] = np.where(fr.condition == "clean", "clean", fr.condition.str.split("_").str[0])
t = fr.pivot_table(index="profile", columns="model", values="fail")[M] * 100
t = t.loc[["clean"] + list(PROFILES)]
fig, ax = plt.subplots(figsize=(14, 4))
t.rename(columns=pt.NAMES).plot.bar(ax=ax, color=C5, width=.8); ax.set_ylabel("% of photos with no mesh")
ax.set_title("No mesh (face not found), per damage"); plt.tight_layout(); pt.save(fig, "v2_failures"); plt.show()''')]
    vits = md("""**ViT-S (RealDenseFace)** is not in these comparisons: 39% of its meshes are flat (its solver expects a much wider
camera angle than FaceScape's), so it is shown separately in notebook 3.""")
    return ([intro, c3[1], c3[2], c3[3], c3[4], md("## 1 · Overall: accuracy on clean photos and robustness under damage"), c3[8], c3[10]]
            + smirk + per_model + [md("## 4 · How the error grows with damage strength"), c3[11],
                                   md("## 5 · Where on the face (REALY regions + eyes)\nThe regions are drawn once on the scan layout, so they cover the same anatomy for every person."),
                                   c3[6], c3[13]] + movement + fails + [vits, c3[-2], c3[-1]])


FOUR_SUMMARY = r'''rows = []
for m in ["deca", "emoca", "mica", "hrn", "smirk"]:
    T = pt.own_pairs(m); D = T[T.condition != "clean"]
    rows.append({"model": pt.NAMES[m], "clean error (mm)": T[T.condition == "clean"].mean_mm.mean(),
                 "avg increase (mm)": D.delta_mm.mean(), "> 0.5 mm worse (%)": 100 * (D.delta_mm > 0.5).mean(),
                 "no mesh (%)": pt.bench()["fail"][m]})
t = pd.DataFrame(rows).set_index("model")
display(t.style.format("{:.2f}").format({"avg increase (mm)": "{:+.3f}"}).background_gradient(cmap="Reds", subset=["avg increase (mm)"]))
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for m, r in zip(["deca", "emoca", "mica", "hrn", "smirk"], rows):
    ax.scatter(r["clean error (mm)"], r["avg increase (mm)"], s=260, color=pt.COL[m], edgecolor="k", zorder=3)
    ax.annotate(r["model"], (r["clean error (mm)"], r["avg increase (mm)"]), xytext=(8, 6), textcoords="offset points", fontweight="bold")
ax.set_xlabel("clean error (mm) → less accurate"); ax.set_ylabel("average increase under damage (mm) → less robust")
ax.set_title("accuracy vs robustness (best = bottom-left)"); plt.tight_layout(); pt.save(fig, "b_four_scatter"); plt.show()'''


def nb_models():
    head = md("""# 2 · The five models: how each builds a 3D face, and how each copes with damage

**Presenters:** DECA lead · EMOCA + MICA teammate 1 · HRN + SMIRK teammate 2. Same input for every model: **subject
344, neutral, front, clean**. For each model: its pipeline, the codes it predicted, the mesh built step by step, its
final mesh against the real scan (DECA also: its skin colour and light), then **its damage result in one figure**
(all 72 test photos × 42 damaged versions).

| Year | Model | Face model | In one line |
|---|---|---|---|
| 2021 | **DECA** | FLAME | one ResNet-50 predicts every code at once (shape, expression, pose, camera, skin colour, light) |
| 2022 | **EMOCA v2** | FLAME | DECA + a second network just for expression (emotion-aware) |
| 2022 | **MICA** | FLAME | identity only, from a face-recognition code; metric, always neutral |
| 2023 | **HRN** | BFM | coarse BFM face + UV deformation + UV displacement (coarse to fine) |
| 2024 | **SMIRK** | FLAME | three small encoders + neural-renderer training; faithful expressions |""")
    c0 = mp.nb0()
    cells = [head, code(SETUP + r'''
PHOTO = pt.photo(344, 1, "front")
plt.figure(figsize=(4, 4)); plt.imshow(PHOTO); plt.axis("off"); plt.title("input: 344 · neutral · front · clean"); plt.show()''')]
    for m in ["deca", "emoca", "mica", "hrn", "smirk"]:
        sec = mp.model_section(m)            # [title md, pipeline, codes, steps, final]; DECA's cells define z, crop, F, DECA_V
        cells += sec[:4] + ([c0[18], c0[19]] if m == "deca" else []) + sec[4:]
        cells += [md(f"#### {pt_name(m)} under damage"), code(f'pt.damage_brief("{m}")')]
    cells += [md("---\n## All five side by side"), code(FOUR_SUMMARY),
              md("""**Take-away:** MICA and EMOCA lean on a prior (a face-recognition code, DECA's identity), so they barely move under
damage; HRN and SMIRK follow the pixels closely, which makes them precise on clean photos and the most hurt by bad
ones. SMIRK is hurt most, which is why our corrector targets it (benchmark, notebook 4).""")]
    return cells


BUILDERS = {"dataset": ("01_dataset_and_damages.ipynb", nb_dataset), "models": ("02_models_and_damage.ipynb", nb_models),
            "vits": ("03_vits.ipynb", nb_vits), "benchmark": ("04_benchmark.ipynb", nb_benchmark)}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(BUILDERS)):
        name, fn = BUILDERS[k]
        print(save(OUT / name, fn()))
