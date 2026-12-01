"""Generate prepared_for_demo/appearance/07_appearance_benchmark.ipynb: the SMIRK appearance benchmark (colour + wrinkles).

    .venv-linux/bin/python prepared_for_demo/builders/make_07_appearance_benchmark.py
    TRUEFACE3D_NO_BROWSER=1 FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/jupyter nbconvert \
        --to notebook --execute --inplace prepared_for_demo/appearance/07_appearance_benchmark.ipynb

Reads the outputs of scripts/appearance_smirk_stage1.py / _stage2.py / _wrinkles.py and build_scan_detail.py under
/mnt/DataBunker/appearance_full. Pictures show only subject 344 (publishable). Executed copies stay local.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# 07 · Appearance benchmark on SMIRK's mesh: colour and wrinkles

**Question.** Given one (possibly degraded) real photo and SMIRK's mesh of that face, which method gives skin colour
and wrinkles closest to the real person, and which survives the damage best?

**Data.** All FaceScape-C test photos: 6 people (325, 339, 340, 344, 350, 352) x 4 expressions (neutral, smile, mouth
stretch, brow raise) x 3 cameras (front, left 45°, right 45°) x 43 conditions (clean + 14 damage types x 3
strengths) = **3,096 photos**. Pictures show 344 only (FaceScape publishable list).

**How a method is scored** (same as notebook 06): SMIRK's posed mesh is aligned to the scan; every scan face vertex
gets a point on SMIRK's surface, hence a FLAME UV and a photo pixel. Each method's colour is read there and compared
with the FaceScape TU texture at that vertex: **ΔE after one brightness gain** (CIEDE2000; main number), drift
from the same method on the clean photo, and skin-tone angle error (ITA).

| Source | What it is |
|---|---|
| `photo_on_gt` | the photo on the **true scan** through the calibrated camera (no model; reference) |
| `photo` | the photo pasted through **SMIRK's** mesh and camera |
| `gfpgan`, `codeformer`, `esrgan` | the photo restored first (GFPGAN v1.4, CodeFormer w=0.5, Real-ESRGAN x4), then pasted |
| `deca_albedo` | DECA's 50-number BFM albedo |
| `trust_albedo` | TRUST BalanceAlb albedo (on DECA's crop) |
| `<source>+final` | **proposed:** that pasted photo, smoothed over the mesh when it is noisy and blended toward DECA's albedo when very noisy (noise measured on the photo itself, never from the ground truth); albedo where the photo cannot see |
| `<source>+final@photo` | the same colour scored only where the photo is visible (fair comparison with `<source>`) |
| `photo+final+haze` | `photo+final` after a **de-haze** step: when the photo's skin saturation falls below 0.66 x DECA albedo's (haze; threshold from person 325 only), its chroma is scaled back to the clean ratio 0.80 |
| `auto_<restorer>+final` | the pasted photo while its noise score is low, the restorer's photo once it is noisy, then `+final` |

**Wrinkles.** DECA's and EMOCA's detail decoders predict a displacement map in FLAME UV. Ground truth is the raw
FaceScape multi-view scan: its offset from the TU mesh along the normal at ~90k dense face points (outward
positive). Score: Pearson r on the wrinkle band (minus a 64-point local mean), for the person's own scan and for
the other five people's scans with the same expression. Only `r_own > r_other` shows person-specific wrinkles."""),
        code('''import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import demo_tools as d
if not (d.REPO / "third_party" / "DECA" / "data").is_dir():
    os.environ.setdefault("TRUEFACE3D_THIRD_PARTY", "/mnt/DataBunker/TrueFace3D/third_party")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 10})
A = Path("/mnt/DataBunker/appearance_full")
col = pd.concat([pd.read_csv(A / f"scores_colour_{v}.csv") for v in ("front", "left45", "right45")
                 if (A / f"scores_colour_{v}.csv").is_file()], ignore_index=True)
wr = pd.read_csv(A / "scores_wrinkle.csv")
ctl = pd.read_csv(A / "scores_wrinkle_control.csv")
col["subject"] = col.image_id.str[:3].astype(int)
col["expression"] = col.image_id.str.split("_").str[1].astype(int)
col["view"] = col.image_id.str.split("_").str[2]
col["damage"] = np.where(col.condition == "clean", "clean", col.condition.str.split("_").str[0])
col["strength"] = np.where(col.condition == "clean", 0, col.condition.str[-1:].replace("n", "0")).astype(int)
print(col.image_id.nunique(), "photos ids,", col.groupby(["image_id", "condition"]).ngroups, "photos scored,",
      len(col), "rows")'''),
        md("## 1 · Coverage: which photos got a mesh and which sources exist"),
        code('''meshes = col.drop_duplicates(["image_id", "condition"]).mesh.value_counts()
print("mesh used per photo:\\n", meshes.to_string())
fail = (col.drop_duplicates(["image_id", "condition"]).assign(smirk=lambda t: t.mesh == "smirk")
        .groupby("condition").smirk.mean().sort_values().head(10))
print("\\nlowest SMIRK success rate per condition:\\n", (fail * 100).round(0).to_string())
print("\\nphotos per source:\\n", col.groupby("source").size().to_string())'''),
        md("""## 2 · Colour: the main table

Mean over all photos where **every** listed source exists (same photos for every row). `de_gain` = ΔE after one
brightness gain (lower is better); `de_vs_clean` = how far the colour moves from the same method's clean-photo
colour; `ITA err` = skin-tone angle error in degrees, after the same brightness gain as ΔE (on raw colours the
angle mostly measures exposure: DECA's albedo showed ~50° for two people only because of brightness)."""),
        code('''MAIN = ["photo_on_gt", "photo", "gfpgan", "codeformer", "esrgan", "deca_albedo", "trust_albedo",
        "photo+final@photo", "photo+final+haze@photo", "auto_gfpgan+final@photo", "auto_codeformer+final@photo",
        "gfpgan+final@photo", "codeformer+final@photo", "esrgan+final@photo",
        "photo+final", "photo+final+haze", "auto_codeformer+final"]
MAIN = [s for s in MAIN if s in set(col.source)]
key = ["image_id", "condition"]
have = col[col.source.isin(MAIN)].groupby(key).source.nunique()
full = have[have == len(MAIN)].index
c = col.set_index(key).loc[full].reset_index()
print(len(full), "photos have all", len(MAIN), "sources")
def table(t):
    g = t.groupby("source")
    out = pd.DataFrame({"clean ΔE": t[t.condition == "clean"].groupby("source").de_gain.mean(),
                        "damaged ΔE": t[t.condition != "clean"].groupby("source").de_gain.mean(),
                        "drift": g.de_vs_clean.mean(), "ITA err": g.ita_err_gain.mean(), "vertices": g.n_valid.mean()})
    return out.loc[[s for s in MAIN if s in out.index]].round(2)
table(c)'''),
        md("### Per damage type (ΔE after gain, damaged photos, all strengths)"),
        code('''piv = c.pivot_table(index="damage", columns="source", values="de_gain").loc[:, MAIN].round(1)
show = ["photo_on_gt", "photo", "gfpgan", "codeformer", "esrgan", "deca_albedo", "trust_albedo",
        "photo+final@photo", "photo+final+haze@photo"]
show = [s for s in show if s in piv.columns]
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(piv[show].values, cmap="magma_r", vmin=3, vmax=16)
ax.set_xticks(range(len(show)), show, rotation=35, ha="right"); ax.set_yticks(range(len(piv)), piv.index)
for i in range(len(piv)):
    for j in range(len(show)):
        ax.text(j, i, f"{piv[show].values[i, j]:.1f}", ha="center", va="center", fontsize=7,
                color="white" if piv[show].values[i, j] > 10 else "black")
plt.colorbar(im, label="ΔE after gain"); ax.set_title("Colour error per damage type"); plt.tight_layout(); plt.show()
piv[show]'''),
        md("### Spread over people, expressions and cameras (damaged photos)"),
        code('''sel = c[(c.condition != "clean") & c.source.isin(["photo", "gfpgan", "deca_albedo", "trust_albedo",
                                                      "photo+final@photo", "photo+final+haze@photo"])]
for by in ("subject", "expression", "view"):
    print(sel.pivot_table(index=by, columns="source", values="de_gain").round(2).to_string(), "\\n")'''),
        md("""### TRUST vs DECA albedo, person by person

TRUST was built for fair skin tone. On 344 alone it was worse than DECA; here is every test person."""),
        code('''ta = col[col.source.isin(["deca_albedo", "trust_albedo"])]
ta.pivot_table(index="subject", columns="source", values=["de_gain", "ita_err_gain"]).round(2)'''),
        md("""## 3 · The lighting fix that did not work (measured on person 325 before the full run)

Removing the photo's lighting with a spherical-harmonic fit to DECA's albedo (per channel, grey, or only the haze
offset) made every condition **worse** (clean ΔE 5.4 -> 8.1 / 9.9 / 8.4, all damage 7.1 -> 10.8 / 12.9 / 11.7).
Reason: the FaceScape TU texture is the skin *as photographed* under the studio lights, with their shading
baked in; it is not a light-free albedo. Taking the shading out moves the colour away from the target. What
hurts the pasted photo under low light and noise is pixel noise, not lighting; hence the noise-gated `+final`.
Haze, in contrast, is a veil that washes out colour; restoring the chroma (de-haze) fixes most of it."""),
        md("""## 4 · Pass gates (damaged photos, all people)

The gates were set before the run. Note on *drift < 3*: any colour read from the photo moves when the photo is
damaged (6–7 ΔE for every photo-based source); only the albedo models (computed from a few numbers) stay below 3.
The gate measures stability, not accuracy, and conflicts with using the photo at all."""),
        code('''t = table(c)
best = min([s for s in t.index if "+final" in s and s.endswith("@photo")], key=lambda s: t.loc[s, "damaged ΔE"])
fill = best.replace("@photo", "")
g = pd.DataFrame([
    ["best +final ΔE (photo vertices) < 7.5", best, t.loc[best, "damaged ΔE"], t.loc[best, "damaged ΔE"] < 7.5],
    ["beats pasted photo", best, f"{t.loc[best, 'damaged ΔE']} vs {t.loc['photo', 'damaged ΔE']}", t.loc[best, "damaged ΔE"] < t.loc["photo", "damaged ΔE"]],
    ["beats DECA albedo", best, f"{t.loc[best, 'damaged ΔE']} vs {t.loc['deca_albedo', 'damaged ΔE']}", t.loc[best, "damaged ΔE"] < t.loc["deca_albedo", "damaged ΔE"]],
    ["clean ΔE <= 7.8", best, t.loc[best, "clean ΔE"], t.loc[best, "clean ΔE"] <= 7.8],
    ["drift < 3", best, t.loc[best, "drift"], t.loc[best, "drift"] < 3],
    ["ITA error < 5° (after gain)", best, t.loc[best, "ITA err"], t.loc[best, "ITA err"] < 5],
    ["with albedo fill (all near vertices) < 7.5", fill, t.loc[fill, "damaged ΔE"], t.loc[fill, "damaged ΔE"] < 7.5],
], columns=["gate", "source", "value", "pass"])
g'''),
        md("""## 5 · Wrinkles

**Positive control first:** can this measurement see person-specific detail at all? The same person's scan detail
across two expressions should agree more than two different people's."""),
        code('''ctl.groupby("band")[["r_same_person", "r_other_people"]].mean().round(3)'''),
        code('''W = [k for k in wr.columns if k.endswith("_own") or k.endswith("_other")]
wr["clean"] = wr.condition == "clean"
s = wr.groupby("clean")[W].mean().T.round(3)
s.columns = ["damaged", "clean"]
s'''),
        code('''hp = wr[wr.clean]
rows = []
for m in ("deca", "emoca"):
    for reg in ("face", "forehead"):
        rows.append([m, reg, hp[f"{m}_hp_{reg}_own"].mean(), hp[f"{m}_hp_{reg}_other"].mean()])
w = pd.DataFrame(rows, columns=["model", "region", "r own scan", "r other people"])
w["person-specific (own - other)"] = w["r own scan"] - w["r other people"]
print("wrinkle band, clean photos")
w.round(3)'''),
        code('''print("brow raise (expression 19), forehead, wrinkle band, clean photos")
b = wr[wr.clean & (wr.expression == 19)]
b[[k for k in W if "hp_forehead" in k]].mean().round(3)'''),
        md("## 6 · What it looks like (subject 344, smile, front)"),
        code('''import cv2
from src.appearance import smirk_bench as sb, score_vertex as sv
from src.facescape.dataset import FaceScapeC
ds = FaceScapeC.find(); root = str(ds.root)
face = np.flatnonzero(sv.fs_score.face_mask_vertices(root))
IMG, CONDS = "344_02_front", ["clean", "C05_s2", "C04_s3", "R3_s2", "C01_s2"]
case = ds.cases(subject=344, expression=2, view="front", condition="clean")[0]
xy = case.gt_vertices_tu()[face][:, :2]
def paint(ax, rgb, valid, title):
    ax.set_facecolor("0.15"); m = valid & np.isfinite(rgb).all(1)
    ax.scatter(xy[m, 0], xy[m, 1], c=np.clip(rgb[m], 0, 1), s=1.6, marker="s", linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8)
rest = A / "restored"
for cond in CONDS:
    z = np.load(A / "stage1" / f"{IMG}__{cond}.npz")
    rows, _, cols = sb.stage2(A / "stage1" / f"{IMG}__{cond}.npz", rest if rest.is_dir() else None)
    de = {r["source"]: r["de_gain"] for r in rows}
    srcs = [s for s in ["photo", "gfpgan", "photo+final+haze", "deca_albedo", "trust_albedo"] if s in cols]
    c0 = ds.cases(subject=344, expression=2, view="front", condition=cond)[0]
    fig, ax = plt.subplots(1, len(srcs) + 2, figsize=(2.3 * (len(srcs) + 2), 2.8))
    ax[0].imshow(cv2.resize(c0.image(), (256, 256))); ax[0].set_title(f"input {cond}", fontsize=8); ax[0].axis("off")
    paint(ax[1], z["gt"], np.ones(len(face), bool), "true colour (TU)")
    for a, s in zip(ax[2:], srcs):
        paint(a, cols[s][0], cols[s][1], f"{s}\\nΔE {de.get(s, np.nan):.1f}")
    plt.tight_layout(); plt.show()'''),
        code('''# wrinkles: brow raise, DECA / EMOCA prediction on the scan points vs the raw-scan wrinkle band
pts, _, forehead, vid, bw = sb.wrinkle_points(root, 344, 19)
gt_hp, ok = sb.gt_displacement(root, 344, 19, True)
z = np.load(A / "stage1" / "344_19_front__clean.npz")
mask = sv.fs_score.face_mask_vertices(root)
full_uv = np.full((len(mask), 2), np.nan); full_uv[face] = z["uv"]
puv = np.nan_to_num(np.einsum("pk,pkd->pd", bw, full_uv[vid]))
xyp = np.stack([puv[:, 0] * 255, (1 - puv[:, 1]) * 255], 1)
nb = sb.point_neighbours(root, 344, 19)
fig, ax = plt.subplots(1, 3, figsize=(12, 4.6))
for a, (t, v) in zip(ax, [("raw scan, wrinkle band", gt_hp)] + [
        (f"{m} detail, wrinkle band", (lambda p: p - p[nb].mean(1))(sb.tt.sample_bilinear(z[f"wr_{m}_map"].astype(np.float32)[..., None], xyp)[:, 0]))
        for m in ("deca", "emoca")]):
    lim = np.percentile(np.abs(v[ok]), 97)
    a.scatter(pts[ok, 0], pts[ok, 1], c=v[ok], s=0.4, cmap="gray", vmin=-lim, vmax=lim)
    a.set_aspect("equal"); a.axis("off"); a.set_title(t)
plt.suptitle("344 brow raise, clean front photo"); plt.tight_layout(); plt.show()'''),
        md("""## 7 · Conclusions

Filled in from the tables above after the full run; see `docs/appearance/01_smirk_benchmark.md` for the written
summary and the numbers quoted there."""),
    ]


if __name__ == "__main__":
    save(HERE / "appearance" / "07_appearance_benchmark.ipynb", cells())
    print("wrote", HERE / "appearance" / "07_appearance_benchmark.ipynb")
