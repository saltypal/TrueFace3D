"""Generate showcase/11_appearance_344.ipynb: the simple appearance story on person 344 only.

Part 1: the four appearance methods (paste photo, DECA albedo, TRUST albedo, DECA detail) on SMIRK's mesh.
Part 2: heavy damage (level 3): restore the photo first (GFPGAN / CodeFormer / Real-ESRGAN), then run the same
methods. Does restoring help?

Data: scripts/appearance_344_restore_then_model.py -> /mnt/DataBunker/appearance_full/restore344.
    .venv-linux/bin/python showcase/builders/make_11_appearance_344.py
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace showcase/11_appearance_344.ipynb
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # the showcase folder
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

SETUP = r'''import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))
import data_tools as d
if not (d.REPO / "third_party" / "DECA" / "data").is_dir():
    os.environ.setdefault("TRUEFACE3D_THIRD_PARTY", "/mnt/DataBunker/TrueFace3D/third_party")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.appearance import smirk_bench as sb, score_vertex as sv
from src.robustness.profiles import PROFILES
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 9, "figure.facecolor": "white"})
pd.set_option("display.precision", 2)

A = Path("/mnt/DataBunker/appearance_full"); R = A / "restore344"
col = pd.read_csv(R / "colour.csv"); wr = pd.read_csv(R / "wrinkle.csv")
col = col[col.method != "ours_face"]          # (also stored: our fix over the whole face incl. hidden points)
col["damage"] = np.where(col.condition == "clean", "clean", col.condition.str[:-3])
NAME = {k: v.name.replace("_", " ") if hasattr(v, "name") else k for k, v in PROFILES.items()}
METHOD = {"paste": "photo pasted", "deca": "DECA albedo", "trust": "TRUST albedo", "ours": "our fix"}
ADJ = sb.face_adjacency(root := str(d.dataset().root))
SOURCE = {"original": "no restorer", "gfpgan": "GFPGAN", "codeformer": "CodeFormer", "esrgan": "Real-ESRGAN"}
face = np.flatnonzero(sv.fs_score.face_mask_vertices(root))
print(col.image_id.nunique(), "camera/expression photos of 344,", col.condition.nunique(), "conditions,",
      len(col), "colour scores")'''


def cells():
    return [
        md("""# 11 · Appearance on person 344: the four methods, and "restore first?"

**Question.** We have SMIRK's 3D face for a photo. How well can each method colour it, and does cleaning up a
badly damaged photo first (with a face restorer) make the methods better?

**Data.** Person 344 only: 4 expressions x 3 cameras, on the clean photo and the **14 damages at their heaviest
level (3)**. SMIRK's mesh is kept the same in every run, so only the colour changes.

**The four methods**

| Method | What it does |
|---|---|
| photo pasted | every point of the face reads the photo pixel it lands on (light, shadow, noise included) |
| DECA albedo | DECA reads the photo, outputs 50 colour numbers -> smooth "skin without light" |
| TRUST albedo | like DECA, but also looks at the whole scene to get the skin tone right |
| DECA detail | a separate DECA network that draws wrinkles (a bump map) |
| **our fix** | the pasted photo, plus: smooth it if grainy (blend toward TRUST if very grainy), bring colour back if washed out (haze), TRUST fills the points the photo can't see. No training. |

**Restorers** (run on the damaged photo first): GFPGAN, CodeFormer, Real-ESRGAN.

**Scores.** Colour: ΔE (after one brightness match) to FaceScape's true scan colour; ~1 just visible, 2–10 clearly
another shade, >10 another colour; lower is better. Wrinkles: correlation with the real scan's wrinkles
(1 = same pattern, 0 = unrelated), with the person's own scan and with other people's (should be higher for own)."""),
        code(SETUP),

        md("## 1 · What each method gives (344, smile, front camera)"),
        code('''P = d.case(344, 2, "front").gt_vertices_tu()[face]
def paint(ax, rgb, ok, title):
    ax.scatter(P[~ok, 0], P[~ok, 1], s=0.6, c="#bbb"); ax.scatter(P[ok, 0], P[ok, 1], s=0.6, c=np.clip(rgb[ok], 0, 1))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)

def row(cond, src="original", image_id="344_02_front"):
    z = np.load(A / "stage1" / f"{image_id}__{cond}.npz"); m = np.load(R / "maps" / src / f"{image_id}__{cond}.npz")
    img = sb.restored_image(A / "restored", src, cond, image_id) if src != "original" else \\
        d.case(344, 2, "front", cond).image()
    s = col[(col.image_id == image_id) & (col.condition == cond) & (col.source == src)].set_index("method").de_gain
    t0 = np.load(R / "maps" / "original" / f"{image_id}__{cond}.npz")["trust"].astype(float)
    ours = sb.final_colour(m["paste"].astype(float), z["photo_valid"], t0, z["near"] & (t0.sum(1) > 1e-3), ADJ, haze=True)[0]
    fig, ax = plt.subplots(1, 7, figsize=(19, 3.2))
    ax[0].imshow(img); ax[0].axis("off"); ax[0].set_title("input" + ("" if src == "original" else f" after {SOURCE[src]}"))
    paint(ax[1], z["gt"], np.ones(len(P), bool), "true colour (answer)")
    maps = {"paste": m["paste"].astype(float), "deca": m["deca"].astype(float), "trust": m["trust"].astype(float), "ours": ours}
    for a, k in zip(ax[2:6], ["paste", "deca", "trust", "ours"]):
        ok = z["photo_valid"] if k in ("paste", "ours") else z["near"]
        paint(a, maps[k], ok, f"{METHOD[k]}  ΔE {s.get(k, np.nan):.1f}")
    ax[6].imshow(m["wr_deca_map"].astype(float), cmap="gray", vmin=-0.004, vmax=0.004); ax[6].axis("off")
    ax[6].set_title("DECA detail (wrinkle map, UV)")
    lab = "clean photo" if cond == "clean" else f"{NAME.get(cond[:-3], cond)}, level 3"
    fig.suptitle(lab, y=1.03); plt.show()

row("clean")'''),
        md("""* **Photo pasted** keeps the person's real skin and is the closest on a clean photo.
* **DECA / TRUST albedo** give smooth, generic skin: no lighting, but also not exactly this person.
* **DECA detail** draws generic creases (forehead, smile lines); section 4 checks if they are this person's."""),

        md("## 2 · All 344 photos: clean vs heavy damage (no restorer)"),
        code('''o = col[col.source == "original"]
t = o.assign(state=np.where(o.condition == "clean", "clean", "heavy damage")).pivot_table(
    index="method", columns="state", values="de_gain").rename(index=METHOD)
t["damage cost"] = t["heavy damage"] - t["clean"]; t'''),
        code('''p = o[o.condition != "clean"].pivot_table(index="damage", columns="method", values="de_gain").rename(columns=METHOD)
p.index = [NAME.get(i, i) for i in p.index]
ax = p.plot.barh(figsize=(8, 6), width=0.8, color=["#e0a040", "#bbb", "#3b6fd8", "#2a9d5c"])
ax.invert_yaxis(); ax.set_xlabel("ΔE (lower is better)"); ax.set_title("344, heavy damage, no restorer"); plt.tight_layout(); plt.show()'''),
        md("""Reading: the pasted photo is best when the photo is fine and worst when the damage hits the pixels
(low light, noise, haze, shadow). The albedos barely move with damage: their error is about the same on clean and
damaged photos, because it comes from being generic, not from the damage."""),

        md("## 3 · Restore first, then the method (heavy damage only)"),
        code('''for cond in ["C04_s3", "R3_s3", "R4_s3"]:
    for src in ["original", "gfpgan", "codeformer"]:
        f = R / "maps" / src / f"344_02_front__{cond}.npz"
        if f.is_file(): row(cond, src)'''),
        code('''h = col[col.condition != "clean"]
t = h.pivot_table(index="method", columns="source", values="de_gain")[list(SOURCE)].rename(index=METHOD, columns=SOURCE)
print("mean ΔE over all heavy-damage 344 photos (lower is better)"); t'''),
        code('''base = h[h.source == "original"].set_index(["image_id", "condition", "method"]).de_gain
g = h[h.source != "original"].copy()
g["gain"] = base.reindex(pd.MultiIndex.from_frame(g[["image_id", "condition", "method"]])).values - g.de_gain
gp = g.pivot_table(index="damage", columns=["method", "source"], values="gain")
gp.index = [NAME.get(i, i) for i in gp.index]
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
for a, m in zip(ax, ["paste", "deca", "trust"]):
    gp[m][["gfpgan", "codeformer", "esrgan"]].rename(columns=SOURCE).plot.barh(ax=a, width=0.8, legend=a is ax[0])
    a.axvline(0, c="k", lw=0.8); a.set_title(f"{METHOD[m]}: ΔE gained by restoring first"); a.set_xlabel("> 0 = restoring helped")
ax[0].invert_yaxis(); plt.tight_layout(); plt.show()'''),

        md("""### Where restoring helps and where it hurts

Each cell: ΔE **gained** by running that restorer before the method (positive = better than no restorer).
Green = helps by more than 0.5, red = hurts by more than 0.5, plain = no real change."""),
        code('''def tag(v):
    return "background-color:#c8ecd4" if v > 0.5 else "background-color:#f6c9c4" if v < -0.5 else ""
gm = g.pivot_table(index="damage", columns=["method", "source"], values="gain")
gm = gm[[c for c in gm.columns if c[0] in METHOD]]
gm.index = [NAME.get(i, i) for i in gm.index]
gm.columns = pd.MultiIndex.from_tuples([(METHOD[a], SOURCE[b]) for a, b in gm.columns])
gm.style.format("{:+.1f}").map(tag)'''),
        code('''best_gain = gm.T.groupby(level=0).max().T          # best restorer per method and damage
for m in ["photo pasted", "our fix", "DECA albedo", "TRUST albedo"]:
    s = best_gain[m]
    print(f"{m:13s} HELPS: {', '.join(f'{k} (+{v:.1f})' for k, v in s[s > 0.5].items()) or 'nowhere'}")
    worst = gm[m].min(1)
    print(f"{'':13s} HURTS: {', '.join(f'{k} ({v:.1f})' for k, v in worst[worst < -0.5].items()) or 'nowhere'}")'''),

        md("""## 4 · Our fix: where it is excellent and where it is poor

Per damage (no restorer), our fix against the pasted photo and the two albedos. **Excellent** = best of all four
or within 0.3 of the best and at least 1 better than the pasted photo; **good** = close to the best (within 1);
**poor** = more than 1 worse than the best method for that damage."""),
        code('''o = col[col.source == "original"].pivot_table(index="damage", columns="method", values="de_gain")
o = o[["paste", "deca", "trust", "ours"]]
o.index = ["clean photo" if i == "clean" else NAME.get(i, i) for i in o.index]
best_other = o[["paste", "deca", "trust"]].min(1)
bestall = o.min(1)
def rate(r):
    if r.ours <= bestall[r.name] + 0.3 and r.paste - r.ours >= 1: return "EXCELLENT"
    if r.ours <= bestall[r.name] + 1: return "good"
    return "POOR"
o["rating"] = o.apply(rate, axis=1)
o["best method"] = o[["paste", "deca", "trust", "ours"]].idxmin(1).map(METHOD)
o = o.rename(columns=METHOD)
def colr(v): return {"EXCELLENT": "background-color:#c8ecd4", "POOR": "background-color:#f6c9c4"}.get(v, "")
o.style.format("{:.1f}", subset=list(METHOD.values())).map(colr, subset=["rating"])'''),
        md("""**Why:** our fix only repairs what is wrong with the *pixels* (grain, washed-out colour). Where the light
itself is wrong (hard shadow, overexposure, strong haze, the classic degradation's colour shifts), it keeps the bad colours, and a
generic albedo that ignores the light is closer."""),

        md("## 5 · Wrinkles (DECA detail), with and without restoring"),
        code('''w = wr.copy(); w["condition"] = w.condition.astype(str)
w["state"] = np.where(w.condition == "clean", "clean", "heavy damage")
cols = ["deca_hp_face_own", "deca_hp_face_other"]
t = w.groupby(["state", "source"])[cols].mean().unstack(0).round(3)
t.columns = [f"{a.replace('deca_hp_face_', 'with ').replace('own', 'own scan').replace('other', 'other people')} / {b}" for a, b in t.columns]
t.rename(index=SOURCE)'''),
        md("""For reference: two real scans of the same person agree at about **0.24**, different people at 0.03. A
wrinkle map that captured this person's skin would score well above the "other people" column."""),

        md("## 6 · What we conclude"),
        code('''o = col[col.source == "original"]
cl = o[o.condition == "clean"].groupby("method").de_gain.mean(); hv = o[o.condition != "clean"].groupby("method").de_gain.mean()
best = h.groupby(["method", "source"]).de_gain.mean()
print("clean photo     :", {METHOD[k]: round(v, 2) for k, v in cl.items()})
print("heavy damage    :", {METHOD[k]: round(v, 2) for k, v in hv.items()})
for m in ["paste", "deca", "trust", "ours"]:
    b = best[m].idxmin(); print(f"{METHOD[m]:13s}: best with {SOURCE[b]:12s} {best[m][b]:.2f}  (no restorer {best[m]['original']:.2f})")
print("wrinkles, own vs other people:", w.groupby("source")[cols].mean().round(3).to_dict("index"))'''),
        md("""**Measured on 344 (heavy = level 3; low light level 3 is missing because SMIRK found no face there):**

1. **Clean photo: pasting the photo is best** (ΔE 8.2 vs DECA 9.1, TRUST 9.2); our fix leaves a clean photo as it is.
2. **Heavy damage hurts the pasted photo most** (8.2 -> 10.9). The albedos barely move (DECA 9.1 -> 9.4, TRUST
   9.2 -> 9.8): their error is "generic skin", not damage.
3. **Our fix: 10.9 -> 9.9 on heavy damage.**
   *Excellent* (best of all, >= 1 better than the photo): sensor noise (14.4 -> 8.3), cheap webcam (9.7 -> 8.3).
   *Good* (best or near best): clean, low resolution, blur, JPEG, beauty filter, messaging chain, second-order.
   *Poor* (> 1 worse than DECA albedo): hard shadow (15.5 vs 9.1), overexposure (14.3 vs 8.8), classic
   degradation (13.4 vs 9.5), haze (improved 14.7 -> 10.9, but DECA 9.1). There the light or colour cast itself is
   wrong and our fix keeps it; a generic albedo that ignores the light is closer.
4. **Restoring first helps the pasted photo only on noise-like damage** (sensor noise 14.4 -> 8.6, webcam
   9.7 -> 8.5, JPEG 9.6 -> 8.9) and **hurts** where the restorer must invent the face (low resolution 8.3 -> 12,
   messaging chain 9.8 -> 11.6). Haze, shadow, overexposure: no restorer fixes them.
5. **Restoring before DECA does nothing; before TRUST it makes it worse** (9.8 -> 11.4, skin-tone error 4.6° -> 9.7°).
   **Before our fix it also makes it worse** (9.9 -> 10.3–10.7): our noise check already does the useful part.
6. **DECA detail (wrinkles):** 0.02 with the person's own scan vs 0.00 with other people's, far from two real scans
   of the same person (0.24); restoring changes nothing.

**Bottom line:** no single method wins everywhere. Pixel damage (noise, haze, webcam): our fix. Light damage
(shadow, overexposure): an albedo (TRUST / DECA). Restorers: only for the plain pasted photo on noisy photos."""),
    ]


if __name__ == "__main__":
    save(HERE / "11_appearance_344.ipynb", cells())
    print("wrote 11_appearance_344.ipynb")
