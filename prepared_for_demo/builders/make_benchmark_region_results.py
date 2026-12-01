"""Generate prepared_for_demo/benchmark_region_results.ipynb: the benchmark by face region (REALY regions).

    .venv-linux/bin/python prepared_for_demo/builders/make_benchmark_region_results.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/benchmark_region_results.ipynb

Light to run: reads the Kaggle region scores (K16 regsmirk / regdeca / regem / reghrn) and benchmark_local/self_compare.csv.
Models whose region scores have not arrived yet are listed and left out. Only subject 344 is shown in images.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Benchmark by region · where on the face does damage hurt?

**Regions** follow REALY (Chai et al., ECCV 2022): **forehead, nose, mouth, cheeks**, plus **eyes** (not a REALY
region). Defined once on the FaceScape scan layout from facial landmarks (`src/facescape/regions.py`); the layout
is shared, so the regions are the same points for every person.

**Three numbers per region, all as change from the same clean photo:**
* **vs scan, whole-face alignment** (`g`): the benchmark's alignment, then that region's scan points. Includes
  *placement* error (where the model put the region).
* **vs scan, region-wise alignment** (`r`, REALY): re-aligned on the region alone, then measured. *Shape* error only.
* **vs own clean mesh** (`s`): how far that region of the mesh moved, FLAME's own region masks, no scan involved
  (FLAME models only: HRN's BFM mesh has no FLAME masks).

**Models:** DECA, EMOCA v2, MICA, SMIRK, HRN. RealDenseFace ViT-S is left out (40 % flat meshes, the rest ~7.8 mm off on
clean photos; see `benchmark_results` 2.7).

If `g` grows but `r` does not, the damage moved the region (pose, scale) without changing its shape; a corrector
should then fix placement codes first."""),
        code('''import glob, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
import demo_tools as d, results_tools as rt
from src.facescape import regions as R
from src.robustness.profiles import PROFILES
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 10})
REG = ["forehead", "nose", "mouth", "cheeks", "eyes"]
RCOL = {"forehead": "#f39c34", "nose": "#e8534a", "mouth": "#b46ee0", "cheeks": "#4cc38a", "eyes": "#4f8df5"}
ALL = ["deca", "emoca", "mica", "smirk", "hrn"]; NAMES = {m: d.NAMES[m] for m in ALL}   # ViT-S dropped (flat / distorted fits)
COL = dict(zip(ALL, ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#937860"]))
profiles = list(PROFILES); PNAME = {p: getattr(PROFILES[p], "name", p).replace("_", " ") for p in PROFILES}
parts = [pd.read_csv(p) for p in sorted(glob.glob(str(rt.KAGGLE / "k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv")))]
S = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["model"])
S = S[(S.protocol == "posed") & (S.score_status == "success") & S.get("r_nose", pd.Series(dtype=float)).notna()]
S = S.drop_duplicates(["model", "image_id", "condition"])
S["subject"] = S.image_id.str[:3].astype(int); S["view"] = S.image_id.str.split("_").str[2]
S["profile"] = np.where(S.condition == "clean", "clean", S.condition.str.split("_").str[0])
S["severity"] = np.where(S.condition == "clean", 0, S.condition.str[-1]).astype(int)
MODELS = [m for m in ALL if m in set(S.model)]
cols = [f"{a}_{r}" for a in "gr" for r in REG] + ["mean_mm"]
clean = S[S.condition == "clean"].set_index(["model", "image_id"])[cols]
D = S[S.condition != "clean"].copy()
key = pd.MultiIndex.from_arrays([D.model, D.image_id])
for c in cols: D["d_" + c] = D[c].to_numpy() - clean[c].reindex(key).to_numpy()
D = D.dropna(subset=["d_mean_mm"])
SC = pd.read_csv(rt.LOCAL / "self_compare.csv"); SC = SC[SC.status == "ok"]
print(f"region scores from {len(parts)} Kaggle shards; models with region scores: {[NAMES[m] for m in MODELS]}")
print(f"missing (still running or not run): {[NAMES[m] for m in ALL if m not in MODELS]}")
display(S.groupby(["model", "subject"]).size().unstack(fill_value=0).rename(index=NAMES))'''),
        md("## 1. The regions on the scan and on a photo (subject 344)"),
        code('''masks = R.region_masks(); gt = d.case(344, 1, "front").gt_vertices_tu()
case = d.case(344, 3, "front"); img = case.image(); uv = case.project(case.gt_vertices_camera())
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for ax, (i, j, t) in zip(axs[:2], [(0, 1, "scan, front"), (2, 1, "scan, side")]):
    ax.scatter(gt[:, i], gt[:, j], s=.1, c="lightgray")
    for r in REG: p = gt[masks[r]]; ax.scatter(p[:, i], p[:, j], s=1.2, c=RCOL[r], label=f"{r} ({len(p):,})")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t)
axs[0].legend(markerscale=8, fontsize=8, loc="lower left")
axs[2].imshow(img)
for r in REG: p = uv[masks[r]]; axs[2].scatter(p[:, 0], p[:, 1], s=.6, c=RCOL[r], alpha=.5)
axs[2].axis("off"); axs[2].set_title("projected on the photo (344, mouth stretch)")
plt.tight_layout(); plt.show()'''),
        md("## 2. Clean photos: accuracy per region (mm)"),
        code('''fig, axs = plt.subplots(1, 2, figsize=(15, 4), sharey=True)
w = .8 / max(len(MODELS), 1)
for ax, a, t in zip(axs, "gr", ["vs scan, whole-face alignment", "vs scan, region-wise alignment (shape only)"]):
    for k, m in enumerate(MODELS):
        c = S[(S.model == m) & (S.condition == "clean")]
        ax.bar(np.arange(len(REG)) + (k - (len(MODELS) - 1) / 2) * w, [c[f"{a}_{r}"].mean() for r in REG], w, color=COL[m], label=NAMES[m])
    ax.set_xticks(range(len(REG)), REG); ax.set_title(t); ax.grid(axis="y", alpha=.3)
axs[0].set_ylabel("mm"); axs[0].legend(); plt.tight_layout(); plt.show()'''),
        md("## 3. Damage per region: paired increase with 95 % intervals (all 42 damaged versions)"),
        code('''rows = []
for m in MODELS:
    dm = D[D.model == m]; cl = S[(S.model == m) & (S.condition == "clean")]
    for a in "gr":
        for r in REG:
            x = dm[f"d_{a}_{r}"].dropna().to_numpy(); lo, hi = rt.bootstrap_ci(x)
            rows.append({"model": m, "alignment": a, "region": r, "inc": x.mean(), "lo": lo, "hi": hi,
                         "pct": 100 * x.mean() / cl[f"{a}_{r}"].mean()})
    sv = SC[SC.model == m]
    for r in REG:
        x = sv[f"s_{r}"].dropna().to_numpy()
        if len(x): lo, hi = rt.bootstrap_ci(x); rows.append({"model": m, "alignment": "s", "region": r, "inc": x.mean(), "lo": lo, "hi": hi, "pct": np.nan})
T = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 3, figsize=(19, 4.2))
for ax, a, t in zip(axs, "grs", ["vs scan, whole-face (mm)", "vs scan, region-wise (mm)", "movement vs own clean (mm)"]):
    for k, m in enumerate(MODELS):
        t_ = T[(T.model == m) & (T.alignment == a)].set_index("region").reindex(REG)
        xs = np.arange(len(REG)) + (k - (len(MODELS) - 1) / 2) * w
        ax.bar(xs, t_.inc, w, yerr=[t_.inc - t_.lo, t_.hi - t_.inc], capsize=2, color=COL[m], label=NAMES[m])
    ax.axhline(0, c="k", lw=.6); ax.set_xticks(range(len(REG)), REG); ax.set_title(t); ax.grid(axis="y", alpha=.3)
axs[0].legend(); plt.tight_layout(); plt.show()
display(T[T.alignment != "s"].pivot_table(index=["model", "alignment"], columns="region", values="pct").reindex(columns=REG).round(1)
        .rename(index=NAMES, level=0).style.format("{:+.1f} %").background_gradient(cmap="Reds", axis=None))'''),
        md("## 4. How much of each region's damage is placement?"),
        code('''fig, ax = plt.subplots(figsize=(10, 3.8))
for k, m in enumerate(MODELS):
    g = T[(T.model == m) & (T.alignment == "g")].set_index("region").inc.reindex(REG)
    r = T[(T.model == m) & (T.alignment == "r")].set_index("region").inc.reindex(REG)
    share = np.where(g > 0.005, 100 * (1 - r / g), np.nan)
    ax.bar(np.arange(len(REG)) + (k - (len(MODELS) - 1) / 2) * w, share, w, color=COL[m], label=NAMES[m])
ax.axhline(100, c="k", lw=.5, ls=":"); ax.set_xticks(range(len(REG)), REG); ax.set_ylabel("% of the increase removed by aligning the region alone")
ax.set_title("placement share (100 % = the region only moved; 0 % = its shape changed)"); ax.legend(); plt.tight_layout(); plt.show()'''),
        md("## 5. Which damage hurts which region (strongest strength s3)"),
        code('''for a, t in (("g", "whole-face"), ("r", "region-wise")):
    fig, axs = plt.subplots(1, max(len(MODELS), 1), figsize=(4.6 * max(len(MODELS), 1), 5.5), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], MODELS):
        hm = D[(D.model == m) & (D.severity == 3)].groupby("profile")[[f"d_{a}_{r}" for r in REG]].mean().reindex(profiles)
        im = ax.imshow(hm.to_numpy(), cmap="coolwarm", vmin=-.8, vmax=.8, aspect="auto")
        ax.set_xticks(range(len(REG)), REG, rotation=35, ha="right"); ax.set_yticks(range(len(profiles)), [f"{p} {PNAME[p][:13]}" for p in profiles], fontsize=8)
        ax.set_title(f"{NAMES[m]}, {t}")
        for i in range(hm.shape[0]):
            for j in range(hm.shape[1]):
                v = hm.iat[i, j]
                if np.isfinite(v): ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=axs, shrink=.8, label="paired increase at s3 (mm)"); plt.show()'''),
        md("## 6. Growth with strength, per region"),
        code('''fig, axs = plt.subplots(len(MODELS), len(REG), figsize=(19, 3.1 * max(len(MODELS), 1)), sharey="row", squeeze=False)
for i, m in enumerate(MODELS):
    for j, r in enumerate(REG):
        ax = axs[i, j]
        for a, ls, lab in (("g", "-", "whole-face"), ("r", "--", "region-wise")):
            g = D[D.model == m].groupby("severity")[f"d_{a}_{r}"].mean()
            ax.plot([0] + list(g.index), [0] + list(g.to_numpy()), ls, marker="o", color=RCOL[r], label=lab)
        sv = SC[SC.model == m].assign(sev=lambda t: t.condition.str[-1].astype(int)).groupby("sev")[f"s_{r}"].mean()
        ax.plot([0] + list(sv.index), [0] + list(sv.to_numpy()), ":", marker="s", color="gray", label="own clean")
        ax.axhline(0, c="k", lw=.4); ax.set_title(f"{NAMES[m]} · {r}", fontsize=9); ax.set_xticks([0, 1, 2, 3], ["c", "s1", "s2", "s3"])
axs[0, 0].legend(fontsize=7); plt.tight_layout(); plt.show()'''),
        md("## 7. Distribution per region (region-wise, every damaged photo)"),
        code('''fig, axs = plt.subplots(1, len(REG), figsize=(19, 3.6), sharey=True)
bins = np.linspace(-1, 1.5, 51)
for ax, r in zip(axs, REG):
    for m in MODELS:
        ax.hist(D[D.model == m][f"d_r_{r}"].clip(-1, 1.5), bins=bins, histtype="step", lw=1.4, color=COL[m], label=NAMES[m])
    ax.axvline(0, c="k", lw=.6); ax.set_yscale("log"); ax.set_title(r)
axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()'''),
        md("## 8. What this says (computed)"),
        code('''for m in MODELS:
    t = T[T.model == m]; g = t[t.alignment == "g"].set_index("region"); r = t[t.alignment == "r"].set_index("region")
    wg, wr = g.pct.idxmax(), r.pct.idxmax()
    print(f"{NAMES[m]}: worst region vs scan (whole-face) {wg} {g.loc[wg, 'pct']:+.1f} %; shape only (region-wise) {wr} {r.loc[wr, 'pct']:+.1f} %; "
          f"whole face {100 * D[D.model == m].d_mean_mm.mean() / S[(S.model == m) & (S.condition == 'clean')].mean_mm.mean():+.1f} %")
display(Markdown("**Explorer, Regions mode:** [http://localhost:8765/](http://localhost:8765/) (start with `prepared_for_demo/Open 3D viewer.sh`)."))'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "benchmark_region_results.ipynb", cells()))
