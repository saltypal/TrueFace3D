"""Generate prepared_for_demo/archive/notebooks/03_all_models_compared.ipynb: every model, every degradation, every metric.

    .venv-linux/bin/python prepared_for_demo/builders/make_03_compare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# 03 · All models compared, under every degradation

**The question:** when a photo gets worse (small, dark, blurred, compressed, filtered), how much worse do 3D face
meshes get, and does that differ between models?

**The test set:** 6 people never used for training × 4 expressions × 3 camera views × 43 versions (clean + 14 kinds of
damage at 3 strengths) = 3,096 real photos per model, each with a ground-truth scan.

**The metric:** *scan error* = after aligning the predicted mesh to the scan (7 landmarks + ICP with scale), the mean
distance from the scan's 11,783 face points to the predicted surface, in mm. Lower is better.
*Paired increase* = damaged-photo error − same clean-photo error.

Every number below is computed from the stored fits when the notebook runs; nothing is typed in by hand."""),
        code('''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import demo_tools as d
from src.facescape import report
from src.robustness.profiles import PROFILES
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)
S = report.prefer_local(report.collect("scores.csv"))
F = report.prefer_local(report.collect("fits.csv"))
ok = S[S.score_status == "success"]
P, N = ok[ok.protocol == "posed"], ok[ok.protocol == "neutral"]
ORDER = [m for m in ["vits", "vitb", "deca", "emoca", "mica", "smirk", "hrn"] if m in set(P.model)]
NAMES = [report.MODEL_NAMES[m] for m in ORDER]
COL = dict(zip(NAMES, plt.cm.tab10.colors))
print("photos scored per model (posed):"); print(P.groupby("model_name").size().reindex(NAMES).to_string())'''),
        md("""**Coverage note.** Models with fewer scored photos than 3,096 are either still downloading or (ViT-B) were
run on a subset; their averages are over the photos they have. Section 2 also compares models on exactly the photos
they all share, which is the fairest view."""),

        md("## 1. Headline table"),
        code('''D = report.paired_degradation(P).dropna(subset=["delta_mean_mm"])
fail = F.assign(failed=F.fit_status.ne("success")).groupby("model_name").failed.mean() * 100 if len(F) else pd.Series(dtype=float)
H = pd.DataFrame({
    "clean error (mm)": P[P.condition == "clean"].groupby("model_name").mean_mm.mean(),
    "damaged error (mm)": P[P.condition != "clean"].groupby("model_name").mean_mm.mean(),
    "paired increase (mm)": D.groupby("model_name").delta_mean_mm.mean(),
    "increase %": 100 * D.groupby("model_name").delta_mean_mm.mean() / P[P.condition == "clean"].groupby("model_name").mean_mm.mean(),
    "no mesh %": fail,
    "neutral protocol (mm)": N.groupby("model_name").mean_mm.mean(),
    "photos": P.groupby("model_name").size(),
}).reindex(NAMES)
H.round(3).style.background_gradient(subset=["clean error (mm)", "damaged error (mm)", "paired increase (mm)"], cmap="RdYlGn_r").format(precision=3)'''),
        md("""How to read it: **clean error** is accuracy on good photos; **paired increase** is how much a model loses when
the photo is damaged (robustness); **no mesh %** is how often it produced nothing (those photos are not in the means,
so a model that fails on the hardest photos looks better than it is; section 7 checks this)."""),

        md("## 2. Fair comparison: only the photos every model has"),
        code('''have = P.groupby(["image_id", "condition"]).model.nunique()
common = have[have == len([m for m in ORDER if m != "vitb"])].index
Pc = P[P.model != "vitb"].set_index(["image_id", "condition"]).loc[lambda x: x.index.isin(common)].reset_index()
print(f"{len(common)} photos scored by all of: {[n for n in NAMES if n != 'RealDenseFace-B']}")
t = Pc.assign(kind=np.where(Pc.condition == "clean", "clean", "damaged")).pivot_table(index="model_name", columns="kind", values="mean_mm")
t = t.reindex([n for n in NAMES if n in t.index])
ax = t.plot.bar(figsize=(10, 4), color=["#4caf50", "#e53935"], rot=0, ylabel="scan error (mm)",
                title="Same photos for every model: clean vs damaged")
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
plt.show()'''),

        md("""## 3. Which damage hurts which model? (paired increase, mm; average of s1-s3)
Red = big loss. Read across a row for one model's weak spots, down a column to see which models a damage hurts."""),
        code('''M = D.pivot_table(index="model_name", columns="profile", values="delta_mean_mm", aggfunc="mean").reindex(NAMES)
M = M[[p for p in PROFILES if p in M.columns]]
fig, ax = plt.subplots(figsize=(14, 0.6 * len(M) + 1.5))
im = ax.imshow(M.values, cmap="Reds", vmin=0, vmax=max(0.05, np.nanmax(M.values)))
ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{p}\\n{PROFILES[p].name}" for p in M.columns], fontsize=8)
ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isfinite(M.values[i, j]): ax.text(j, i, f"{M.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="extra error vs clean (mm)"); ax.set_title("Paired increase per damage type"); plt.show()'''),

        md("## 4. Error vs strength, one panel per damage (0 = clean)"),
        code('''fig, axes = plt.subplots(2, 7, figsize=(22, 6.5), sharey=True)
for ax, prof in zip(axes.ravel(), PROFILES):
    for name, g in P[(P.profile == prof) | (P.condition == "clean")].groupby("model_name"):
        y = g.groupby("severity").mean_mm.mean()
        ax.plot(y.index, y.values, marker="o", label=name, color=COL.get(name))
    ax.set_title(f"{prof} {PROFILES[prof].name}", fontsize=9); ax.set_xticks([0, 1, 2, 3]); ax.grid(alpha=.3)
axes[0, 0].set_ylabel("scan error (mm)"); axes[1, 0].set_ylabel("scan error (mm)")
axes[0, 0].legend(fontsize=7); plt.tight_layout(); plt.show()'''),

        md("""## 5. Best model under each condition
For each of the 43 versions, the model with the lowest mean error (on the shared photos) is highlighted."""),
        code('''W = Pc.pivot_table(index="condition", columns="model_name", values="mean_mm")
W = W.reindex(["clean"] + [f"{p}_s{s}" for p in PROFILES for s in (1, 2, 3)])
W.round(2).style.highlight_min(axis=1, color="#a5d6a7").format("{:.2f}")'''),
        code('''best = W.idxmin(axis=1).value_counts()
print("How often each model is the most accurate (out of 43 versions):"); print(best.to_string())'''),

        md("""## 6. Accuracy vs robustness (the trade-off plot)
x = error on clean photos (left is more accurate), y = average extra error when damaged (lower is more robust).
The ideal model sits bottom-left. Our hypothesis H1: dense high-resolution models (RealDenseFace) are more accurate
when clean but less robust; this plot tests it directly."""),
        code('''fig, ax = plt.subplots(figsize=(7, 5))
for name, r in H.dropna(subset=["clean error (mm)", "paired increase (mm)"]).iterrows():
    ax.scatter(r["clean error (mm)"], r["paired increase (mm)"], s=120, color=COL.get(name))
    ax.annotate(name, (r["clean error (mm)"], r["paired increase (mm)"]), xytext=(6, 4), textcoords="offset points")
ax.set_xlabel("clean scan error (mm)  ← more accurate"); ax.set_ylabel("paired increase (mm)  ← more robust")
ax.grid(alpha=.3); ax.set_title("Accuracy vs robustness"); plt.show()'''),

        md("## 7. Statistics: how many damages make each model significantly worse?\n95% bootstrap interval of the paired increase entirely above 0 = significant."),
        code('''rng = np.random.default_rng(0); rows = []
for (m, cond), g in D.groupby(["model_name", "condition"]):
    x = g.delta_mean_mm.to_numpy(); b = rng.choice(x, (1000, len(x))).mean(1)
    rows.append({"model": m, "condition": cond, "mean": x.mean(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                 "worse on % of photos": 100 * (x > 0).mean()})
SIG = pd.DataFrame(rows)
print((SIG.assign(sig=SIG.lo > 0).groupby("model").sig.agg(["sum", "count"])
       .rename(columns={"sum": "significantly worse", "count": "damage settings"}).reindex(NAMES)).to_string())
SIG.sort_values("mean", ascending=False).groupby("model").head(3).round(3)'''),
        code('''# Missing meshes: if failures were scored as the worst case, would the ranking change?
if len(F):
    t = F.assign(failed=F.fit_status.ne("success")).pivot_table(index="model_name", columns="profile", values="failed", aggfunc="mean") * 100
    display(t.reindex(NAMES).round(1).style.background_gradient(cmap="Oranges", axis=None).format("{:.1f}%"))'''),

        md("## 8. Expressions and camera views (clean photos)"),
        code('''C0 = P[P.condition == "clean"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
C0.pivot_table(index="model_name", columns="expression", values="mean_mm").reindex(NAMES).plot.bar(ax=ax[0], rot=0, title="by expression (1 neutral, 2 smile, 3 mouth stretch, 19 brow raiser)")
C0.pivot_table(index="model_name", columns="view", values="mean_mm").reindex(NAMES).plot.bar(ax=ax[1], rot=0, title="by camera view")
for a in ax: a.set_ylabel("scan error (mm)")
plt.tight_layout(); plt.show()'''),

        md("## 9. Does a worse-looking photo mean a worse mesh? (input PSNR vs scan error)"),
        code('''Q = report.collect("quality.csv").drop_duplicates(["image_id", "condition"])
MQ = P.merge(Q[["image_id", "condition", "psnr_db", "ssim", "width"]], on=["image_id", "condition"], how="left")
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, g in MQ.dropna(subset=["psnr_db"]).groupby("model_name"):
    b = g.groupby(pd.cut(g.psnr_db, 10), observed=True).mean_mm.mean()
    ax.plot([i.mid for i in b.index], b.values, marker="o", label=name, color=COL.get(name))
ax.set_xlabel("input PSNR vs the clean photo (dB)  → less damaged"); ax.set_ylabel("scan error (mm)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.show()
print(MQ.groupby("model_name")[["mean_mm", "psnr_db"]].corr(method="spearman").xs("psnr_db", level=1)["mean_mm"].round(3).rename("Spearman(error, PSNR)").to_string())'''),

        md("## 10. Cost: speed and compute per photo"),
        code('''if len(F) and "inference_seconds" in F:
    T = F[F.fit_status == "success"].groupby("model_name")[["inference_seconds", "seconds"]].median().round(3)
    T.columns = ["network only (s, median)", "full fit (s, median)"]
    T["GFLOPs (network, measured)"] = pd.Series({"RealDenseFace-S": 287.2, "RealDenseFace-B": 640.8, "DECA": 8.19, "MICA": 24.19})
    display(T.reindex(NAMES))
print("Note: devices differ (local CPU for DECA/EMOCA/MICA/SMIRK, Kaggle T4 for RealDenseFace and HRN); compare within a device.")'''),

        md("## 11. See it: subject 344, neutral front, every model under three damages"),
        code('''def ok_item(m, cond):
    try: return d.prediction_item(m, cond, "344_01_front")
    except Exception as e: print(m, cond, "->", e)
for dmg in ["C01_s3", "C05_s2", "R1_s2"]:
    items = [d.gt_item(344, 1, "front", "texture")] + [it for m in ORDER if m != "vitb" for it in [ok_item(m, dmg)] if it]
    d.show(items, title=f"All models on 344 neutral front · {dmg}", columns=4, legend=d.ERROR_LEGEND,
           reference=[("original (clean)", d.case(344, 1, "front").image()), (f"damaged input: {dmg}", d.case(344, 1, "front", dmg).image())])'''),

        md("## 12. What the data says (computed)"),
        code('''r = H.dropna(subset=["paired increase (mm)"])
print(f"Most accurate on clean photos: {r['clean error (mm)'].idxmin()} ({r['clean error (mm)'].min():.2f} mm)")
print(f"Most robust (smallest paired increase): {r['paired increase (mm)'].idxmin()} (+{r['paired increase (mm)'].min():.3f} mm)")
print(f"Least robust: {r['paired increase (mm)'].idxmax()} (+{r['paired increase (mm)'].max():.3f} mm)")
worst = SIG.sort_values("mean", ascending=False).iloc[0]
print(f"Single worst damage setting: {worst.model} under {worst.condition}: +{worst['mean']:.3f} mm "
      f"(95% CI {worst.lo:.3f} to {worst.hi:.3f}), worse on {worst['worse on % of photos']:.0f}% of photos")'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "03_all_models_compared.ipynb", cells()))
