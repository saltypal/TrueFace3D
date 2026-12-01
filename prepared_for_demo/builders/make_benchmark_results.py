"""Generate prepared_for_demo/archive/notebooks/benchmark_results.ipynb: the Stage 1 geometry benchmark, explained on one photo then
summarised over the whole test set.

    .venv-linux/bin/python prepared_for_demo/builders/make_benchmark_results.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/archive/notebooks/benchmark_results.ipynb

Light to run: meshes come from the explorer cache (built on Kaggle, K18), numbers from the score files. Figures are
saved inside the notebook; 3D views are interactive plotly figures inside the notebook (no server, no links to break).
The explorer for everything else: http://localhost:8765/ ("Open 3D viewer.sh"). Photos shown: subject 344 only.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Benchmark results · 3D face geometry under degradation

**Question.** When a real photo is damaged, how much worse do published single-image 3D face models get?

**Data.** 6 test people (never used for training) × 4 expressions × 3 views × 43 versions (clean + 14 damage types ×
3 strengths), each photo with a ground-truth 3D scan. **Models:** DECA, EMOCA v2, MICA, SMIRK (FLAME regressors), HRN
(BFM mesh with a detail layer), and RealDenseFace ViT-S (dropped, separate section).

**Two comparisons.**
* **vs the scan:** scan error (mm) = mean distance from the scan's face points to the aligned mesh
  (`05_scoring_explained`); *paired increase* = damaged photo minus the same clean photo.
* **vs the model's own clean mesh:** how far each point of the mesh moves when the photo is damaged (mm), no scan
  involved. A model can move a lot and still not get further from the truth.

**Part 1** follows one photo through every damage. **Part 2** summarises all photos as plots. **Part 3** applies our
code corrector (DECA, SMIRK) and shows SMIRK with and without it on one person through every damage. Region results are in
`benchmark_region_results`. Explorer: http://localhost:8765/"""),
        code('''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from scipy.stats import wilcoxon
import demo_tools as d, results_tools as rt
from src.robustness.profiles import PROFILES
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 10})
M4 = rt.MODELS; M5 = rt.ALL; NAMES = {m: d.NAMES[m] for m in M5 + ["vits"]}
COL = dict(zip(M5 + ["vits"], ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#937860", "#8172b3"]))
PNAME = {p: getattr(PROFILES[p], "name", p).replace("_", " ") for p in PROFILES}
profiles = list(PROFILES)
S = rt.load_scores(); F = rt.load_fits(); P = S[S.protocol == "posed"]
C = rt.paired(P, models=M5); D = C[C.condition != "clean"]
SC = pd.read_csv(rt.LOCAL / "self_compare.csv"); SC = SC[SC.status == "ok"]
print(f"common set: {C[C.condition == 'clean'].image_id.nunique()} clean photos, {len(D) // len(M5)} damaged photos per model (all five models have a mesh), "
      f"people {sorted(C.subject.unique())}")'''),

        md("""# Part 1 · One photo through every damage
Subject 344, mouth stretch, front camera. Below: the 43 input photos, then each model's mesh for each of them,
coloured by distance to the real scan (blue 0 mm → red ≥ 5 mm), with that photo's scan error."""),
        code('''IMAGE = "344_03_front"; S_, E_, V_ = IMAGE.split("_")
CONDS = ["clean"] + [f"{p}_s{s}" for p in profiles for s in (1, 2, 3)]
PHOTO = {c: d.case(int(S_), int(E_), V_, c).image() for c in CONDS}
fig, axs = plt.subplots(len(profiles) + 1, 4, figsize=(8, 2.1 * (len(profiles) + 1)))
for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
axs[0, 0].imshow(PHOTO["clean"]); axs[0, 0].set_title("clean", fontsize=8)
for ax in axs[0, 1:]: ax.set_axis_off()
for i, p in enumerate(profiles, 1):
    axs[i, 0].text(0.5, 0.5, f"{p}\\n{PNAME[p]}", ha="center", va="center", fontsize=9, transform=axs[i, 0].transAxes)
    for s in (1, 2, 3):
        axs[i, s].imshow(PHOTO[f"{p}_s{s}"]); axs[i, s].set_title(f"{p}_s{s}", fontsize=8)
plt.suptitle("input photos", y=1.0); plt.tight_layout(); plt.show()
print("meshes in the explorer cache for this photo:"); display(rt.cache_status(M5, IMAGE, CONDS))'''),
        code('''def label(it): return "no mesh" if it is None else (f"{it['mean_mm']:.2f} mm" if it.get("mean_mm") is not None else "")
ITEMS = {(m, c): rt.cached_item(m, IMAGE, c) for m in M5 for c in CONDS}
def lab(m, c):
    if ITEMS[(m, c)] is not None: return label(ITEMS[(m, c)])
    return "no mesh" if (rt.VIEW_CACHE / m / IMAGE / f"{c}.missing").is_file() else "not cached yet"
fig, axs = plt.subplots(len(profiles) + 1, 5, figsize=(11, 2.15 * (len(profiles) + 1)))
for j, m in enumerate(M5):
    rt.render(axs[0, j], ITEMS[(m, "clean")], f"{NAMES[m]}\\nclean: {lab(m, 'clean')}")
for i, p in enumerate(profiles, 1):
    for j, m in enumerate(M5):
        txt = " · ".join(lab(m, f"{p}_s{s}") for s in (1, 2, 3))
        rt.render(axs[i, j], ITEMS[(m, f"{p}_s3")], f"{p}_s3 ({txt})")
plt.suptitle("each model's mesh: clean (top) and the strongest version of each damage; s1 · s2 · s3 errors in brackets", y=1.0)
plt.tight_layout(); plt.show()'''),
        md("### This photo in numbers (scan error, mm; and movement vs each model's own clean mesh)"),
        code('''rows = P[(P.image_id == IMAGE) & (P.score_status == "success")].pivot_table(index="condition", columns="model", values="mean_mm")
mv = SC[SC.image_id == IMAGE].pivot_table(index="condition", columns="model", values="s_face")
fig, axs = plt.subplots(1, 2, figsize=(15, 4.2), sharex=True)
x = np.arange(len(CONDS))
for m in M5:
    if m in rows: axs[0].plot(x, rows[m].reindex(CONDS).to_numpy(), "o-", ms=3, color=COL[m], label=NAMES[m])
    if m in mv: axs[1].plot(x, mv[m].reindex(CONDS).to_numpy(), "o-", ms=3, color=COL[m], label=NAMES[m])
axs[0].set_ylabel("scan error (mm)"); axs[1].set_ylabel("movement vs own clean mesh (mm)")
for ax in axs: ax.set_xticks(x, CONDS, rotation=90, fontsize=7); ax.grid(alpha=.3)
axs[0].legend(fontsize=8); axs[0].set_title(f"{IMAGE}: scan error per version"); axs[1].set_title(f"{IMAGE}: how far the mesh moved")
plt.tight_layout(); plt.show()'''),
        md("""### Interactive 3D, inside the notebook
Drag to rotate, scroll to zoom. The scan (true skin colour) and each model, for the clean photo and three strong
damages. Nothing here needs a server."""),
        code('''GT = d.gt_item(int(S_), int(E_), V_, colour="texture")
for c in ["clean", "C07_s3", "C01_s3", "R1_s2"]:
    items = [GT] + [ITEMS[(m, c)] for m in M5]
    titles = ["scan"] + [f"{NAMES[m]} {lab(m, c)}" for m in M5]
    rt.plotly_meshes(items, titles).update_layout(title=f"{c} {PNAME.get(c.split('_')[0], '')}").show()'''),

        md("# Part 2 · The whole test set, as plots"),
        md("## 2.1 Accuracy and robustness per model (vs the scan)"),
        code('''rows = {}
for m in M5:
    x = D[D.model == m].delta_mm.to_numpy(); lo, hi = rt.bootstrap_ci(x)
    clean = C[(C.model == m) & (C.condition == "clean")].mean_mm.mean()
    rows[m] = {"clean": clean, "increase": x.mean(), "lo": lo, "hi": hi, "pct": 100 * x.mean() / clean,
               "p": wilcoxon(x).pvalue, "nomesh": 100 * (F[F.model == m].fit_status != "success").mean(), "worse05": 100 * (x > 0.5).mean()}
H = pd.DataFrame(rows).T
fig, axs = plt.subplots(1, 4, figsize=(18, 3.8))
axs[0].bar([NAMES[m] for m in M5], H.clean, color=[COL[m] for m in M5]); axs[0].set_title("clean scan error (mm), lower is better")
axs[1].bar([NAMES[m] for m in M5], H.increase, yerr=[H.increase - H.lo, H.hi - H.increase], capsize=4, color=[COL[m] for m in M5])
axs[1].set_title("paired increase under damage (mm, 95% CI)")
axs[2].bar([NAMES[m] for m in M5], H.pct, color=[COL[m] for m in M5]); axs[2].set_title("increase in % of clean error")
axs[3].bar([NAMES[m] for m in M5], H.nomesh, color=[COL[m] for m in M5]); axs[3].set_title("no mesh: face not found (%)")
for ax in axs: ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.show()
display(H.rename(index=NAMES).style.format({"clean": "{:.3f}", "increase": "{:+.3f}", "lo": "{:+.3f}", "hi": "{:+.3f}",
        "pct": "{:.1f}", "p": "{:.1e}", "nomesh": "{:.1f}", "worse05": "{:.1f}"}))'''),
        md("## 2.2 Distribution of the paired increase (every damaged photo)"),
        code('''fig, axs = plt.subplots(1, 2, figsize=(15, 4))
bins = np.linspace(-1, 2, 61)
for m in M5:
    axs[0].hist(D[D.model == m].delta_mm.clip(-1, 2), bins=bins, histtype="step", lw=1.6, color=COL[m], label=NAMES[m])
axs[0].axvline(0, c="k", lw=.7); axs[0].set_yscale("log"); axs[0].set_xlabel("paired increase (mm)"); axs[0].legend(); axs[0].set_title("histogram (log count)")
axs[1].violinplot([D[D.model == m].delta_mm.clip(-1, 2) for m in M5], showmedians=True)
axs[1].set_xticks(range(1, len(M5) + 1), [NAMES[m] for m in M5]); axs[1].axhline(0, c="k", lw=.7); axs[1].set_title("violin")
plt.tight_layout(); plt.show()
for m in M5:
    x = D[D.model == m].delta_mm.sort_values(ascending=False); share = x.head(int(.1 * len(x))).sum() / max(x[x > 0].sum(), 1e-9)
    print(f"{NAMES[m]:10s} the worst 10 % of damaged photos carry {100 * share:.0f} % of the total increase")'''),
        md("## 2.3 Which damage hurts which model (paired increase, mm)"),
        code('''Mx = D.pivot_table(index="condition", columns="model", values="delta_mm")[M5].sort_index()
fig, ax = plt.subplots(figsize=(8, 13))
im = ax.imshow(Mx.to_numpy(), cmap="coolwarm", vmin=-.6, vmax=.6, aspect="auto")
ax.set_xticks(range(len(M5)), [NAMES[m] for m in M5]); ax.set_yticks(range(len(Mx)), [f"{c}  {PNAME.get(c.split('_')[0], '')}" for c in Mx.index], fontsize=7)
for i in range(Mx.shape[0]):
    for j in range(len(M5)):
        if np.isfinite(Mx.iat[i, j]): ax.text(j, i, f"{Mx.iat[i, j]:+.2f}", ha="center", va="center", fontsize=6.5)
plt.colorbar(im, ax=ax, shrink=.5, label="paired increase (mm)"); plt.tight_layout(); plt.show()'''),
        md("## 2.4 How each damage grows with strength"),
        code('''fig, axs = plt.subplots(3, 5, figsize=(17, 9), sharey=True)
for ax, p in zip(axs.ravel(), profiles):
    for m in M5:
        g = C[(C.model == m) & ((C.profile == p) | (C.condition == "clean"))].groupby("severity").delta_mm.mean()
        ax.plot(g.index, g.to_numpy(), "o-", color=COL[m], label=NAMES[m])
    ax.axhline(0, c="k", lw=.5); ax.set_title(f"{p} {PNAME[p]}", fontsize=9); ax.set_xticks([0, 1, 2, 3], ["clean", "s1", "s2", "s3"])
for ax in axs.ravel()[len(profiles):]: ax.set_axis_off()
axs[0, 0].legend(fontsize=7); plt.tight_layout(); plt.show()'''),
        md("## 2.5 Movement vs each model's own clean mesh (no scan involved; FLAME models only, HRN uses another mesh layout)"),
        code('''regs = ["forehead", "nose", "mouth", "cheeks", "eyes", "face"]
mvr = SC[SC.model.isin(M4)].groupby("model")[[f"s_{r}" for r in regs]].mean().reindex(M4)
fig, axs = plt.subplots(1, 2, figsize=(16, 4))
w = .2
for k, m in enumerate(M4):
    axs[0].bar(np.arange(len(regs)) + (k - 1.5) * w, mvr.loc[m].to_numpy(), w, color=COL[m], label=NAMES[m])
axs[0].set_xticks(range(len(regs)), regs); axs[0].set_ylabel("mm"); axs[0].legend(); axs[0].set_title("average movement per FLAME region, all damages")
for m in M4:
    g = SC[SC.model == m].assign(sev=lambda t: t.condition.str[-1].astype(int)).groupby("sev").s_face.mean()
    axs[1].plot([0] + list(g.index), [0] + list(g.to_numpy()), "o-", color=COL[m], label=NAMES[m])
axs[1].set_xticks([0, 1, 2, 3], ["clean", "s1", "s2", "s3"]); axs[1].set_title("whole-face movement by strength"); axs[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
print("Moving is not the same as getting worse: compare these mm with the paired increase vs the scan in 2.1.")'''),
        md("## 2.6 When the face is not found"),
        code('''fr = F.assign(fail=F.fit_status != "success").pivot_table(index="condition", columns="model", values="fail")[M5] * 100
fr = fr[fr.max(axis=1) > 0]
fig, ax = plt.subplots(figsize=(12, 3.8))
fr.rename(columns=NAMES).plot.bar(ax=ax, color=[COL[m] for m in M5], width=.8); ax.set_ylabel("% of photos with no mesh")
ax.set_title("no mesh by damage (conditions where any model failed)"); plt.tight_layout(); plt.show()'''),

        md("""## 2.7 RealDenseFace ViT-S (preprint)
Its per-photo FLAME fit searches camera angles of 20-60 deg; FaceScape's lens is ~9 deg. 39 % of its meshes are flat
(invalid) and the valid ones are distorted, so it is reported apart and not used for conclusions."""),
        code('''VS = rt.load_vits(); VP = VS[VS.protocol == "posed"]
state = np.select([VP.score_status == "success", VP.flat.fillna(False).astype(bool), VP.bad_box.fillna(False).astype(bool)],
                  ["valid", "flat mesh", "wrong box"], "no mesh / not scored")
display(pd.crosstab(VP.view, state, margins=True))
VC = rt.paired(VP, models=["vits"]); VD = VC[VC.condition != "clean"]
if len(VD):
    lo, hi = rt.bootstrap_ci(VD.delta_mm)
    print(f"ViT-S valid paired photos: clean {VC[VC.condition == 'clean'].mean_mm.mean():.3f} mm, increase {VD.delta_mm.mean():+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}] over {len(VD)} photos")
print(f"movement vs own clean mesh: {SC[SC.model == 'vits'].s_face.mean():.1f} mm on average (unstable fits)")'''),

        md("""# Part 3 · Our code corrector (no priors, no images)
A small network reads the model's FLAME codes (shape, expression, jaw) from the damaged photo plus 6 blind
photo-quality measures, and outputs a correction to those codes. It is trained on the 32 training people only (their
clean and damaged photos), with the loss = distance between the decoded mesh and the mesh the same model gives for the
clean photo, weighted by face region (`src/correction/deca_code_corrector.py`). Below, the corrected meshes are scored
against the scans exactly like the originals, on the 6 test people it never saw."""),
        md("## 3.1 Whole test set: before and after the corrector (vs the scan)"),
        code('''COR = {m: rt.load_corrected(m) for m in ("deca", "smirk")}
rows, by = {}, {}
for m, cor in COR.items():
    o = P[(P.model == m) & (P.score_status == "success")][["image_id", "condition", "profile", "mean_mm"]]
    x = o.merge(cor[["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("", "_cor"))
    cl = x[x.condition == "clean"].set_index("image_id").mean_mm
    dm = x[x.condition != "clean"].assign(base=lambda t: t.image_id.map(cl)).dropna(subset=["base"])
    inc, inc_c = (dm.mean_mm - dm.base).mean(), (dm.mean_mm_cor - dm.base).mean()
    rows[NAMES[m]] = {"photos": len(x), "clean": cl.mean(), "clean corrected": x[x.condition == "clean"].mean_mm_cor.mean(),
                      "damaged": dm.mean_mm.mean(), "damaged corrected": dm.mean_mm_cor.mean(),
                      "increase from damage": inc, "increase corrected": inc_c, "increase removed %": 100 * (1 - inc_c / inc),
                      "photos improved %": 100 * (dm.mean_mm_cor < dm.mean_mm).mean()}
    g = dm.groupby("profile")[["mean_mm", "mean_mm_cor"]].mean(); by[NAMES[m]] = 100 * (g.mean_mm_cor / g.mean_mm - 1)
display(pd.DataFrame(rows).T.style.format("{:.3f}").format({"photos": "{:.0f}", "increase removed %": "{:.0f}", "photos improved %": "{:.0f}"}))
B = pd.DataFrame(by)
fig, ax = plt.subplots(figsize=(14, 3.8))
B.plot.bar(ax=ax, color=[COL["deca"], COL["smirk"]], width=.8); ax.axhline(0, c="k", lw=.6)
ax.set_xticklabels([f"{p}\\n{PNAME.get(p, '')}" for p in B.index], fontsize=7, rotation=0)
ax.set_ylabel("change in scan error (%)"); ax.set_title("corrector: change in scan error per damage type (negative = closer to the scan)")
plt.tight_layout(); plt.show()'''),
        md("""## 3.1b Does it help to tell the corrector the damage type?
A second SMIRK corrector gets the damage type and severity as extra inputs (one-hot; `--damage-known`), same training
otherwise. Damage-induced increase over SMIRK's clean error, on the same test photos."""),
        code('''DK = rt.load_corrected("smirk", damage_known=True)
o = P[(P.model == "smirk") & (P.score_status == "success")][["image_id", "condition", "profile", "mean_mm"]]
x = (o.merge(COR["smirk"][["image_id", "condition", "mean_mm"]].rename(columns={"mean_mm": "blind"}), on=["image_id", "condition"])
      .merge(DK[["image_id", "condition", "mean_mm"]].rename(columns={"mean_mm": "known"}), on=["image_id", "condition"]))
cl = x[x.condition == "clean"].set_index("image_id").mean_mm
dm = x[x.condition != "clean"].assign(base=lambda t: t.image_id.map(cl)).dropna(subset=["base"])
inc = dm[["mean_mm", "blind", "known"]].sub(dm.base, axis=0).assign(profile=dm.profile)
g = inc.groupby("profile").mean()
R = pd.DataFrame({"increase, SMIRK (mm)": g.mean_mm, "removed, blind %": 100 * (1 - g.blind / g.mean_mm),
                  "removed, damage known %": 100 * (1 - g.known / g.mean_mm)})
R.loc["all damages"] = [inc.mean_mm.mean(), 100 * (1 - inc.blind.mean() / inc.mean_mm.mean()), 100 * (1 - inc.known.mean() / inc.mean_mm.mean())]
R.index = [f"{p}  {PNAME.get(p, '')}" for p in R.index]
display(R.style.format("{:.0f}").format({"increase, SMIRK (mm)": "{:+.3f}"}))
a = R.loc[R.index[-1]]
print(f"blind removes {a.iloc[1]:.0f} % of the damage-induced error, damage-known {a.iloc[2]:.0f} %: knowing the damage type adds "
      f"nothing on average (it helps on some types and hurts on others). Rows with a tiny increase give unstable percentages.")'''),
        md("""## 3.2 SMIRK with and without the corrector: subject 344, every damage
The same photo as Part 1 through all 43 versions, then the average over all 12 photos of subject 344
(4 expressions × 3 views)."""),
        code('''SM = P[(P.model == "smirk") & (P.score_status == "success") & (P.subject == 344)][["image_id", "condition", "mean_mm"]]
SM = SM.merge(COR["smirk"][["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("", "_cor"))
one = SM[SM.image_id == IMAGE].set_index("condition").reindex(CONDS)
avg = SM.groupby("condition")[["mean_mm", "mean_mm_cor"]].mean().reindex(CONDS)
fig, axs = plt.subplots(2, 1, figsize=(16, 7.5), sharex=True)
x = np.arange(len(CONDS))
for ax, t, ttl in ((axs[0], one, f"{IMAGE}"), (axs[1], avg, "subject 344, mean of 12 photos")):
    ax.plot(x, t.mean_mm.to_numpy(), "o-", ms=3, color=COL["smirk"], label="SMIRK")
    ax.plot(x, t.mean_mm_cor.to_numpy(), "o-", ms=3, color="#2a9d8f", label="SMIRK + corrector")
    ax.axhline(t.mean_mm["clean"], c="k", lw=.6, ls="--", label="clean photo")
    ax.set_ylabel("scan error (mm)"); ax.set_title(ttl); ax.grid(alpha=.3); ax.legend(fontsize=8)
axs[1].set_xticks(x, CONDS, rotation=90, fontsize=7); plt.tight_layout(); plt.show()
T = pd.DataFrame({"SMIRK (this photo)": one.mean_mm, "corrected (this photo)": one.mean_mm_cor,
                  "SMIRK (344 mean)": avg.mean_mm, "corrected (344 mean)": avg.mean_mm_cor})
T["change % (344 mean)"] = 100 * (T["corrected (344 mean)"] / T["SMIRK (344 mean)"] - 1)
T.index = [f"{c}  {PNAME.get(c.split('_')[0], '')}" if c != "clean" else c for c in T.index]
display(T.style.format("{:.3f}").format({"change % (344 mean)": "{:+.1f}"}).background_gradient(subset=["change % (344 mean)"], cmap="RdYlGn_r", vmin=-15, vmax=15))
dmg = avg.drop("clean")
print(f"subject 344, 42 damaged versions: SMIRK {dmg.mean_mm.mean():.3f} mm -> corrected {dmg.mean_mm_cor.mean():.3f} mm; "
      f"clean {avg.mean_mm['clean']:.3f} -> {avg.mean_mm_cor['clean']:.3f} mm; "
      f"better in {(dmg.mean_mm_cor < dmg.mean_mm).sum()} of 42 versions")'''),
        md("""### The meshes, side by side
For the clean photo and the five damages that hurt SMIRK most on this photo: SMIRK's mesh (from the explorer cache)
and the corrected mesh (built here from the corrected fit, coloured the same way: distance to the scan, blue 0 → red ≥ 5 mm)."""),
        code('''import os
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
from src.facescape.dataset import FaceScapeC
from src.facescape.viewer_items import model_mesh
DS = FaceScapeC.find()
def corrected_item(c):
    try:
        v, f, col, mm = model_mesh(DS, "smirk", rt.CORRECTED["smirk"] / "fits" / "smirk" / c / IMAGE, IMAGE, c)
        return {"vertices": v, "faces": f, "colors": col, "mean_mm": mm}
    except Exception:
        return None
WORST = ["clean"] + list((one.mean_mm.drop("clean") - one.mean_mm["clean"]).sort_values(ascending=False).head(5).index)
CI = {c: corrected_item(c) for c in WORST}
fig, axs = plt.subplots(2, len(WORST), figsize=(3.2 * len(WORST), 7))
for j, c in enumerate(WORST):
    rt.render(axs[0, j], ITEMS[("smirk", c)], f"SMIRK · {c}\\n{lab('smirk', c)}")
    rt.render(axs[1, j], CI[c], f"+ corrector · {c}\\n{label(CI[c])}")
plt.suptitle(f"{IMAGE}: SMIRK (top) vs SMIRK + corrector (bottom)", y=1.0); plt.tight_layout(); plt.show()
for c in WORST[1:3]:
    rt.plotly_meshes([GT, ITEMS[("smirk", c)], CI[c]], ["scan", f"SMIRK {lab('smirk', c)}",
                     f"SMIRK + corrector {label(CI[c])}"]).update_layout(title=f"{c} {PNAME.get(c.split('_')[0], '')}").show()'''),

        md("## 4. What this says (computed)"),
        code('''best = H.clean.idxmin(); robust = H.increase.idxmin(); fragile = H.pct.idxmax()
print(f"Most accurate on clean photos: {NAMES[best]} ({H.loc[best, 'clean']:.2f} mm). Most robust: {NAMES[robust]} "
      f"({H.loc[robust, 'increase']:+.3f} mm). Least robust: {NAMES[fragile]} ({H.loc[fragile, 'pct']:.1f} %, "
      f"{H.loc[fragile, 'worse05']:.1f} % of photos worse by more than 0.5 mm, {H.loc[fragile, 'nomesh']:.1f} % no mesh).")
w = Mx.assign(mean=Mx.mean(axis=1)).sort_values("mean", ascending=False).head(5)
print("Harshest damage:", ", ".join(f"{c} {PNAME.get(c.split('_')[0], '')} {v:+.2f} mm" for c, v in w["mean"].items()))
moves = [f"{NAMES[m]} {mvr.loc[m, 's_face']:.2f} mm" for m in M4]
print("Movement vs own clean mesh:", ", ".join(moves))
for m, r in rows.items():
    print(f"Corrector, {m}: removes {r['increase removed %']:.0f} % of the error damage adds; clean photos {r['clean']:.3f} -> {r['clean corrected']:.3f} mm.")
display(Markdown("**Explorer:** [http://localhost:8765/](http://localhost:8765/) (start it with `prepared_for_demo/Open 3D viewer.sh`)."))'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "benchmark_results.ipynb", cells()))
