"""Generate prepared_for_demo/benchmark_results.ipynb: Stage 1 geometry benchmark (DECA, EMOCA, MICA, SMIRK, ViT-S).

    .venv-linux/bin/python prepared_for_demo/make_benchmark_results.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 prepared_for_demo/benchmark_results.ipynb

Every number is computed from the stored scores when the notebook runs. People 325/339/340 for DECA/EMOCA/MICA are
included automatically once their Kaggle scores (K16) are in kaggle_outputs/k16_scores. Renders and 3D scenes use
subject 344 only (publishable). Executed copies stay local (git-ignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Benchmark results · 3D face geometry under degradation

**Question.** When a real photo is damaged (small, blurred, noisy, dark, over-exposed, compressed, filtered...), how
much worse do the 3D face meshes of published single-image models get?

**Data.** FaceScape-C test people (never used for training) x 4 expressions x 3 views x 43 versions
(clean + 14 damage types x 3 strengths), each photo with a ground-truth 3D scan.
**Metric.** Scan error (mm): mean distance from the scan's 11,783 face points to the aligned predicted surface
(see `05_scoring_explained`). **Paired increase** = damaged-photo error minus the same clean photo's error, same model.

**Fairness.** All tables use the **common set**: photos where all four models produced a mesh *and* the clean version
of that photo was scored for all four. Photos where a model found no face are counted separately (failure rate).
RealDenseFace ViT-S has its own section (7): 39 % of its meshes are flat because its camera search (20-60 deg) does not
reach FaceScape's ~9 deg lens, so it is compared on the photos where its mesh is valid."""),
        code('''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import HTML, display
from scipy.stats import wilcoxon
import demo_tools as d, results_tools as rt
from src.robustness.profiles import PROFILES
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)
NAMES = {m: d.NAMES[m] for m in rt.MODELS}
PNAME = {p: getattr(PROFILES[p], "name", p).replace("_", " ") for p in PROFILES}
S = rt.load_scores(); F = rt.load_fits()
P = S[S.protocol == "posed"]
C = rt.paired(P)
D = C[C.condition != "clean"]
cov = P[P.score_status == "success"].groupby(["model", "subject"]).size().unstack(fill_value=0)
print("scored photos per model and person (posed):"); display(cov)
print(f"common set: {C[C.condition == 'clean'].image_id.nunique()} clean photos, {len(D) // 4} damaged photos per model, "
      f"people {sorted(C.subject.unique())}")'''),

        md("""## 1. Headline: accuracy and robustness per model

* **clean error**: accuracy on good photos; **damaged error**: average over all 42 damaged versions;
* **paired increase**: how much worse the *same* photo gets, with a 95 % bootstrap interval and a Wilcoxon signed-rank
  test (is the increase different from zero?);
* **no mesh %**: share of all photos where the model did not find the face."""),
        code('''rows = {}
for m in rt.MODELS:
    x = D[D.model == m].delta_mm.to_numpy(); lo, hi = rt.bootstrap_ci(x)
    clean = C[(C.model == m) & (C.condition == "clean")].mean_mm.mean()
    f = F[F.model == m]
    rows[NAMES[m]] = {"clean error (mm)": clean, "damaged error (mm)": D[D.model == m].mean_mm.mean(),
                      "paired increase (mm)": x.mean(), "95% CI low": lo, "95% CI high": hi,
                      "increase %": 100 * x.mean() / clean, "Wilcoxon p": wilcoxon(x).pvalue,
                      "photos worse by >0.5 mm %": 100 * (x > 0.5).mean(),
                      "no mesh % (all photos)": 100 * (f.fit_status != "success").mean(), "damaged photos": len(x)}
H = pd.DataFrame(rows).T
display(H.style.format({c: "{:.3f}" for c in H.columns if "mm" in c or "CI" in c} |
                       {"increase %": "{:.1f}", "Wilcoxon p": "{:.1e}", "photos worse by >0.5 mm %": "{:.1f}",
                        "no mesh % (all photos)": "{:.1f}", "damaged photos": "{:.0f}"}))
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in rt.MODELS:
    r = H.loc[NAMES[m]]
    ax.errorbar(r["clean error (mm)"], r["paired increase (mm)"], yerr=[[r["paired increase (mm)"] - r["95% CI low"]],
                [r["95% CI high"] - r["paired increase (mm)"]]], fmt="o", ms=9, capsize=4, label=NAMES[m])
ax.set_xlabel("clean error (mm)  <- more accurate"); ax.set_ylabel("paired increase under damage (mm)  <- more robust")
ax.set_title("accuracy vs robustness"); ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()'''),

        md("""## 2. Which damage hurts which model? (paired increase in mm, every condition)
Rows are the 42 damaged versions (type x strength); red = worse than the clean photo, blue = better."""),
        code('''M = D.pivot_table(index="condition", columns="model", values="delta_mm", aggfunc="mean")[rt.MODELS]
M = M.sort_index()
fig, ax = plt.subplots(figsize=(7, 13))
im = ax.imshow(M.to_numpy(), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(4), [NAMES[m] for m in rt.MODELS]); ax.set_yticks(range(len(M)), [f"{c}  {PNAME.get(c.split('_')[0], '')}" for c in M.index], fontsize=7)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.iat[i, j]
        if np.isfinite(v): ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5)
plt.colorbar(im, ax=ax, label="paired increase (mm)", shrink=0.5); ax.set_title("paired increase per condition"); plt.tight_layout(); plt.show()
n = D.groupby(["condition", "model"]).size().unstack()[rt.MODELS]
print("photos per cell: min", int(n.min().min()), "max", int(n.max().max()), "(harsh conditions have fewer: faces not found)")'''),

        md("## 3. How each damage type grows with strength"),
        code('''profiles = [p for p in PROFILES if p in set(D.profile)]
fig, axs = plt.subplots(3, 5, figsize=(16, 9), sharey=True)
for ax, p in zip(axs.ravel(), profiles):
    for m in rt.MODELS:
        g = C[(C.model == m) & ((C.profile == p) | (C.condition == "clean"))].groupby("severity").delta_mm.mean()
        ax.plot(g.index, g.to_numpy(), "o-", label=NAMES[m])
    ax.axhline(0, c="k", lw=0.6); ax.set_title(f"{p} {PNAME[p]}", fontsize=9); ax.set_xticks([0, 1, 2, 3], ["clean", "s1", "s2", "s3"])
for ax in axs.ravel()[len(profiles):]: ax.set_axis_off()
axs[0, 0].set_ylabel("paired increase (mm)"); axs[1, 0].set_ylabel("paired increase (mm)"); axs[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.show()'''),

        md("## 4. The worst conditions, and where the damage concentrates"),
        code('''W = M.assign(mean=M.mean(1)).sort_values("mean", ascending=False)
display(W.head(10).rename(columns=NAMES).style.format("{:+.3f}").background_gradient(cmap="Reds", axis=None))
for m in rt.MODELS:
    x = D[D.model == m].delta_mm
    top = x.sort_values(ascending=False); share = top.head(int(0.1 * len(top))).sum() / max(top[top > 0].sum(), 1e-9)
    print(f"{NAMES[m]:10s}: the worst 10 % of damaged photos carry {100 * share:.0f} % of the total increase")'''),

        md("## 5. Does it depend on view or expression?"),
        code('''fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, key in zip(axs, ["view", "expression"]):
    D.pivot_table(index=key, columns="model", values="delta_mm")[rt.MODELS].rename(columns=NAMES).plot.bar(ax=ax, rot=0)
    ax.set_ylabel("paired increase (mm)"); ax.set_title(f"by {key}"); ax.axhline(0, c="k", lw=0.6)
plt.tight_layout(); plt.show()
display(C[C.condition == "clean"].pivot_table(index="view", columns="model", values="mean_mm")[rt.MODELS].rename(columns=NAMES).round(3))'''),

        md("""## 6. When the face is not found at all
A model that cannot find the face gives no mesh. This is the biggest robustness loss at the harsh end and is not
visible in the mm averages above (those photos are not in the common set)."""),
        code('''fr = F.assign(fail=F.fit_status != "success").pivot_table(index="condition", columns="model", values="fail")[rt.MODELS] * 100
fr = fr[fr.max(1) > 0]
display(fr.rename(columns=NAMES).style.format("{:.0f} %").background_gradient(cmap="Oranges", axis=None))'''),


        md("""## 7. RealDenseFace ViT-S (preprint), on its valid meshes
ViT-S predicts dense per-point priors and then fits FLAME to them per photo. On FaceScape that fit diverged for 39 % of
photos (flat mesh, mostly front views, also on clean photos), and on the harshest photos its detector returned a box
much smaller than a face instead of failing. Both count as **invalid** here (like "no mesh" for the other models).
People 344/350/352 were scored only for their non-flat fits."""),
        code('''VS = rt.load_vits(); VP = VS[VS.protocol == "posed"]
status = VP.assign(state=np.select([VP.score_status == "success", VP.flat.fillna(False).astype(bool), VP.bad_box.fillna(False).astype(bool)],
                                   ["valid", "flat mesh", "wrong box"], "no mesh / not scored"))
print("ViT-S posed fits by state and view:"); display(pd.crosstab(status.view, status.state, margins=True))
print("valid share by damage strength:"); display((status.state == "valid").groupby(status.severity).mean().mul(100).round(1).rename("valid %").to_frame().T)
VC = rt.paired(VP, models=["vits"]); VD = VC[VC.condition != "clean"]
x = VD.delta_mm.to_numpy(); lo, hi = rt.bootstrap_ci(x)
print(f"ViT-S on its own valid paired photos: clean {VC[VC.condition == 'clean'].mean_mm.mean():.3f} mm, paired increase "
      f"{x.mean():+.3f} mm [{lo:+.3f}, {hi:+.3f}] over {len(x)} damaged photos ({100 * x.mean() / VC[VC.condition == 'clean'].mean_mm.mean():.1f} %)")
ALL5 = pd.concat([P, VP[VP.columns.intersection(P.columns)]], ignore_index=True)
C5 = rt.paired(ALL5, models=rt.MODELS + ["vits"]); D5 = C5[C5.condition != "clean"]
T5 = pd.DataFrame({d.NAMES[m]: {"clean error (mm)": C5[(C5.model == m) & (C5.condition == "clean")].mean_mm.mean(),
                                "paired increase (mm)": D5[D5.model == m].delta_mm.mean(),
                                "increase %": 100 * D5[D5.model == m].delta_mm.mean() / C5[(C5.model == m) & (C5.condition == "clean")].mean_mm.mean()}
                   for m in rt.MODELS + ["vits"]}).T
print(f"All five models on the photos where all five are valid ({C5[C5.condition == 'clean'].image_id.nunique()} clean photos, "
      f"{len(D5) // 5} damaged photos each; mostly side views, because most ViT-S front views are flat):")
display(T5.round(3))
M5 = D5.pivot_table(index="profile", columns="model", values="delta_mm")[rt.MODELS + ["vits"]].rename(columns=d.NAMES)
display(M5.style.format("{:+.3f}").background_gradient(cmap="coolwarm", vmin=-0.6, vmax=0.6, axis=None))'''),
        md("""## 8. Region-aware view: is the damage concentrated in parts of the face?
The face average can hide large local errors. Each scored face point is assigned to the nearest of the 68 facial
landmarks, grouped into 5 regions (plot below). Per-point error maps exist for subject 344 (all 43 versions, 12 photos),
so this section uses 344 only. The full region-aware evaluation (REALY regions, region-wise alignment) is in
`region_aware_evaluation`."""),
        code('''labels, pts = rt.face_regions()
fig, ax = plt.subplots(figsize=(4, 4.5))
for r in rt.REGION_GROUPS:
    ax.scatter(pts[labels == r, 0], pts[labels == r, 1], s=0.5, label=f"{r} ({(labels == r).sum():,})")
ax.set_aspect("equal"); ax.axis("off"); ax.legend(markerscale=12, fontsize=7, loc="lower right"); ax.set_title("5 face regions")
plt.show()
R = pd.concat([rt.region_table(m, labels) for m in rt.MODELS])
regions = list(rt.REGION_GROUPS)
clean = R[R.condition == "clean"].set_index(["model", "image_id"])
RD = R[R.condition != "clean"].copy()
for r in regions + ["all"]:
    RD[r] = RD[r].to_numpy() - clean[r].reindex(pd.MultiIndex.from_arrays([RD.model, RD.image_id])).to_numpy()
T = RD.groupby("model")[regions + ["all"]].mean().loc[rt.MODELS].rename(index=NAMES)
Cl = clean.groupby(level=0)[regions + ["all"]].mean().loc[rt.MODELS].rename(index=NAMES)
print("clean error per region (mm):"); display(Cl.round(3))
print("paired increase per region (mm), all 42 damaged versions:"); display(T.style.format("{:+.3f}").background_gradient(cmap="Reds", axis=None))
print("relative increase per region (%):"); display((100 * T / Cl).round(1))
RD["profile"] = RD.condition.str[:3].str.rstrip("_")
harsh = RD[RD.condition.str.endswith("s3")]
fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, m in zip(axs, rt.MODELS):
    hm = harsh[harsh.model == m].groupby("profile")[regions].mean()
    im = ax.imshow(hm.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(regions)), regions, rotation=35, ha="right", fontsize=8); ax.set_yticks(range(len(hm)), hm.index)
    ax.set_title(f"{NAMES[m]}: strongest damage (s3)")
plt.colorbar(im, ax=axs, label="paired increase (mm)", shrink=0.8); plt.show()'''),

        md("""## 9. The meshes themselves (subject 344, mouth stretch, front camera)
For every model and damage type: the input photos (clean, s1, s2, s3) and the predicted mesh coloured by its
distance to the real scan (blue 0 mm -> red >= 5 mm). Each row has a link that opens the same meshes in the 3D viewer,
next to the real scan and with the input photo under each mesh.

The links need the viewer's local server: run `python prepared_for_demo/serve.py` (or the notebook starts one while
it is open), then click. `http://localhost:8765/scenes.html` lists every scene."""),
        code('''IMAGE = "344_03_front"; S_, E_, V_ = IMAGE.split("_")
CONDS = ["clean"] + [f"{p}_s{s}" for p in profiles for s in (1, 2, 3)]
import time; t0 = time.time()
R_MODELS = rt.MODELS + ["vits"]
ITEMS = rt.predictions(R_MODELS, CONDS, IMAGE, workers=3)
print(f"{sum(v is not None for v in ITEMS.values())} meshes aligned, {sum(v is None for v in ITEMS.values())} missing (no face), {time.time() - t0:.0f}s")
GT = d.gt_item(int(S_), int(E_), V_, colour="texture", title="Real scan (ground truth)")
PHOTO = {c: d.case(int(S_), int(E_), V_, c).image() for c in CONDS}
fig, axs = plt.subplots(len(profiles) + 1, 4, figsize=(9, 2.4 * (len(profiles) + 1)))
axs[0, 0].imshow(PHOTO["clean"]); axs[0, 0].set_title("clean", fontsize=8)
for ax in axs[0, 1:]: ax.set_axis_off()
for i, p in enumerate(profiles, 1):
    for j, s in enumerate((1, 2, 3), 1):
        axs[i, j].imshow(PHOTO[f"{p}_s{s}"]); axs[i, j].set_title(f"{p}_s{s}", fontsize=8)
    axs[i, 0].text(0.5, 0.5, f"{p}\\n{PNAME[p]}", ha="center", va="center", fontsize=9, transform=axs[i, 0].transAxes)
for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
axs[0, 0].set_axis_on(); plt.suptitle("input photos", y=1.0); plt.tight_layout(); plt.show()'''),
        code('''def mm(item): return "no valid mesh" if item is None else f"{item['mean_mm']:.2f} mm"
LINKS = {}
for m in R_MODELS:
    fig, axs = plt.subplots(len(profiles), 4, figsize=(8.5, 2.3 * len(profiles)))
    for i, p in enumerate(profiles):
        conds = ["clean", f"{p}_s1", f"{p}_s2", f"{p}_s3"]
        for ax, c in zip(axs[i], conds):
            rt.render(ax, ITEMS[(m, c)], f"{c}: {mm(ITEMS[(m, c)])}")
        items = [GT] + [dict(ITEMS[(m, c)], title=f"{c}", subtitle=mm(ITEMS[(m, c)])) for c in conds if ITEMS[(m, c)] is not None]
        LINKS[(m, p)] = d.show(items, title=f"{d.NAMES[m]} · {p} {PNAME[p]} · {IMAGE}", name=f"bench_{m}_{p}", columns=5,
                               legend=d.ERROR_LEGEND, open_browser=False,
                               reference=[(c, PHOTO[c]) for c in conds])
    plt.suptitle(f"{d.NAMES[m]}: clean, s1, s2, s3 for each damage type (colour = error vs scan)", y=1.0); plt.tight_layout(); plt.show()
    rows = "".join(f'<tr><td>{p} {PNAME[p]}</td><td><a href="{LINKS[(m, p)]}" target="_blank">open {d.NAMES[m]} · {p} in 3D</a></td></tr>' for p in profiles)
    display(HTML(f"<b>{d.NAMES[m]}: 3D viewer links</b><table>{rows}</table>"))'''),
        md("### All four models side by side, at the strongest damage (s3) of each type"),
        code('''rows = []
for p in profiles:
    c = f"{p}_s3"
    items = [GT] + [dict(ITEMS[(m, c)], title=NAMES[m], subtitle=mm(ITEMS[(m, c)])) for m in R_MODELS if ITEMS[(m, c)] is not None]
    url = d.show(items, title=f"All models · {c} {PNAME[p]} · {IMAGE}", name=f"bench_all_{c}", columns=5,
                 legend=d.ERROR_LEGEND, open_browser=False, reference=[("clean", PHOTO["clean"]), (c, PHOTO[c])])
    rows.append(f'<tr><td>{c} {PNAME[p]}</td><td>' + " · ".join(f"{d.NAMES[m]} {mm(ITEMS[(m, c)])}" for m in R_MODELS) +
                f'</td><td><a href="{url}" target="_blank">open in 3D</a></td></tr>')
display(HTML("<table>" + "".join(rows) + "</table>"))
import serve; serve.write_index(); print("scene index: http://localhost:8765/scenes.html")'''),

        md("""## 10. What this says (computed from the tables above)"""),
        code('''best_clean = H["clean error (mm)"].idxmin(); most_robust = H["paired increase (mm)"].idxmin()
print(f"Most accurate on clean photos: {best_clean} ({H.loc[best_clean, 'clean error (mm)']:.2f} mm). "
      f"Most robust (smallest paired increase): {most_robust} ({H.loc[most_robust, 'paired increase (mm)']:+.3f} mm).")
print(f"Average paired increase ranges {H['increase %'].min():.1f}-{H['increase %'].max():.1f} % of the clean error; "
      f"every model's increase is significant (max Wilcoxon p = {H['Wilcoxon p'].max():.1e}).")
w = W.head(5)
print("Harshest conditions (mean over models):", ", ".join(f"{c} {PNAME.get(c.split('_')[0], '')} {v:+.2f} mm" for c, v in w["mean"].items()))
reg = (100 * T / Cl).drop(columns="all").mean()
print("Region with the largest relative increase (mean over models, subject 344):", reg.idxmax(), f"{reg.max():.1f} %")'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "benchmark_results.ipynb", cells()))
