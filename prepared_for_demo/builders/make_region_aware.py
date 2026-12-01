"""Generate prepared_for_demo/archive/notebooks/region_aware_evaluation.ipynb: where on the face does degradation hurt?

    .venv-linux/bin/python prepared_for_demo/builders/make_region_aware.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=7200 prepared_for_demo/archive/notebooks/region_aware_evaluation.ipynb

Regions and protocol follow REALY (Chai et al., ECCV 2022): nose, mouth, forehead, cheeks, each also aligned on its
own (region-wise ICP). Results are cached in /mnt/DataBunker/demo_cache/regions_344.csv (delete it to recompute).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Region-aware evaluation · where on the face does degradation hurt?

**Why.** The benchmark's headline number is one average over the whole face. A model can keep the cheeks right and
get the nose or the brows badly wrong, and the average hides it. In our first look (benchmark notebook, section 8) the
damage was 2-3x larger in the brows/forehead than on the face as a whole.

**Which regions.** We follow **REALY** (Chai et al., *REALY: Rethinking the Evaluation of 3D Face Reconstruction*,
ECCV 2022), the standard region-aware benchmark for single-image 3D faces. It scores four regions: **nose, mouth,
forehead, cheeks**. HiFace (Chai et al., ICCV 2023) reports on the same four. We add **eyes** as an extra (REALY leaves
them out).

**How a region is scored.** REALY's point is that one global alignment can hide or move regional errors: if the
alignment is pulled by the cheeks, the nose error grows. So each region is scored two ways:
* **global**: the benchmark's whole-face alignment, then the mean distance on that region's scan points;
* **region-wise** (REALY): start from the global alignment, re-align (ICP with scale) on that region's points alone,
  then measure. This is the region's own shape error, with placement removed.

**Regions on our data.** REALY's masks are drawn on its own mesh layout. FaceScape scans all share one layout (TU,
26,317 points), so we define the same regions once, from the 68 facial landmarks of one reference scan
(`src/facescape/regions.py`, rules below), and they apply to every person and expression.

**Photos.** Subject 344 (publishable), 4 expressions, clean + the strongest version (s3) of each of the 14 damage
types. DECA, EMOCA, MICA, SMIRK on the front view; ViT-S on the 45 deg left view (most of its front views are flat)."""),
        code('''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from IPython.display import display
import demo_tools as d, results_tools as rt
from src.facescape import regions as R, score as sc
from src.robustness.profiles import PROFILES
pd.set_option("display.width", 200)
MASKS = R.region_masks()
gt_ref = d.case(344, 1, "front").gt_vertices_tu()
print({k: int(v.sum()) for k, v in MASKS.items()}, "scan points per region")
print(R.region_masks.__doc__)'''),
        md("""## 1. The regions
Point counts differ because the scan layout is dense on the nose and mouth (~0.5 mm spacing) and coarse on the
forehead (~3.7 mm); each region's error is the mean over its points, so density does not bias it."""),
        code('''fig, axs = plt.subplots(1, 2, figsize=(10, 5.5))
cols = dict(zip(R.REGIONS, ["tab:orange", "tab:red", "tab:purple", "tab:green", "tab:blue"]))
for ax, (i, j, title) in zip(axs, [(0, 1, "front"), (2, 1, "side")]):
    ax.scatter(gt_ref[:, i], gt_ref[:, j], s=0.15, c="lightgray")
    for r in R.REGIONS:
        p = gt_ref[MASKS[r]]; ax.scatter(p[:, i], p[:, j], s=1.5, c=cols[r], label=f"{r} ({len(p):,})")
    ax.set_aspect("equal"); ax.set_title(title); ax.axis("off")
axs[0].legend(markerscale=6, fontsize=8, loc="lower left"); plt.tight_layout(); plt.show()'''),
        md("## 2. Compute region errors (global and region-wise) for every photo in the set"),
        code('''CACHE = Path("/mnt/DataBunker/demo_cache/regions_344.csv")
profiles = list(PROFILES)
conds = ["clean"] + [f"{p}_s3" for p in profiles]
jobs = [(m, c, f"344_{e:02d}_{'left45' if m == 'vits' else 'front'}") for m in rt.MODELS + ["vits"] for e in (1, 2, 3, 19) for c in conds]

def one(job):
    m, c, img = job
    if m == "vits" and rt.vits_invalid(c, img):
        return [{"model": m, "condition": c, "image_id": img, "status": "invalid (flat or wrong box)"}]
    folder = d.fit_folder(m, c, img)
    if folder is None:
        return [{"model": m, "condition": c, "image_id": img, "status": "no mesh"}]
    try:
        s_, e_, v_ = img.split("_"); case = d.case(int(s_), int(e_), v_, c); gt = case.gt_vertices_tu()
        v, f, lmk, _ = sc.prediction(m, folder, "posed")
        out = R.region_errors(v, f, lmk, gt, d.face_mask(), gt[d.topology()["landmarks68"][sc.IBUG7]], MASKS)
    except Exception as exc:
        return [{"model": m, "condition": c, "image_id": img, "status": f"failed: {exc}"[:80]}]
    return [{"model": m, "condition": c, "image_id": img, "status": "ok", "alignment": k, **out[k]} for k in ("global", "regional")]

if CACHE.exists():
    RE = pd.read_csv(CACHE)
else:
    import time; t0 = time.time()
    with ProcessPoolExecutor(3) as pool:
        RE = pd.DataFrame([r for rows in pool.map(one, jobs, chunksize=2) for r in rows])
    RE.to_csv(CACHE, index=False); print(f"computed {len(jobs)} photos in {time.time() - t0:.0f}s")
print(RE.groupby(["model", "status"]).size().unstack(fill_value=0) // 1)
OK = RE[RE.status == "ok"]'''),
        md("""## 3. Accuracy per region on clean photos
Region-wise numbers are lower because placement error is removed; the gap between the two is how much of a region's
error comes from where the model put it rather than its shape."""),
        code('''regs = list(R.REGIONS)
cl = OK[OK.condition == "clean"].groupby(["alignment", "model"])[regs + ["all"]].mean()
for a in ("global", "regional"):
    print(f"clean error per region, {a} alignment (mm):")
    display(cl.loc[a].reindex(rt.MODELS + ["vits"]).rename(index=d.NAMES).round(3))'''),
        md("""## 4. Degradation per region (strongest damage s3 minus the same clean photo)"""),
        code('''def deltas(alignment):
    t = OK[OK.alignment == alignment]
    clean = t[t.condition == "clean"].set_index(["model", "image_id"])
    dmg = t[t.condition != "clean"].copy()
    for r in regs + ["all"]:
        dmg[r] = dmg[r].to_numpy() - clean[r].reindex(pd.MultiIndex.from_arrays([dmg.model, dmg.image_id])).to_numpy()
    dmg["profile"] = dmg.condition.str.split("_").str[0]
    return dmg
for a in ("global", "regional"):
    dm = deltas(a)
    T = dm.groupby("model")[regs + ["all"]].mean().reindex(rt.MODELS + ["vits"])
    Cl = cl.loc[a].reindex(rt.MODELS + ["vits"])
    print(f"\\n{a} alignment: paired increase per region (mm), average over the 14 damage types at s3")
    display(T.rename(index=d.NAMES).style.format("{:+.3f}").background_gradient(cmap="Reds", axis=None))
    print(f"{a} alignment: relative increase (%)")
    display((100 * T / Cl).rename(index=d.NAMES).round(1))'''),
        code('''dm = deltas("regional")
fig, axs = plt.subplots(1, 5, figsize=(21, 5), sharey=True)
for ax, m in zip(axs, rt.MODELS + ["vits"]):
    hm = dm[dm.model == m].groupby("profile")[regs].mean().reindex(profiles)
    im = ax.imshow(hm.to_numpy(), cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(regs)), regs, rotation=35, ha="right"); ax.set_yticks(range(len(profiles)),
        [f"{p} {getattr(PROFILES[p], 'name', '')[:14]}" for p in profiles], fontsize=8)
    ax.set_title(f"{d.NAMES[m]} (region-wise)")
plt.colorbar(im, ax=axs, label="increase at s3 (mm)", shrink=0.8); plt.show()'''),
        md("## 5. What this says (computed)"),
        code('''for a in ("global", "regional"):
    dm = deltas(a); T = dm.groupby("model")[regs + ["all"]].mean().reindex(rt.MODELS + ["vits"])
    rel = (100 * T[regs] / cl.loc[a].reindex(rt.MODELS + ["vits"])[regs])
    worst = rel.mean().sort_values(ascending=False)
    print(f"{a}: region hurt most (mean relative increase over models): {worst.index[0]} {worst.iloc[0]:.1f} %, "
          f"then {worst.index[1]} {worst.iloc[1]:.1f} %; whole face {(100 * T['all'] / cl.loc[a].reindex(rt.MODELS + ['vits'])['all']).mean():.1f} %")
    for m in rt.MODELS + ["vits"]:
        if m in rel.index and rel.loc[m].notna().any():
            print(f"   {d.NAMES[m]:20s} worst region {rel.loc[m].idxmax():9s} {rel.loc[m].max():+.1f} %")
print("\\nCaveat: one person, 4 expressions, one view per model; a direction for the full 6-person run, not a final result.")'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "region_aware_evaluation.ipynb", cells()))
