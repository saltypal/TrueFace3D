"""Generate prepared_for_demo/region_results.ipynb: REALY-style region benchmark for SMIRK and DECA, all 6 test people.

    .venv-linux/bin/python prepared_for_demo/make_region_results.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/region_results.ipynb

Reads the Kaggle region scores (K16 regsmirk / regdeca) from /mnt/DataBunker/kaggle_outputs/k16_scores. Numbers only:
no photos are shown.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Region results · SMIRK and DECA under degradation, by face region

Regions and protocol follow REALY (Chai et al., ECCV 2022): **forehead, nose, mouth, cheeks** (plus eyes, not a REALY
region). Every photo of the 6 test people is scored per region two ways:
* **whole-face alignment** (`g_`): the benchmark's alignment, then the region's scan points;
* **region-wise alignment** (`r_`, REALY): re-aligned on that region alone, then measured.

The gap between them is **placement** error (where the model put the region); the region-wise number is **shape**
error. Paired increase = damaged photo minus the same clean photo, same model. Region definitions: notebook
`region_aware_evaluation`, code `src/facescape/regions.py`."""),
        code('''import glob, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
import results_tools as rt
from src.robustness.profiles import PROFILES
REG = ["forehead", "nose", "mouth", "cheeks", "eyes"]
NAMES = {"smirk": "SMIRK", "deca": "DECA"}
parts = [pd.read_csv(p) for p in sorted(glob.glob("/mnt/DataBunker/kaggle_outputs/k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv"))]
S = pd.concat(parts, ignore_index=True)
S = S[(S.protocol == "posed") & (S.score_status == "success") & S["r_nose"].notna()].drop_duplicates(["model", "image_id", "condition"])
S["subject"] = S.image_id.str[:3].astype(int); S["view"] = S.image_id.str.split("_").str[2]
S["profile"] = np.where(S.condition == "clean", "clean", S.condition.str.split("_").str[0])
S["severity"] = np.where(S.condition == "clean", 0, S.condition.str[-1]).astype(int)
cols = [f"{a}_{r}" for a in "gr" for r in REG] + ["mean_mm"]
clean = S[S.condition == "clean"].set_index(["model", "image_id"])[cols]
D = S[S.condition != "clean"].copy()
key = pd.MultiIndex.from_arrays([D.model, D.image_id])
for c in cols:
    D["d_" + c] = D[c].to_numpy() - clean[c].reindex(key).to_numpy()
D = D.dropna(subset=["d_mean_mm"])
print("photos with region scores:"); display(S.groupby(["model", "subject"]).size().unstack(fill_value=0))
print(f"shards loaded: {len(parts)} of 10")'''),
        md("## 1. Clean photos: accuracy per region"),
        code('''for m in NAMES:
    c = S[(S.model == m) & (S.condition == "clean")]
    t = pd.DataFrame({"whole-face alignment": c[[f"g_{r}" for r in REG]].mean().to_numpy(),
                      "region-wise alignment": c[[f"r_{r}" for r in REG]].mean().to_numpy()}, index=REG).T
    print(f"{NAMES[m]}: clean error per region (mm), {c.image_id.nunique()} photos"); display(t.round(3))'''),
        md("""## 2. Degradation per region: paired increase (all 42 damaged versions)
With a 95 % bootstrap interval. Relative = increase / the same region's clean error."""),
        code('''rows = []
for m in NAMES:
    dm = D[D.model == m]
    for a, lab in (("g", "whole-face"), ("r", "region-wise")):
        for r in REG + ["mean_mm"]:
            col = f"d_{a}_{r}" if r != "mean_mm" else "d_mean_mm"
            if a == "r" and r == "mean_mm": continue
            x = dm[col].dropna().to_numpy(); lo, hi = rt.bootstrap_ci(x)
            base = S[(S.model == m) & (S.condition == "clean")][f"{a}_{r}" if r != "mean_mm" else "mean_mm"].mean()
            rows.append({"model": NAMES[m], "alignment": lab, "region": "whole face" if r == "mean_mm" else r,
                         "increase (mm)": x.mean(), "CI low": lo, "CI high": hi, "relative %": 100 * x.mean() / base})
T = pd.DataFrame(rows)
display(T.pivot_table(index=["model", "alignment"], columns="region", values="relative %").round(1))
display(T.round(3))'''),
        md("## 3. The harshest conditions (s3, and the conditions where faces are often lost)"),
        code('''harsh = ["R1_s2", "R1_s3", "C08_s3", "C01_s3", "C05_s1", "C05_s2", "R2_s3", "C03_s3", "C04_s3", "C07_s3"]
H = D[D.condition.isin(harsh)]
for m in NAMES:
    h = H[H.model == m]
    t = pd.DataFrame({"whole-face": [h[f"d_g_{r}"].mean() for r in REG], "region-wise": [h[f"d_r_{r}"].mean() for r in REG]}, index=REG).T
    t["whole face"] = [h.d_mean_mm.mean(), np.nan]
    print(f"{NAMES[m]}: paired increase on the harsh conditions (mm), {len(h)} photos"); display(t.round(3))'''),
        md("## 4. Which damage hurts which region (strongest strength s3, region-wise alignment)"),
        code('''profiles = list(PROFILES)
fig, axs = plt.subplots(1, 4, figsize=(20, 5.5))
for k, (m, a) in enumerate([(m, a) for m in NAMES for a in ("g", "r")]):
    ax = axs[k]; d3 = D[(D.model == m) & (D.severity == 3)]
    hm = d3.groupby("profile")[[f"d_{a}_{r}" for r in REG]].mean().reindex(profiles)
    im = ax.imshow(hm.to_numpy(), cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(REG)), REG, rotation=35, ha="right")
    ax.set_yticks(range(len(profiles)), [f"{p} {getattr(PROFILES[p], 'name', '')[:13]}" for p in profiles], fontsize=8)
    ax.set_title(f"{NAMES[m]}, {'whole-face' if a == 'g' else 'region-wise'} alignment")
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm.iat[i, j]
            if np.isfinite(v): ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5)
plt.colorbar(im, ax=axs, label="paired increase at s3 (mm)", shrink=0.8); plt.show()'''),
        md("## 5. How the region damage grows with strength"),
        code('''fig, axs = plt.subplots(2, 5, figsize=(20, 7), sharey="row")
for i, m in enumerate(NAMES):
    for j, r in enumerate(REG):
        ax = axs[i, j]
        for a, ls in (("g", "-"), ("r", "--")):
            g = pd.concat([pd.Series({0: 0.0}), D[D.model == m].groupby("severity")[f"d_{a}_{r}"].mean()])
            ax.plot(g.index, g.to_numpy(), ls, marker="o", label="whole-face" if a == "g" else "region-wise")
        ax.axhline(0, c="k", lw=0.5); ax.set_title(f"{NAMES[m]} · {r}"); ax.set_xticks([0, 1, 2, 3], ["clean", "s1", "s2", "s3"])
axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel("paired increase (mm)"); axs[1, 0].set_ylabel("paired increase (mm)")
plt.tight_layout(); plt.show()'''),
        md("## 6. What this says (computed)"),
        code('''for m in NAMES:
    t = T[(T.model == NAMES[m])]
    g = t[t.alignment == "whole-face"].set_index("region"); r = t[t.alignment == "region-wise"].set_index("region")
    worst_g = g.drop("whole face")["relative %"].idxmax(); worst_r = r["relative %"].idxmax()
    print(f"{NAMES[m]}: whole face +{g.loc['whole face', 'increase (mm)']:.3f} mm ({g.loc['whole face', 'relative %']:.1f} %). "
          f"Worst region, whole-face alignment: {worst_g} {g.loc[worst_g, 'relative %']:+.1f} %; "
          f"region-wise: {worst_r} {r.loc[worst_r, 'relative %']:+.1f} %.")
    for reg in REG:
        share = 1 - r.loc[reg, "increase (mm)"] / g.loc[reg, "increase (mm)"] if g.loc[reg, "increase (mm)"] > 0 else np.nan
        print(f"   {reg:9s} increase {g.loc[reg, 'increase (mm)']:+.3f} (whole-face) vs {r.loc[reg, 'increase (mm)']:+.3f} (region-wise)"
              + (f": {100 * share:.0f} % of it is placement" if np.isfinite(share) else ""))'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "region_results.ipynb", cells()))
