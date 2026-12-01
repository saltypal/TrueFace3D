"""Generate prepared_for_demo/restore_first.ipynb: does restoring the photo first help SMIRK, against the real scan?

    .venv-linux/bin/python prepared_for_demo/builders/make_restore_first.py
    TRUEFACE3D_NO_BROWSER=1 .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace \
        prepared_for_demo/restore_first.ipynb

Data: scripts/restore_first.py (subject 344; GFPGAN and CodeFormer; SMIRK; damage-aware corrector; scan scores) in
/mnt/DataBunker/restore_first, plus the benchmark's SMIRK and corrected-SMIRK scores for the same photos.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402


def cells():
    return [
        md("""# Restore first, then reconstruct?

**Idea.** Put an image restorer in front of SMIRK: restore the damaged photo, build the mesh from the restored
photo, then run our code corrector. Restorers should help the face detector find the face, and give SMIRK a cleaner
photo.

**Risk.** Face restorers (GFPGAN, CodeFormer) are generative: they paint a plausible sharp face, not necessarily the
person's real one. A mesh can look clean and stable and still be wrong. Only the 3D scan can tell, so everything here
is scored against the scan, exactly like the benchmark.

**Setup.** Subject 344 (4 expressions × 3 views = 12 photos), SMIRK's five worst damage types (R1 face restoration
(BFR) look, C05 low light, C08 messaging chain, R2 Real-ESRGAN look, C01 low resolution) at 3 strengths, plus the clean
photo as a control. Restorers: **GFPGAN v1.4** and **CodeFormer** (fidelity w = 0.5); the face is found by
RetinaFace on the damaged photo itself (never taken from the clean photo). Real-ESRGAN was left out: 155 s per photo
on CPU.

**Pipelines compared** (same photos, same scorer):
1. SMIRK on the damaged photo (the benchmark)
2. SMIRK + our corrector (damage-aware, the explorer's version)
3. restorer → SMIRK
4. restorer → SMIRK → corrector (note: the corrector was trained on unrestored photos)"""),
        code('''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, cv2
from IPython.display import display, Markdown
import demo_tools as d, results_tools as rt
from src.robustness.profiles import PROFILES
pd.set_option("display.width", 220)
plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 10})
DATA = Path("/mnt/DataBunker/restore_first"); FSC = Path("/mnt/DataBunker/facescape_c_full")
DAMAGES = ["R1", "C05", "C08", "R2", "C01"]; CONDS = ["clean"] + [f"{p}_s{s}" for p in DAMAGES for s in (1, 2, 3)]
PNAME = {p: getattr(PROFILES[p], "name", p).replace("_", " ") for p in PROFILES}
IDS = [f"344_{e:02d}_{v}" for e in (1, 2, 3, 19) for v in ("front", "left45", "right45")]
PIPES = {"smirk": "SMIRK", "smirk_corr": "SMIRK + corrector", "gfpgan": "GFPGAN → SMIRK", "gfpgan_corr": "GFPGAN → SMIRK → corrector",
         "codeformer": "CodeFormer → SMIRK", "codeformer_corr": "CodeFormer → SMIRK → corrector"}
COL = dict(zip(PIPES, ["#c44e52", "#e8a0a2", "#4c72b0", "#9fb6dd", "#55a868", "#a6d3b0"]))
def ok(t): return t[(t.protocol == "posed") & (t.score_status == "success") & t.image_id.isin(IDS) & t.condition.isin(CONDS)]
S = rt.load_scores(); parts = {"smirk": ok(S[S.model == "smirk"]), "smirk_corr": ok(rt.load_corrected("smirk", damage_known=True))}
for m in ("gfpgan", "codeformer"):
    for k in (m, m + "_corr"):
        parts[k] = ok(pd.read_csv(DATA / k / "scores.csv"))
L = pd.concat([t[["image_id", "condition", "mean_mm"]].assign(pipe=k) for k, t in parts.items()], ignore_index=True)
L = L.drop_duplicates(["pipe", "image_id", "condition"])
CLEAN = L[(L["pipe"] == "smirk") & (L.condition == "clean")].set_index("image_id").mean_mm     # SMIRK on the clean photo
L["inc"] = L.mean_mm - L.image_id.map(CLEAN)          # extra scan error vs SMIRK on the clean photo
L["profile"] = L.condition.str.split("_").str[0]
print({PIPES[k]: len(v) for k, v in parts.items()}, "scored meshes;", len(IDS) * len(CONDS), "photos per pipeline")'''),

        md("## 1. What the restorers do to the photo\nOne photo, every damage at its strongest: damaged, GFPGAN, CodeFormer."),
        code('''IMG = "344_01_front"
def photo(kind, c):
    if kind == "damaged":
        p = FSC / "subjects/344/1_neutral/front" / ("clean.png" if c == "clean" else f"degraded/{c}.png")
    else:
        p = DATA / "images" / kind / IMG / f"{c}.png"
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
show = ["clean"] + [f"{p}_s3" for p in DAMAGES]
fig, axs = plt.subplots(3, len(show), figsize=(2.6 * len(show), 8))
for j, c in enumerate(show):
    for i, kind in enumerate(("damaged", "gfpgan", "codeformer")):
        axs[i, j].imshow(photo(kind, c)); axs[i, j].set_axis_off()
        axs[i, j].set_title(f"{kind} · {c if c == 'clean' else c + ' ' + PNAME[c[:3].rstrip('_')]}", fontsize=8)
plt.tight_layout(); plt.show()'''),

        md("## 2. Does the face get found?\nMeshes SMIRK produced, out of 12 photos per damage and strength (no mesh = MediaPipe found no face)."),
        code('''N = L.groupby(["condition", "pipe"]).size().unstack().reindex(index=CONDS, columns=list(PIPES)).fillna(0).astype(int)
N = N[[c for c in PIPES if not c.endswith("_corr")]].rename(columns=PIPES)
N.index = [c if c == "clean" else f"{c}  {PNAME[c.split('_')[0]]}" for c in N.index]
display(N.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=12, axis=None))
tot = N.drop(index="clean").sum()
print("meshes on the 180 damaged photos:", ", ".join(f"{k} {v}" for k, v in tot.items()))'''),

        md("""## 3. Accuracy against the scan
Extra scan error compared with SMIRK on the **clean** photo (mm; 0 = as good as SMIRK on the undamaged photo,
negative = better). Averaged over the photos where **every** pipeline produced a mesh, so the comparison is fair.
The clean row shows what restoring an undamaged photo does."""),
        code('''W = L.pivot_table(index=["image_id", "condition"], columns="pipe", values="inc").dropna()
W = W.reset_index(); W["profile"] = W.condition.str.split("_").str[0]
T = W.groupby("condition")[list(PIPES)].mean().reindex([c for c in CONDS if c in set(W.condition)])
T["photos"] = W.groupby("condition").size()
T.index = [c if c == "clean" else f"{c}  {PNAME[c.split('_')[0]]}" for c in T.index]
display(T.rename(columns=PIPES).style.format("{:+.3f}").format({"photos": "{:.0f}"})
        .background_gradient(subset=list(PIPES.values()), cmap="RdYlGn_r", vmin=-0.1, vmax=0.4))
dm = W[W.condition != "clean"]
A = dm[list(PIPES)].mean()
print(f"{len(dm)} damaged photos where every pipeline has a mesh. Mean extra scan error vs SMIRK on the clean photo:")
for k, v in A.items(): print(f"   {PIPES[k]:32s} {v:+.3f} mm   ({100 * (1 - v / A['smirk']):+.0f} % of SMIRK's damage-induced error removed)")'''),
        code('''G = dm.groupby("profile")[list(PIPES)].mean().reindex(DAMAGES)
fig, ax = plt.subplots(figsize=(12, 3.8))
G.rename(columns=PIPES).plot.bar(ax=ax, color=[COL[k] for k in PIPES], width=.85); ax.axhline(0, c="k", lw=.6)
ax.set_xticklabels([f"{p}\\n{PNAME[p]}" for p in G.index], rotation=0, fontsize=8)
ax.set_ylabel("extra scan error vs clean SMIRK (mm)"); ax.legend(fontsize=7, ncol=3)
ax.set_title("lower is better; same photos for every pipeline")
plt.tight_layout(); plt.show()'''),

        md("""## 4. Rescued photos: SMIRK found no face, the restored photo gave a mesh
Is the rescued mesh any good? Its scan error vs SMIRK on the clean photo of the same face."""),
        code('''have = set(zip(L[L["pipe"] == "smirk"].image_id, L[L["pipe"] == "smirk"].condition))
for m in ("gfpgan", "codeformer"):
    r = L[(L["pipe"].isin([m, m + "_corr"])) & ~pd.Series(list(zip(L.image_id, L.condition))).isin(have).values & (L.condition != "clean")]
    if not len(r):
        print(f"{PIPES[m]}: no rescued photos"); continue
    g = r.pivot_table(index=["image_id", "condition"], columns="pipe", values="inc")
    print(f"{PIPES[m]}: {len(g)} photos rescued; extra scan error vs clean SMIRK: "
          + ", ".join(f"{PIPES[k]} {g[k].mean():+.3f} mm (median {g[k].median():+.3f})" for k in g.columns))
    display(g.rename(columns=PIPES).round(3).head(12))'''),

        md("""## 5. The meshes
One photo (front, neutral) under strong low light (C05 s2) and strong messaging chain (C08 s3): each pipeline's
mesh coloured by distance to the scan (blue 0 → red ≥ 5 mm). The scan is on the left."""),
        code('''import os
os.environ.setdefault("FACESCAPE_C", str(FSC))
from src.facescape.dataset import FaceScapeC
from src.facescape.viewer_items import model_mesh
DS = FaceScapeC.find()
FOLD = {"smirk": rt.LOCAL / "k10_smirk/fits/smirk", "smirk_corr": rt.CORRECTED_DK["smirk"] / "fits/smirk",
        **{k: DATA / k / "fits/smirk" for k in ("gfpgan", "gfpgan_corr", "codeformer", "codeformer_corr")}}
def item(k, c):
    try:
        v, f, col, mm = model_mesh(DS, "smirk", FOLD[k] / c / IMG, IMG, c)
        return {"vertices": v, "faces": f, "colors": col, "mean_mm": mm}
    except Exception:
        return None
GT = d.gt_item(344, 1, "front", colour="texture")
for c in ("C05_s2", "C08_s3"):
    its = [item(k, c) for k in PIPES]
    fig, axs = plt.subplots(1, len(PIPES) + 1, figsize=(2.4 * (len(PIPES) + 1), 3.2))
    rt.render(axs[0], GT, "scan")
    for ax, k, it in zip(axs[1:], PIPES, its):
        rt.render(ax, it, f"{PIPES[k]}\\n" + ("no mesh" if it is None else f"{it['mean_mm']:.2f} mm"))
    plt.suptitle(f"{IMG} · {c} {PNAME[c[:3]]}  (SMIRK on the clean photo: {CLEAN[IMG]:.2f} mm)", y=1.02); plt.tight_layout(); plt.show()
rt.plotly_meshes([GT] + [item(k, "C05_s2") for k in ("smirk", "codeformer", "codeformer_corr")],
                 ["scan", "SMIRK", "CodeFormer → SMIRK", "CodeFormer → SMIRK → corrector"]).update_layout(title="C05 s2 low light").show()'''),

        md("## 6. What this says (computed)"),
        code('''best = A.drop("smirk").idxmin()
lines = [f"On {len(dm)} damaged photos of subject 344 where every pipeline has a mesh, SMIRK alone adds "
         f"{A['smirk']:+.3f} mm of scan error; the best pipeline is **{PIPES[best]}** ({A[best]:+.3f} mm, "
         f"{100 * (1 - A[best] / A['smirk']):.0f} % of the damage-induced error removed)."]
for m in ("gfpgan", "codeformer"):
    lines.append(f"{PIPES[m]}: {A[m]:+.3f} mm alone, {A[m + '_corr']:+.3f} mm with the corrector.")
cl = T.loc["clean", list(PIPES)]
lines.append("Clean control (restoring an undamaged photo): " + ", ".join(f"{PIPES[k]} {cl[k]:+.3f} mm" for k in PIPES if k != "smirk") + ".")
lines.append("Faces found on the 180 damaged photos: " + ", ".join(f"{k} {v}" for k, v in tot.items()) + ".")
display(Markdown("\\n\\n".join(lines)))'''),
    ]


if __name__ == "__main__":
    print(save(HERE / "archive" / "notebooks" / "restore_first.ipynb", cells()))
