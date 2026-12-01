"""Build presentation/06_corrector.ipynb: our contribution, the image-free FLAME-code corrector for SMIRK.

Sections: problem recap, how the corrector works and is trained, overall result (70 % of the damage-induced error
removed, clean photos unchanged), per damage and strength, the three correctors (SMIRK blind, SMIRK damage-known,
DECA), region-aware results, before/after meshes on subject 344, restore-first baseline, own photos, limits.

Reads the shared data under /mnt/DataBunker and the helpers of the main checkout; figures are shown, not saved.
Only subject 344 (FaceScape) and the author's own photo are shown as pictures.

    .venv-linux/bin/python prepared_for_demo/builders/make_06_corrector.py
    .venv-linux/bin/jupyter nbconvert --to notebook --execute --inplace prepared_for_demo/presentation/06_corrector.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "presentation" / "06_corrector.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------------------------------------------------- intro
md(r"""
# 6 · Our contribution: repairing SMIRK's damaged meshes with an image-free code corrector

**Where we are.** Notebook 4 measured five models on 3,096 photos (72 test photos × 43 versions). SMIRK (CVPR 2024)
came out as one of the most accurate models on **clean** photos (1.377 mm, almost tied with MICA's 1.360 mm) but the
**least robust**: damage adds **+0.096 mm** to its scan error on average (+7 %), the most of all five models, and for
**10.3 %** of the photos it finds no face at all.

**Our question.** Can we undo the damage *after* SMIRK has run, without touching SMIRK, without looking at the
pixels again and without any 3D scan at test time?

**Our answer.** Yes, for most of it. A small network that reads SMIRK's numbers (its *codes*) plus six simple photo
quality measures removes **about 70 % of the error the damage adds**, leaves clean photos unchanged, works on
people it never saw, and beats the obvious alternative of restoring the photo first.

| Part | What it shows |
|---|---|
| 1 | How the corrector works and how it is trained |
| 2 | Result: 70 % of the damage-induced error removed, clean photos unchanged |
| 3 | Which damages it fixes, and how the gain grows with damage strength |
| 4 | Three correctors: SMIRK blind (main), SMIRK damage-known, DECA blind |
| 5 | Region-aware view: *where on the face* the corrector helps |
| 6 | Before and after, mesh by mesh, on subject 344 |
| 7 | Baseline: restore the photo first (GFPGAN, CodeFormer), then SMIRK |
| 8 | Our own photos (no scan): does it still pull the mesh back? |
| 9 | Limits, and the summary to say out loud |

**How every number is averaged.** Errors are means over the photos where SMIRK produced a mesh; the *increase* is
always paired (the same photo's damaged score minus its clean score), and *before* and *after* use exactly the same
meshes. Photos with no mesh are not averaged in; they are reported as a failure rate (the corrector cannot repair a
mesh that was never made).
""")

code(r"""
import sys, json, warnings
from pathlib import Path
BASE = Path("/mnt/DataBunker/TrueFace3D")
for p in (BASE, BASE / "prepared_for_demo"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt, cv2
from scipy.stats import wilcoxon
from IPython.display import Markdown, display
import present_tools as pt, results_tools as rt
from src.robustness.profiles import PROFILES
pt.style(); pt.save = lambda fig, name: None          # show figures only
pd.set_option("display.width", 220)
PN = {p: PROFILES[p].name.replace("_", " ") for p in PROFILES}
CD = Path("/mnt/DataBunker/corrector_data/deca_codes")
RED, PINK, GREEN, GREY = pt.COL["smirk"], "#e8a0a0", "#2a7d2a", "#999"

def boot(x, n=2000, seed=0):
    # mean and 95 % bootstrap interval
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def paired_corr(model, damage_known=False):
    # original vs corrected scan error on the same photos; increases are vs the ORIGINAL clean score
    S = rt.load_scores(); o = S[(S.model == model) & (S.protocol == "posed") & (S.score_status == "success")]
    c = rt.load_corrected(model, damage_known)
    J = o.merge(c[["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("_orig", "_corr"))
    cl = J[J.condition == "clean"].set_index("image_id")
    J["clean_orig"] = J.image_id.map(cl.mean_mm_orig); J["clean_corr"] = J.image_id.map(cl.mean_mm_corr)
    J = J.dropna(subset=["clean_orig"])
    J["inc_orig"] = J.mean_mm_orig - J.clean_orig; J["inc_corr"] = J.mean_mm_corr - J.clean_orig
    D = J[J.condition != "clean"].copy()
    D["profile"] = D.condition.str.split("_").str[0]; D["severity"] = D.condition.str[-1].astype(int)
    return J, cl, D

J, CL, D = paired_corr("smirk")
print(f"SMIRK: {len(CL)} clean photos and {len(D)} damaged photos with a mesh before and after correction")
""")

# ---------------------------------------------------------------------------------------------------------- 1 method
md(r"""
## 1 · How the corrector works

SMIRK turns a photo into **353 numbers**: 300 *shape* codes (who the person is), 50 *expression* codes and 3 *jaw*
numbers. FLAME (notebook 1) turns those numbers into a 5,023-point mesh. When the photo is damaged, SMIRK reads the
wrong numbers and the mesh moves. The corrector learns **how damaged numbers differ from clean numbers** and nudges
them back.

| | |
|---|---|
| **Input** | SMIRK's 353 codes from the damaged photo + **6 blind photo-quality measures** computed from the photo: sharpness (variance of the Laplacian), mean brightness, RMS contrast, noise level (median absolute deviation), fraction of clipped white and of clipped black pixels |
| **Network** | small MLP: 359 → 256 → SiLU → 256 → SiLU → 353, its output **added** to the input codes (residual). The last layer starts at zero, so the untrained corrector changes nothing |
| **Target** | the codes SMIRK reads from the **clean** version of the same photo |
| **Loss** | distance in mm between the two FLAME meshes the codes produce: face points weighted 1, rest of the head 0.1. Clean photos are also in the training set (weight ×4) so the corrector learns to leave them alone |
| **Training** | SMIRK on the **32 training people** of FaceScape-C (none of the 6 test people), split by person 28 / 4 for validation; AdamW, learning rate 10⁻³, weight decay 10⁻⁴, cosine schedule, 60 epochs, batch 256. A few minutes on a laptop CPU |
| **Mesh out** | only the corrector's *change* is added to SMIRK's mesh: V′ = V + FLAME(c′) − FLAME(c), so SMIRK's own detail and pose stay |
| **Test** | the 6 test people, scored with **exactly the same scan pipeline** as the benchmark (7-landmark + ICP alignment, mean scan-to-mesh distance) |

**Why "image-free"?** After SMIRK, the corrector never looks at pixels again: it needs only 353 + 6 numbers. That is
why it is tiny (≈ 250 k weights), trains in minutes and runs in under a millisecond per photo.

**Two versions.** *Blind* (the main one) gets only the inputs above. *Damage-known* is also told which of the 14
damages it is and how strong (15 + 3 extra inputs), to test whether knowing the damage helps.
""")

code(r"""
fig = pt.pipeline([("Damaged photo", "e.g. R1 severity 2"), ("SMIRK", "unchanged\n(frozen)"), ("Codes (353)", "shape 300\nexp 50 · jaw 3"),
                   ("Corrector MLP", "+ 6 quality\nmeasures\n→ code nudge"), ("Corrected codes", "≈ what SMIRK\nsays on the\nclean photo"),
                   ("FLAME mesh", "scored against\nthe real scan")],
                  "The SMIRK code corrector (blind)", "p6_pipeline", color=RED)
plt.show()
TR = pd.read_pickle(CD / "smirk_train.pkl")
subj = TR.image_id.str[:3]
print(f"training table: {len(TR):,} (photo, condition) code pairs from {subj.nunique()} people; "
      f"{(TR.condition == 'clean').sum():,} clean, {(TR.condition != 'clean').sum():,} damaged")
""")

# ---------------------------------------------------------------------------------------------------------- 2 overall
md(r"""
## 2 · Result: about 70 % of the damage-induced error removed, clean photos unchanged

Original and corrected SMIRK on the same photos of the 6 test people. *Increase* = damaged score minus the same
photo's **original** clean score, so a perfect corrector would bring it to 0.
""")

code(r"""
a, b = D.inc_orig.mean(), D.inc_corr.mean()
vals = [CL.mean_mm_orig.mean(), CL.mean_mm_corr.mean(), D.mean_mm_orig.mean(), D.mean_mm_corr.mean()]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
bars = ax[0].bar(["clean\noriginal", "clean\ncorrected", "damaged\noriginal", "damaged\ncorrected"], vals, color=["#bbb", "#888", PINK, RED])
for r, v in zip(bars, vals): ax[0].text(r.get_x() + r.get_width() / 2, v + .005, f"{v:.3f}", ha="center")
ax[0].set_ylim(min(vals) * .95, max(vals) * 1.03); ax[0].set_ylabel("mean scan error (mm)"); ax[0].set_title("scan error")
ax[1].bar(["original SMIRK", "corrected SMIRK"], [a, b], color=[PINK, RED])
for i, v in enumerate([a, b]): ax[1].text(i, v + .002, f"+{v:.3f} mm", ha="center", fontweight="bold")
ax[1].set_title(f"damage-induced increase: {100 * (b - a) / a:+.0f} %"); ax[1].set_ylabel("damaged − clean (mm)")
plt.tight_layout(); plt.show()

m0, l0, h0 = boot(D.inc_orig); m1, l1, h1 = boot(D.inc_corr); g, gl, gh = boot(D.inc_orig - D.inc_corr)
p = wilcoxon(D.inc_orig, D.inc_corr).pvalue
dc = (CL.mean_mm_corr - CL.mean_mm_orig)
display(Markdown(f'''
| | value | 95 % interval |
|---|---|---|
| increase before correction | **+{m0:.3f} mm** | {l0:+.3f} to {h0:+.3f} |
| increase after correction | **+{m1:.3f} mm** | {l1:+.3f} to {h1:+.3f} |
| error removed per photo | **{g:.3f} mm** ({100 * g / m0:.0f} % of the increase) | {gl:.3f} to {gh:.3f} |
| damaged photos that improve | **{100 * (D.inc_corr < D.inc_orig).mean():.0f} %** of {len(D):,} | |
| Wilcoxon signed-rank, before vs after | p = {p:.1e} | |
| clean photos: change in scan error | **{dc.mean():+.4f} mm** (largest single change {dc.abs().max():.3f} mm) | {len(CL)} clean photos |
'''))
""")

md(r"""
**How to read it.** The damage makes SMIRK about 0.1 mm worse on average; after correction only about 0.03 mm of that
is left. The interval is narrow and the test is far below 0.05, so this is not luck. Clean photos stay where they
were: the corrector learned to do nothing when there is nothing to fix.

**Why 0.1 mm matters.** The scan error is dominated by the part of the face no model gets right (≈ 1.4 mm even on
clean photos), so damage shows up as a small *increase*. The mesh itself moves much more: notebook 4 showed SMIRK's
damaged meshes moving ≈ 1.4 mm from its own clean mesh. Part 5 shows the corrector cuts that movement too.
""")

# ---------------------------------------------------------------------------------------------------------- 3 per damage
md(r"""
## 3 · Which damages it fixes, and how the gain grows with strength
Left: damage-induced increase per damage type, before (light) and after (dark); the label is the change in the
damaged photos' scan error. Right: the increase by damage strength.
""")

code(r"""
gp = D.groupby("profile")[["inc_orig", "inc_corr", "mean_mm_orig", "mean_mm_corr"]].mean()
gp["removed"] = 100 * (1 - gp.inc_corr / gp.inc_orig)
gp = gp.sort_values("inc_orig")
fig, ax = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
y = np.arange(len(gp))
ax[0].barh(y + .2, gp.inc_orig, .4, color=PINK, label="original SMIRK")
ax[0].barh(y - .2, gp.inc_corr, .4, color=RED, label="corrected SMIRK")
ax[0].set_yticks(y); ax[0].set_yticklabels([f"{p} {PN[p]}" for p in gp.index]); ax[0].axvline(0, color="k", lw=.5)
for i, (p, r) in enumerate(gp.iterrows()):
    pct = 100 * (r.mean_mm_corr - r.mean_mm_orig) / r.mean_mm_orig
    ax[0].text(max(r.inc_orig, r.inc_corr, 0) + .008, i, f"{pct:+.1f} %", va="center",
               color=GREEN if pct < -1 else (RED if pct > 0 else "#555"), fontweight="bold")
ax[0].legend(loc="lower right"); ax[0].set_xlabel("damage-induced increase (mm)"); ax[0].set_title("per damage type (6 test people)")
s = D.groupby("severity")[["inc_orig", "inc_corr"]].mean()
ax[1].plot(s.index, s.inc_orig, "-o", color=PINK, lw=3, label="original"); ax[1].plot(s.index, s.inc_corr, "-o", color=RED, lw=3, label="corrected")
ax[1].fill_between(s.index, s.inc_corr, s.inc_orig, color=RED, alpha=.12)
ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("damage strength"); ax[1].set_ylabel("damage-induced increase (mm)"); ax[1].legend()
ax[1].set_title("the gain grows with damage strength")
plt.tight_layout(); plt.show()
top = gp[gp.inc_orig > .05].sort_values("removed", ascending=False)
display(Markdown("**Biggest damages for SMIRK, share of their increase removed:** " +
                 ", ".join(f"{p} {PN[p]} {r.removed:.0f} %" for p, r in top.iterrows())))
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 6.5))
lim = np.percentile(np.r_[D.inc_orig, D.inc_corr], [1, 99.5])
better = D.inc_corr < D.inc_orig
ax.scatter(D.inc_orig[better], D.inc_corr[better], s=6, alpha=.35, color=GREEN, label=f"improved ({better.mean() * 100:.0f} %)")
ax.scatter(D.inc_orig[~better], D.inc_corr[~better], s=6, alpha=.35, color=RED, label=f"worse ({(~better).mean() * 100:.0f} %)")
ax.plot(lim, lim, "k--", lw=1); ax.axhline(0, color=GREY, lw=.5); ax.axvline(0, color=GREY, lw=.5)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("increase before correction (mm)"); ax.set_ylabel("increase after correction (mm)")
ax.set_title("every damaged photo: below the line = the corrector helped"); ax.legend(markerscale=4)
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading.** The corrector helps most where SMIRK is hurt most: a restorer's output (R1), low resolution (C01),
defocus (C02) and the messaging re-share chain (C08) each lose about 80 % of their increase; low light (C05), the
damage that hurts SMIRK most in absolute terms, about 55 %. Mild damages (shadow R4, small rotations) barely change
SMIRK, so there is little to remove.

**Why only about half the photos improve when the average drops 70 %:** for mild damage SMIRK's mesh hardly moves,
so the change is a few hundredths of a millimetre either way (the cloud around the origin). The photos that damage
really hurts (the right of the plot) are where the corrector removes large amounts, and that is what the average
measures.
""")

# ---------------------------------------------------------------------------------------------------------- 4 three correctors
md(r"""
## 4 · Three correctors side by side
The same recipe trained three times: **SMIRK blind** (our main method), **SMIRK damage-known** (also told the damage
type and strength), and **DECA blind** (the same idea on DECA, the most-used model of the five).
""")

code(r"""
rows = {}
for name, (m, dk) in {"SMIRK blind (main)": ("smirk", False), "SMIRK damage-known": ("smirk", True), "DECA blind": ("deca", False)}.items():
    _, cl_, d_ = paired_corr(m, dk)
    rows[name] = {"clean before (mm)": cl_.mean_mm_orig.mean(), "clean after (mm)": cl_.mean_mm_corr.mean(),
                  "increase before (mm)": d_.inc_orig.mean(), "increase after (mm)": d_.inc_corr.mean(),
                  "share removed": 100 * (1 - d_.inc_corr.mean() / d_.inc_orig.mean()),
                  "photos improved": 100 * (d_.inc_corr < d_.inc_orig).mean(), "damaged photos": len(d_)}
    if name == "SMIRK damage-known": DK = d_
T3 = pd.DataFrame(rows).T
display(T3.style.format({c: "{:.3f}" for c in T3.columns[:4]} | {"share removed": "{:.0f} %", "photos improved": "{:.0f} %", "damaged photos": "{:.0f}"}))

b_ = D.groupby("profile").apply(lambda t: 100 * (1 - t.inc_corr.mean() / t.inc_orig.mean()))
k_ = DK.groupby("profile").apply(lambda t: 100 * (1 - t.inc_corr.mean() / t.inc_orig.mean()))
big = D.groupby("profile").inc_orig.mean().sort_values(ascending=False); big = big[big > .05].index
fig, ax = plt.subplots(figsize=(12, 3.8)); x = np.arange(len(big))
ax.bar(x - .2, b_[big], .4, color=RED, label="blind"); ax.bar(x + .2, k_[big], .4, color="#8c6bb1", label="damage-known")
ax.set_xticks(x, [f"{p}\n{PN[p]}" for p in big], fontsize=8); ax.set_ylabel("share of increase removed (%)"); ax.axhline(0, color="k", lw=.5)
ax.set_title("SMIRK: blind vs damage-known, damages that add more than 0.05 mm"); ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading.**
* **Knowing the damage does not help.** The blind corrector is as good as (slightly better than) the one that is told
  the damage. The six quality measures and the damaged codes already carry the information, so the corrector does
  not need a damage label, which is what you have in real life.
* **DECA gains less** because DECA is hurt less: its codes move less under damage, so there is less to undo. The
  method helps most for the model that needs it most.
""")

# ---------------------------------------------------------------------------------------------------------- 5 regions
md(r"""
## 5 · Region-aware view: where on the face does the corrector help?

One average over the whole face hides *where* the error is. Following REALY (Chai et al., ECCV 2022), the scan is
split into five regions drawn once on the scan layout (forehead, nose, mouth, cheeks, eyes), so each region covers the
same anatomy for every person. Two measurements per region:

* **Scan error by region** (notebook 4): how far the mesh is from the real scan in that region, after a separate
  alignment per region. It tells us **where damage hurts SMIRK**.
* **Movement (drift) by region:** how far the damaged mesh moved from SMIRK's *own clean-photo* mesh, after a
  similarity alignment. It does not need a scan, so it also works on our own photos (Part 8). It tells us **where
  the corrector pulls the mesh back**.
""")

code(r"""
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
case = pt.d.case(344, 1, "front"); gt = case.gt_vertices_tu(); Fg = pt.d.topology()["faces"]
RM = pt.region_masks()
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
uv = case.project(case.gt_vertices_camera()); ax[0].imshow(case.image()); ax[0].axis("off")
for name, mk in RM.items():
    ax[0].add_collection(PolyCollection(uv[Fg[mk[Fg].all(1)]], facecolors=pt.RCOL[name], edgecolors="none", alpha=0.42))
ax[0].set_title("the five regions on subject 344")
col = np.full((len(gt), 3), 0.85)
for name, mk in RM.items(): col[mk] = matplotlib.colors.to_rgb(pt.RCOL[name])
pt.render(ax[1], gt, Fg, colors=col, title="the same regions on the scan")
ax[1].legend([Patch(color=c) for c in pt.RCOL.values()], list(pt.RCOL), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=5, frameon=False)
plt.tight_layout(); plt.show()
""")

code(r"""
import glob
REG = list(pt.RCOL)
R = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(rt.KAGGLE / "k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv")))], ignore_index=True)
R = R[(R.protocol == "posed") & (R.score_status == "success") & (R.model == "smirk")].drop_duplicates(["image_id", "condition"])
cr = R[R.condition == "clean"].set_index("image_id")
DR = R[R.condition != "clean"].copy()
reg_inc = pd.Series({r: (DR[f"g_{r}"].to_numpy() - DR.image_id.map(cr[f"g_{r}"]).to_numpy()) for r in REG}).map(np.nanmean)

SCc = pd.read_csv(CD / "smirk_test_selfcompare_cw4.csv")
SCc = SCc[SCc.condition != "clean"]
SCc["profile"] = SCc.condition.str.split("_").str[0]
mv = SCc.groupby("when")[[f"s_{r}" for r in REG] + ["s_face"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(16, 4.6))
ax[0].bar(REG, reg_inc[REG], color=[pt.RCOL[r] for r in REG])
for i, r in enumerate(REG): ax[0].text(i, reg_inc[r] + .003, f"+{reg_inc[r]:.3f}", ha="center")
ax[0].set_ylabel("increase in scan error (mm)"); ax[0].set_title("where damage hurts SMIRK (scan error, per region)")
x = np.arange(len(REG))
ax[1].bar(x - .2, mv.loc["before", [f"s_{r}" for r in REG]], .4, color=PINK, label="original SMIRK")
ax[1].bar(x + .2, mv.loc["after", [f"s_{r}" for r in REG]], .4, color=RED, label="corrected SMIRK")
for i, r in enumerate(REG):
    b0, b1 = mv.loc["before", f"s_{r}"], mv.loc["after", f"s_{r}"]
    ax[1].text(i, max(b0, b1) + .04, f"{100 * (b1 - b0) / b0:+.0f} %", ha="center", color=GREEN, fontweight="bold")
ax[1].set_xticks(x, REG); ax[1].set_ylabel("movement from own clean mesh (mm)"); ax[1].legend()
ax[1].set_title("where the corrector pulls the mesh back (movement, per region)")
plt.tight_layout(); plt.show()
print("scan-error increase by region:", ", ".join(f"{r} +{reg_inc[r]:.3f}" for r in reg_inc.sort_values(ascending=False).index))
f0, f1 = mv.loc["before", "s_face"], mv.loc["after", "s_face"]
print(f"whole face: movement {f0:.2f} -> {f1:.2f} mm ({100 * (f1 - f0) / f0:+.0f} %) over {len(SCc) // 2:,} damaged photos")
""")

code(r"""
H = SCc.pivot_table(index="profile", columns="when", values=[f"s_{r}" for r in REG], aggfunc="mean")
Hp = pd.DataFrame({r: 100 * (H[(f"s_{r}", "after")] - H[(f"s_{r}", "before")]) / H[(f"s_{r}", "before")] for r in REG})
Hp = Hp.loc[H[("s_mouth", "before")].sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(Hp.values, cmap="RdYlGn_r", vmin=-50, vmax=10, aspect="auto")
ax.set_xticks(range(len(REG)), REG); ax.set_yticks(range(len(Hp)), [f"{p} {PN[p]}" for p in Hp.index])
for i in range(Hp.shape[0]):
    for j in range(Hp.shape[1]): ax.text(j, i, f"{Hp.values[i, j]:+.0f}%", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, label="change in movement after correction (%)")
ax.set_title("change in movement per damage × region (green = pulled back)")
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading.**
* **Scan error** rises most on the **forehead and cheeks** (left): the large, smooth areas whose position depends
  on the head's overall shape, which damage makes SMIRK misjudge.
* **Movement** is largest at the **mouth** (right), yet the mouth's scan error barely changes: SMIRK keeps the mouth
  inside the scan's mouth area but moves it around. The corrector reduces the movement in **every region**; nose
  (−38 %) and forehead (−32 %) most, the mouth least (−22 %), because damage can really hide whether the mouth is open.
* **Moving is not the same as getting worse.** The scan error (left) rises far less than the movement (right): the
  standard scan score hides most of what damage does to the mesh. The movement view is how we see the full effect.
""")

# ---------------------------------------------------------------------------------------------------------- 6 344 meshes
md(r"""
## 6 · Before and after on subject 344
The photos of subject 344 where the damage hurt SMIRK the most **and** the corrector recovered the most (one per
damage type, the four biggest gains). For each: the damaged photo, SMIRK on the clean photo, SMIRK on the damaged
photo, corrected SMIRK on the damaged photo, all coloured by distance to the real scan (blue close, red far).
""")

code(r"""
D344 = D[D.subject == 344].copy(); D344["gain"] = D344.inc_orig - D344.inc_corr
pick = D344[D344.inc_orig > 0.1].sort_values("gain", ascending=False).drop_duplicates("profile").head(4)
display(pick[["image_id", "condition", "clean_orig", "mean_mm_orig", "mean_mm_corr", "gain"]].round(3).rename(columns={
    "clean_orig": "clean (mm)", "mean_mm_orig": "damaged (mm)", "mean_mm_corr": "corrected (mm)", "gain": "recovered (mm)"}))
for _, r in pick.iterrows():
    img, cond = r.image_id, r.condition; s_, e_, v_ = img.split("_")
    its = [pt.aligned_item("smirk", pt.fit_dir("smirk", "clean", img), img, "clean"),
           pt.aligned_item("smirk", pt.fit_dir("smirk", cond, img), img, cond),
           pt.aligned_item("smirk", pt.CORR["smirk"] / cond / img, img, cond)]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
    ax[0].imshow(pt.photo(int(s_), int(e_), v_, cond)); ax[0].axis("off")
    ax[0].set_title(f"{cond.split('_')[0]} {PN[cond.split('_')[0]]}, strength {cond[-1]}\n344 · {pt.TEST_EXPR[int(e_)]} · {pt.VIEWS[v_]}", fontsize=10)
    for a_, it, t in zip(ax[1:], its, ["SMIRK · clean photo", "SMIRK · damaged photo", "corrected SMIRK · damaged photo"]):
        pt.render(a_, it["vertices"], it["faces"], colors=it["colors"], title=f"{t}\n{it['mean_mm']:.2f} mm")
    pt.colorbar(fig, ax[1:], vmax=5, label="distance to scan (mm)", shrink=.8, pad=.01)
    plt.show()
""")

md(r"""
### What the corrector does to the numbers
For the first case above: SMIRK's codes on the clean photo, on the damaged photo, and after correction (first 60
shape codes and all 50 expression codes). The corrector pulls the damaged codes back towards the clean ones.
""")

code(r"""
T = pd.read_pickle(CD / "smirk_test.pkl").set_index(["image_id", "condition"]).code
Z = np.load(CD / "smirk_test_corrected_cw4.npz", allow_pickle=True)
CZ = dict(zip(zip(Z["image_id"], Z["condition"]), Z["code"]))
r = pick.iloc[0]; c0, c1, c2 = T[(r.image_id, "clean")], T[(r.image_id, r.condition)], CZ[(r.image_id, r.condition)]
fig, ax = plt.subplots(2, 1, figsize=(16, 6))
for a_, sl, t in ((ax[0], slice(0, 60), "shape codes 1-60"), (ax[1], slice(300, 350), "expression codes 1-50")):
    k = np.arange(sl.stop - sl.start); w = .28
    a_.bar(k - w, c0[sl], w, color="#55a868", label="clean photo"); a_.bar(k, c1[sl], w, color=PINK, label="damaged photo")
    a_.bar(k + w, c2[sl], w, color=RED, label="damaged, corrected"); a_.axhline(0, color="k", lw=.5); a_.set_title(t, loc="left"); a_.set_xticks([])
ax[0].legend(ncol=3)
plt.suptitle(f"{r.image_id} · {r.condition}: distance of the codes to the clean codes {np.linalg.norm(c1 - c0):.2f} → {np.linalg.norm(c2 - c0):.2f}", fontsize=12)
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------------------- 7 restore-first
md(r"""
## 7 · Baseline: why not just restore the photo first?

The obvious alternative: clean the damaged photo with a face restorer, then run SMIRK on the restored photo. We
tried the two most used restorers, **GFPGAN** (Wang et al., CVPR 2021) and **CodeFormer** (Zhou et al., NeurIPS
2022), on all 12 photos of subject 344 under SMIRK's five worst damages (R1, C05, C08, R2, C01) × 3 strengths =
180 damaged photos, plus the 12 clean photos as a control. Every pipeline is scored with the same scan pipeline.
The corrector here is the damage-known version.
""")

code(r"""
RF = Path("/mnt/DataBunker/restore_first"); FSC = Path("/mnt/DataBunker/facescape_c_full")
DAM5 = ["R1", "C05", "C08", "R2", "C01"]; CONDS = ["clean"] + [f"{p}_s{s}" for p in DAM5 for s in (1, 2, 3)]
IDS = [f"344_{e:02d}_{v}" for e in (1, 2, 3, 19) for v in ("front", "left45", "right45")]
PIPES = {"smirk": "SMIRK", "smirk_corr": "SMIRK + corrector", "gfpgan": "GFPGAN → SMIRK", "gfpgan_corr": "GFPGAN → SMIRK → corrector",
         "codeformer": "CodeFormer → SMIRK", "codeformer_corr": "CodeFormer → SMIRK → corrector"}
PCOL = dict(zip(PIPES, [RED, PINK, "#4c72b0", "#9fb6dd", "#55a868", "#a6d3b0"]))
def ok(t): return t[(t.protocol == "posed") & (t.score_status == "success") & t.image_id.isin(IDS) & t.condition.isin(CONDS)]
S = rt.load_scores(); parts = {"smirk": ok(S[S.model == "smirk"]), "smirk_corr": ok(rt.load_corrected("smirk", damage_known=True))}
for k in ("gfpgan", "gfpgan_corr", "codeformer", "codeformer_corr"): parts[k] = ok(pd.read_csv(RF / k / "scores.csv"))
L = pd.concat([t[["image_id", "condition", "mean_mm"]].assign(pipe=k) for k, t in parts.items()], ignore_index=True).drop_duplicates(["pipe", "image_id", "condition"])
CLEAN = L[(L["pipe"] == "smirk") & (L.condition == "clean")].set_index("image_id").mean_mm
L["inc"] = L.mean_mm - L.image_id.map(CLEAN); L["profile"] = L.condition.str.split("_").str[0]

IMG = "344_01_front"
def rphoto(kind, c):
    p = (FSC / "subjects/344/1_neutral/front" / ("clean.png" if c == "clean" else f"degraded/{c}.png")) if kind == "damaged" else RF / "images" / kind / IMG / f"{c}.png"
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
show = ["clean"] + [f"{p}_s3" for p in DAM5]
fig, axs = plt.subplots(3, len(show), figsize=(2.6 * len(show), 8))
for j, c in enumerate(show):
    for i, kind in enumerate(("damaged", "gfpgan", "codeformer")):
        axs[i, j].imshow(rphoto(kind, c)); axs[i, j].set_axis_off()
        axs[i, j].set_title(f"{'input' if kind == 'damaged' else kind} · {c if c == 'clean' else c[:-3] + ' ' + PN[c[:-3]]}", fontsize=8)
plt.suptitle("the restored photos look much better to a person…", y=1.0); plt.tight_layout(); plt.show()
""")

code(r"""
W = L.pivot_table(index=["image_id", "condition"], columns="pipe", values="inc").dropna().reset_index()
W["profile"] = W.condition.str.split("_").str[0]; dm = W[W.condition != "clean"]
A = dm[list(PIPES)].mean()
fig, ax = plt.subplots(1, 2, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
ax[0].barh(range(len(PIPES))[::-1], A[list(PIPES)], color=[PCOL[k] for k in PIPES])
ax[0].set_yticks(range(len(PIPES))[::-1], list(PIPES.values())); ax[0].axvline(0, color="k", lw=.6)
for i, k in enumerate(PIPES): ax[0].text(A[k] + .005, len(PIPES) - 1 - i, f"{A[k]:+.3f} mm", va="center", fontweight="bold")
ax[0].set_xlabel("extra scan error vs SMIRK on the clean photo (mm)"); ax[0].set_title(f"…but the mesh gets worse ({len(dm)} photos, all pipelines)")
G = dm.groupby("profile")[list(PIPES)].mean().reindex(DAM5)
G.rename(columns=PIPES).plot.bar(ax=ax[1], color=[PCOL[k] for k in PIPES], width=.85); ax[1].axhline(0, c="k", lw=.6)
ax[1].set_xticklabels([f"{p}\n{PN[p]}" for p in G.index], rotation=0, fontsize=8); ax[1].legend(fontsize=7, ncol=3)
ax[1].set_ylabel("extra scan error (mm)"); ax[1].set_title("per damage, lower is better")
plt.tight_layout(); plt.show()

found = {PIPES[k]: int(((L["pipe"] == k) & (L.condition != "clean")).sum()) for k in ("smirk", "gfpgan", "codeformer")}
cl = W[W.condition == "clean"][list(PIPES)].mean()
display(Markdown(f'''
| | SMIRK | SMIRK + corrector | GFPGAN → SMIRK | CodeFormer → SMIRK |
|---|---|---|---|---|
| extra error on damaged photos | +{A['smirk']:.3f} mm | **+{A['smirk_corr']:.3f} mm ({100 * (1 - A['smirk_corr'] / A['smirk']):.0f} % removed)** | +{A['gfpgan']:.3f} mm | +{A['codeformer']:.3f} mm |
| restoring a **clean** photo (control) | 0 | {cl['smirk_corr']:+.3f} mm | {cl['gfpgan']:+.3f} mm | {cl['codeformer']:+.3f} mm |
| faces found on the 180 damaged photos | {found['SMIRK']} | {found['SMIRK']} | {found['GFPGAN → SMIRK']} | {found['CodeFormer → SMIRK']} |
'''))
""")

md(r"""
**Reading.**
* **Restoring first makes the mesh worse**, not better, even though the photos look better. A restorer paints a
  plausible, generic face: it sharpens edges, smooths skin and redraws eyes and mouth from what faces usually look
  like, and that changes the shape SMIRK reads. Even an **undamaged** photo gets worse after restoration (the control row).
* **Our corrector removes most of the damage** on the same photos, with no image model at all.
* **What restoring is good for:** finding the face. SMIRK finds a face on far more damaged photos after restoration.
  So the two are complementary: restore only to *detect* the face, then build the mesh from the original photo and
  correct it. That combination is future work.
""")

# ---------------------------------------------------------------------------------------------------------- 8 own photos
md(r"""
## 8 · Our own photos (no scan)
Six photos taken outside the lab (phones, different light, different people), damaged with SMIRK's five worst damages
at three strengths. There is no 3D scan, so the measure is **movement**: how far the damaged mesh is from SMIRK's mesh
of the clean photo (median over face points, after similarity alignment). Lower = closer to what the clean photo gives.

For these photos the corrector changes only **expression and jaw** (353 → 53 numbers), not identity. Faces in the
wild differ more from FaceScape's 32 training people than the test people do, and correcting identity moved even the
clean photos; expression and jaw carry most of the damage anyway (Part 5).
""")

code(r"""
# newest own-photos cache (6 photos incl. the author's); the main checkout may hold an older 5-photo one
WILD = max((p for p in (BASE / ".claude/worktrees/scoring-jobs-handoff-c37dab/prepared_for_demo/viewer/cache/wild",
                        BASE / "prepared_for_demo/viewer/cache/wild") if (p / "index.json").is_file()),
           key=lambda p: len(json.loads((p / "index.json").read_text())["photos"]))
IX = json.loads((WILD / "index.json").read_text())
rows = [(IX["names"][n], c, v["orig"], v["corr"]) for n, dd in IX["drift"].items() for c, v in dd.items() if c != "clean"]
OW = pd.DataFrame(rows, columns=["photo", "condition", "original", "corrected"]); OW["profile"] = OW.condition.str[:-3]
n_all = len(IX["photos"]) * (len(IX["conditions"]) - 1)
m0, m1 = OW.original.mean(), OW.corrected.mean()
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
P = OW.groupby("photo")[["original", "corrected"]].mean()
x = np.arange(len(P)); ax[0].bar(x - .2, P.original, .4, color=PINK, label="original SMIRK"); ax[0].bar(x + .2, P.corrected, .4, color=RED, label="corrected")
ax[0].set_xticks(x, P.index); ax[0].set_ylabel("movement from clean mesh (mm)"); ax[0].legend(); ax[0].set_title("per photo")
Q = OW.groupby("profile")[["original", "corrected"]].mean().reindex(DAM5)
x = np.arange(len(Q)); ax[1].bar(x - .2, Q.original, .4, color=PINK); ax[1].bar(x + .2, Q.corrected, .4, color=RED)
ax[1].set_xticks(x, [f"{p}\n{PN[p]}" for p in Q.index], fontsize=8); ax[1].set_title("per damage")
plt.tight_layout(); plt.show()
clean_move = np.mean([dd["clean"]["corr"] for dd in IX["drift"].values() if "clean" in dd])
display(Markdown(f'''* **{len(OW)}** damaged photos with a mesh out of {n_all} (no face found on {len(IX.get("missing", []))}).
* Movement **{m0:.2f} → {m1:.2f} mm ({100 * (m1 - m0) / m0:+.0f} %)**; better on **{(OW.corrected < OW.original).sum()} of {len(OW)}**.
* Side effect: on the clean photos the corrector moves the mesh by {clean_move:.2f} mm on average (it was trained on FaceScape faces only).'''))
""")

md(r"""
### One of our photos, mesh by mesh (the author's own photo; the others are shown as numbers only)
Each mesh is coloured by how far it moved from SMIRK's mesh of the clean photo (blue = not moved, red = moved 3 mm+).
""")

code(r"""
who = "satya"
cases = [c for c in ("R1_s3", "C08_s3", "R2_s3") if (WILD / who / f"{c}_orig.ply").is_file()]
fig, axs = plt.subplots(len(cases), 3, figsize=(12, 4.2 * len(cases)))
for i, c in enumerate(cases):
    ph = WILD / who / f"{c}.jpg"
    if ph.is_file(): axs[i, 0].imshow(cv2.cvtColor(cv2.imread(str(ph)), cv2.COLOR_BGR2RGB))
    axs[i, 0].axis("off"); axs[i, 0].set_title(f"{c[:-3]} {PN[c[:-3]]}, strength {c[-1]}")
    for j, tag in enumerate(("orig", "corr")):
        v, f, _ = rt.read_ply(WILD / who / f"{c}_{tag}.ply"); dr = np.fromfile(WILD / who / f"{c}_{tag}.drift", np.float32)
        pt.render(axs[i, j + 1], v, f, colors=pt.heat(dr, 3.0),
                  title=f"{'SMIRK' if tag == 'orig' else 'corrected SMIRK'}\nmedian movement {np.median(dr):.2f} mm")
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------------------- 9 limits + summary
md(r"""
## 9 · Limits (say these before someone asks)
* **No mesh, no repair.** The corrector fixes meshes; it cannot help the ≈ 10 % of damaged photos where SMIRK finds
  no face. Restoration helps detection (Part 7), which points to a combined pipeline.
* **The target is SMIRK's own clean result.** The corrector can at best bring a damaged photo back to what SMIRK gives
  on the clean photo; it cannot get closer to the true face than that. Training against the scans is the next step.
* **Small test set.** 6 test people (72 photos × 43 versions); the confidence intervals reflect photos, not a large
  population. Own photos have no scan, so they only measure consistency.
* **Synthetic damage.** The 14 damages are realistic simulations, not real damaged photos with matching scans.
* **Gains in mm are small** because damage moves SMIRK's scan score by only ≈ 0.1 mm; the movement view (Part 5)
  shows the larger effect on the mesh itself.
""")

code(r"""
f0, f1 = mv.loc["before", "s_face"], mv.loc["after", "s_face"]
display(Markdown(f'''## Summary
* **Method:** a 250 k-weight MLP on SMIRK's 353 codes + 6 photo-quality numbers; trained in minutes on 32 other people;
  no pixels, no scans and no damage label needed at test time.
* **Main result (6 unseen people, {len(D):,} damaged photos):** damage-induced scan error **+{D.inc_orig.mean():.3f} → +{D.inc_corr.mean():.3f} mm
  ({100 * (1 - D.inc_corr.mean() / D.inc_orig.mean()):.0f} % removed)**, {100 * (D.inc_corr < D.inc_orig).mean():.0f} % of photos improve (mild damages barely move either way); clean photos change by {dc.mean():+.4f} mm.
* **Strongest where it matters:** about 80 % removed for R1, C01, C02 and C08, and the gain grows with damage strength.
* **Blind = damage-known:** no damage label is needed. **DECA:** {T3.loc['DECA blind', 'share removed']:.0f} % (DECA is hurt less).
* **Whole mesh:** movement from the clean mesh {f0:.2f} → {f1:.2f} mm ({100 * (f1 - f0) / f0:+.0f} %), lower in every face region.
* **Beats restore-first:** on subject 344, +{A['smirk_corr']:.3f} mm with the corrector vs +{A['gfpgan']:.3f} (GFPGAN) and +{A['codeformer']:.3f} (CodeFormer) mm.
* **Own photos (no scan):** movement {m0:.2f} → {m1:.2f} mm ({100 * (m1 - m0) / m0:+.0f} %), better on {(OW.corrected < OW.original).sum()} of {len(OW)}.'''))
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
