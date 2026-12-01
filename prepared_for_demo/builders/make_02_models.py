"""Generate one degradation notebook per model: prepared_for_demo/archive/notebooks/02_<model>_degradations.ipynb.

    .venv-linux/bin/python prepared_for_demo/builders/make_02_models.py            # all models
    .venv-linux/bin/python prepared_for_demo/builders/make_02_models.py deca       # one

Same simple layout for every model, built around subject 344 (pink cap, publishable), then the numbers over all 6
test people. Error maps come from the cache written by precompute_errors.py. Executed copies stay local.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

ABOUT = {
    "vits": ("RealDenseFace ViT-S", "2025, dense model",
             "A Vision Transformer (ViT-Small) looks at a 512×512 face crop and predicts, for every one of FLAME's 5,023 "
             "vertices, where it lies in the image and how deep it is, plus how sure it is (log-variance). A FLAME "
             "fitting step (the CUDA solver) then finds the FLAME shape, expression and pose that best match those "
             "predictions. Detailed when the photo is good; it reads fine pixel detail, so damage can hurt it."),
    "vitb": ("RealDenseFace ViT-B", "2025, dense model (bigger)",
             "Same as ViT-S with a larger transformer (ViT-Base): more capacity, slower."),
    "deca": ("DECA", "2021, FLAME regressor",
             "A ResNet-50 looks at a 224×224 crop and directly outputs FLAME codes: 100 shape, 50 expression, 6 pose, "
             "3 camera, 50 texture and 27 lighting numbers. The mesh is FLAME evaluated with those codes. Coarse but "
             "stable: shrinking the face to 224 px throws away the fine detail that damage destroys."),
    "emoca": ("EMOCA v2", "2022, DECA + emotion-aware expression encoder",
              "DECA's shape/pose/camera encoder (identical weights, checked bit for bit) plus a second ResNet-50 trained "
              "with an emotion-recognition loss that outputs the 50 expression codes. Same neutral face as DECA; "
              "different expressions."),
    "mica": ("MICA", "2022, identity-only",
             "A face-recognition network (ArcFace, 112×112 input) produces a 512-number identity code; a small network "
             "maps it to 300 FLAME shape codes. It predicts the neutral identity only (no expression), so on the "
             "'posed' protocol it is compared with its neutral face."),
    "smirk": ("SMIRK", "2024, FLAME regressor with neural-render training",
              "Three small MobileNet-v3 encoders on a 224×224 MediaPipe-landmark crop predict FLAME shape (300), "
              "expression (50), jaw, eyelids, pose and camera. Trained by re-rendering the face and comparing with the "
              "photo, which makes expressions more faithful than DECA's."),
    "hrn": ("HRN", "2023, hierarchical BFM model",
            "A ResNet-50 predicts BFM (Basel Face Model) coefficients for a coarse face; then a mid-frequency "
            "deformation map and a high-frequency displacement map add detail in UV space. Different mesh family (BFM, "
            "35,709 vertices) from the FLAME models; scored the same way after alignment."),
}


def cells(model):
    name, year, about = ABOUT[model]
    out = [
        md(f"""# {name} under degradation

**{name}** ({year}). {about}

**What this notebook shows, in order**
1. How often {name} produced a mesh at all, per kind of damage.
2. Subject 344 on clean photos: every expression and camera view, with the error map of each mesh.
3. A tour of all 14 kinds of damage on her neutral front photo: the original on the left, then strength s1, s2, s3.
4. One table with all 516 of her photos (4 expressions × 3 views × 43 versions).
5. A 3D explorer cell.
6. The numbers over all 6 test people: how much the error grows under each damage, with confidence intervals.

**How to read an error map:** the face is drawn from the front using the real scan; each dot is one of the 11,783
scored scan points, coloured by how far {name}'s surface is from it after alignment (blue 0 mm → red ≥ 5 mm). The
number above each map is the mean (the photo's scan error)."""),
        code(f'''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import demo_tools as d
from src.facescape import report
from src.robustness.profiles import PROFILES
MODEL, NAME, SUBJECT = "{model}", "{name}", 344
pd.set_option("display.width", 200)
CACHE = np.load(f"/mnt/DataBunker/demo_cache/errors_{{MODEL}}_{{SUBJECT}}_posed.npz")
ERR = {{k: CACHE[k].astype(float) for k in CACHE.files if k != "__notes__"}}
NOTES = dict(line.split("\\t", 1) for line in CACHE["__notes__"]) if "__notes__" in CACHE.files else {{}}
gt0 = d.case(SUBJECT, 1, "front").gt_vertices_tu()[d.face_mask()]
XY = gt0[:, :2]
print(f"{{NAME}}: {{len(ERR)}} error maps cached for subject {{SUBJECT}}; {{len(NOTES)}} without a map")

def emap(ax, cond, iid, title=None, vmax=5):
    e = ERR.get(f"{{cond}}|{{iid}}")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    if e is None:
        ax.text(0.5, 0.5, "no mesh\\n" + NOTES.get(f"{{cond}}|{{iid}}", "")[:40], ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="crimson"); return None
    sc = ax.scatter(XY[:, 0], XY[:, 1], c=e, s=0.25, cmap="turbo", vmin=0, vmax=vmax)
    ax.set_title(f"{{title + chr(10) if title else ''}}{{e.mean():.2f}} mm", fontsize=9)
    return sc

def photo(ax, cond, iid, title=None):
    s, e, v = iid.split("_"); ax.imshow(d.case(s, e, v, cond).image()); ax.axis("off")
    if title: ax.set_title(title, fontsize=9)'''),

        md("## 1. Did it produce a mesh? (all 6 test people, 3,096 photos)"),
        code('''F = report.prefer_local(report.collect("fits.csv"))
F = F[F.model == MODEL]
if len(F):
    print(f"{NAME}: {int((F.fit_status == 'success').sum())} of {len(F)} photos produced a mesh")
    t = F.assign(failed=F.fit_status.ne("success")).groupby("profile").failed.agg(["sum", "count"])
    t["failed %"] = (100 * t["sum"] / t["count"]).round(1)
    display(t.rename(columns={"sum": "no mesh", "count": "photos"}).T)
else:
    print("no fit records downloaded yet for", MODEL)'''),
        md("Failures are almost always *no face detected* (very dark or heavily destroyed photos). A missing mesh is "
           "reported as missing, never scored as zero."),

        md("## 2. Subject 344, clean photos: every expression and view\nLeft of each pair: the photo. Right: the error map of the mesh made from it."),
        code('''exprs = [(1, "neutral"), (2, "smile"), (3, "mouth_stretch"), (19, "brow_raiser")]
fig, ax = plt.subplots(4, 6, figsize=(16, 11.5))
for i, (e, en) in enumerate(exprs):
    for j, view in enumerate(["left45", "front", "right45"]):
        iid = f"{SUBJECT}_{e:02d}_{view}"
        photo(ax[i, 2 * j], "clean", iid, f"{en} · {view}")
        sc = emap(ax[i, 2 * j + 1], "clean", iid)
fig.colorbar(sc, ax=ax, shrink=0.5, label="scan error (mm)")
plt.suptitle(f"{NAME} on clean photos of subject {SUBJECT}", fontsize=14); plt.show()'''),

        md("""## 3. The 14 kinds of damage, one by one (neutral, front camera)

Each block: top row the photo (original on the left, then s1 mild → s3 strong), bottom row the error map of the
mesh made from that photo. Watch where the map turns red and whether the number grows with strength."""),
        code('''iid = f"{SUBJECT}_01_front"
for code in PROFILES:
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.6))
    photo(ax[0, 0], "clean", iid, "original (clean)"); sc = emap(ax[1, 0], "clean", iid)
    for j in (1, 2, 3):
        cond = f"{code}_s{j}"; photo(ax[0, j], cond, iid, f"{cond}"); sc = emap(ax[1, j], cond, iid) or sc
    if sc is not None: fig.colorbar(sc, ax=ax[1, :], shrink=0.9, label="scan error (mm)")
    plt.suptitle(f"{code} · {PROFILES[code].name}: {PROFILES[code].scenario}", fontsize=12); plt.show()'''),

        md("## 4. All 516 of her photos in one table (scan error, mm)\nRows: the 43 versions (clean first). Columns: expression × view. Grey = no mesh."),
        code('''conds = ["clean"] + [f"{c}_s{s}" for c in PROFILES for s in (1, 2, 3)]
cols = [f"{SUBJECT}_{e:02d}_{v}" for e, _ in exprs for v in ("left45", "front", "right45")]
T = pd.DataFrame([[ERR[f"{c}|{i}"].mean() if f"{c}|{i}" in ERR else np.nan for i in cols] for c in conds],
                 index=conds, columns=[i.split("_", 1)[1] for i in cols])
T.round(2).style.background_gradient(cmap="RdYlGn_r", axis=None, vmin=T.min().min(), vmax=T.max().max()).format("{:.2f}", na_rep="—")'''),
        code('''inc = (T.drop("clean") - T.loc["clean"]).mean(axis=1).sort_values(ascending=False)
print(f"Clean error of subject {SUBJECT} (mean of 12 photos): {T.loc['clean'].mean():.2f} mm")
print("Largest increases for her (mm over the same clean photo):"); print(inc.head(6).round(3).to_string())
print("\\nSmallest:"); print(inc.tail(4).round(3).to_string())'''),

        md("""## 5. Explore in 3D
Change the three values and run the cell: it opens the original scan, then the mesh from the clean photo and from
s1, s2, s3 of the chosen damage, coloured by error (colour bar on the right, original photo pinned on the left)."""),
        code('''EXPRESSION, VIEW, DAMAGE = 1, "front", "C05"          # e.g. 2 / "left45" / "R1"
iid = f"{SUBJECT}_{EXPRESSION:02d}_{VIEW}"
items = [d.gt_item(SUBJECT, EXPRESSION, VIEW, "texture")]
for cond in ["clean"] + [f"{DAMAGE}_s{s}" for s in (1, 2, 3)]:
    try:
        items.append(d.prediction_item(MODEL, cond, iid))
    except Exception as e:  # noqa: BLE001
        print(cond, "->", e)
d.show(items, title=f"{NAME} · {iid} · {DAMAGE}", columns=5, legend=d.ERROR_LEGEND)'''),

        md("""## 6. All 6 test people: how much does damage cost?

**Paired increase** = error on the damaged photo − error on the same clean photo (same person, expression, view),
averaged. Bars show the mean with a 95% bootstrap confidence interval; a bar whose interval stays above 0 is a real
increase, not noise."""),
        code('''S = report.prefer_local(report.collect("scores.csv"))
P = S[(S.model == MODEL) & (S.protocol == "posed") & (S.score_status == "success")]
if len(P):
    Dp = report.paired_degradation(P).dropna(subset=["delta_mean_mm"])
    print(f"{NAME}: clean scan error {P[P.condition == 'clean'].mean_mm.mean():.3f} mm over "
          f"{(P.condition == 'clean').sum()} clean photos of {P.subject.nunique()} people")
    rng = np.random.default_rng(0)
    rows = []
    for cond, g in Dp.groupby("condition"):
        x = g.delta_mean_mm.to_numpy(); boots = rng.choice(x, (2000, len(x))).mean(1)
        rows.append({"condition": cond, "profile": cond.split("_")[0], "severity": int(cond[-1]), "mean": x.mean(),
                     "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5), "n": len(x)})
    B = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(16, 4.8))
    colors = {1: "#9ecae1", 2: "#4292c6", 3: "#08519c"}
    for k, (_, r) in enumerate(B.sort_values(["profile", "severity"]).iterrows()):
        x = k + list(PROFILES).index(r.profile) * 0.8
        ax.bar(x, r["mean"], color=colors[r.severity], width=0.9)
        ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], color="k", lw=0.8, capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ticks = [B[B.profile == p].index for p in PROFILES]
    ax.set_xticks([k * 3.8 + 1 for k in range(len(PROFILES))]); ax.set_xticklabels(list(PROFILES))
    ax.set_ylabel("extra scan error vs clean (mm)"); ax.set_title(f"{NAME}: cost of each damage (light → dark = s1 → s3)")
    plt.show()
    sig = B[B.lo > 0]
    print(f"{len(sig)} of {len(B)} damage settings make {NAME} significantly worse (95% interval above 0).")
    print("Worst five:"); print(B.sort_values("mean", ascending=False).head(5)[["condition", "mean", "lo", "hi", "n"]].round(3).to_string(index=False))
else:
    print("no scores for", MODEL, "yet")'''),
    ]
    if model == "vits":
        out += [
            md("""## 7. ViT-S vs ViT-B: does the bigger transformer help?

ViT-B is RealDenseFace with a **Vision Transformer Base** backbone (about 86 M parameters, 640 GFLOPs per image)
instead of **Small** (about 22 M parameters, 287 GFLOPs). Same training data, same FLAME fitting. We only have ViT-B
on 774 photos (people 344/350/352, mouth stretch and brow raiser), so the comparison uses exactly those photos for both."""),
            code('''V = S[(S.model.isin(["vits", "vitb"])) & (S.protocol == "posed") & (S.score_status == "success")]
shared = V.groupby(["image_id", "condition"]).model.nunique().pipe(lambda s: s[s == 2]).index
V = V.set_index(["image_id", "condition"]).loc[shared].reset_index()
if len(V):
    t = V.pivot_table(index="profile", columns="model_name", values="mean_mm", aggfunc="mean")
    display(t.round(3))
    t.plot.bar(figsize=(12, 3.8), ylabel="scan error (mm)", title=f"ViT-S vs ViT-B on the same {len(shared)} photos"); plt.show()
else:
    print("ViT-B scores not available yet (vitb-e3-19 still downloading)")'''),
        ]
    return out


if __name__ == "__main__":
    for m in (sys.argv[1:] or ["vits", "deca", "emoca", "mica", "smirk", "hrn"]):
        print(save(HERE / "archive" / "notebooks" / f"02_{m}_degradations.ipynb", cells(m)))
