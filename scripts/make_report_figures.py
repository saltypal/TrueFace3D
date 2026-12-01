"""Figures and tables for the Stage 1 report (Journal.md and the Amrita-template report).

    OMP_NUM_THREADS=1 FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/python scripts/make_report_figures.py

Writes PNG figures (300 dpi) and CSV tables to /mnt/DataBunker/TrueFace3D/report/{figures,tables}. Numbers come from
the same score files and helpers as prepared_for_demo/benchmark_results.ipynb, so they match the notebooks. Only
subject 344 (FaceScape publishable list) and the author's own photo appear as images.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "prepared_for_demo"))
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
import demo_tools as d  # noqa: E402
import results_tools as rt  # noqa: E402
from src.robustness.profiles import PROFILES  # noqa: E402

OUT = HERE / "report"; FIG = OUT / "figures"; TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150})
M5 = rt.ALL; M4 = rt.MODELS; NAMES = {m: d.NAMES[m] for m in M5}
COL = dict(zip(M5, ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#937860"]))
PNAME = {p: getattr(PROFILES[p], "name", p).replace("_", " ") for p in PROFILES}
PROF = list(PROFILES)
FSC = Path("/mnt/DataBunker/facescape_c_full")


def save(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight"); plt.close(fig); print("figure", name, flush=True)


# ------------------------------------------------------------------ data (same as benchmark_results.ipynb)
S = rt.load_scores(); F = rt.load_fits(); P = S[S.protocol == "posed"]
C = rt.paired(P, models=M5); D = C[C.condition != "clean"]
SC = pd.read_csv(rt.LOCAL / "self_compare.csv"); SC = SC[SC.status == "ok"]


def model_table():
    from scipy.stats import wilcoxon
    rows = {}
    for m in M5:
        x = D[D.model == m].delta_mm.to_numpy(); lo, hi = rt.bootstrap_ci(x)
        clean = C[(C.model == m) & (C.condition == "clean")].mean_mm.mean()
        rows[NAMES[m]] = {"clean_mm": clean, "increase_mm": x.mean(), "ci_lo": lo, "ci_hi": hi, "increase_pct": 100 * x.mean() / clean,
                          "wilcoxon_p": wilcoxon(x).pvalue, "no_mesh_pct": 100 * (F[F.model == m].fit_status != "success").mean(),
                          "worse_0.5mm_pct": 100 * (x > 0.5).mean(),
                          "drift_mm": SC[SC.model == m].s_face.mean() if m in M4 else np.nan,
                          "worst10_share_pct": 100 * np.sort(x)[::-1][: int(.1 * len(x))].sum() / x[x > 0].sum()}
    H = pd.DataFrame(rows).T
    H.to_csv(TAB / "tab_models.csv", float_format="%.4f")
    n = {"clean_photos": int(C[C.condition == "clean"].image_id.nunique()), "damaged_per_model": int(len(D) // len(M5))}
    (TAB / "common_set.json").write_text(json.dumps(n))
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1))
    names = [NAMES[m] for m in M5]; cols = [COL[m] for m in M5]
    axs[0].bar(names, H.clean_mm, color=cols); axs[0].set_title("(a) clean scan error (mm)")
    axs[1].bar(names, H.increase_mm, yerr=[H.increase_mm - H.ci_lo, H.ci_hi - H.increase_mm], capsize=3, color=cols)
    axs[1].set_title("(b) paired increase under damage (mm, 95% CI)")
    axs[2].bar(names, H.no_mesh_pct, color=cols); axs[2].set_title("(c) no mesh: face not found (%)")
    for ax in axs: ax.tick_params(axis="x", rotation=30); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); save(fig, "fig_models.png")
    return H


def damage_matrix():
    D2 = D.assign(profile=D.condition.str.split("_").str[0])
    Mx = D2.pivot_table(index="profile", columns="model", values="delta_mm")[M5].reindex(PROF)
    Mx.rename(columns=NAMES).to_csv(TAB / "tab_damage_matrix.csv", float_format="%.4f")
    Ms = D.pivot_table(index="condition", columns="model", values="delta_mm")[M5]
    Ms.rename(columns=NAMES).to_csv(TAB / "tab_damage_matrix_by_strength.csv", float_format="%.4f")
    fig, ax = plt.subplots(figsize=(3.5, 4.2))
    im = ax.imshow(Mx.to_numpy(), cmap="coolwarm", vmin=-.35, vmax=.35, aspect="auto")
    ax.set_xticks(range(len(M5)), [NAMES[m] for m in M5], rotation=30); ax.set_yticks(range(len(Mx)), [f"{p} {PNAME[p]}" for p in Mx.index])
    for i in range(Mx.shape[0]):
        for j in range(len(M5)):
            ax.text(j, i, f"{Mx.iat[i, j]:+.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=ax, shrink=.6, label="paired increase (mm), mean of 3 strengths")
    plt.tight_layout(); save(fig, "fig_damage_heatmap.png")
    fig, axs = plt.subplots(3, 5, figsize=(7.16, 4.6), sharey=True)
    for ax, p in zip(axs.ravel(), PROF):
        for m in M5:
            g = C[(C.model == m) & ((C.profile == p) | (C.condition == "clean"))].groupby("severity").delta_mm.mean()
            ax.plot(g.index, g.to_numpy(), "o-", ms=2.5, lw=1, color=COL[m], label=NAMES[m])
        ax.axhline(0, c="k", lw=.4); ax.set_title(f"{p} {PNAME[p]}", fontsize=7); ax.set_xticks([0, 1, 2, 3], ["0", "s1", "s2", "s3"])
        ax.grid(alpha=.25)
    axs[-1, -1].set_axis_off(); axs[0, 0].set_ylabel("increase (mm)"); axs[1, 0].set_ylabel("increase (mm)"); axs[2, 0].set_ylabel("increase (mm)")
    axs[0, 0].legend(fontsize=5.5, loc="upper left")
    plt.tight_layout(); save(fig, "fig_severity.png")


def drift_vs_error():
    regs = ["forehead", "nose", "mouth", "cheeks", "eyes", "face"]
    mvr = SC[SC.model.isin(M4)].groupby("model")[[f"s_{r}" for r in regs]].mean().reindex(M4)
    mvr.rename(index=NAMES).to_csv(TAB / "tab_drift_regions.csv", float_format="%.4f")
    inc = D.groupby("model").delta_mm.mean()
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2))
    w = .2
    for k, m in enumerate(M4):
        axs[0].bar(np.arange(len(regs)) + (k - 1.5) * w, mvr.loc[m].to_numpy(), w, color=COL[m], label=NAMES[m])
    axs[0].set_xticks(range(len(regs)), regs); axs[0].set_ylabel("drift (mm)"); axs[0].legend(ncol=2); axs[0].set_title("(a) drift from own clean mesh, per region")
    x = [mvr.loc[m, "s_face"] for m in M4]; y = [inc[m] for m in M4]
    axs[1].scatter(x, y, c=[COL[m] for m in M4], s=30)
    for m, a, b in zip(M4, x, y): axs[1].annotate(NAMES[m], (a, b), fontsize=7, xytext=(4, 2), textcoords="offset points")
    axs[1].set_xlabel("drift from own clean mesh (mm)"); axs[1].set_ylabel("scan-error increase (mm)"); axs[1].grid(alpha=.3)
    axs[1].set_title("(b) moving is not the same as getting worse")
    plt.tight_layout(); save(fig, "fig_drift_vs_error.png")


def damages_photo():
    show = ["clean"] + [f"{p}_s3" for p in PROF]
    fig, axs = plt.subplots(3, 5, figsize=(7.16, 4.5))
    for ax, c in zip(axs.ravel(), show):
        p = FSC / "subjects/344/1_neutral/front" / ("clean.png" if c == "clean" else f"degraded/{c}.png")
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        ax.imshow(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA if im.shape[0] > 256 else cv2.INTER_NEAREST))
        ax.set_title("clean" if c == "clean" else f"{c[:3].rstrip('_')} {PNAME[c[:3].rstrip('_')]}", fontsize=6.5); ax.set_axis_off()
    plt.tight_layout(); save(fig, "fig_damages_344.png")


def corrector():
    out = {}
    for m in ("deca", "smirk"):
        for tag, kw in (("blind", {}), ("damage-known", {"damage_known": True})):
            if tag == "damage-known" and m != "smirk":
                continue
            cor = rt.load_corrected(m, **kw)
            o = P[(P.model == m) & (P.score_status == "success")][["image_id", "condition", "mean_mm"]]
            x = o.merge(cor[["image_id", "condition", "mean_mm"]], on=["image_id", "condition"], suffixes=("", "_cor"))
            cl = x[x.condition == "clean"].set_index("image_id")
            dm = x[x.condition != "clean"].assign(base=lambda t: t.image_id.map(cl.mean_mm)).dropna(subset=["base"])
            dm["profile"] = dm.condition.str.split("_").str[0]
            inc, incc = (dm.mean_mm - dm.base), (dm.mean_mm_cor - dm.base)
            out[(NAMES[m], tag)] = {"photos": len(x), "clean_mm": cl.mean_mm.mean(), "clean_corrected_mm": cl.mean_mm_cor.mean(),
                                    "damaged_mm": dm.mean_mm.mean(), "damaged_corrected_mm": dm.mean_mm_cor.mean(),
                                    "increase_mm": inc.mean(), "increase_corrected_mm": incc.mean(),
                                    "removed_pct": 100 * (1 - incc.mean() / inc.mean()),
                                    "improved_photos_pct": 100 * (dm.mean_mm_cor < dm.mean_mm).mean()}
            g = dm.assign(i=inc, ic=incc).groupby("profile")[["i", "ic"]].mean().reindex(PROF)
            g["removed_pct"] = 100 * (1 - g.ic / g.i)
            g.to_csv(TAB / f"tab_corrector_{m}_{tag}_by_damage.csv", float_format="%.4f")
            out[(NAMES[m], tag)]["by"] = g
    T = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "by"} for k, v in out.items()}).T
    T.to_csv(TAB / "tab_corrector.csv", float_format="%.4f")
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=False)
    for ax, (m, tags) in zip(axs, (("SMIRK", ("blind", "damage-known")), ("DECA", ("blind",)))):
        g = out[(m, "blind")]["by"]; xs = np.arange(len(PROF)); w = .27
        ax.bar(xs - w, g.i, w, color="#c44e52" if m == "SMIRK" else "#4c72b0", label=f"{m}")
        ax.bar(xs, g.ic, w, color="#eba3a5" if m == "SMIRK" else "#a9bfe3", label=f"{m} + corrector (blind)")
        if "damage-known" in tags:
            ax.bar(xs + w, out[(m, "damage-known")]["by"].ic, w, color="#7a7a7a", label=f"{m} + corrector (damage known)")
        ax.axhline(0, c="k", lw=.5); ax.set_xticks(xs, PROF, rotation=90); ax.set_ylabel("increase vs clean (mm)")
        ax.set_title(f"({'a' if m == 'SMIRK' else 'b'}) {m}: scan-error increase per damage type"); ax.legend(fontsize=6); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); save(fig, "fig_corrector_by_damage.png")
    return T


def meshes():
    from src.facescape.dataset import FaceScapeC
    from src.facescape.viewer_items import model_mesh
    DS = FaceScapeC.find(); IMG = "344_01_front"
    conds = ["clean", "C01_s3", "C08_s3", "R2_s3"]
    GT = d.gt_item(344, 1, "front", colour="texture")
    def corr(c):
        try:
            v, f, col, mm = model_mesh(DS, "smirk", rt.CORRECTED["smirk"] / "fits/smirk" / c / IMG, IMG, c)
            return {"vertices": v, "faces": f, "colors": col, "mean_mm": mm}
        except Exception:
            return None
    fig, axs = plt.subplots(2, len(conds) + 1, figsize=(7.16, 3.3))
    rt.render(axs[0, 0], GT, "scan (ground truth)"); axs[1, 0].set_axis_off()
    for j, c in enumerate(conds, 1):
        a = rt.cached_item("smirk", IMG, c); b = corr(c)
        lab = lambda it: "no mesh" if it is None else f"{it['mean_mm']:.2f} mm"
        rt.render(axs[0, j], a, f"SMIRK · {c}\n{lab(a)}"); rt.render(axs[1, j], b, f"+ corrector · {c}\n{lab(b)}")
    plt.tight_layout(); save(fig, "fig_meshes_344.png")


def restore_first():
    R = Path("/mnt/DataBunker/restore_first")
    IDS = [f"344_{e:02d}_{v}" for e in (1, 2, 3, 19) for v in ("front", "left45", "right45")]
    CONDS = ["clean"] + [f"{p}_s{s}" for p in ("R1", "C05", "C08", "R2", "C01") for s in (1, 2, 3)]
    ok = lambda t: t[(t.protocol == "posed") & (t.score_status == "success") & t.image_id.isin(IDS) & t.condition.isin(CONDS)]
    parts = {"SMIRK": ok(S[S.model == "smirk"]), "SMIRK + corrector": ok(rt.load_corrected("smirk", damage_known=True))}
    for m, nm in (("gfpgan", "GFPGAN"), ("codeformer", "CodeFormer")):
        parts[f"{nm} → SMIRK"] = ok(pd.read_csv(R / m / "scores.csv")); parts[f"{nm} → SMIRK → corrector"] = ok(pd.read_csv(R / f"{m}_corr" / "scores.csv"))
    L = pd.concat([t[["image_id", "condition", "mean_mm"]].assign(pl=k) for k, t in parts.items()]).drop_duplicates(["pl", "image_id", "condition"])
    clean = L[(L.pl == "SMIRK") & (L.condition == "clean")].set_index("image_id").mean_mm
    L["inc"] = L.mean_mm - L.image_id.map(clean)
    W = L.pivot_table(index=["image_id", "condition"], columns="pl", values="inc").dropna().reset_index()
    dm = W[W.condition != "clean"]; cl = W[W.condition == "clean"]
    found = L[L.condition != "clean"].groupby("pl").size()
    T = pd.DataFrame({"faces_found_of_180": found, "extra_error_damaged_mm": dm[list(parts)].mean(), "extra_error_clean_mm": cl[list(parts)].mean()})
    T["damage_removed_pct"] = 100 * (1 - T.extra_error_damaged_mm / T.loc["SMIRK", "extra_error_damaged_mm"])
    T = T.reindex(list(parts)); T.to_csv(TAB / "tab_restore_first.csv", float_format="%.4f")
    (TAB / "restore_first_n.json").write_text(json.dumps({"fair_damaged_photos": int(len(dm))}))
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3))
    cols = ["#c44e52", "#eba3a5", "#4c72b0", "#a9bfe3", "#55a868", "#a6d3b0"]
    axs[0].barh(list(parts)[::-1], T.extra_error_damaged_mm[::-1], color=cols[::-1]); axs[0].axvline(0, c="k", lw=.5)
    axs[0].set_xlabel("extra scan error vs SMIRK on the clean photo (mm)"); axs[0].set_title(f"(a) accuracy, {len(dm)} damaged photos")
    sel = [k for k in parts if "corrector" not in k]
    axs[1].bar(sel, [found[k] for k in sel], color=[cols[0], cols[2], cols[4]]); axs[1].set_ylim(0, 190)
    for i, k in enumerate(sel): axs[1].text(i, found[k] + 3, str(found[k]), ha="center", fontsize=7)
    axs[1].set_title("(b) faces found on 180 damaged photos"); axs[1].tick_params(axis="x", rotation=15)
    plt.tight_layout(); save(fig, "fig_restore_first.png")
    show = ["clean", "C05_s2", "C08_s3", "R1_s3", "C01_s3"]
    fig, axs = plt.subplots(3, len(show), figsize=(7.16, 4.4))
    for j, c in enumerate(show):
        for i, kind in enumerate(("damaged", "gfpgan", "codeformer")):
            p = (FSC / "subjects/344/1_neutral/front" / ("clean.png" if c == "clean" else f"degraded/{c}.png")) if kind == "damaged" else R / "images" / kind / "344_01_front" / f"{c}.png"
            axs[i, j].imshow(cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (256, 256)), cv2.COLOR_BGR2RGB)); axs[i, j].set_axis_off()
            axs[i, j].set_title(f"{['damaged', 'GFPGAN', 'CodeFormer'][i]} · {c}", fontsize=6.5)
    plt.tight_layout(); save(fig, "fig_restore_photos_344.png")
    return T


def own_photos():
    idx = json.loads((HERE / "prepared_for_demo/viewer/cache/wild/index.json").read_text())
    rows = {}
    for n in idx["photos"]:
        dd = idx["drift"][n]; cs = [c for c in idx["conditions"][1:] if c in dd]
        o = np.mean([dd[c]["orig"] for c in cs]); k = np.mean([dd[c]["corr"] for c in cs])
        rows[idx["names"][n]] = {"damaged_with_face": len(cs), "no_face": sum(m.startswith(n + "/") for m in idx["missing"]),
                                  "drift_smirk_mm": o, "drift_corrected_mm": k, "change_pct": 100 * (k / o - 1),
                                  "better_images": sum(dd[c]["corr"] < dd[c]["orig"] for c in cs)}
    T = pd.DataFrame(rows).T; T.to_csv(TAB / "tab_own_photos.csv", float_format="%.4f")
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2), gridspec_kw={"width_ratios": [1.1, 1]})
    xs = np.arange(len(T)); axs[0].bar(xs - .2, T.drift_smirk_mm, .4, color="#c44e52", label="SMIRK")
    axs[0].bar(xs + .2, T.drift_corrected_mm, .4, color="#eba3a5", label="SMIRK + corrector (expression/jaw)")
    axs[0].set_xticks(xs, T.index); axs[0].set_ylabel("median drift from clean mesh (mm)"); axs[0].legend(fontsize=6); axs[0].grid(axis="y", alpha=.3)
    axs[0].set_title("(a) own photos (no scan): drift with and without the corrector")
    W = HERE / "prepared_for_demo/viewer/cache/wild/satya"
    ims = [cv2.cvtColor(cv2.imread(str(W / f"{c}.jpg")), cv2.COLOR_BGR2RGB) for c in ("clean", "C08_s2", "C01_s3", "R2_s3")]
    axs[1].imshow(np.hstack([cv2.resize(i, (160, 160)) for i in ims])); axs[1].set_axis_off()
    axs[1].set_title("(b) author's photo: clean, C08 s2, C01 s3, R2 s3")
    plt.tight_layout(); save(fig, "fig_own_photos.png")
    return T


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#4c72b0", fs=5.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=.8, color="#333333", **kw))


def diagrams():
    # system architecture (high level)
    fig, ax = plt.subplots(figsize=(7.16, 3.0)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.set_axis_off()
    box(ax, .05, 3.0, 1.8, .9, "FaceScape\nmulti-view photos\n+ TU scans\n(38 people)", fc="#f6f6f6", ec="#777")
    box(ax, 2.2, 3.0, 1.9, .9, "Benchmark crop\n768 px, face 480 px\n(camera + scan known)")
    box(ax, 4.45, 3.0, 2.0, .9, "FaceScape-C damage\n14 types × 3 strengths\n(seeded, reproducible)")
    box(ax, 6.8, 3.0, 1.9, .9, "Face models\nDECA · EMOCA v2\nMICA · SMIRK · HRN")
    box(ax, 9.05, 3.0, 1.9, .9, "Fit bundles\nposed / neutral mesh\nlandmarks, codes")
    for a, b in (((1.85, 3.45), (2.2, 3.45)), ((4.1, 3.45), (4.45, 3.45)), ((6.45, 3.45), (6.8, 3.45)), ((8.7, 3.45), (9.05, 3.45))): arrow(ax, a, b)
    box(ax, 7.75, 1.55, 3.2, 1.0, "Scan scorer (NoW-style)\n7-landmark similarity + similarity ICP\nmean scan→mesh distance, mm\nwhole-face and 5 regions", fc="#fdf1e6", ec="#dd8452")
    arrow(ax, (10.0, 3.0), (10.0, 2.55))
    box(ax, 3.75, 1.55, 3.6, 1.0, "Code corrector (ours)\nFLAME code + 6 blind quality measures\n(+ optional damage type) → residual MLP\n→ corrected code → delta-transferred mesh", fc="#eaf6ee", ec="#55a868")
    arrow(ax, (9.3, 3.0), (6.9, 2.55)); arrow(ax, (7.35, 2.05), (7.75, 2.05))
    box(ax, .1, 1.55, 3.2, 1.0, "Drift analysis\ndamaged mesh vs the same model's\nclean mesh (no scan)", fc="#f3eef8", ec="#8172b3")
    arrow(ax, (9.1, 3.0), (2.0, 2.55))
    box(ax, 1.0, .1, 9.0, .95, "Outputs: paired accuracy loss per model / damage / strength / region · corrector gain · restore-first test ·\n"
        "explorer (3D viewer, Three.js) · notebooks · own-photo generalisation check", fc="#f6f6f6", ec="#777")
    arrow(ax, (9.35, 1.55), (8.6, 1.05)); arrow(ax, (5.55, 1.55), (5.5, 1.05)); arrow(ax, (1.7, 1.55), (2.4, 1.05))
    save(fig, "fig_architecture.png")
    # corrector (low level)
    fig, ax = plt.subplots(figsize=(7.16, 2.3)); ax.set_xlim(0, 10); ax.set_ylim(-0.15, 3); ax.set_axis_off()
    box(ax, .1, 1.9, 1.6, .8, "damaged photo")
    box(ax, .1, .5, 1.6, .8, "face model\n(frozen SMIRK\nor DECA)")
    arrow(ax, (.9, 1.9), (.9, 1.3))
    box(ax, 2.0, 1.9, 2.3, .8, "6 blind quality measures\nsharpness, brightness, contrast,\nnoise, clipped white/black")
    box(ax, 2.0, .5, 2.3, .8, "FLAME code c\nshape (100/300) + expr 50\n+ jaw 3")
    box(ax, 2.0, -.05, 2.3, .45, "damage type + strength (optional)", fs=5.2)
    arrow(ax, (1.7, 2.3), (2.0, 2.3)); arrow(ax, (1.7, .9), (2.0, .9))
    box(ax, 4.5, .7, 2.4, 1.6, "MLP (residual)\nconcat → 256 → SiLU →\n256 → SiLU → Δc\n(last layer zero-init)", fc="#eaf6ee", ec="#55a868")
    for y in (2.3, .9, .18): arrow(ax, (4.3, y), (4.5, 1.5))
    box(ax, 7.3, 1.1, 1.2, .8, "c' = c + Δc")
    arrow(ax, (6.9, 1.5), (7.3, 1.5))
    box(ax, 8.8, 1.1, 1.1, .8, "FLAME\ndecode", fc="#fdf1e6", ec="#dd8452")
    arrow(ax, (8.5, 1.5), (8.8, 1.5))
    ax.text(7.3, 2.6, "training loss: face-weighted vertex distance between FLAME(c') and FLAME(c_clean),\n"
            "c_clean = the same model's code on the clean photo; clean→clean pairs weighted ×4", fontsize=6, ha="center")
    save(fig, "fig_corrector_arch.png")


if __name__ == "__main__":
    diagrams()
    H = model_table(); print(H.round(3))
    damage_matrix(); drift_vs_error(); damages_photo()
    T = corrector(); print(T.round(4))
    print(restore_first().round(3))
    print(own_photos().round(3))
    meshes()
