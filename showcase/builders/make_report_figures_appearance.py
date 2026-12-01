"""Report-ready appearance figures and tables -> showcase/report_figures/appearance/ (git-ignored: face images).

Reads only finished results: viewer/appearance/ (build_appearance_demo.py) and
/mnt/DataBunker/appearance_full/restore344 (scripts/appearance_344_restore_then_model.py).
    .venv-linux/bin/python showcase/builders/make_report_figures_appearance.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parents[1]   # the showcase folder
V = HERE / "viewer" / "appearance"
R = Path("/mnt/DataBunker/appearance_full/restore344")
OUT = HERE / "report_figures" / "appearance"
D = json.loads((V / "data.json").read_text())
NAME = {c["id"].split("_")[0]: c["name"] for c in D["conditions"]}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
GREY, ORANGE, BLUE, GREEN, RED = "#9aa0a6", "#e0a040", "#3b6fd8", "#2a9d5c", "#d9534f"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def f1_main():
    rows = [("Photo on true scan\n(perfect placement, reference)", 4.59, 7.21, "#cfd3d8"),
            *[(r["name"].replace(", then pasted", " → paste").replace("Our colour, DECA fills hidden points", "Our fix (no training)"),
               r["clean"], r["damaged"], None) for r in D["summary"]["table"]
              if r["name"] in ("Photo pasted on the mesh", "GFPGAN, then pasted", "CodeFormer, then pasted",
                               "Real-ESRGAN, then pasted", "DECA albedo", "TRUST albedo",
                               "Our colour, DECA fills hidden points")]]
    t = pd.DataFrame(rows, columns=["method", "clean", "damaged", "c"])
    t.drop(columns="c").to_csv(OUT / "table_main.csv", index=False)
    t = t.iloc[[0] + list(np.argsort(-t.damaged.values[1:]) + 1)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(t))
    cols = [GREEN if "Our fix" in m else ("#cfd3d8" if "reference" in m else BLUE) for m in t.method]
    ax.barh(y + 0.2, t.damaged, 0.4, color=cols, label="damaged photos")
    ax.barh(y - 0.2, t.clean, 0.4, color=cols, alpha=0.45, label="clean photos")
    for i, (c, dmg) in enumerate(zip(t.clean, t.damaged)):
        ax.text(dmg + 0.05, i + 0.2, f"{dmg:.2f}", va="center", fontsize=8, weight="bold" if "Our" in t.method.iloc[i] else None)
        ax.text(c + 0.05, i - 0.2, f"{c:.2f}", va="center", fontsize=7, color="#555")
    ax.set_yticks(y, t.method); ax.invert_yaxis(); ax.set_xlim(4, 10)
    ax.set_xlabel("colour error ΔE2000 to the real skin (lower is better)")
    ax.set_title("Skin colour on the 3D face, 3,096 FaceScape-C photos (6 people, 14 damages x 3 levels)")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=BLUE), Patch(color=BLUE, alpha=0.45)], ["damaged photos", "clean photos"],
              loc="upper right", frameon=False)
    save(fig, "fig1_main_comparison")


def f2_per_damage():
    p = pd.DataFrame(D["summary"]["per_damage"]).set_index("damage")
    p = p.drop(index=[i for i in p.index if i == "clean"], errors="ignore")
    p.index = [NAME.get(i, i) for i in p.index]
    p = p.rename(columns={"photo": "photo pasted", "ours": "our fix", "trust_albedo": "TRUST albedo"})
    p.to_csv(OUT / "table_per_damage.csv")
    p = p.sort_values("photo pasted")
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(p))
    for k, (c, col) in enumerate([("photo pasted", GREY), ("TRUST albedo", ORANGE), ("our fix", GREEN)]):
        ax.barh(y + (k - 1) * 0.27, p[c], 0.27, color=col, label=c)
    ax.set_yticks(y, p.index); ax.invert_yaxis()
    ax.set_xlabel("ΔE2000 (lower is better)"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Colour error per damage type (all levels, all people)")
    save(fig, "fig2_per_damage")


def f3_strip():
    conds = [("clean", "clean photo"), ("C05_s2", "low light"), ("C04_s3", "sensor noise"), ("R3_s3", "haze"),
             ("R4_s3", "hard shadow")]
    heads = ["input photo", "real skin colour\n(FaceScape scan)", "photo pasted", "TRUST albedo", "our fix"]
    fig, ax = plt.subplots(len(conds), 5, figsize=(9, 9.6))
    P = D["photos"]
    for i, (c, lab) in enumerate(conds):
        key = f"344_02_{c}"
        ims = [V / "photo" / f"{key}.jpg", V / "344_02" / "gt.png", V / "344_02" / f"{c}_photo.png",
               V / "344_02" / f"{c}_trust.png", V / "344_02" / f"{c}_ours.png"]
        sc = [None, None, P.get(key, {}).get("photo"), P.get(key, {}).get("trust"), P.get(key, {}).get("ours")]
        for j, (im, s) in enumerate(zip(ims, sc)):
            a = ax[i, j]; a.axis("off")
            if im.is_file():
                a.imshow(Image.open(im))
            if s:
                a.text(0.5, -0.04, f"ΔE {s['de']:.1f}", transform=a.transAxes, ha="center", va="top", fontsize=8,
                       weight="bold" if j == 4 else None)
            if i == 0:
                a.set_title(heads[j], fontsize=8)
        ax[i, 0].text(-0.08, 0.5, lab, transform=ax[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
    fig.suptitle("Person 344, smile, front camera", y=0.995)
    plt.tight_layout(); save(fig, "fig3_visual_344")


def f4_restorers():
    c = pd.read_csv(R / "colour.csv")
    h = c[(c.condition != "clean") & c.method.isin(["paste", "deca", "trust", "ours"])].copy()
    base = h[h.source == "original"].set_index(["image_id", "condition", "method"]).de_gain
    g = h[h.source != "original"].copy()
    g["gain"] = base.reindex(pd.MultiIndex.from_frame(g[["image_id", "condition", "method"]])).values - g.de_gain
    g["damage"] = g.condition.str[:-3].map(lambda k: NAME.get(k, k))
    m = g.pivot_table(index="damage", columns=["method", "source"], values="gain")
    order = [("paste", "photo pasted"), ("ours", "our fix"), ("deca", "DECA albedo"), ("trust", "TRUST albedo")]
    src = [("gfpgan", "GFPGAN"), ("codeformer", "CodeFormer"), ("esrgan", "Real-ESRGAN")]
    m = m[[(a, b) for a, _ in order for b, _ in src]]
    m.to_csv(OUT / "table_restore_gain_344.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(m.values, cmap="RdYlGn", vmin=-4, vmax=4, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(m.shape[1]), [s for _ in order for _, s in src], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(m.shape[0]), m.index)
    for k, (_, lab) in enumerate(order):
        ax.text(k * 3 + 1, -1.0, lab, ha="center", fontsize=8, weight="bold")
        if k:
            ax.axvline(k * 3 - 0.5, c="k", lw=1)
    plt.colorbar(im, ax=ax, fraction=0.03, label="ΔE gained by restoring first (green = helps)")
    ax.set_title("Restore first? Person 344, heaviest level of each damage", pad=22)
    save(fig, "fig4_restore_helps_hurts_344")


def f5_rating():
    c = pd.read_csv(R / "colour.csv")
    o = c[(c.source == "original") & c.method.isin(["paste", "deca", "trust", "ours"])].pivot_table(
        index="condition", columns="method", values="de_gain")
    o.index = ["clean photo" if i == "clean" else NAME.get(i[:-3], i) for i in o.index]
    best = o.min(1)
    rate = np.where((o.ours <= best + 0.3) & (o.paste - o.ours >= 1), "excellent",
                    np.where(o.ours <= best + 1, "good", "poor"))
    o["rating"] = rate
    o.to_csv(OUT / "table_our_fix_rating_344.csv")
    o = o.sort_values("ours")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(o))
    ax.barh(y, o.ours, color=[{"excellent": GREEN, "good": BLUE, "poor": RED}[r] for r in o.rating], label="our fix")
    ax.scatter(o.paste, y, marker="|", s=120, c="k", label="photo pasted", zorder=3)
    ax.scatter(o[["deca", "trust"]].min(1), y, marker="D", s=18, c=ORANGE, label="best albedo (DECA/TRUST)", zorder=3)
    for i, r in enumerate(o.rating):
        ax.text(o.ours.iloc[i] + 0.15, i, r, va="center", fontsize=7)
    ax.set_yticks(y, o.index); ax.invert_yaxis(); ax.set_xlabel("ΔE2000 (lower is better)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.set_title("Our fix per damage (person 344, heaviest level): where it excels and where it fails")
    save(fig, "fig5_our_fix_rating_344")


def f6_wrinkles():
    S = D["summary"]["wrinkles"]
    labels = ["two real scans,\nsame person", "two real scans,\ndifferent people", "DECA detail\nvs own scan",
              "DECA detail\nvs others", "EMOCA detail\nvs own scan", "EMOCA detail\nvs others"]
    vals = [S["scan_same_person"], S["scan_other_people"], S["deca_own"], S["deca_other"], S["emoca_own"], S["emoca_other"]]
    pd.DataFrame({"comparison": [l.replace("\n", " ") for l in labels], "r": vals}).to_csv(OUT / "table_wrinkles.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(range(6), vals, color=[GREEN, "#b8dcc6", BLUE, "#b9c9ef", ORANGE, "#f1d39f"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(6), labels, fontsize=7); ax.set_ylabel("correlation of wrinkle pattern")
    ax.set_title("Wrinkles: real scans share a person's pattern; DECA / EMOCA do not")
    save(fig, "fig6_wrinkles")


def f7_gap():
    fig, ax = plt.subplots(figsize=(6, 2.6))
    rows = [("perfect placement\n(true scan + camera)", 4.59, "#cfd3d8"), ("SMIRK placement,\nphoto pasted", 7.41, GREY),
            ("SMIRK placement,\nour fix", 7.37, GREEN)]
    ax.barh(range(3), [r[1] for r in rows], color=[r[2] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.05, i, f"{r[1]:.2f}", va="center")
    ax.set_yticks(range(3), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 9)
    ax.set_xlabel("ΔE2000 on CLEAN photos"); ax.set_title("Remaining error is placement, not photo quality (gap 2.8)")
    save(fig, "fig7_placement_gap")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (f1_main, f2_per_damage, f3_strip, f4_restorers, f5_rating, f6_wrinkles, f7_gap):
        f(); print("ok", f.__name__)
