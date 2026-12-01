"""Pre-render the Appearance demo (explorer tab + notebooks 08/09) into prepared_for_demo/viewer/appearance/.

For subjects 340 and 344 (the only ones shown in public), 4 expressions, front camera, all 43 conditions:
  photo/<s>_<e>_<cond>.jpg       input photo
  <s>_<e>/gt.png                 true colour (FaceScape TU texture on the scan)
  <s>_<e>/<cond>_<source>.png    colour from: pasted photo, our colour, TRUST albedo, DECA albedo
  wrinkles/<s>_<e>.png           raw-scan wrinkle band vs DECA / EMOCA detail (clean photo)
  data.json                      per-photo ΔE / skin-tone error, summary tables, wrinkle scores
"Our colour" = pasted photo -> noise gate + de-haze, TRUST albedo fills what the photo can't see (studio light kept).
Every ΔE is after one brightness gain, on the scan points the photo sees (the benchmark's main number).

    FACESCAPE_C=/mnt/DataBunker/facescape_c_full .venv-linux/bin/python prepared_for_demo/builders/build_appearance_demo.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")
from src.appearance import smirk_bench as sb, score_vertex as sv  # noqa: E402
from src.facescape.dataset import FaceScapeC  # noqa: E402

A = Path("/mnt/DataBunker/appearance_full")
OUT = HERE / "viewer" / "appearance"
SUBJECTS, EXPRS, VIEW, PX = (340, 344), (1, 2, 3, 19), "front", 320
SOURCES = {"photo": "Photo pasted on the mesh", "ours": "Our colour", "trust": "TRUST albedo", "deca": "DECA albedo"}
DAMAGE = {"clean": "Clean"}


def damage_names():
    """Readable names from the dataset's damage profiles (fallback: the table above)."""
    try:
        from src.robustness.profiles import PROFILES
        return {k: getattr(p, "name", k).replace("_", " ").replace("bfr classical", "classic degradation").replace("realesrgan second order", "second-order degradation") for k, p in PROFILES.items()} | {"clean": "Clean"}
    except Exception:
        return DAMAGE


def raster(xy, z, faces, px=PX, pad=0.04):
    """Pixel -> (triangle, barycentric) map of an orthographic front view (z-buffer, +z towards the viewer)."""
    lo, hi = xy.min(0), xy.max(0)
    s = (1 - 2 * pad) * px / (hi - lo).max()
    off = (px - s * (hi - lo)) / 2
    p = (xy - lo) * s + off
    p[:, 1] = px - p[:, 1]
    tri = -np.ones((px, px), int)
    bary = np.zeros((px, px, 3), np.float32)
    zb = np.full((px, px), -np.inf)
    for t, (a, b, c) in enumerate(faces):
        P = p[[a, b, c]]
        x0, y0 = np.floor(P.min(0)).astype(int)
        x1, y1 = np.ceil(P.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, px - 1), min(y1, px - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (P[1, 1] - P[2, 1]) * (P[0, 0] - P[2, 0]) + (P[2, 0] - P[1, 0]) * (P[0, 1] - P[2, 1])
        if abs(d) < 1e-12:
            continue
        w0 = ((P[1, 1] - P[2, 1]) * (gx - P[2, 0]) + (P[2, 0] - P[1, 0]) * (gy - P[2, 1])) / d
        w1 = ((P[2, 1] - P[0, 1]) * (gx - P[2, 0]) + (P[0, 0] - P[2, 0]) * (gy - P[2, 1])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        zz = w0 * z[a] + w1 * z[b] + w2 * z[c]
        ys, xs = np.nonzero(inside)
        ys, xs = ys + y0, xs + x0
        zi = zz[inside]
        win = zi > zb[ys, xs]
        ys, xs = ys[win], xs[win]
        zb[ys, xs] = zi[win]
        tri[ys, xs] = t
        bary[ys, xs] = np.stack([w0[inside][win], w1[inside][win], w2[inside][win]], 1)
    return tri, bary


def paint(R, faces, rgb, valid, bg=(24, 26, 31), hidden=(70, 72, 78)):
    tri, bary = R
    img = np.empty(tri.shape + (3,), np.uint8)
    img[:] = bg
    on = tri >= 0
    f = faces[tri[on]]
    col = np.clip(np.nan_to_num(rgb), 0, 1)
    c = (bary[on][..., None] * col[f]).sum(1)
    ok = valid[f].all(1)
    c = np.where(ok[:, None], c * 255, np.array(hidden, float))
    img[on] = c.astype(np.uint8)
    return img


def save_png(path, img):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)


def colours(z, adj):
    """The four sources for one stage-1 file: {name: (rgb, valid)}."""
    pv = z["photo_valid"]
    ph = z["photo"].astype(np.float64)
    out = {"photo": (ph, pv)}
    if "trust_albedo" in z:
        t, tv = z["trust_albedo"].astype(np.float64), z["trust_albedo_valid"]
        c, ok, _ = sb.final_colour(ph, pv, t, tv, adj, haze=True)
        out["ours"] = (c, ok & z["near"])
        out["trust"] = (t, tv)
    if "deca_albedo" in z:
        out["deca"] = (z["deca_albedo"].astype(np.float64), z["deca_albedo_valid"])
    return out


def wrinkle_png(root, s, e, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = A / "stage1" / f"{s}_{e:02d}_{VIEW}__clean.npz"
    z = np.load(f)
    if "wr_deca_map" not in z.files:
        return None
    face = np.flatnonzero(sv.fs_score.face_mask_vertices(root))
    pts, _, _, vid, bw = sb.wrinkle_points(root, s, e)
    gt_hp, ok = sb.gt_displacement(root, s, e, True)
    full_uv = np.full((len(sv.fs_score.face_mask_vertices(root)), 2), np.nan)
    full_uv[face] = z["uv"]
    puv = np.nan_to_num(np.einsum("pk,pkd->pd", bw, full_uv[vid]))
    xyp = np.stack([puv[:, 0] * 255, (1 - puv[:, 1]) * 255], 1)
    nb = sb.point_neighbours(root, s, e)
    panels = [("Real skin (raw scan)", gt_hp)]
    for m, name in (("deca", "DECA"), ("emoca", "EMOCA")):
        if f"wr_{m}_map" in z.files:
            p = sb.tt.sample_bilinear(z[f"wr_{m}_map"].astype(np.float32)[..., None], xyp)[:, 0]
            panels.append((f"{name} prediction", p - p[nb].mean(1)))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6), facecolor="#181a1f")
    for a, (t, v) in zip(ax, panels):
        lim = np.percentile(np.abs(v[ok]), 97)
        a.scatter(pts[ok, 0], pts[ok, 1], c=v[ok], s=0.35, cmap="gray", vmin=-lim, vmax=lim, linewidths=0)
        a.set_aspect("equal"); a.axis("off"); a.set_title(t, color="#d8dbe2", fontsize=10)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def summary():
    """Benchmark-wide tables (all 6 people, all cameras) from the saved score files."""
    d = pd.concat([pd.read_csv(A / f"scores_colour_{v}.csv") for v in ("front", "left45", "right45")])
    t = pd.read_csv(A / "trust_fill" / "scores.csv")
    ours = t[(t.restorer == "photo") & (t.fill == "trust") & (t.cover == "photo")]
    rest = t[(t.fill == "trust") & (t.cover == "photo")]
    d = d[d.source.isin(["photo", "gfpgan", "codeformer", "esrgan", "deca_albedo", "trust_albedo"])]
    have = set(zip(ours.image_id, ours.condition))
    d = d[[k in have for k in zip(d.image_id, d.condition)]]
    names = {"photo": "Photo pasted on the mesh", "gfpgan": "GFPGAN, then pasted", "codeformer": "CodeFormer, then pasted",
             "esrgan": "Real-ESRGAN, then pasted", "deca_albedo": "DECA albedo", "trust_albedo": "TRUST albedo"}
    rows = []

    def add(name, x, note=""):
        rows.append({"name": name, "clean": round(x[x.condition == "clean"].de_gain.mean(), 2),
                     "damaged": round(x[x.condition != "clean"].de_gain.mean(), 2),
                     "tone": round(x[x.condition != "clean"].ita_err_gain.mean(), 1), "note": note})
    for k, n in names.items():
        add(n, d[d.source == k])
    for k, n in (("gfpgan", "GFPGAN + our colour"), ("codeformer", "CodeFormer + our colour")):
        add(n, rest[rest.restorer == k])
    add("Our colour, DECA fills hidden points", t[(t.restorer == "photo") & (t.fill == "deca") & (t.cover == "photo")])
    add("Our colour, TRUST fills hidden points", ours, "ours")
    per = []
    dd = pd.concat([d.assign(src=d.source), ours.assign(src="ours")])
    dd["dmg"] = dd.condition.where(dd.condition == "clean", dd.condition.str.split("_").str[0])
    p = dd.pivot_table(index="dmg", columns="src", values="de_gain")
    for dmg, r in p.iterrows():
        per.append({"damage": dmg, **{k: round(float(r[k]), 2) for k in ("photo", "ours", "trust_albedo") if k in r}})
    w = pd.read_csv(A / "scores_wrinkle.csv")
    ctrl = pd.read_csv(A / "scores_wrinkle_control.csv") if (A / "scores_wrinkle_control.csv").is_file() else None
    wr = {}
    for m in ("deca", "emoca"):
        for k in ("own", "other"):
            col = f"{m}_hp_face_{k}"
            if col in w:
                wr[f"{m}_{k}"] = round(float(w[w.condition == "clean"][col].mean()), 3)
    if ctrl is not None:
        hp = ctrl[ctrl.band == "highpass"]
        wr["scan_same_person"] = round(float(hp.r_same_person.mean()), 3)
        wr["scan_other_people"] = round(float(hp.r_other_people.mean()), 3)
    return {"table": rows, "per_damage": per, "wrinkles": wr,
            "photos": int(len(have)), "people": 6}


def main(only_json=False):
    ds = FaceScapeC.find()
    root = str(ds.root)
    topo = np.load(Path(root) / "topology.npz")
    mask = sv.fs_score.face_mask_vertices(root)
    face = np.flatnonzero(mask)
    idx = -np.ones(len(mask), int)
    idx[face] = np.arange(len(face))
    faces = idx[topo["faces"][mask[topo["faces"]].all(1)]]
    adj = sb.face_adjacency(root)
    names = damage_names()
    conds = sorted({p.stem.split("__")[1] for p in (A / "stage1").glob("344_01_front__*.npz")},
                   key=lambda c: (c != "clean", c))
    data = {"subjects": SUBJECTS, "expressions": {1: "Neutral", 2: "Smile", 3: "Mouth stretch", 19: "Brow raise"},
            "sources": SOURCES, "conditions": [{"id": c, "name": names.get(c.split("_")[0], c),
                                               "level": 0 if c == "clean" else int(c[-1])} for c in conds],
            "photos": {}}
    from PIL import Image
    for s in (() if only_json else SUBJECTS):
        for e in EXPRS:
            key = f"{s}_{e:02d}"
            case = ds.cases(subject=s, expression=e, view=VIEW, condition="clean")[0]
            v = case.gt_vertices_tu()[face]
            R = raster(v[:, :2], v[:, 2], faces)
            z0 = np.load(A / "stage1" / f"{key}_{VIEW}__clean.npz")
            save_png(OUT / key / "gt.png", paint(R, faces, z0["gt"].astype(float), np.ones(len(face), bool)))
            for c in conds:
                f = A / "stage1" / f"{key}_{VIEW}__{c}.npz"
                z = dict(np.load(f))
                cs = ds.cases(subject=s, expression=e, view=VIEW, condition=c)[0]
                im = Image.fromarray(cs.image()).resize((PX, PX), Image.LANCZOS)
                (OUT / "photo").mkdir(parents=True, exist_ok=True)
                im.save(OUT / "photo" / f"{key}_{c}.jpg", quality=88)
                rec = {"mesh": str(z["mesh"])}
                if "photo" in z:
                    gt = z["gt"].astype(np.float64)
                    pv = z["photo_valid"] & np.isfinite(gt).all(1)
                    for k, (rgb, ok) in colours(z, adj).items():
                        save_png(OUT / key / f"{c}_{k}.png", paint(R, faces, rgb, ok))
                        m, _ = sv.colour_metrics(rgb, gt, pv)
                        rec[k] = {"de": round(float(m["de_gain"]), 2), "tone": round(float(m["ita_err_gain"]), 1)}
                data["photos"][f"{key}_{c}"] = rec
            wrinkle_png(root, s, e, OUT / "wrinkles" / f"{key}.png")
            print(key, "done", flush=True)
    if only_json:
        data["photos"] = json.loads((OUT / "data.json").read_text())["photos"]
    data["summary"] = summary()
    w = pd.read_csv(A / "scores_wrinkle.csv")
    w = w[(w.condition == "clean") & (w.view == VIEW)]
    data["wrinkle_photo"] = {f"{r.subject}_{r.expression:02d}": {m: round(float(getattr(r, f"{m}_hp_face_own")), 3)
                             for m in ("deca", "emoca")} for r in w.itertuples()}
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main(only_json="--json" in sys.argv)
