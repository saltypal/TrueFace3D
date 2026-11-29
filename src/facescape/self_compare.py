"""Compare each model's mesh from a damaged photo with the same model's mesh from the clean photo (no scan needed).

DECA, EMOCA, SMIRK, MICA and ViT-S all output the FLAME mesh layout (5,023 points in the same order), so the
comparison is point to point: align the damaged mesh to the clean one with a similarity transform fitted on the
face points (Umeyama), then measure each point's distance. Distances are converted to mm with the clean mesh's
scale from the benchmark (the `scale` column of scores.csv, the similarity scale that maps it onto the scan).
Regions are FLAME's official masks (FLAME_masks.pkl): forehead, nose, lips (mouth), eye region (eyes), and cheeks =
the rest of the FLAME face mask minus those and its boundary ring.

    .venv-linux/bin/python -m src.facescape.self_compare --workers 3   # -> benchmark_local/self_compare.csv
"""
from __future__ import annotations

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import fit_similarity

MASKS = Path("/mnt/DataBunker/TrueFace3D/third_party/smirk/assets/FLAME_masks/FLAME_masks.pkl")
OUT = Path("/mnt/DataBunker/benchmark_local/self_compare.csv")
K = Path("/mnt/DataBunker/kaggle_outputs")
ROOTS = {
    "deca": [K / "tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "emoca": [K / "tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "mica": [K / "tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "smirk": [Path("/mnt/DataBunker/benchmark_local/k10_smirk/fits")],
    "vits": [K / p / "fits" for p in ("tf3d-k10-vits-e1-2/k10_vits_e1-2", "tf3d-k10-vits-e3-19/k10_vits_e3-19",
                                      "tf3d-k13-vits-e1-2/k13_vits_e1-2", "tf3d-k13-vits-e3-19/k13_vits_e3-19")],
}
REGIONS = ("forehead", "nose", "mouth", "cheeks", "eyes")


@lru_cache(maxsize=1)
def flame_regions():
    m = pickle.load(open(MASKS, "rb"), encoding="latin1")
    face = set(m["face"].tolist()) - set(m["boundary"].tolist())
    reg = {"forehead": set(m["forehead"].tolist()), "nose": set(m["nose"].tolist()),
           "mouth": set(m["lips"].tolist()), "eyes": set(m["eye_region"].tolist())}
    reg["cheeks"] = face - set().union(*reg.values())
    whole = face | reg["forehead"]
    out = {k: np.array(sorted(v & face if k != "forehead" else v)) for k, v in reg.items()}
    out["face"] = np.array(sorted(whole))
    return out


def _obj_vertices(path):
    with open(path) as f:
        return np.array([l.split()[1:4] for l in f if l.startswith("v ")], float)


def vertices(model, folder):
    """Posed FLAME vertices (MICA: its neutral mesh, as in the benchmark)."""
    folder = Path(folder)
    if model == "vits":
        return np.load(folder / "fit" / "face.npz")["vertices"].astype(float)
    if model in ("deca", "emoca", "smirk"):
        return _obj_vertices(folder / "native" / "posed.obj")
    return _obj_vertices(folder / "neutral.obj")


def compare(clean_v, dmg_v, scale_mm):
    reg = flame_regions()
    face = reg["face"]
    t = fit_similarity(dmg_v[face], clean_v[face], scale=True)
    aligned = dmg_v @ t[:3, :3].T + t[:3, 3]
    d = np.linalg.norm(aligned - clean_v, axis=1) * scale_mm
    return {f"s_{k}": float(d[idx].mean()) for k, idx in reg.items()}


def _one(args):
    model, image_id, folders, scale = args
    try:
        clean = vertices(model, folders["clean"])
    except Exception as exc:
        return [{"model": model, "image_id": image_id, "condition": c, "status": f"no clean mesh: {exc}"[:80]}
                for c in folders if c != "clean"]
    rows = []
    for cond, folder in folders.items():
        if cond == "clean":
            continue
        try:
            rows.append({"model": model, "image_id": image_id, "condition": cond, "status": "ok",
                         **compare(clean, vertices(model, folder), scale)})
        except Exception as exc:
            rows.append({"model": model, "image_id": image_id, "condition": cond, "status": f"no mesh: {exc}"[:80]})
    return rows


def jobs(scores):
    """One job per (model, photo): the clean folder and every damaged folder that exists with a successful fit."""
    import json
    out = []
    clean_scale = scores[(scores.condition == "clean") & (scores.protocol == "posed") & (scores.score_status == "success")]
    clean_scale = clean_scale.set_index(["model", "image_id"]).scale
    for model, roots in ROOTS.items():
        found = {}
        for root in roots:
            for rec in root.glob(f"{model}/*/*/record.json"):
                cond, img = rec.parts[-3], rec.parts[-2]
                try:
                    if json.loads(rec.read_text()).get("fit_status") != "success":
                        continue
                except Exception:
                    continue
                found.setdefault(img, {})[cond] = rec.parent
        for img, folders in found.items():
            if "clean" in folders and (model, img) in clean_scale.index and len(folders) > 1:
                out.append((model, img, folders, float(clean_scale.loc[(model, img)])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prepared_for_demo"))
    import results_tools as rt
    S = rt.load_scores()
    V = rt.load_vits()
    S = pd.concat([S, V[V.columns.intersection(S.columns)]], ignore_index=True)
    J = jobs(S)
    print(f"{len(J)} (model, photo) jobs", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(_one, J, chunksize=8) for r in part]
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)
    if "vits" in set(t.model):          # flat / wrong-box ViT-S fits are not valid meshes
        flags = pd.read_csv("/mnt/DataBunker/corrector_data/test.csv")
        bad = set(zip(flags.image_id[flags.flat | flags.bad_box], flags.condition[flags.flat | flags.bad_box]))
        inv = t.model.eq("vits").to_numpy() & np.array(
            [(i, c) in bad or (i, "clean") in bad for i, c in zip(t.image_id, t.condition)], bool)
        t.loc[inv, "status"] = "invalid ViT-S fit"
    t.to_csv(OUT, index=False)
    print(t.groupby(["model", "status"]).size().unstack(fill_value=0), flush=True)
    ok = t[t.status == "ok"]
    print(ok.groupby("model")[[f"s_{r}" for r in REGIONS + ("face",)]].mean().round(3), flush=True)


if __name__ == "__main__":
    main()
