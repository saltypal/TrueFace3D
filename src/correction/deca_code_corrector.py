"""DECA code corrector: nudge the FLAME codes DECA reads from a damaged photo towards the codes it reads from the
clean photo of the same face (no priors, no images: codes + blind photo-quality measures only; with --damage-known
also the damage type and severity, the demo setting where the damage is given rather than detected).

Input  : damaged shape (100) + expression (50) + jaw pose (3) + 6 blind quality measures of the photo.
Output : a correction added to those codes (the last layer starts at zero, so the untrained model changes nothing).
Loss   : the decoded FLAME mesh (no global rotation: the benchmark removes placement with a similarity fit) against
         the mesh decoded from the clean photo's codes, in mm, weighted by FLAME region (face regions 1, the rest 0.1).
Data   : train = DECA on the 32 training people (benchmark_local/train_deca, clean + 3 damages per photo), split by
         person (28 train / 4 validation); test = DECA on the 6 test people (K11), never used for training.
Result : per condition and region, mean distance to the own-clean mesh before and after correction (test), and the
         corrected codes (corrector_data/deca_test_corrected.npz) for scan scoring.

    OMP_NUM_THREADS=3 .venv-linux/bin/python -m src.correction.deca_code_corrector [--epochs 60]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..facescape.self_compare import flame_regions

DECA = Path("/mnt/DataBunker/TrueFace3D/third_party/DECA")
TRAIN = Path("/mnt/DataBunker/benchmark_local/train_deca")
TEST = Path("/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica")
OUT = Path("/mnt/DataBunker/corrector_data/deca_codes")
QUALITY = ["sharpness_lapvar", "brightness_mean", "contrast_rms", "noise_sigma_mad", "clipped_white_frac",
           "clipped_black_frac"]
VAL_SUBJECTS = 4
# per model: (train root, test root, quality.csv for train, quality.csv for test, number of shape codes)
MODELS = {
    "deca": (TRAIN, TEST, TRAIN / "quality.csv", TEST / "quality.csv", 100),
    "smirk": (Path("/mnt/DataBunker/kaggle_outputs/tf3d-k17-smirk-train/k17_smirk"),
              Path("/mnt/DataBunker/benchmark_local/k10_smirk"), TRAIN / "quality.csv",   # K17 = the K12 photos
              Path("/mnt/DataBunker/benchmark_local/k10_smirk/quality.csv"), 300),
}


def code_of(model: str, z) -> np.ndarray:
    if model == "smirk":
        return np.concatenate([z["shape_params"], z["expression_params"], z["jaw_params"]])
    return np.concatenate([z["shape"], z["exp"], z["pose"][3:6]])


def load_codes(root: Path, name: str, model: str = "deca", quality: Path | None = None) -> pd.DataFrame:
    cache = OUT / (f"{name}.pkl" if model == "deca" else f"{model}_{name}.pkl")
    if cache.exists():
        return pd.read_pickle(cache)
    rows = []
    for f in sorted((root / "fits" / model).glob("*/*/native/native_fit.npz")):
        z = np.load(f)
        rows.append({"condition": f.parents[2].name, "image_id": f.parents[1].name,
                     "code": code_of(model, z).astype(np.float32)})
    df = pd.DataFrame(rows)
    q = pd.read_csv(quality or root / "quality.csv")
    df = df.merge(q[["image_id", "condition", *QUALITY]], on=["image_id", "condition"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def pairs(df: pd.DataFrame):
    """Every damaged (and clean) fit paired with the clean fit of the same photo."""
    clean = df[df.condition == "clean"].set_index("image_id").code
    d = df[df.image_id.isin(clean.index)].copy()
    d["target"] = d.image_id.map(clean)
    return d


PROFILE_IDS = ["clean", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "R1", "R2", "R3", "R4"]


def damage_features(d: pd.DataFrame) -> np.ndarray:
    """Known damage (demo setting: the damage type is given, not detected): one-hot damage type (clean included)
    + one-hot severity (all zero for clean)."""
    prof = d.condition.str.split("_").str[0].to_numpy()
    sev = d.condition.str.extract(r"_s(\d)$")[0].fillna(0).astype(int).to_numpy()
    x = np.zeros((len(d), len(PROFILE_IDS) + 3), np.float32)
    x[np.arange(len(d)), [PROFILE_IDS.index(p) for p in prof]] = 1
    m = sev > 0
    x[np.flatnonzero(m), len(PROFILE_IDS) + sev[m] - 1] = 1
    return x


def quality_features(d: pd.DataFrame, stats=None):
    x = d[QUALITY].to_numpy(np.float32).copy()
    x[:, 0] = np.log1p(x[:, 0]); x[:, 3] = np.log1p(x[:, 3])
    x = np.nan_to_num(x)
    if stats is None:
        stats = (x.mean(0), x.std(0) + 1e-6)
    return (x - stats[0]) / stats[1], stats


class Flame(nn.Module):
    """FLAME vertices from shape + expression + jaw (no global rotation, neck or eyes), in mm."""

    def __init__(self, n_shape: int = 100):
        super().__init__()
        self.n_shape = n_shape
        sys.path.insert(0, str(DECA))
        from decalib.models.FLAME import FLAME
        from types import SimpleNamespace
        cfg = SimpleNamespace(flame_model_path=str(DECA / "data" / "generic_model.pkl"), n_shape=n_shape, n_exp=50,
                              flame_lmk_embedding_path=str(DECA / "data" / "landmark_embedding.npy"))
        self.f = FLAME(cfg).eval()
        for p in self.f.parameters():
            p.requires_grad_(False)

    def forward(self, code):
        from decalib.models.lbs import lbs
        n = code.shape[0]
        k = self.n_shape + 50
        betas = code[:, :k]
        zero = code.new_zeros(n, 3)
        full_pose = torch.cat([zero, zero, code[:, k:k + 3], zero, zero], 1)
        v, _ = lbs(betas, full_pose, self.f.v_template.unsqueeze(0).expand(n, -1, -1), self.f.shapedirs,
                   self.f.posedirs, self.f.J_regressor, self.f.parents, self.f.lbs_weights, dtype=torch.float32)
        return v * 1000.0


class Corrector(nn.Module):
    def __init__(self, n_code=153, n_q=len(QUALITY), hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_code + n_q, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, n_code))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, code, q):
        return code + self.net(torch.cat([code, q], 1))


def region_weights():
    reg = flame_regions()
    w = np.full(5023, 0.1, np.float32)
    w[reg["face"]] = 1.0
    return torch.from_numpy(w / w.sum()), reg


def per_region(err: np.ndarray, reg) -> dict:
    return {k: err[:, reg[k]].mean(1) for k in ("face", "forehead", "nose", "mouth", "cheeks", "eyes")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="deca")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clean-weight", type=float, default=1.0, help="loss weight of clean->clean pairs")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--damage-known", action="store_true",
                    help="also give the corrector the damage type and severity (demo setting; no detector)")
    a = ap.parse_args()
    torch.manual_seed(0); t0 = time.time()
    tr_root, te_root, q_tr, q_te, n_shape = MODELS[a.model]
    tr_all = pairs(load_codes(tr_root, "train", a.model, q_tr))
    te = pairs(load_codes(te_root, "test", a.model, q_te))
    subj = sorted(tr_all.image_id.str[:3].unique())
    val_s = set(subj[-VAL_SUBJECTS:])
    va = tr_all[tr_all.image_id.str[:3].isin(val_s)]; tr = tr_all[~tr_all.image_id.str[:3].isin(val_s)]
    print(f"pairs: train {len(tr)} ({len(subj) - VAL_SUBJECTS} people), val {len(va)} ({sorted(val_s)}), "
          f"test {len(te)} | load {time.time() - t0:.0f}s", flush=True)
    qtr, stats = quality_features(tr)
    extra = (lambda d: damage_features(d)) if a.damage_known else (lambda d: np.zeros((len(d), 0), np.float32))
    qf = lambda d, st=None: np.concatenate([quality_features(d, st)[0], extra(d)], 1)
    qtr = qf(tr)
    T = lambda d, q: (torch.from_numpy(np.stack(d.code.to_numpy())), torch.from_numpy(q),
                      torch.from_numpy(np.stack(d.target.to_numpy())),
                      torch.from_numpy(np.where(d.condition.to_numpy() == "clean", a.clean_weight, 1.0).astype(np.float32)))
    Xtr, Xva, Xte = T(tr, qtr), T(va, qf(va, stats)), T(te, qf(te, stats))
    flame, model = Flame(n_shape), Corrector(n_code=n_shape + 53, n_q=qtr.shape[1])
    w, reg = region_weights()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def loss_fn(code, q, tgt, sw):
        with torch.no_grad():
            vt = flame(tgt)
        d = (flame(model(code, q)) - vt).norm(dim=-1)          # (n, 5023) mm
        return ((d * w).sum(1) * sw).sum() / sw.sum()

    def evaluate(X):
        model.eval(); errs = {"before": [], "after": []}
        with torch.no_grad():
            for i in range(0, len(X[0]), 512):
                c, q, t = (x[i:i + 512] for x in X[:3])
                vt = flame(t)
                errs["before"].append((flame(c) - vt).norm(dim=-1).numpy())
                errs["after"].append((flame(model(c, q)) - vt).norm(dim=-1).numpy())
        model.train()
        return {k: np.concatenate(v) for k, v in errs.items()}

    best, best_state = 1e9, None
    for ep in range(a.epochs):
        perm = torch.randperm(len(Xtr[0])); tot = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            loss = loss_fn(*(x[idx] for x in Xtr))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        e = evaluate(Xva); dmg = va.condition.to_numpy() != "clean"
        v_before = (e["before"][dmg] * w.numpy()).sum(1).mean(); v_after = (e["after"][dmg] * w.numpy()).sum(1).mean()
        if v_after < best:
            best, best_state = v_after, {k: x.clone() for k, x in model.state_dict().items()}
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"ep {ep:3d} train {tot / len(perm):.4f} | val damaged weighted mm before {v_before:.4f} "
                  f"after {v_after:.4f} ({100 * (v_after / v_before - 1):+.1f}%) | {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "quality_stats": [s.tolist() for s in stats], "damage_known": a.damage_known},
               OUT / f"{a.model}_corrector{a.tag}.pt")

    # Test: the 6 held-out people. Distance to the own-clean mesh, per region, before vs after.
    e = evaluate(Xte)
    rows = []
    for when in ("before", "after"):
        r = per_region(e[when], reg)
        rows.append(pd.DataFrame({"image_id": te.image_id.to_numpy(), "condition": te.condition.to_numpy(),
                                  "when": when, **{f"s_{k}": v for k, v in r.items()}}))
    res = pd.concat(rows)
    res.to_csv(OUT / f"{a.model}_test_selfcompare{a.tag}.csv", index=False)
    res["profile"] = res.condition.str.split("_").str[0]
    dm = res[res.condition != "clean"]
    summary = dm.pivot_table(index="when", values=[c for c in res if c.startswith("s_")], aggfunc="mean").T
    summary["change_%"] = 100 * (summary["after"] / summary["before"] - 1)
    print("\nTEST (6 people), damaged photos, mm to own-clean mesh:\n", summary.round(4).to_string())
    by = dm.pivot_table(index="profile", columns="when", values="s_face", aggfunc="mean")
    by["change_%"] = 100 * (by["after"] / by["before"] - 1)
    print("\nby damage type (face):\n", by.round(4).to_string())
    clean = res[res.condition == "clean"].groupby("when").s_face.mean()
    print("\nclean photos moved by the corrector (mm, face):", round(float(clean.get("after", 0)), 4))
    with torch.no_grad():
        corrected = model(Xte[0], Xte[1]).numpy()
    np.savez_compressed(OUT / f"{a.model}_test_corrected{a.tag}.npz", image_id=te.image_id.to_numpy().astype(str),
                        condition=te.condition.to_numpy().astype(str), code=corrected)
    (OUT / f"{a.model}_summary{a.tag}.json").write_text(json.dumps({"summary": summary.round(5).to_dict(),
                                                       "by_profile": by.round(5).to_dict()}, indent=1))
    print(f"done {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
