"""Prior corrector v2 (GARD-inspired): degraded ViT-S priors -> clean-photo priors, conditioned on blind image quality.

    .venv-linux/bin/python -m src.correction.train_v2 --data /mnt/DataBunker/corrector_data --epochs 25

Differences from v1 (prior_corrector.py):
- conditioning on 8 blind image-quality measures of the input photo + log face-box size (v1 used face width only and a
  fixed gate that switched the correction off for 9 of the 14 FaceScape degradations, whose faces stay large);
- the gate is learned (sigmoid of the quality embedding), so clean photos can still be left untouched;
- training pairs from the 32 FaceScape training people (K12), wrong-box samples dropped; 4 people held out for
  validation (person-disjoint); clean -> clean pairs included so the model learns to leave good photos alone.

Evaluation (test = 6 benchmark people, never seen): per-vertex prior error against the same photo's clean priors,
before and after correction, in % of face-box size (u, v) and depth units; "gap recovered" = 1 - corrected/degraded.
Writes model.pt, test_corrected.npy (float16 features) and metrics CSVs next to the data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

QUALITY = ("log_width", "log_sharpness", "brightness", "contrast", "noise", "blockiness", "clipped", "dark", "log_box")


class CorrectorV2(nn.Module):
    """Per-vertex residual MLP with a vertex embedding, a global shape summary and FiLM quality conditioning."""

    def __init__(self, n_vertices=5023, n_quality=len(QUALITY), width=128, embed=16):
        super().__init__()
        self.vertex_embed = nn.Embedding(n_vertices, embed)
        self.cond = nn.Sequential(nn.Linear(n_quality, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.film = nn.Linear(64, 2 * width)
        self.gate = nn.Linear(64, 1)
        self.local = nn.Sequential(nn.Linear(5 + embed, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, 5))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)   # starts as the identity

    def forward(self, x, q):
        b, n, _ = x.shape
        c = self.cond(q)
        scale, shift = self.film(c).chunk(2, -1)
        h = self.local(torch.cat([x, self.vertex_embed.weight[None].expand(b, n, -1)], -1))
        h = h * (1 + scale[:, None]) + shift[:, None]
        g = h.max(1, keepdim=True).values.expand(-1, n, -1)
        gate = torch.sigmoid(self.gate(c))[:, None]
        return x + gate * self.head(torch.cat([h, g], -1))


def loss_fn(pred, target):
    w = torch.exp(-target[..., 3:4]).clamp(max=1e4)
    w = w / w.mean()
    return ((w * (pred[..., :3] - target[..., :3]).abs()).mean()
            + 0.1 * (pred[..., 3:] - target[..., 3:]).abs().mean())


def prior_error(pred, clean):
    """Mean per-vertex error: 2D position in % of face-box size, depth (prior units)."""
    uv = np.linalg.norm(pred[..., :2] - clean[..., :2], axis=-1).mean(-1) * 100
    dz = np.abs(pred[..., 2] - clean[..., 2]).mean(-1)
    return uv, dz


def pairs(table, feats):
    """Index of each sample's clean counterpart (same image_id, condition 'clean', usable box), or -1."""
    clean = table[(table.condition == "clean") & ~table.bad_box]
    where = dict(zip(clean.image_id, clean.index))
    return table.image_id.map(where).fillna(-1).astype(int).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/mnt/DataBunker/corrector_data"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--val-people", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0); np.random.seed(0)

    tr = pd.read_csv(a.data / "train.csv"); te = pd.read_csv(a.data / "test.csv")
    ftr = np.load(a.data / "train_features.npy", mmap_mode="r"); fte = np.load(a.data / "test_features.npy")
    qmu = tr[list(QUALITY)].mean(); qsd = tr[list(QUALITY)].std() + 1e-6
    qtr = ((tr[list(QUALITY)] - qmu) / qsd).to_numpy(np.float32)
    qte = ((te[list(QUALITY)] - qmu) / qsd).to_numpy(np.float32)

    ctr = pairs(tr, ftr)
    use = (~tr.bad_box.to_numpy()) & (ctr >= 0)
    people = sorted(tr.subject.unique()); val_people = people[-a.val_people:]
    is_val = tr.subject.isin(val_people).to_numpy()
    idx_tr = np.flatnonzero(use & ~is_val); idx_va = np.flatnonzero(use & is_val)
    print(f"train pairs {len(idx_tr)} | val pairs {len(idx_va)} (people {val_people})", flush=True)

    def batch(ix, feats, q, clean_ix):
        x = torch.from_numpy(np.asarray(feats[ix], np.float32))
        y = torch.from_numpy(np.asarray(feats[clean_ix[ix]], np.float32))
        return x, torch.from_numpy(q[ix]), y

    model = CorrectorV2()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(idx_tr) // a.batch + 1))
    best, t0 = np.inf, time.time()
    for ep in range(a.epochs):
        model.train(); np.random.shuffle(idx_tr); tot = 0.0
        for s in range(0, len(idx_tr), a.batch):
            x, q, y = batch(np.sort(idx_tr[s:s + a.batch]), ftr, qtr, ctr)
            loss = loss_fn(model(x, q), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(x)
        model.eval(); vl = 0.0
        with torch.no_grad():
            for s in range(0, len(idx_va), 64):
                x, q, y = batch(idx_va[s:s + 64], ftr, qtr, ctr)
                vl += float(loss_fn(model(x, q), y)) * len(x)
        vl /= len(idx_va)
        print(f"epoch {ep + 1:2d} train {tot / len(idx_tr):.5f} val {vl:.5f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best = vl; torch.save({"model": model.state_dict(), "qmu": qmu.to_dict(), "qsd": qsd.to_dict()},
                                  a.data / "corrector_v2.pt")

    # ------------------------------------------------------------------ test: 6 unseen people
    ck = torch.load(a.data / "corrector_v2.pt"); model.load_state_dict(ck["model"]); model.eval()
    cte = pairs(te, fte)
    ok = (~te.bad_box.to_numpy()) & (cte >= 0)
    out = fte.copy()
    with torch.no_grad():
        for s in range(0, len(te), 64):
            ix = np.arange(s, min(s + 64, len(te)))
            out[ix] = model(torch.from_numpy(fte[ix].astype(np.float32)), torch.from_numpy(qte[ix])).numpy()
    np.save(a.data / "test_corrected.npy", out.astype(np.float16))
    i = np.flatnonzero(ok)
    clean = fte[cte[i]].astype(np.float32)
    uv_d, dz_d = prior_error(fte[i].astype(np.float32), clean)
    uv_c, dz_c = prior_error(out[i].astype(np.float32), clean)
    r = te.iloc[i][["image_id", "condition", "subject", "flat"]].assign(
        uv_degraded=uv_d, uv_corrected=uv_c, depth_degraded=dz_d, depth_corrected=dz_c)
    r.to_csv(a.data / "test_prior_errors.csv", index=False)
    deg = r[r.condition != "clean"]
    summ = {
        "test samples (degraded, usable)": int(len(deg)),
        "uv error degraded (% box)": float(deg.uv_degraded.mean()), "uv error corrected (% box)": float(deg.uv_corrected.mean()),
        "uv gap recovered %": float(100 * (1 - deg.uv_corrected.mean() / deg.uv_degraded.mean())),
        "depth error degraded": float(deg.depth_degraded.mean()), "depth error corrected": float(deg.depth_corrected.mean()),
        "depth gap recovered %": float(100 * (1 - deg.depth_corrected.mean() / deg.depth_degraded.mean())),
        "clean photos: uv change by corrector (% box)": float(r[r.condition == "clean"].uv_corrected.mean()),
        "photos improved (uv)": float((deg.uv_corrected < deg.uv_degraded).mean()),
    }
    print(json.dumps(summ, indent=1))
    by = deg.assign(profile=deg.condition.str[:3]).groupby("condition")[["uv_degraded", "uv_corrected",
                                                                           "depth_degraded", "depth_corrected"]].mean()
    by["uv_recovered_%"] = 100 * (1 - by.uv_corrected / by.uv_degraded)
    by["depth_recovered_%"] = 100 * (1 - by.depth_corrected / by.depth_degraded)
    by.round(3).to_csv(a.data / "test_by_condition.csv")
    print(by.sort_values("uv_degraded", ascending=False).round(2).head(15).to_string())
    (a.data / "test_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
