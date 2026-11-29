"""Write DECA fit bundles with the corrector's codes, in the layout the scan scorer reads, so corrected DECA can be
scored exactly like the original (src/facescape/score.py, model name "deca").

For each test fit: decode the original and the corrected codes with FLAME (no global rotation), fit the similarity
that maps the original decode onto the stored posed.obj (DECA's own placement), and apply it to the corrected decode.
Same for the neutral mesh (identity only). landmarks68 (on the neutral mesh) and record.json are copied.

    OMP_NUM_THREADS=2 .venv-linux/bin/python -m src.correction.deca_corrected_fits --tag _cw4
    -> /mnt/DataBunker/benchmark_local/deca_corr<tag>/fits/deca/<condition>/<image_id>/
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from ..evaluation import fit_similarity
from ..facescape.score import _obj
from .deca_code_corrector import MODELS, OUT as CODES, Flame, code_of


def write_obj(path, v, f):
    with open(path, "w") as fh:
        fh.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))


def similarity_apply(src, dst, pts):
    T = fit_similarity(src, dst)                     # 4x4, column vectors
    return pts @ T[:3, :3].T + T[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", choices=MODELS, default="deca")
    a = ap.parse_args()
    z = np.load(CODES / f"{a.model}_test_corrected{a.tag}.npz")
    out = Path(f"/mnt/DataBunker/benchmark_local/{a.model}_corr{a.tag}/fits/{a.model}")
    n_shape = MODELS[a.model][4]
    flame = Flame(n_shape)
    src_root = MODELS[a.model][1] / "fits" / a.model
    n = 0
    for i0 in range(0, len(z["code"]), 256):
        ids, conds = z["image_id"][i0:i0 + 256], z["condition"][i0:i0 + 256]
        new = torch.from_numpy(z["code"][i0:i0 + 256])
        old = torch.from_numpy(np.stack([code_of(a.model, np.load(src_root / c / i / "native" / "native_fit.npz"))
                                         for i, c in zip(ids, conds)]).astype(np.float32))
        neutral = lambda c: torch.cat([c[:, :n_shape], torch.zeros_like(c[:, n_shape:])], 1)
        with torch.no_grad():
            vo, vn, no, nn_ = (flame(x).numpy().astype(np.float64) for x in (old, new, neutral(old), neutral(new)))
        for k, (i, c) in enumerate(zip(ids, conds)):
            src, dst = src_root / c / i, out / c / i
            (dst / "native").mkdir(parents=True, exist_ok=True)
            pv, pf = _obj(src / "native" / "posed.obj")
            nv, nf = _obj(src / "neutral.obj")
            # add only the corrector's change, carried into the stored mesh's frame (keeps what FLAME's
            # shape/expression/jaw decode leaves out, e.g. SMIRK's eyelids)
            write_obj(dst / "native" / "posed.obj", pv + similarity_apply(vo[k], pv, vn[k]) - similarity_apply(vo[k], pv, vo[k]), pf)
            write_obj(dst / "neutral.obj", nv + similarity_apply(no[k], nv, nn_[k]) - similarity_apply(no[k], nv, no[k]), nf)
            shutil.copy(src / "native" / "landmarks68.npy", dst / "native" / "landmarks68.npy")
            for name in ("record.json", "neutral_landmarks.npy"):
                if (src / name).exists():
                    shutil.copy(src / name, dst / name)
            n += 1
    print(n, "corrected fit bundles ->", out)


if __name__ == "__main__":
    main()
