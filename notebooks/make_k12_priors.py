"""Generate notebooks/kaggle/K12_vits_train_priors.ipynb: RealDenseFace ViT-S priors for the corrector's training split.

    .venv-linux/bin/python notebooks/make_k12_priors.py
    .venv-linux/bin/python scripts/kaggle_push.py notebooks/kaggle/K12_vits_train_priors.ipynb --account a \
        --slug tf3d-k12-vits-train-priors --data face1-full

Scope: FaceScape-C training split (32 subjects x 20 expressions x 3 views clean = 1,920, plus 3 sampled
degradations each = 5,760) = 7,680 images. Priors only (no FLAME solver), lean format (~0.5 MB per image).
A parity gate first checks that priors-only mode reproduces the full fit's per-vertex priors on one image.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "facescape").is_dir())
sys.path.insert(0, str(REPO))

from src.kaggle.notebook_kit import clone_cell, code, md, run_info_cell, save, zip_cell  # noqa: E402

OUT = "/kaggle/working/k12_vits_train_priors"


def cells():
    return [
        md("""# K12 - RealDenseFace ViT-S priors on the FaceScape-C training split (corrector training data)

Real FaceScape photos only. 32 training subjects (never a test subject) x 20 expressions x 3 views:
1,920 clean photos + 5,760 degraded (3 sampled degradations each) = **7,680 images**.

For every image the RealDenseFace network runs once and its per-vertex priors (2D position, depth and both
log-variances for 5,023 FLAME vertices, plus the face box) are saved at full precision, with the raw UV maps
at 256x256 float16. The FLAME solver is skipped: the corrector learns degraded priors -> clean priors.
A parity gate checks this mode against a full fit before the run."""),
        code(clone_cell()),
        code(run_info_cell(OUT)),
        md("## 1. GPUs and environment"),
        code('''from src.kaggle import readiness
ENV = readiness.environment()
print(ENV["nvidia_smi"]); print(json.dumps(ENV["torch"], indent=1))
(OUT / "environment.json").write_text(json.dumps(ENV, indent=1, default=str))
assert ENV["torch"].get("available"), "no CUDA device"
MODEL = "vits"'''),
        md("## 2. Upstream code, weights and CUDA extensions"),
        code('''from src.kaggle import setup
t = time.time(); REPORT = setup.main(["--skip-appearance"])
(OUT / "setup_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
print("[setup] builds:", REPORT.get("builds"), f"{(time.time() - t) / 60:.1f} min", flush=True)
import importlib
IMPORTS = {}
for m in ("nvdiffrast.torch", "flame_solver", "pytorch3d"):
    try:
        importlib.import_module(m); IMPORTS[m] = "ok"
    except Exception as e:  # noqa: BLE001
        IMPORTS[m] = f"{type(e).__name__}: {e}"[:200]
print("[import]", IMPORTS, flush=True)
for m in ("nvdiffrast.torch", "flame_solver"):
    assert IMPORTS[m] == "ok", f"{m}: {IMPORTS[m]}"'''),
        md("## 3. Training split"),
        code('''import pandas as pd
from src.facescape.dataset import FaceScapeC
from src.kaggle import facescape_jobs as fj, priors_jobs as pj, runner
DS = FaceScapeC.find(); print("[data]", DS.root, flush=True)
ROWS = fj.benchmark_cases(DS, split="train")
scope = pd.DataFrame(ROWS); scope.to_csv(OUT / "scope.csv", index=False)
print(f"[data] {len(ROWS)} images; {scope.subject.nunique()} subjects; {scope.expression.nunique()} expressions; "
      f"clean {int((scope.condition == 'clean').sum())}", flush=True)
TEST_SUBJECTS = {int(r["subject"]) for r in DS.subjects if r["split"] == "test"}
assert len(ROWS) == 7680 and not set(scope.subject.astype(int)) & TEST_SUBJECTS, "test subject in training split"'''),
        md("## 4. Parity gate: priors-only mode must match a full fit on the same image"),
        code('''import numpy as np
first = next(r for r in ROWS if r["condition"] == "clean")
item = [[first["image_id"], "clean", first["path"]]]
PAR = OUT / "parity"
runner.launch("src.kaggle.facescape_jobs:run_job", [{"kind": "facescape", "model": MODEL, "variant": "clean",
              "items": item, "out": str(PAR / "full")}], PAR / "logs_full", gpu_ids=[0], cwd=REPO, report_every=30)
runner.launch("src.kaggle.priors_jobs:run_job", [{"model": MODEL, "variant": "clean", "items": item,
              "out": str(PAR / "lean")}], PAR / "logs_lean", gpu_ids=[0], cwd=REPO, report_every=30)
full = sorted((PAR / "full").rglob("priors.npz")); lean = sorted((PAR / "lean").rglob("priors.npz"))
assert full and lean, ((PAR / "logs_lean" / "worker_gpu0.log").read_text()[-3000:])
a, b = np.load(full[0]), np.load(lean[0])
DIFF = {k: float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
        for k in ("vertex_coord", "vertex_coord_log_var", "vertex_depth", "vertex_depth_log_var", "face_bbox")}
print("[parity] max abs difference full fit vs priors-only:", DIFF, flush=True)
(OUT / "parity.json").write_text(json.dumps(DIFF, indent=1))
assert max(DIFF.values()) < 1e-3, "priors-only mode differs from the full fit"'''),
        md("## 5. Full run on both GPUs (no new chunks after 10.5 h)"),
        code('''DEADLINE = T0 + 10.5 * 3600
JOBS = []
for cond in fj.condition_order(ROWS):
    JOBS.append({"model": MODEL, "variant": cond, "out": str(OUT),
                 "items": [[r["image_id"], cond, r["path"]] for r in ROWS if r["condition"] == cond]})
print(f"[run] {len(JOBS)} jobs, {len(ROWS)} images on 2 GPUs; deadline {time.strftime('%H:%M', time.localtime(DEADLINE))}",
      flush=True)
codes = runner.launch("src.kaggle.priors_jobs:run_job", JOBS, OUT / "logs", gpu_ids=[0, 1], cwd=REPO,
                      extra_env={"TRUEFACE3D_DEADLINE": str(DEADLINE)}, report_every=120)
print("[run] worker exit codes", codes, flush=True)'''),
        md("## 6. Results: coverage and timing"),
        code('''R = pd.DataFrame(pj.read_records(OUT)); R.to_csv(OUT / "priors.csv", index=False)
print(f"[result] {len(R)} of {len(ROWS)} images; success {(R.status == 'success').sum()}", flush=True)
R["profile"] = R.condition.str.split("_").str[0]
display(R.pivot_table(index="profile", columns="status", values="image_id", aggfunc="count", fill_value=0))
display(R[R.batch_index > 0].prior_seconds.describe().round(3))'''),
        md("## 7. Zip every output"),
        code(zip_cell(OUT, exclude=("*.whl", "__pycache__"))),
    ]


if __name__ == "__main__":
    print(save(REPO / "notebooks" / "kaggle" / "K12_vits_train_priors.ipynb", cells()))
