"""Generate the FaceScape-C mesh benchmark notebooks (K10), one per model, for either Kaggle account.

    .venv-linux/bin/python notebooks/make_k10_benchmark.py            # writes notebooks/kaggle/K10_*.ipynb
    .venv-linux/bin/python scripts/kaggle_push.py notebooks/kaggle/K10_deca.ipynb --account b --slug tf3d-k10-deca

Scope (test grid): test subjects x expressions (1, 2, 3, 19) x 3 views x 43 conditions = 1,548 images per model.
Each notebook: fresh clone -> run info -> GPUs -> CUDA builds (asserted) -> dataset scope -> image quality
of every input -> one-image gate -> full run on both GPUs with an 11 h deadline -> tables -> 344 preview -> zip.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "facescape").is_dir())
sys.path.insert(0, str(REPO))

from src.kaggle.notebook_kit import clone_cell, code, md, run_info_cell, save, zip_cell  # noqa: E402

NEEDS = {"vits": ("nvdiffrast.torch", "flame_solver"), "vitb": ("nvdiffrast.torch", "flame_solver"),
         "deca": (), "emoca": (), "mica": (), "smirk": (), "hrn": ("nvdiffrast.torch", "pytorch3d")}
NAMES = {"vits": "RealDenseFace ViT-S", "vitb": "RealDenseFace ViT-B", "deca": "DECA", "emoca": "EMOCA v2", "mica": "MICA",
         "smirk": "SMIRK", "hrn": "HRN"}


def cells(models, expressions=(1, 2, 3, 19), tag="", subjects=(344, 350, 352), prefix="k10", quality=True, split="test"):
    models = (models,) if isinstance(models, str) else tuple(models)
    model = models[0]
    # HRN writes ~7 MB per fit: fits go to /tmp and only the zip to /kaggle/working (20 GB output limit).
    root = "/tmp" if "hrn" in models else "/kaggle/working"
    out = f"{root}/{prefix}_{'_'.join(models)}{tag}"
    n = 3 * 43 * len(expressions) * len(subjects) if split == "test" else 7680
    names = " + ".join(NAMES[m] for m in models)
    return [
        md(f"""# {prefix.upper()} - FaceScape-C mesh benchmark: {names}

Real FaceScape photos (no renders). Test subjects {", ".join(map(str, subjects))} x expressions {list(expressions)} x views front / left45 / right45
x 43 conditions (clean + C01-C10 and R1-R4 at 3 severities) = **{n:,} images** per model.

Saved for every image: the full fit bundle (meshes, priors when the model has them, renders, logs),
`record.json` (status, timing, GPU), and `quality.csv` (PSNR, SSIM, sharpness, noise, brightness of each input).
Scoring against the TU scans runs locally afterwards (notebook 32); no GPU time is spent on it. Progress prints every 2 minutes."""),
        code(clone_cell()),
        code(run_info_cell(out)),
        md("## 1. GPUs and environment"),
        code(f'''from src.kaggle import readiness
ENV = readiness.environment()
print(ENV["nvidia_smi"]); print(json.dumps(ENV["torch"], indent=1))
(OUT / "environment.json").write_text(json.dumps(ENV, indent=1, default=str))
assert ENV["torch"].get("available"), "no CUDA device"
MODELS = {list(models)!r}
SPLIT = {split!r}
SUBJECTS = {(list(subjects) if split == "test" else None)!r}
EXPRESSIONS = {(list(expressions) if split == "test" else None)!r}
if "hrn" in MODELS and SPLIT == "train":
    os.environ["TRUEFACE3D_HRN_LEAN"] = "1"   # training split: mesh only, no UV textures or deformation maps
import shutil; print("[disk] /tmp free %.0f GB" % (shutil.disk_usage("/tmp").free / 1e9), flush=True)'''),
        md("## 2. Upstream code, weights and CUDA extensions"),
        code(f'''from src.kaggle import setup
t = time.time(); REPORT = setup.main(["--skip-appearance"])
(OUT / "setup_report.json").write_text(json.dumps(REPORT, indent=1, default=str))
print("[setup] builds:", REPORT.get("builds"), f"{{(time.time() - t) / 60:.1f}} min", flush=True)
print("[setup] missing weights:", REPORT.get("missing_weights"), flush=True)
import importlib
IMPORTS = {{}}
for m in ("nvdiffrast.torch", "flame_solver", "pytorch3d"):
    try:
        importlib.import_module(m); IMPORTS[m] = "ok"
    except Exception as e:  # noqa: BLE001
        IMPORTS[m] = f"{{type(e).__name__}}: {{e}}"[:200]
print("[import]", IMPORTS, flush=True)
(OUT / "imports.json").write_text(json.dumps(IMPORTS, indent=1))
ck = sorted(Path("/kaggle/input").glob("**/EMOCA_v2_lr_mse_20.ckpt")) if Path("/kaggle/input").is_dir() else []
if ck:
    os.environ["TRUEFACE3D_EMOCA_CKPT"] = str(ck[0]); print("[setup] EMOCA checkpoint", ck[0], flush=True)
assert "emoca" not in MODELS or ck, "attach the tf3d-emoca-v2 dataset"
if "smirk" in MODELS:
    assert "not attached" not in str(REPORT.get("smirk_assets")), "attach the tf3d-smirk-assets dataset"
    try:
        importlib.import_module("mediapipe")
    except Exception:  # noqa: BLE001
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=False)
    print("[smirk] mediapipe", getattr(importlib.import_module("mediapipe"), "__version__", "?"), flush=True)
if "hrn" in MODELS:
    assert "not attached" not in str(REPORT.get("hrn_assets")), "attach the tf3d-hrn-assets dataset"
    for pkg, mod in (("tensorflow", "tensorflow"), ("face_alignment", "face_alignment"), ("kornia", "kornia")):
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
        print("[hrn]", mod, getattr(importlib.import_module(mod), "__version__", "?"), flush=True)
for m in {sorted({x for mm in models for x in NEEDS[mm]})!r}:
    assert IMPORTS[m] == "ok", f"{{MODELS}} need {{m}}: {{IMPORTS[m]}}"'''),
        md("## 3. Dataset and benchmark scope"),
        code('''import pandas as pd
from src.facescape.dataset import FaceScapeC
from src.kaggle import facescape_jobs as fj
DS = FaceScapeC.find(); print("[data]", DS.root, flush=True)
ROWS = fj.benchmark_cases(DS, subjects=SUBJECTS, expressions=EXPRESSIONS, split=SPLIT)
scope = pd.DataFrame(ROWS)
print(f"[data] {len(ROWS)} images; subjects {sorted(scope.subject.unique())}; "
      f"expressions {sorted(scope.expression.unique())}; views {sorted(scope.view.unique())}; "
      f"conditions {scope.condition.nunique()}", flush=True)
assert len(ROWS) == (3 * 43 * len(EXPRESSIONS) * len(SUBJECTS) if SPLIT == "test" else 7680), len(ROWS)
scope.to_csv(OUT / "scope.csv", index=False)
scope.groupby(["subject", "view"]).size().unstack()'''),
        *([] if not quality else [
        md("## 4. Input quality of every image (CPU)"),
            code('''from src.facescape import quality
clean_by = {r["image_id"]: r for r in DS.clean_rows}
Q = []
for i, r in enumerate(ROWS, 1):
    Q.append(quality.measure(DS.root, r, clean_by[r["image_id"]]))
    if i % 300 == 0 or i == len(ROWS):
            print(f"[quality] {i}/{len(ROWS)}", flush=True)
Q = pd.DataFrame(Q); Q.to_csv(OUT / "quality.csv", index=False)
Q["profile"] = Q.condition.str.split("_").str[0]
Q.groupby("profile")[["psnr_db", "ssim", "sharpness_lapvar", "noise_sigma_mad", "brightness_mean", "width"]].mean().round(2)'''),
        ]),
        md("## 5. Gate: one clean image per model on GPU 0 must fit before the full run"),
        code('''from src.kaggle import runner
GATE_OUT = OUT   # same folder: the full run skips this finished fit
first = next(r for r in ROWS if r["condition"] == "clean")
gate_job = [{"kind": "facescape", "model": m, "variant": "clean",
             "items": [[first["image_id"], "clean", first["path"]]], "out": str(GATE_OUT)} for m in MODELS]
runner.launch("src.kaggle.facescape_jobs:run_job", gate_job, OUT / "logs_gate", gpu_ids=[0], cwd=REPO, report_every=30)
GATE = fj.read_records(GATE_OUT)
print("[gate]", [(g["image_id"], g["fit_status"], g.get("wall_seconds"), (g.get("message") or "")[:300]) for g in GATE], flush=True)
print((OUT / "logs_gate" / "worker_gpu0.log").read_text()[-3000:])
PASSED = [m for m in MODELS if any(g["model"] == m and g["fit_status"] == "success" for g in GATE)]
print("[gate] passed:", PASSED, "| failed:", [m for m in MODELS if m not in PASSED], flush=True)
assert PASSED, "every gate fit failed; see the log above"
MODELS = PASSED            # a model whose gate failed is skipped; the others still run'''),
        md("## 6. Full run on both GPUs (stops starting new fits after 10.25 h so the zip finishes inside 12 h)"),
        code('''DEADLINE = T0 + 10.25 * 3600
JOBS = fj.make_jobs(ROWS, MODELS, OUT)
print(f"[run] {len(JOBS)} jobs ({sum(len(j['items']) for j in JOBS)} fits) on 2 GPUs; "
      f"deadline {time.strftime('%H:%M', time.localtime(DEADLINE))}", flush=True)
codes = runner.launch("src.kaggle.facescape_jobs:run_job", JOBS, OUT / "logs", gpu_ids=[0, 1], cwd=REPO,
                      extra_env={"TRUEFACE3D_DEADLINE": str(DEADLINE)}, report_every=120)
print("[run] worker exit codes", codes, flush=True)'''),
        md("## 7. Results: status, timing, priors"),
        code('''R = pd.DataFrame(fj.read_records(OUT))
R.drop(columns=["files"], errors="ignore").to_csv(OUT / "fits.csv", index=False)
print(f"[result] {len(R)} records; success {(R.fit_status == 'success').sum()}", flush=True)
R["profile"] = R.condition.str.split("_").str[0]
display(R.pivot_table(index=["model", "profile"], columns="fit_status", values="image_id", aggfunc="count", fill_value=0))
display(R.groupby(["model", "fit_status"]).wall_seconds.describe().round(1))
if "error_stage" in R:
    display(R[R.fit_status != "success"].groupby(["error_stage"]).size().rename("failures"))
print("[result] fits with priors.npz:", int(R.get("has_priors", pd.Series(dtype=bool)).fillna(False).sum()), flush=True)'''),
        md("## 8. Preview: subject 344 (publishable), front view, neutral"),
        code('''import matplotlib.pyplot as plt, cv2
pick = ["clean", "C01_s3", "C04_s3", "C07_s3", "R2_s3"]
img_id = "344_01_front"
fig, ax = plt.subplots(1 + len(MODELS), len(pick), figsize=(3.2 * len(pick), 3.3 * (1 + len(MODELS))))
for j, cond in enumerate(pick):
    row = next((r for r in ROWS if r["image_id"] == img_id and r["condition"] == cond), None)
    if row is not None:
        ax[0, j].imshow(cv2.cvtColor(cv2.imread(str(DS.root / row["path"])), cv2.COLOR_BGR2RGB))
    for i, m in enumerate(MODELS, 1):
        folder = OUT / "fits" / m / cond / img_id
        shots = sorted(folder.rglob("overlay.png")) or sorted(folder.rglob("render.png")) or sorted(folder.rglob("*.png"))
        if shots:
            ax[i, j].imshow(cv2.cvtColor(cv2.imread(str(shots[0])), cv2.COLOR_BGR2RGB)); ax[i, j].set_title(m, fontsize=8)
    ax[0, j].set_title(cond); [a.axis("off") for a in ax[:, j]]
plt.tight_layout(); plt.savefig(OUT / "preview_344.png", dpi=90); plt.show()'''),
        md("## 9. Zip every output (fit bundles, records, quality, logs)"),
        code(zip_cell(out, exclude=("*.whl", "__pycache__"), move=model.startswith("vit") or "hrn" in models,
                     zip_dir="/kaggle/working" if "hrn" in models else None)),
    ]


def main():
    written = []
    # RealDenseFace keeps ~12 MB per fit (9 MB priors), so it is split in two halves of 774 images (~9 GB each).
    for model in ("vits", "vitb"):
        for exprs, tag in (((1, 2), "_e1-2"), ((3, 19), "_e3-19")):
            written.append(save(REPO / "notebooks" / "kaggle" / f"K10_{model}{tag}.ipynb", cells(model, exprs, tag)))
    for model in ("deca", "emoca", "mica"):
        written.append(save(REPO / "notebooks" / "kaggle" / f"K10_{model}.ipynb", cells(model)))
    # K13: RealDenseFace ViT-S on the three extra test subjects (Face1 Full), in two halves like K10.
    for exprs, tag in (((1, 2), "_e1-2"), ((3, 19), "_e3-19")):
        written.append(save(REPO / "notebooks" / "kaggle" / f"K13_vits{tag}.ipynb",
                            cells("vits", exprs, tag, subjects=(325, 339, 340), prefix="k13")))
    # K11: DECA + EMOCA v2 + MICA on the full build (Face1 Full), all six test subjects, one notebook.
    written.append(save(REPO / "notebooks" / "kaggle" / "K11_deca_emoca_mica.ipynb",
                        cells(("deca", "emoca", "mica"), subjects=(325, 339, 340, 344, 350, 352), prefix="k11")))
    # K14: HRN (CUDA only; BFM topology) on all six test subjects. SMIRK runs locally on CPU.
    written.append(save(REPO / "notebooks" / "kaggle" / "K14_hrn_smirk.ipynb",
                        cells(("hrn", "smirk"), subjects=(325, 339, 340, 344, 350, 352), prefix="k14", quality=False)))
    written.append(save(REPO / "notebooks" / "kaggle" / "K15_hrn.ipynb",
                        cells("hrn", subjects=(325, 339, 340, 344, 350, 352), prefix="k15", quality=False)))
    # K17: SMIRK on the training split (32 subjects x 20 expressions x 3 views, clean + 3 sampled degradations each =
    # 7,680 images, the same photos as K12): training data for the FLAME-code prior corrector.
    # K19: HRN on the training split (same 7,680 photos), lean outputs (mesh only).
    written.append(save(REPO / "notebooks" / "kaggle" / "K19_hrn_train.ipynb",
                        cells("hrn", prefix="k19", quality=False, split="train")))
    written.append(save(REPO / "notebooks" / "kaggle" / "K17_smirk_train.ipynb",
                        cells("smirk", prefix="k17", quality=False, split="train")))
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
