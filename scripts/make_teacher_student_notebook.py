"""Generate notebooks/kaggle/K23_smirk_teacher_student.ipynb: fine-tune SMIRK's encoder so a damaged photo gives the
mesh SMIRK gives for the clean photo (teacher-student; the image-seeing version of our code corrector).

    .venv-linux/bin/python scripts/make_teacher_student_notebook.py
    .venv-linux/bin/python scripts/kaggle_push.py notebooks/kaggle/K23_smirk_teacher_student.ipynb --account b \
        --slug tf3d-k23-smirk-ts --data face1-full --dataset satyapaladuguplus/tf3d-smirk-assets

Teacher: the original SMIRK encoder on the clean photo (frozen). Student: a copy, trained on damaged versions made on
the fly with src/robustness/profiles.py (all 14 damage types x 3 strengths, new random damage every epoch) plus some
clean photos (kept unchanged). Loss: the same face-weighted FLAME vertex distance as the code corrector (mm). Training
people: the 32 train subjects (last 4 held out for validation). Then the student fits all 3,096 test photos (6 test
people x 4 expressions x 3 views x 43 conditions) through the normal SMIRK pipeline, and every mesh is scored against
the TU scan on Kaggle (same scorer as the benchmark).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

TRAIN_HOURS = 3.0


def cells():
    return [
        md("""# K23 · SMIRK teacher-student: a corrector that sees the image

Teacher = SMIRK on the clean photo (frozen). Student = SMIRK fine-tuned on damaged photos to give the teacher's mesh.
Real FaceScape photos only; damage made on the fly with the benchmark's own damage functions. Test: all 3,096 test
photos, scored against the TU scans here (no local CPU)."""),
        code('''import os, shutil, subprocess, sys, time, json
REPO_URL, BRANCH = "https://github.com/saltypal/TrueFace3D.git", "facescape-c"
REPO = "/tmp/TrueFace3D" if os.path.isdir("/kaggle") else os.path.abspath("_clone_TrueFace3D")
shutil.rmtree(REPO, ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO], check=True)
COMMIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
os.chdir(REPO); sys.path.insert(0, REPO)
T0 = time.time()
from pathlib import Path
OUT = Path("/kaggle/working/k23"); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "run_info.json").write_text(json.dumps({"commit": COMMIT, "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
print(f"[setup] commit {COMMIT}", flush=True)'''),
        code('''from src.kaggle import readiness, setup
ENV = readiness.environment(); print(ENV["nvidia_smi"]); assert ENV["torch"].get("available"), "no CUDA device"
REPORT = setup.main(["--skip-appearance"])
assert "not attached" not in str(REPORT.get("smirk_assets")), "attach the tf3d-smirk-assets dataset"
import importlib
try:
    importlib.import_module("mediapipe")
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=False)
os.environ["TRUEFACE3D_COMPARATOR_DEVICE"] = "cuda"
print("[setup] done", f"{(time.time() - T0) / 60:.1f} min", flush=True)'''),

        md("## 1. Data: training photos (clean) and the test grid"),
        code('''import numpy as np, pandas as pd, cv2, torch, pickle, random
from src.facescape.dataset import FaceScapeC
from src.kaggle import facescape_jobs as fj
from src.robustness.profiles import apply, PROFILES, SEVERITIES
DS = FaceScapeC.find(); DROOT = Path(DS.root)
man = pd.read_csv(DROOT / "manifest_clean.csv")
TRAIN = man[man.split == "train"].reset_index(drop=True)
subj = sorted(TRAIN.subject.unique()); VAL_S = set(subj[-4:])
TEST_ROWS = fj.benchmark_cases(DS, split="test")
FACE_PX = np.array([json.loads((DROOT / c).read_text())["face_px"] for c in TRAIN.camera])
print(f"[data] {len(TRAIN)} clean training photos ({len(subj)} people, validation {sorted(VAL_S)}); {len(TEST_ROWS)} test images", flush=True)'''),

        md("## 2. SMIRK: encoder, FLAME, face crops, teacher meshes"),
        code(r'''from src.geometry import baseline_worker as bw
from src.geometry.baselines import SMIRK
from skimage.transform import estimate_transform
enc_mod, flame_mod = bw._smirk_modules()
_orig = enc_mod.create_backbone
enc_mod.create_backbone = lambda name, pretrained=True: _orig(name, pretrained=False)     # weights come from the checkpoint
CK = torch.load(SMIRK / "pretrained_models/SMIRK_em1.pt", map_location="cpu", weights_only=True)
def new_encoder():
    e = enc_mod.SmirkEncoder()
    e.load_state_dict({k[len("smirk_encoder."):]: v for k, v in CK.items() if k.startswith("smirk_encoder.")}, strict=True)
    return e
bw.load_chumpy()
with bw._cwd(SMIRK):
    FL = flame_mod.FLAME(flame_model_path=str(SMIRK / "assets/FLAME2020/generic_model.pkl"),
                         flame_lmk_embedding_path=str(SMIRK / "assets/landmark_embedding.npy")).eval().cuda()
for p in FL.parameters(): p.requires_grad_(False)
masks = pickle.load(open(SMIRK / "assets/FLAME_masks/FLAME_masks.pkl", "rb"), encoding="latin1")
W = torch.full((5023,), 0.1, device="cuda"); W[torch.as_tensor(masks["face"])] = 1.0       # face region counts most

def verts(o):
    """FLAME vertices in mm from shape + expression + jaw + eyelids, no global rotation (scan scoring aligns rigidly)."""
    n = o["shape_params"].shape[0]
    d = {k: o[k].float() for k in ("shape_params", "expression_params", "jaw_params", "eyelid_params")}
    d["pose_params"] = torch.zeros(n, 3, device=d["shape_params"].device)
    with torch.autocast("cuda", enabled=False):
        return FL.forward(d)["vertices"] * 1000.0

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
DET = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(SMIRK / "assets/face_landmarker.task")),
    num_faces=1, min_face_detection_confidence=0.1, min_face_presence_confidence=0.1))
def crop_params(bgr):
    """SMIRK demo crop (1.4 x the landmark box), as fractions of the image width/height."""
    r = DET.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    if not r.face_landmarks: return None
    h, w = bgr.shape[:2]; k = np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]])
    l, rt, t, b = k[:, 0].min(), k[:, 0].max(), k[:, 1].min(), k[:, 1].max()
    size = (rt - l + b - t) / 2 * 1.4
    return np.array([(l + rt) / 2 / w, (t + b) / 2 / h, size / w], np.float32)
def crop(bgr, p, jitter=None):
    h, w = bgr.shape[:2]; cx, cy, size = p[0] * w, p[1] * h, p[2] * w
    if jitter is not None:
        cx += jitter[0] * size; cy += jitter[1] * size; size *= 1 + jitter[2]
    src = np.array([[cx - size / 2, cy - size / 2], [cx - size / 2, cy + size / 2], [cx + size / 2, cy - size / 2]])
    M = estimate_transform("similarity", src, np.array([[0, 0], [0, 223], [223, 0]])).params[:2]
    return cv2.warpAffine(bgr, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
def to_tensor(bgr224): return torch.from_numpy(np.ascontiguousarray(bgr224[..., ::-1])).permute(2, 0, 1).float() / 255.0

t = time.time()
CROPS = [crop_params(cv2.imread(str(DROOT / p))) for p in TRAIN.path]
keep = np.array([c is not None for c in CROPS])
TRAIN = TRAIN[keep].reset_index(drop=True); FACE_PX = FACE_PX[keep]; CROPS = np.stack([c for c in CROPS if c is not None])
teacher = new_encoder().cuda().eval()
TV = []
with torch.no_grad():
    for i in range(0, len(TRAIN), 64):
        x = torch.stack([to_tensor(crop(cv2.imread(str(DROOT / TRAIN.path[j])), CROPS[j])) for j in range(i, min(i + 64, len(TRAIN)))]).cuda()
        TV.append(verts(teacher(x)))
TV = torch.cat(TV)                                     # teacher mesh of every clean training photo (mm)
print(f"[teacher] {len(TRAIN)} clean photos with a face, meshes {tuple(TV.shape)}, {time.time() - t:.0f}s", flush=True)'''),

        md("## 3. Training: new random damage every epoch"),
        code(f'''CONDS = [(p, s) for p in PROFILES for s in SEVERITIES]
class Pairs(torch.utils.data.Dataset):
    def __init__(self, idx, n_per, clean_p, train):
        self.idx, self.n_per, self.clean_p, self.train = list(idx), n_per, clean_p, train
    def __len__(self): return len(self.idx) * self.n_per
    def __getitem__(self, i):
        k = self.idx[i % len(self.idx)]
        rng = np.random.default_rng(None if self.train else 1000 + i)
        bgr = cv2.imread(str(DROOT / TRAIN.path[k]))
        clean = rng.random() < self.clean_p
        cond = "clean"
        if not clean:
            p, s = CONDS[rng.integers(len(CONDS))]; cond = f"{{p}}_s{{s}}"
            rgb, _ = apply(np.ascontiguousarray(bgr[..., ::-1]), p, int(s), face_px=float(FACE_PX[k]), seed=int(rng.integers(2**31)))
            bgr = np.ascontiguousarray(rgb[..., ::-1])
        jit = (rng.normal(0, .03), rng.normal(0, .03), rng.normal(0, .04)) if self.train else None   # detection noise
        return to_tensor(crop(bgr, CROPS[k], jit)), k, float(clean)
tr_idx = [i for i in range(len(TRAIN)) if TRAIN.subject[i] not in VAL_S]
va_idx = [i for i in range(len(TRAIN)) if TRAIN.subject[i] in VAL_S]
DL = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=48, shuffle=sh, num_workers=4, persistent_workers=False, drop_last=sh)
VA = Pairs(va_idx, 2, 0.15, False)

student = new_encoder().cuda()
for p in student.pose_encoder.parameters(): p.requires_grad_(False)      # pose does not change the scored shape
params = [p for p in student.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
scaler = torch.cuda.amp.GradScaler()
def wloss(v, k):
    return ((v - TV[k]).norm(dim=-1) * W).sum(1) / W.sum()             # face-weighted mean vertex distance, mm

@torch.no_grad()
def evaluate(model):
    model.eval(); d, c = [], []
    for x, k, cl in DL(VA, False):
        e = wloss(verts(model(x.cuda())), k.cuda()).cpu()
        d += e[cl == 0].tolist(); c += e[cl == 1].tolist()
    return float(np.mean(d)), float(np.mean(c)) if c else float("nan")
base = evaluate(teacher)
print(f"[val] original SMIRK: damaged photos {{base[0]:.3f}} mm from its clean mesh, clean photos {{base[1]:.3f}} mm", flush=True)
LOG = {{"baseline": base, "epochs": []}}
best, best_state, t_end, ep = 1e9, None, time.time() + {TRAIN_HOURS} * 3600, 0
sched = None
while time.time() < t_end and ep < 40:
    ep += 1; student.train(); t = time.time(); losses = []
    for x, k, cl in DL(Pairs(tr_idx, 3, 0.2, True), True):
        x, k, cl = x.cuda(non_blocking=True), k.cuda(), cl.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            o = student(x)
        l = (wloss(verts(o), k) * (1 + cl)).mean()                        # clean photos count double: keep them unchanged
        opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); losses.append(l.item())
        if time.time() > t_end: break
    if sched is None:                                                   # cosine over the epochs that fit in the budget
        n_ep = max(2, min(40, int(({TRAIN_HOURS} * 3600) / max(1, time.time() - t))))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep - 1)
    sched.step()
    v = evaluate(student)
    LOG["epochs"].append({{"epoch": ep, "train": float(np.mean(losses)), "val_damaged": v[0], "val_clean": v[1], "seconds": time.time() - t}})
    print(f"[epoch {{ep}}] train {{np.mean(losses):.3f}} | val damaged {{v[0]:.3f}} (SMIRK {{base[0]:.3f}}), clean {{v[1]:.3f}} | {{time.time() - t:.0f}}s", flush=True)
    if v[0] + 0.5 * v[1] < best:
        best = v[0] + 0.5 * v[1]; best_state = {{k: x.detach().cpu().clone() for k, x in student.state_dict().items()}}
    (OUT / "train_log.json").write_text(json.dumps(LOG, indent=1))
student.load_state_dict(best_state); student.eval()
torch.save({{k: x.half() for k, x in best_state.items()}}, OUT / "student_encoder_fp16.pt")
print("[train] best epoch", min(LOG["epochs"], key=lambda e: e["val_damaged"] + 0.5 * e["val_clean"]), flush=True)'''),

        md("## 4. Test: the student through the normal SMIRK pipeline (detection on the damaged photo itself)"),
        code('''t = time.time()
warm = OUT / "_warm"; shutil.rmtree(warm, ignore_errors=True)
bw.fit_one("smirk", DROOT / TEST_ROWS[0]["path"], warm, batch=True)    # loads SMIRK, FLAME and MediaPipe once
key = next(k for k in bw._MODELS if k[0] == "smirk")
_, fl, det, mpmod = bw._MODELS[key]
bw._MODELS[key] = (student, fl, det, mpmod)                               # same pipeline, student encoder
shutil.rmtree(warm, ignore_errors=True)
torch.set_grad_enabled(False)
ok = 0
for i, r in enumerate(TEST_ROWS, 1):
    d = OUT / "fits/smirk" / r["condition"] / r["image_id"]
    if not (d / "record.json").exists():
        res = bw.fit_one("smirk", DROOT / r["path"], d, batch=True)
        d.mkdir(parents=True, exist_ok=True)
        (d / "record.json").write_text(json.dumps({"model": "smirk", "image_id": r["image_id"], "condition": r["condition"],
                                                   "fit_status": res.get("fit_status"), "encoder": "teacher-student"}))
    ok += json.loads((d / "record.json").read_text())["fit_status"] == "success"
    if i % 300 == 0: print(f"[test] {i}/{len(TEST_ROWS)} fitted ({ok} with a face), {(time.time() - t) / 60:.1f} min", flush=True)
print(f"[test] {ok} of {len(TEST_ROWS)} with a mesh, {(time.time() - t) / 60:.1f} min", flush=True)'''),

        md("## 5. Score every mesh against the TU scan (benchmark scorer)"),
        code('''from src.facescape.score import score_folder
t = time.time()
S = score_folder(OUT / "fits", OUT / "scores.csv", protocols=("posed",), workers=4, progress_every=500)
print(f"[score] {len(S)} rows, {(S.score_status == 'success').sum()} scored, {(time.time() - t) / 60:.1f} min", flush=True)
ok = S[S.score_status == "success"]
cl = ok[ok.condition == "clean"].set_index("image_id").mean_mm
dm = ok[ok.condition != "clean"].assign(base=lambda x: x.image_id.map(cl)).dropna(subset=["base"])
print(f"[score] student: clean {cl.mean():.4f} mm, damaged {dm.mean_mm.mean():.4f} mm, increase over its own clean {(dm.mean_mm - dm.base).mean():+.4f} mm", flush=True)'''),

        md("## 6. Zip: scores, training log, student weights, meshes of subjects 340/344 (the ones that may be shown)"),
        code('''import zipfile
ZIP = OUT.with_suffix(".zip"); n = 0
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if not p.is_file(): continue
        rel = p.relative_to(OUT)
        if rel.parts[0] == "fits" and not rel.parts[3].startswith(("340_", "344_")): continue
        zf.write(p, p.relative_to(OUT.parent)); n += 1
print(f"[zip] {n} files, {ZIP.stat().st_size / 1e6:.0f} MB; total {(time.time() - T0) / 60:.0f} min", flush=True)'''),
    ]


if __name__ == "__main__":
    print(save(ROOT / "notebooks/kaggle/K23_smirk_teacher_student.ipynb", cells()))
