"""Generate one "how does it work" notebook per algorithm: prepared_for_demo/archive/notebooks/04_<model>_how_it_works.ipynb.

    .venv-linux/bin/python prepared_for_demo/builders/make_04_algorithms.py

Each notebook: the idea, the pipeline (module -> input -> output), the real modules with parameter counts read from
the checkpoint, then the model run step by step on a demo photo from prepared_for_demo/demo_images/
(<model>_demo1.jpg, <model>_demo2.jpg, ... or demo1.jpg ...; falls back to subject 344's clean photo).
DECA, EMOCA, MICA and SMIRK run on this CPU; RealDenseFace and HRN need CUDA, so their notebooks walk through a
stored Kaggle fit of subject 344 instead. Text is plain on purpose: add your own diagrams in the marked cells.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # prepared_for_demo/
sys.path.insert(0, str(HERE.parent))
from src.kaggle.notebook_kit import code, md, save  # noqa: E402

R = "/mnt/DataBunker/TrueFace3D"
INFO = {
    "deca": dict(
        name="DECA", paper="Feng, Feng, Black, Bolkart. *Learning an Animatable Detailed 3D Face Model from In-The-Wild Images.* SIGGRAPH 2021.",
        idea="""One image in, one set of numbers out. A ResNet-50 **encoder** looks at a 224×224 face crop and regresses
236 numbers in one go: who the person is (shape), what face they make (expression), how the head and jaw are turned
(pose), where the camera is, plus skin colour (texture) and lighting. Those numbers drive **FLAME**, a statistical
head model, which turns them into a 5,023-vertex mesh. DECA learned this *without 3D labels*: it renders its own
guess, compares the render with the photo (pixels, landmarks, identity) and adjusts.""",
        steps=[("1 Detect", "SCRFD face detector (ours; DECA ships FAN)", "photo", "face box"),
               ("2 Crop", "square crop, 1.25× the box, resized", "photo + box", "224×224 RGB"),
               ("3 Encode", "E_flame: ResNet-50 + linear layer", "crop", "236 numbers: shape 100, expression 50, pose 6, camera 3, texture 50, light 27"),
               ("4 Build mesh", "FLAME (shape + expression blendshapes, linear blend skinning of neck/jaw/eyes)", "shape, expression, pose", "5,023 vertices, 9,976 triangles"),
               ("5 Neutral face", "FLAME with expression and pose set to 0", "shape only", "neutral identity mesh"),
               ("(6 Detail)", "E_detail + D_detail: UV displacement map (not used in our geometry score)", "crop + expression", "256×256 displacement")],
        ckpt=f"{R}/third_party/DECA/data/deca_model.tar", local=True),
    "emoca": dict(
        name="EMOCA v2", paper="Danecek, Black, Bolkart. *EMOCA: Emotion Driven Monocular Face Capture and Animation.* CVPR 2022.",
        idea="""EMOCA keeps DECA's encoder for identity, pose and camera (we checked: the weights are bit-identical) and
adds a **second ResNet-50 just for expression**. That expression encoder was trained with an extra loss: an
emotion-recognition network must see the same emotion in EMOCA's render as in the photo. Result: same neutral face as
DECA, more expressive (sometimes exaggerated) expressions.""",
        steps=[("1 Detect + crop", "same as DECA", "photo", "224×224 RGB"),
               ("2 Encode", "E_flame (= DECA's)", "crop", "shape 100, pose 6, camera 3, texture, light"),
               ("3 Encode expression", "E_expression: second ResNet-50", "crop", "expression 50 (replaces DECA's)"),
               ("4 Build mesh", "FLAME", "shape + EMOCA expression + pose", "5,023 vertices")],
        ckpt=f"{R}/checkpoints/emoca/EMOCA_v2_lr_mse_20.ckpt", local=True),
    "mica": dict(
        name="MICA", paper="Zielonka, Bolkart, Thies. *Towards Metrical Reconstruction of Human Faces.* ECCV 2022.",
        idea="""MICA only answers *who is this?* It reuses a **face-recognition network (ArcFace)**, which is trained to give
the same 512-number code to the same person regardless of lighting, pose and expression, and learns a small
**mapping network** from that code to 300 FLAME shape numbers. It was trained with real 3D scans (about 2,300 people
from several datasets), so its shapes are metrically accurate. No expression, no pose: always a neutral face.""",
        steps=[("1 Detect", "SCRFD: box + 5 keypoints (eyes, nose, mouth corners)", "photo", "5 keypoints"),
               ("2 Align", "similarity transform to the ArcFace template", "photo + keypoints", "112×112 aligned face"),
               ("3 Identity", "ArcFace (ResNet-100 style)", "aligned face", "512-number identity code (unit length)"),
               ("4 Map", "MLP mapping network", "identity code", "300 FLAME shape numbers"),
               ("5 Build mesh", "FLAME, expression = 0", "shape", "neutral 5,023-vertex mesh (mm)")],
        ckpt=f"{R}/third_party/Pixel3DMM/src/pixel3dmm/preprocessing/MICA/data/pretrained/mica.tar", local=True),
    "smirk": dict(
        name="SMIRK", paper="Retsinas, Filntisis, Danecek, Abrevaya, Roussos, Bolkart, Maragos. *3D Facial Expressions through Analysis-by-Neural-Synthesis.* CVPR 2024.",
        idea="""Three small, fast encoders (MobileNet-v3) each predict one part of FLAME: **pose + camera**, **shape**, and
**expression (+ jaw and eyelids)**. Its trick is in training: instead of a simple graphics render, a **neural
renderer** redraws the face from SMIRK's mesh plus a few sparse pixels of the photo; if the expression is wrong, the
redraw cannot match the photo. It also trains on made-up expressions to avoid copying the same few. Faster and more
expression-faithful than DECA/EMOCA.""",
        steps=[("1 Landmarks", "MediaPipe FaceLandmarker (478 points)", "photo", "face landmarks"),
               ("2 Crop", "square crop 1.4× the landmark box", "photo + landmarks", "224×224 RGB"),
               ("3 Pose encoder", "MobileNet-v3 small", "crop", "head rotation 3 + camera 3"),
               ("4 Shape encoder", "MobileNet-v3 large", "crop", "300 shape numbers"),
               ("5 Expression encoder", "MobileNet-v3 large", "crop", "50 expression + 3 jaw + 2 eyelid"),
               ("6 Build mesh", "FLAME (with eyelid blendshapes)", "all of the above", "5,023 vertices")],
        ckpt=f"{R}/third_party/smirk/pretrained_models/SMIRK_em1.pt", local=True),
    "vits": dict(
        name="RealDenseFace (ViT-S / ViT-B)", paper="Li et al., RealDenseFace (2025), github.com/LinzhouLi/RealDenseFace.",
        idea="""Instead of guessing ~200 numbers directly, RealDenseFace predicts **where every one of FLAME's 5,023 vertices
is in the image, and how deep it is**, with an uncertainty for each. A frozen, self-supervised **DINOv3 vision
transformer** (ViT-S+ or ViT-B, patch 16) reads a 512×512 crop; two transformer **decoders** turn learned queries laid
out on FLAME's UV map into dense maps of 2D position and depth; these are sampled at each vertex's UV location. A
separate **FLAME solver** (a CUDA least-squares optimiser) then finds the FLAME shape, expression, pose and camera that
best agree with those per-vertex predictions, trusting confident vertices more. Rich detail on good photos, but it
depends on fine pixels, which damage removes. Its per-vertex predictions (*priors*) are what our corrector repairs.""",
        steps=[("1 Detect", "FaceBoxes detector (RealDenseFace's own)", "photo", "face box"),
               ("2 Crop", "512×512 crop", "photo + box", "network input"),
               ("3 Encode", "DINOv3 ViT-S+/16 (frozen), 4 feature levels", "crop", "32×32 grid of patch features"),
               ("4 Decode", "2 ViT decoders (position, depth) with UV-map queries + DPT heads", "patch features", "UV maps: 2D position (2), depth (1), log-variances"),
               ("5 Sample", "bilinear sampling at FLAME vertex UVs", "UV maps", "per vertex: x, y, depth, uncertainty = the *priors*"),
               ("6 Fit", "FLAME solver (CUDA, Levenberg-Marquardt style)", "priors", "FLAME shape, expression, pose, camera → mesh")],
        ckpt=f"{R}/third_party/RealDenseFace/weights/realdenseface/vits.pth", local=False),
    "hrn": dict(
        name="HRN", paper="Lei, Chen, Zhang, Song, Zheng, Wang. *A Hierarchical Representation Network for Accurate and Detailed Face Reconstruction from In-The-Wild Images.* CVPR 2023.",
        idea="""HRN builds the face in three layers, coarse to fine. **Coarse:** a ResNet-50 predicts 257 numbers for the
**Basel Face Model** (BFM: identity 80, expression 64, texture 80, rotation 3, lighting 27, translation 3), like
Deep3DFaceRecon. **Mid:** a U-Net predicts a 64×64 *deformation map* in UV space that moves vertices to add shape the
statistical model cannot express. **High:** another U-Net predicts a 256×256 *displacement map* for wrinkles and pores.
A de-retouching network also estimates clean skin albedo. Different mesh family from FLAME (BFM, 35,709 vertices).""",
        steps=[("1 Detect", "RetinaFace + 'large base' landmark net (5 points)", "photo", "5 keypoints"),
               ("2 68 landmarks", "face_alignment 3D-FAN", "aligned crop", "68 landmarks"),
               ("3 Align + mask", "similarity alignment to BFM landmarks; TF face-segmentation net", "photo", "224 px face + face mask"),
               ("4 Coarse", "ResNet-50 → 257 BFM coefficients", "224 px face", "coarse BFM mesh + texture + light"),
               ("5 Mid", "U-Net (mid_net) on UV position + texture maps", "coarse mesh in UV", "64×64 deformation map → mid mesh (scored)"),
               ("6 High", "U-Net (high_net)", "UV maps at 256", "256×256 displacement map (detail)"),
               ("7 Albedo", "de-retouching network", "UV texture", "de-retouched albedo (Stage 2)")],
        ckpt=f"{R}/third_party/HRN/assets/pretrained_models/hrn_v1.1/epoch_10.pth", local=False),
}


def cells(model):
    i = INFO[model]
    table = "| Step | Module | Input | Output |\n|---|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {c} | {e} |" for a, b, c, e in i["steps"])
    out = [
        md(f"""# How {i['name']} works

{i['paper']}

## The idea in one paragraph
{i['idea']}"""),
        md(f"""## The pipeline, step by step
{table}

> **[Add your architecture diagram here]**"""),
        code(f'''import sys, json, subprocess
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import demo_tools as d
MODEL, CKPT = "{model}", Path("{i['ckpt']}")'''),
        md("## The real modules (read from the checkpoint file, nothing executed)"),
        code('''def load_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        from src.models.safe_ckpt import load_state_dict      # Lightning / numpy-metadata checkpoints, no pickle code
        return load_state_dict(path)
def tensors(obj, prefix=""):
    if torch.is_tensor(obj): yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items(): yield from tensors(v, f"{prefix}{k}.")
try:
    W = dict(tensors(load_weights(CKPT)))
    top = pd.Series({k: v.numel() for k, v in W.items()}).groupby(lambda k: ".".join(k.split(".")[:2])).sum()
    top = top[top > 0].sort_values(ascending=False)
    print(f"{CKPT.name}: {len(W)} tensors, {sum(v.numel() for v in W.values()) / 1e6:.1f} M numbers in total")
    display((top / 1e6).round(2).rename("million parameters").to_frame().head(15))
except Exception as e:  # noqa: BLE001
    print("could not read", CKPT, "->", type(e).__name__, e)'''),
    ]
    if i["local"]:
        out += [
            md("""## Run it on a demo photo, step by step
Put photos in `prepared_for_demo/demo_images/` named `<model>_demo1.jpg`, `<model>_demo2.jpg` (or `demo1.jpg`, ...).
Without one, subject 344's clean front photo is used. The run happens in a separate process exactly as in the
benchmark, and every intermediate file it writes is shown below in pipeline order."""),
            code('''demo = sorted(Path("demo_images").glob(f"{MODEL}_demo*.*")) or sorted(Path("demo_images").glob("demo*.*"))
PHOTOS = [p for p in demo if p.suffix.lower() in (".jpg", ".jpeg", ".png")] or [d.dataset().root / d.case(344, 1, "front").path]
print("photos:", [p.name for p in PHOTOS])
from src.geometry.baselines import run_baseline
RUNS = {}
for p in PHOTOS:
    run_dir = Path("/mnt/DataBunker/demo_cache/runs") / MODEL / p.stem
    if run_dir.exists(): import shutil; shutil.rmtree(run_dir)
    res = run_baseline(MODEL, p, run_dir)
    RUNS[p] = run_dir
    print(p.name, "->", res.get("fit_status"), res.get("error_stage") or "", (res.get("message") or "")[:200],
          f"| total {res.get('seconds') or 0:.2f} s, network {res.get('inference_seconds') or 0:.3f} s")'''),
            code('''for p, run in RUNS.items():
    if not (run / "native/crop.png").exists(): continue
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
    ax[0].imshow(plt.imread(p)); ax[0].set_title("original photo"); ax[0].axis("off")
    ax[1].imshow(plt.imread(run / "native/crop.png")); ax[1].set_title("what the network sees (its crop)"); ax[1].axis("off")
    plt.show()'''),
            md("### The numbers the network predicted"),
            code('''for p, run in RUNS.items():
    f = run / "native/native_fit.npz"
    if not f.exists(): continue
    z = np.load(f)
    groups = {k: z[k] for k in z.files if z[k].ndim == 1 and z[k].size <= 512 and k not in ("detected_box",)}
    print(p.name, {k: v.shape[0] for k, v in groups.items()})
    if (run / "native/identity.npy").exists(): groups["FLAME shape (from identity)"] = np.load(run / "native/identity.npy")
    fig, axes = plt.subplots(len(groups), 1, figsize=(12, 1.4 * len(groups)), squeeze=False)
    for ax, (k, v) in zip(axes[:, 0], groups.items()):
        ax.bar(range(len(v)), v, color="#4292c6"); ax.set_ylabel(k, rotation=0, ha="right", fontsize=9); ax.set_xticks([])
    plt.suptitle(f"{p.name}: predicted codes (each bar is one number)"); plt.tight_layout(); plt.show()'''),
            md("""### The resulting 3D face
Opens in the browser: the photo is pinned on the left; the expression mesh (*posed*) and the identity-only mesh
(*neutral*, expression and pose set to zero) are side by side."""),
            code('''import trimesh
for p, run in RUNS.items():
    items = []
    for label, f in (("posed (with expression)", run / "native/posed.obj"), ("neutral (identity only)", run / "neutral.obj")):
        if f.exists():
            m = trimesh.load(str(f), process=False, force="mesh")
            items.append({"vertices": np.asarray(m.vertices), "faces": np.asarray(m.faces), "title": f"{MODEL}: {label}",
                          "subtitle": f"{len(m.vertices):,} vertices"})
    if items:
        d.show(items, title=f"{MODEL} on {p.name}", reference=[(p.name, plt.imread(p)[..., :3] * (255 if plt.imread(p).max() <= 1 else 1))])'''),
        ]
    else:
        out += [
            md(f"""## Walk through a stored fit (subject 344, clean, front)
{i['name']} needs a CUDA GPU (nvdiffrast / its CUDA solver), which this PC does not have, so the run happened on
Kaggle. The files below are that run's outputs for subject 344. To run your own demo photos, put them in
`demo_images/` and we push a small Kaggle notebook for them."""),
        ]
        if model == "vits":
            out += [code('''folder = d.fit_folder("vits", "clean", "344_01_front")
print("fit folder:", folder)
pr = np.load(folder / "fit/priors.npz")
print({k: pr[k].shape for k in pr.files if pr[k].ndim})'''),
                    code('''crop = pr["crop_rgb"] if "crop_rgb" in pr.files else None
xy = pr["vertex_coord"].reshape(-1, 2); dep = pr["vertex_depth"].ravel(); lv = pr["vertex_coord_log_var"].reshape(len(xy), -1).mean(1)
fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
if crop is not None:
    c = np.asarray(crop); c = c.transpose(1, 2, 0) if c.shape[0] == 3 else c
    ax[0].imshow((c - c.min()) / (np.ptp(c) + 1e-9)); ax[0].set_title("network input crop")
for a, val, t in ((ax[1], dep, "predicted depth per vertex"), (ax[2], lv, "uncertainty (log-variance) per vertex")):
    if crop is not None: a.imshow((c - c.min()) / (np.ptp(c) + 1e-9), alpha=0.35)
    sc = a.scatter(*xy.T, c=val, s=0.5, cmap="viridis"); a.set_title(t); fig.colorbar(sc, ax=a, shrink=0.8)
for a in ax: a.axis("off")
plt.suptitle("RealDenseFace priors: every FLAME vertex placed in the image (dots), with depth and confidence"); plt.show()'''),
                    code('''d.show([d.gt_item(344, 1, "front", "texture"), d.prediction_item("vits", "clean", "344_01_front"),
        d.prediction_item("vits", "C01_s3", "344_01_front")], title="RealDenseFace ViT-S: clean vs tiny (C01_s3)", legend=d.ERROR_LEGEND)''')]
        else:
            out += [code('''folder = d.fit_folder("hrn", "clean", "344_01_front")
print("fit folder:", folder)
if folder:
    nat = folder / "native"
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, f, t in zip(ax, ["hrn_texture_uv.png", "hrn_albedo_uv.png", "hrn_texture_valid.png"], ["UV texture (from the photo)", "de-retouched albedo", "valid texture region"]):
        if (nat / f).exists(): a.imshow(plt.imread(nat / f)); a.set_title(t)
        a.axis("off")
    plt.show()
    z = np.load(nat / "native_fit.npz"); print({k: z[k].shape for k in z.files})
    d.show([d.gt_item(344, 1, "front", "texture"), d.prediction_item("hrn", "clean", "344_01_front")], title="HRN mid mesh vs scan", legend=d.ERROR_LEGEND)
else:
    print("HRN outputs not downloaded yet (K14 on Kaggle)")''')]
    out += [md(f"""## How it holds up under damage
See `02_{model}_degradations.ipynb` for the full tour on subject 344 and the numbers over all test people, and
`03_all_models_compared.ipynb` for how it ranks against the others.""")]
    return out


if __name__ == "__main__":
    for m in (sys.argv[1:] or list(INFO)):
        print(save(HERE / "archive" / "notebooks" / f"04_{m}_how_it_works.ipynb", cells(m)))
