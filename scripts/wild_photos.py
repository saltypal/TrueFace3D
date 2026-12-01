"""SMIRK on the user's own photos (no scans): crop like the benchmark, apply SMIRK's worst damages, fit SMIRK,
run the damage-known code corrector, and write meshes + drift for the explorer's "Own photos" tab.

Stages (run in order; each skips work already done):
    .venv-linux/bin/python scripts/wild_photos.py prep      # crop + damage + quality measures
    .venv-linux/bin/python scripts/wild_photos.py fit       # SMIRK on every image (main checkout's worker, CPU)
    .venv-linux/bin/python scripts/wild_photos.py correct   # corrector + meshes + drift -> viewer cache

Photos and fits live in /mnt/DataBunker/wild_photos (never in git); viewer files in
prepared_for_demo/viewer/cache/wild (git-ignored). No scan exists for these faces, so the only measure is the
drift from SMIRK's mesh of the clean photo (same as the explorer's "Drift from clean" colouring).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
MAIN = Path("/mnt/DataBunker/TrueFace3D")                 # main checkout: holds third_party/smirk for the worker
PY = MAIN / ".venv-linux/bin/python"
DATA = Path("/mnt/DataBunker/wild_photos")
VIEW = Path(os.environ.get("WILD_VIEW", HERE / "prepared_for_demo/viewer/cache/wild"))   # viewer cache to write
PHOTOS = {"son": MAIN / "manual_tests/photos/SON.jpeg", "speed": MAIN / "manual_tests/photos/speed.jpeg",
          "vijay": MAIN / "manual_tests/photos/vijay.png", "raydon": MAIN / "manual_tests/photos/raydon.jpeg",
          "churchst": MAIN / "manual_tests/photos/churchst.jpeg", "satya": MAIN / "manual_tests/photos/Satya_High.jpeg",
          "photo7": DATA / "originals/photo7.png"}
NAMES = {"son": "SON", "speed": "Speed", "vijay": "Vijay", "raydon": "Raydon", "churchst": "ChurchSt", "satya": "Satya",
         "photo7": "Photo 7"}
# SMIRK's five worst damage types on the benchmark (paired scan-error increase, mean over the 3 strengths)
DAMAGES = ["R1", "C05", "C08", "R2", "C01"]
CONDS = ["clean"] + [f"{p}_s{s}" for p in DAMAGES for s in (1, 2, 3)]


def landmarks(rgb):
    """MediaPipe face mesh (478 points, pixels) with SMIRK's detector settings."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opt = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MAIN / "third_party/smirk/assets/face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.1, min_face_presence_confidence=0.1)
    with vision.FaceLandmarker.create_from_options(opt) as det:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks:
        raise ValueError("no face")
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]])


def bench_crop(rgb):
    """Benchmark crop (src/facescape/crop.py): square of 1.6 x jaw width around the face centre (raised by 0.10 x
    width), resized to 768 px so the jaw-to-jaw width is 480 px. Edges are replicated where the photo ends."""
    from src.facescape.constants import CROP_CENTER_UP, CROP_PX, FACE_PX
    k = landmarks(rgb)
    width = float(np.linalg.norm(k[234] - k[454]))        # MediaPipe face-oval points level with the jaw ends
    cx, cy = k.mean(0) - np.array([0.0, CROP_CENTER_UP * width])
    side = int(round(width * CROP_PX / FACE_PX))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = max(0, -x0, -y0, x0 + side - rgb.shape[1], y0 + side - rgb.shape[0])
    img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else rgb
    patch = img[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    interp = cv2.INTER_AREA if side > CROP_PX else cv2.INTER_CUBIC
    return cv2.resize(patch, (CROP_PX, CROP_PX), interpolation=interp), width, FACE_PX


def prep():
    from src.facescape.constants import BASE_SEED
    from src.facescape.quality import no_reference
    from src.robustness.profiles import apply, condition_seed
    rows = []
    for name, src in PHOTOS.items():
        rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
        crop, w_src, face_px = bench_crop(rgb)
        for c in CONDS:
            out = DATA / "images" / name / f"{c}.png"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                if c == "clean":
                    img = crop
                else:
                    p, s = c.split("_s")
                    img, _ = apply(crop, p, int(s), face_px=face_px, seed=condition_seed(BASE_SEED, name, p, int(s)))
                cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            q = no_reference(cv2.imread(str(out)))
            rows.append({"image_id": name, "condition": c, **q})
        print(f"{name}: face {w_src:.0f} px in the photo -> 480 px crop; {len(CONDS)} images", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(DATA / "quality.csv", index=False)


def fit():
    jobs = [[str(DATA / "images" / n / f"{c}.png"), str(DATA / "fits/smirk" / c / n)]
            for n in PHOTOS for c in CONDS if not (DATA / "fits/smirk" / c / n / "baseline_result.json").exists()]
    print(len(jobs), "SMIRK fits to run", flush=True)
    if jobs:
        for _, d in jobs:
            Path(d).parent.mkdir(parents=True, exist_ok=True)
        batch = DATA / "smirk_batch.json"
        batch.write_text(json.dumps(jobs))
        subprocess.run([str(PY), "-m", "src.geometry.baseline_worker", "smirk", "--batch", str(batch)], cwd=MAIN,
                       check=False, env={"OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    bad = [(n, c) for n in PHOTOS for c in CONDS
           if json.loads((DATA / "fits/smirk" / c / n / "baseline_result.json").read_text()).get("fit_status") != "success"]
    print("failed fits:", bad or "none", flush=True)


def correct():
    import pandas as pd
    import torch
    from scipy.spatial import cKDTree
    from src.correction.deca_code_corrector import (OUT, Corrector, Flame, code_of, damage_features,
                                                    quality_features)
    from src.evaluation import fit_similarity
    sys.path.insert(0, str(HERE / "prepared_for_demo"))
    import demo_tools as d

    ck = torch.load(OUT / "smirk_corrector_cw4_dk.pt", map_location="cpu", weights_only=False)
    stats = [np.asarray(s, np.float32) for s in ck["quality_stats"]]
    q = pd.read_csv(DATA / "quality.csv")
    rows = []
    for _, r in q.iterrows():
        f = DATA / "fits/smirk" / r.condition / r.image_id / "native/native_fit.npz"
        if f.exists():
            rows.append({**r.to_dict(), "code": code_of("smirk", np.load(f)).astype(np.float32)})
    df = pd.DataFrame(rows)
    x = torch.from_numpy(np.stack(df.code.to_numpy()))
    qf = torch.from_numpy(np.concatenate([quality_features(df, stats)[0], damage_features(df)], 1))
    net = Corrector(n_code=353, n_q=qf.shape[1]); net.load_state_dict(ck["state"]); net.eval()
    flame = Flame(300)
    with torch.no_grad():
        # Only the expression + jaw part of the correction is applied. The shape part pulls these faces towards the
        # 32 FaceScape training people (full correction: drift 1.12 -> 1.57 mm, clean photos moved 0.39 mm);
        # expression + jaw alone: 1.12 -> 1.03 mm, better on 35 of 55 damaged images, clean moved 0.11 mm.
        corr = x.clone()
        corr[:, 300:] = net(x, qf)[:, 300:]
        v_orig, v_corr = flame(x).numpy(), flame(corr).numpy()       # mm, FLAME frame, no global rotation
    faces = flame.f.faces_tensor.numpy()
    import pickle
    with open(MAIN / "third_party/smirk/assets/FLAME_masks/FLAME_masks.pkl", "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    keep = np.zeros(len(v_orig[0]), bool); keep[masks["face"]] = True
    fkeep = keep[faces].all(1)
    remap = -np.ones(len(keep), int); remap[keep] = np.arange(keep.sum())
    ff = remap[faces[fkeep]]
    clean_idx = {n: i for i, (n, c) in enumerate(zip(df.image_id, df.condition)) if c == "clean"}
    index = {"photos": [], "conditions": CONDS, "damages": DAMAGES, "names": NAMES, "drift": {}}
    for k, (n, c) in enumerate(zip(df.image_id, df.condition)):
        if n not in clean_idx:
            continue
        ref = v_orig[clean_idx[n]][keep]
        out = VIEW / n
        out.mkdir(parents=True, exist_ok=True)
        tree = cKDTree(ref)
        for tag, v in (("orig", v_orig[k]), ("corr", v_corr[k])):
            if c == "clean" and tag == "corr":
                pass
            face = v[keep]
            T = fit_similarity(face, ref)                       # same idea as the benchmark: similarity, then compare
            face = face @ T[:3, :3].T + T[:3, 3]
            dist = tree.query(face)[0].astype(np.float32)
            d.write_ply(out / f"{c}_{tag}.ply", face, ff)
            (out / f"{c}_{tag}.drift").write_bytes(dist.tobytes())
            index["drift"].setdefault(n, {}).setdefault(c, {})[tag] = round(float(np.median(dist)), 3)
        img = cv2.imread(str(DATA / "images" / n / f"{c}.png"))
        cv2.imwrite(str(out / f"{c}.jpg"), cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    index["photos"] = [n for n in PHOTOS if n in clean_idx]
    missing = sorted({(n, c) for n in PHOTOS for c in CONDS} - set(zip(df.image_id, df.condition)))
    index["missing"] = [f"{n}/{c}" for n, c in missing]
    (VIEW / "index.json").write_text(json.dumps(index, indent=1))
    for n in index["photos"]:
        dd = index["drift"][n]
        o = np.mean([dd[c]["orig"] for c in CONDS[1:] if c in dd]); cc = np.mean([dd[c]["corr"] for c in CONDS[1:] if c in dd])
        print(f"{NAMES[n]:9s} median drift from clean over {sum(c in dd for c in CONDS[1:])} damaged: "
              f"SMIRK {o:.2f} mm -> corrected {cc:.2f} mm ({100 * (cc / o - 1):+.0f} %)", flush=True)
    print("missing:", index["missing"] or "none")


if __name__ == "__main__":
    {"prep": prep, "fit": fit, "correct": correct}[sys.argv[1]]()
