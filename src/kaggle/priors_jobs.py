"""RealDenseFace priors-only jobs (notebook K12): corrector training data from the FaceScape-C training split.

The worker loads the inferencer once per chunk and saves lean priors.npz (src.geometry.worker --priors-batch)
through the same capture hooks as a full fit, without the FLAME solver. Output:
out/priors/<model>/<condition>/<image_id>/priors.npz + priors_record.json. Re-running skips finished images.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..facescape.dataset import FaceScapeC

CHUNK = 150   # images per worker process: a deadline cut loses at most one chunk


def _command(model, image, out_dir, batch_file):
    from ..geometry.backend import UPSTREAM
    worker = Path(__file__).resolve().parents[1] / "geometry" / "worker.py"
    return [sys.executable, str(worker), "--input", str(image), "--output_npz", str(Path(out_dir) / "unused.npz"),
            "--model_config", f"configs/model/{model}.yaml", "--model_weights", f"weights/realdenseface/{model}.pth",
            "--device", "cuda", "--no_compile", "--capture-dir", str(out_dir), "--precision", "fp32-compat",
            "--priors-batch", str(batch_file)], UPSTREAM


def run_job(job):
    """job = {"model", "variant", "items": [[image_id, condition, rel_path], ...], "out"}; runs on one GPU."""
    ds_root = FaceScapeC.find().root
    out = Path(job["out"])
    deadline = float(os.environ.get("TRUEFACE3D_DEADLINE", "inf"))
    gpu = os.environ.get("TRUEFACE3D_GPU_INDEX", "0")
    todo = [(ds_root / rel, out / "priors" / job["model"] / cond / image_id)
            for image_id, cond, rel in job["items"]
            if not (out / "priors" / job["model"] / cond / image_id / "priors_record.json").is_file()]
    logs = out / "logs_priors"
    logs.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), CHUNK):
        if time.time() > deadline:
            print(f"[priors] deadline reached; {len(todo) - start} images of {job['variant']} not run", flush=True)
            return
        chunk = todo[start:start + CHUNK]
        batch = logs / f"batch_{job['variant']}_{start}_gpu{gpu}.json"
        batch.write_text(json.dumps([[str(i), str(o)] for i, o in chunk]), encoding="utf-8")
        command, cwd = _command(job["model"], chunk[0][0], chunk[0][1], batch)
        t = time.time()
        with (logs / f"{job['variant']}_gpu{gpu}.log").open("a", encoding="utf-8") as log:
            code = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        ok = sum((o / "priors.npz").is_file() for _, o in chunk)
        print(f"[priors] {job['model']} {job['variant']} {start + len(chunk)}/{len(todo)}: {ok}/{len(chunk)} ok, "
              f"exit {code}, {time.time() - t:.0f}s", flush=True)


def read_records(out) -> list[dict]:
    rows = []
    for p in sorted(Path(out, "priors").glob("*/*/*/priors_record.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        model, cond, image_id = p.parts[-4:-1]
        stages = rec.pop("seconds", {}) or {}
        rows.append({**rec, "model": model, "condition": cond, "image_id": image_id,
                     "prior_seconds": sum(stages.get("prior_detection_and_inference", []) or [0.0])})
    return rows
