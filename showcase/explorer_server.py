"""TrueFace3D explorer: browse photos, meshes and results by subject, expression, view, degradation and environment.

    .venv-linux/bin/python showcase/explorer_server.py        # then open http://localhost:8766/

Environment 1 (benchmark): each model's mesh for the selected photo and damage, coloured by error vs the real scan,
plus a table of the error change under every damage. Environment 2 (damage + correction): the same with corrected
results, read from /mnt/DataBunker/corrections/*.csv (columns model, image_id, condition, mean_mm; model names like
"deca+corr"); empty until a corrector has produced mesh-level results.

Meshes are computed on demand (aligned exactly like the benchmark scorer) and cached in viewer/cache/. Only the
publishable subjects 340 and 344 are served.
"""
from __future__ import annotations

import http.server
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data_tools as d  # noqa: E402
import results_tools as rt  # noqa: E402
from src.robustness.profiles import PROFILES  # noqa: E402

PORT = int(os.environ.get("TRUEFACE3D_EXPLORER_PORT", "8765"))   # one fixed address for the whole project
BUILD = os.environ.get("TRUEFACE3D_EXPLORER_BUILD") == "1"          # model meshes come from the Kaggle-built cache
REGION_NAMES = ("forehead", "nose", "mouth", "cheeks", "eyes")
SHOWABLE = (340, 344)
EXPRESSIONS = {1: "neutral", 2: "smile", 3: "mouth stretch", 19: "brow raiser"}
VIEWS = ("front", "left45", "right45")
CONDITIONS = ["clean"] + [f"{p}_s{s}" for p in PROFILES for s in (1, 2, 3)]
CACHE = HERE / "viewer" / "cache"
MODELS = rt.ALL + ["vits"]
CORRECTIONS = Path("/mnt/DataBunker/corrections")
# code-corrector results scored against the scans (src/correction), served as "<model>+corr". The demo assumes the
# damage type is known: the damage-known corrector (tag _cw4_dk) is used once scored, else the blind one (_cw4).
def _corr_scores(m):
    for tag in ("_cw4_dk", "_cw4"):
        f = Path(f"/mnt/DataBunker/benchmark_local/{m}_corr{tag}/scores.csv")
        if f.is_file():
            return f
    return Path(f"/mnt/DataBunker/benchmark_local/{m}_corr_cw4/scores.csv")


CORR_SCORES = {m: _corr_scores(m) for m in ("deca", "smirk")}
CORR_MESH = tuple(m + "_corr" for m in CORR_SCORES)          # mesh names of the corrected models (built on demand)


def _mesh_job(args):
    """Build one PLY (runs in a worker process). Returns (path, mean_mm or None, error or None)."""
    model, s, e, v, c, path = args
    try:
        if model == "gt":
            item = d.gt_item(s, e, v, colour="texture")
            mean = None
        elif model in CORR_MESH:                    # corrector output: same alignment and colouring as the benchmark
            from src.facescape.viewer_items import model_mesh
            base = model[:-5]
            folder = CORR_SCORES[base].parent / "fits" / base / c / f"{s}_{e:02d}_{v}"
            if not (folder / "native" / "posed.obj").is_file():
                raise FileNotFoundError(f"no corrected {base} fit for {c}")
            va, f, col, mean = model_mesh(d.dataset(), base, folder, f"{s}_{e:02d}_{v}", c)
            item = {"vertices": va, "faces": f, "colors": col}
        elif model == "vits" and rt.vits_invalid(c, f"{s}_{e:02d}_{v}"):
            raise ValueError("ViT-S fit invalid: flat mesh (FLAME fit diverged) or wrong face box")
        else:
            item = d.prediction_item(model, c, f"{s}_{e:02d}_{v}")
            mean = item["mean_mm"]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        d.write_ply(tmp, item["vertices"], item["faces"], item.get("colors"))
        tmp.replace(path)
        if mean is not None:
            path.with_suffix(".json").write_text(json.dumps({"mean_mm": mean}))
        return str(path), mean, None
    except Exception as exc:                       # no fit (face not found) or missing data
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".missing").write_text(f"{type(exc).__name__}: {exc}")
        return str(path), None, str(exc)


class State:
    def __init__(self):
        # "spawn": workers are started from request threads; forking a multi-threaded server can deadlock them
        import multiprocessing
        self.pool = ProcessPoolExecutor(int(os.environ.get("TRUEFACE3D_EXPLORER_WORKERS", "3")),
                                        mp_context=multiprocessing.get_context("spawn"))
        self.pending = {}
        self.lock = threading.Lock()
        self.scores, self.loaded = None, 0

    def mesh(self, model, s, e, v, c):
        # corrected meshes are cached per corrector version (folder name = the bundle folder, e.g. smirk_corr_cw4_dk)
        folder = CORR_SCORES[model[:-5]].parent.name if model in CORR_MESH else model
        path = CACHE / folder / f"{s}_{e:02d}_{v}" / (("gt" if model == "gt" else c) + ".ply")
        if path.exists():
            return path, None
        if path.with_suffix(".missing").exists():
            return None, path.with_suffix(".missing").read_text()
        if model not in ("gt",) + CORR_MESH and not BUILD:      # never compute model meshes on screen; the scan meshes are cheap
            return None, "not cached yet (the Kaggle cache build is still running)"
        with self.lock:
            fut = self.pending.get(path)
            if fut is None:
                fut = self.pool.submit(_mesh_job, (model, s, e, v, c, path))
                self.pending[path] = fut
        _, _, err = fut.result()
        with self.lock:
            self.pending.pop(path, None)
        return (None, err) if err else (path, None)

    def table(self):
        if self.scores is None or time.time() - self.loaded > 1e9:      # loaded once per start (restart the viewer to pick up new scores)
            S = rt.load_scores()
            P = S[S.protocol == "posed"]
            V = rt.load_vits(); V = V[V.protocol == "posed"]
            vc = rt.paired(V, models=["vits"])
            vbench = vc[vc.condition != "clean"].groupby("condition").delta_mm.mean().rename("vits")
            P = pd.concat([P, V[V.columns.intersection(P.columns)]], ignore_index=True)
            extra = [pd.read_csv(p) for p in sorted(CORRECTIONS.glob("*.csv"))] if CORRECTIONS.is_dir() else []
            for m, f in CORR_SCORES.items():
                if f.is_file():
                    k = pd.read_csv(f)
                    k = k[(k.protocol == "posed") & (k.score_status == "success")]
                    extra.append(k.assign(model=m + "+corr")[["model", "image_id", "condition", "mean_mm"]])
            self.corr = pd.concat(extra, ignore_index=True) if extra else pd.DataFrame(
                columns=["model", "image_id", "condition", "mean_mm"])
            C = rt.paired(P[P.model.isin(rt.ALL)], models=rt.ALL)
            self.bench = C[C.condition != "clean"].groupby(["condition", "model"]).delta_mm.mean().unstack()
            self.bench = self.bench.join(vbench, how="outer")
            D = C[C.condition != "clean"]
            g = D.groupby(["condition", "model"])
            self.bench_pct = (100 * g.delta_mm.sum() / g.clean_mm.sum()).unstack()
            # corrected: mean (corrected error - original clean error) over the same common photos
            self.corr_bench = {}
            for m in CORR_SCORES:
                k = self.corr[self.corr.model == m + "+corr"].set_index(["image_id", "condition"]).mean_mm
                x = D[D.model == m].set_index(["image_id", "condition"])
                x = x.assign(corr_mm=k.reindex(x.index).values).dropna(subset=["corr_mm"])
                self.corr_bench[m] = (x.corr_mm - x.clean_mm).groupby(level="condition").mean()
            # region scores (Kaggle K16 reg*) and the model-vs-its-own-clean comparison (self_compare.py)
            parts = [pd.read_csv(p) for p in sorted(rt.KAGGLE.glob("k16_scores/tf3d-k16-score-reg*-s*/scores_*.csv"))]
            R = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["model", "image_id", "condition"])
            if len(R):
                R = R[(R.protocol == "posed") & (R.score_status == "success")].drop_duplicates(["model", "image_id", "condition"])
            self.regions = R.set_index(["model", "image_id", "condition"]) if len(R) else None
            sc_path = rt.LOCAL / "self_compare.csv"
            SC = pd.read_csv(sc_path) if sc_path.is_file() else pd.DataFrame(columns=["model", "image_id", "condition", "status"])
            SC = SC[SC.status == "ok"]
            self.selfc = SC.set_index(["model", "image_id", "condition"]) if len(SC) else None
            self.selfc_bench = SC.groupby(["condition", "model"])[[c for c in SC.columns if c.startswith("s_")]].mean() if len(SC) else None
            self.scores, self.loaded = P, time.time()
        return self.scores


STATE = State()


def _cached(path, make):
    """Disk cache for the small per-photo items (photo PNG, region overlay, drift): built once, then just read."""
    if path.is_file():
        return path.read_bytes()
    body = make()
    if body is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
    return body


def photo_png(s, e, v, c):
    def make():
        from PIL import Image
        buf = io.BytesIO()
        im = Image.fromarray(d.case(s, e, v, c).image())
        im.thumbnail((640, 640))
        im.save(buf, "PNG")
        return buf.getvalue()
    return _cached(CACHE / "_photo" / f"{s}_{e:02d}_{v}" / f"{c}.png", make)


def results(s, e, v, env):
    P = STATE.table()
    img = f"{s}_{e:02d}_{v}"
    rows = P[(P.image_id == img) & (P.score_status == "success")].pivot_table(
        index="condition", columns="model", values="mean_mm")
    out = []
    for c in CONDITIONS:
        row = {"condition": c, "profile": c.split("_")[0], "name": getattr(PROFILES.get(c.split("_")[0]), "name", "clean")}
        for m in MODELS:
            mm = rows.at[c, m] if c in rows.index and m in rows.columns else np.nan
            cl = rows.at["clean", m] if "clean" in rows.index and m in rows.columns else np.nan
            row[m] = None if np.isnan(mm) else round(float(mm), 3)
            row[m + "_delta"] = None if np.isnan(mm) or np.isnan(cl) or c == "clean" else round(float(mm - cl), 3)
            b = STATE.bench.at[c, m] if c in STATE.bench.index and m in STATE.bench.columns else np.nan
            row[m + "_bench"] = None if np.isnan(b) else round(float(b), 3)
            bp = STATE.bench_pct.at[c, m] if c in STATE.bench_pct.index and m in STATE.bench_pct.columns else np.nan
            row[m + "_benchpct"] = None if np.isnan(bp) else round(float(bp), 2)
            sv = STATE.selfc.loc[(m, img, c), "s_face"] if STATE.selfc is not None and (m, img, c) in STATE.selfc.index else np.nan
            row[m + "_self"] = None if np.isnan(sv) else round(float(sv), 3)
            sb = STATE.selfc_bench.loc[(c, m), "s_face"] if STATE.selfc_bench is not None and (c, m) in STATE.selfc_bench.index else np.nan
            row[m + "_selfbench"] = None if np.isnan(sb) else round(float(sb), 3)
            if m in STATE.corr_bench and c in STATE.corr_bench[m].index:
                row[m + "_corrbench"] = round(float(STATE.corr_bench[m][c]), 3)
            if env == "2":
                k = STATE.corr[(STATE.corr.model == m + "+corr") & (STATE.corr.image_id == img) & (STATE.corr.condition == c)]
                row[m + "_corr"] = None if k.empty else round(float(k.mean_mm.iloc[0]), 3)
        out.append(row)
    have = [m for m in MODELS if any(r[m] is not None for r in out)]
    return {"image": img, "rows": out, "models_scored": have, "corrections": int(len(STATE.corr))}


def drift(m, s, e, v, c):
    """Per-vertex distance (mm) from the damaged mesh to the same model's clean mesh. Both cached meshes are already
    aligned to the scan the way the benchmark scores them, so no extra alignment; float32, one per vertex
    (distance to the nearest clean vertex)."""
    from scipy.spatial import cKDTree       # nearest vertex: the meshes are dense, and exact surface search is slow on HRN
    # a corrected mesh is compared with the original model's clean mesh
    a, b = STATE.mesh(m, s, e, v, c)[0], STATE.mesh(m.removesuffix("_corr"), s, e, v, "clean")[0]
    if a is None or b is None:
        return None
    def make():
        va, _, _ = rt.read_ply(a)
        vb, _, _ = rt.read_ply(b)
        return cKDTree(vb).query(va)[0].astype(np.float32).tobytes()
    return _cached(a.with_suffix(".drift"), make)        # next to the damaged mesh, so it follows the corrector version


def region_overlay(s, e, v, c):
    """Scan points of each REALY region projected into the shown photo (same 640 px thumbnail as /api/photo)."""
    return json.loads(_cached(CACHE / "_regions" / f"{s}_{e:02d}_{v}" / f"{c}.json",
                              lambda: json.dumps(_region_overlay(s, e, v, c)).encode()))


def _region_overlay(s, e, v, c):
    from src.facescape.regions import region_masks
    case = d.case(s, e, v, c)
    h, w = case.image().shape[:2]
    k = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    uv = case.project(case.gt_vertices_camera()) * k
    rng = np.random.default_rng(0)
    out = {}
    for name, mk in region_masks().items():
        idx = np.flatnonzero(mk)
        idx = idx[rng.choice(len(idx), min(1200, len(idx)), replace=False)]
        out[name] = np.round(uv[idx], 1).tolist()
    return {"width": round(w * k), "height": round(h * k), "regions": out}


def region_table(s, e, v, c):
    """Per region and model: change vs the clean photo against the scan (whole-face and region-wise alignment),
    the movement vs the model's own clean mesh, and the same three averaged over all test photos."""
    STATE.table()
    img = f"{s}_{e:02d}_{v}"
    R, SC = STATE.regions, STATE.selfc
    rows = []
    for m in MODELS:
        for r in REGION_NAMES:
            row = {"model": m, "region": r}
            for a in ("g", "r"):
                col = f"{a}_{r}"
                cur = R.loc[(m, img, c), col] if R is not None and (m, img, c) in R.index and col in R.columns else np.nan
                cl = R.loc[(m, img, "clean"), col] if R is not None and (m, img, "clean") in R.index and col in R.columns else np.nan
                row[a] = None if np.isnan(cur) else round(float(cur), 3)
                row[a + "_delta"] = None if np.isnan(cur) or np.isnan(cl) or c == "clean" else round(float(cur - cl), 3)
                if R is not None and col in R.columns and c != "clean":
                    t = R.reset_index(); t = t[t.model == m]
                    base = t[t.condition == "clean"].set_index("image_id")[col]
                    dd = t[t.condition == c].set_index("image_id")[col] - base
                    row[a + "_bench"] = None if dd.dropna().empty else round(float(dd.mean()), 3)
            sv = SC.loc[(m, img, c), f"s_{r}"] if SC is not None and (m, img, c) in SC.index else np.nan
            row["s"] = None if np.isnan(sv) else round(float(sv), 3)
            sb = STATE.selfc_bench.loc[(c, m), f"s_{r}"] if STATE.selfc_bench is not None and (c, m) in STATE.selfc_bench.index else np.nan
            row["s_bench"] = None if np.isnan(sb) else round(float(sb), 3)
            rows.append(row)
    return {"image": img, "condition": c, "rows": rows, "region_scores": R is not None}


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE / "viewer"), **k)

    def log_message(self, *a):
        pass

    def end_headers(self):
        if self.path.split("?")[0].endswith(".html"):      # pages always revalidate, so a new version shows on reload
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send(self, body, ctype, code=200, store=True):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") or not store else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index"):
                self.path = "/explorer.html"
                return super().do_GET()
            if not u.path.startswith("/api/"):
                return super().do_GET()
            if u.path == "/api/options":
                return self._send(json.dumps({
                    "subjects": list(SHOWABLE), "expressions": EXPRESSIONS, "views": VIEWS, "models": MODELS,
                    "names": {m: d.NAMES[m] for m in MODELS},
                    "conditions": [{"id": c, "name": "clean" if c == "clean" else
                                    getattr(PROFILES[c.split("_")[0]], "name", c).replace("_", " ")} for c in CONDITIONS],
                }).encode(), "application/json")
            s, e = int(q.get("s", 344)), int(q.get("e", 3))
            v, c = q.get("v", "front"), q.get("c", "clean")
            if s not in SHOWABLE or v not in VIEWS or c not in CONDITIONS or e not in EXPRESSIONS:
                return self._send(b'{"error": "not allowed"}', "application/json", 403)
            if q.get("m", "deca") not in ("gt",) + tuple(MODELS) + CORR_MESH:
                return self._send(b'{"error": "unknown model"}', "application/json", 403)
            if u.path == "/api/photo":
                return self._send(photo_png(s, e, v, c), "image/png")
            if u.path == "/api/mesh":
                path, err = STATE.mesh(q.get("m", "deca"), s, e, v, c)
                if path is None:
                    return self._send(json.dumps({"error": err}).encode(), "application/json", 404)
                return self._send(path.read_bytes(), "application/octet-stream")
            if u.path == "/api/drift":
                body = drift(q.get("m", "deca"), s, e, v, c)
                if body is None:
                    return self._send(b'{"error": "no mesh"}', "application/json", 404)
                return self._send(body, "application/octet-stream", store=False)
            if u.path == "/api/regions":
                return self._send(json.dumps(region_overlay(s, e, v, c)).encode(), "application/json")
            if u.path == "/api/region_table":
                return self._send(json.dumps(region_table(s, e, v, c)).encode(), "application/json")
            if u.path == "/api/results":
                return self._send(json.dumps(results(s, e, v, q.get("env", "1"))).encode(), "application/json")
            self._send(b'{"error": "unknown"}', "application/json", 404)
        except Exception as exc:
            self._send(json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json", 500)


def prebuild(workers=2):
    """Fill the mesh cache for every showable photo (all expressions, views, conditions, models) in the background."""
    jobs = []
    for s in SHOWABLE:
        for e in EXPRESSIONS:
            for v in VIEWS:
                jobs.append(("gt", s, e, v, "clean", CACHE / "gt" / f"{s}_{e:02d}_{v}" / "gt.ply"))
                for c in CONDITIONS:
                    for m in MODELS:
                        p = CACHE / m / f"{s}_{e:02d}_{v}" / f"{c}.ply"
                        if not p.exists() and not p.with_suffix(".missing").exists():
                            jobs.append((m, s, e, v, c, p))
    jobs = [j for j in jobs if not j[-1].exists()]
    print(f"prebuild: {len(jobs)} meshes to build", flush=True)
    import multiprocessing
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, _ in enumerate(pool.map(_mesh_job, jobs, chunksize=4), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"prebuild {i}/{len(jobs)}", flush=True)


def prebuild_small():
    """Fill the photo / region-overlay / drift caches for every showable photo (needs the meshes already cached).
    Runs in this process, one item at a time: light on memory."""
    names = list(MODELS) + list(CORR_MESH)
    t0, n = time.time(), 0
    for s in SHOWABLE:
        for e in EXPRESSIONS:
            for v in VIEWS:
                STATE.mesh("gt", s, e, v, "clean")
                for c in CONDITIONS:
                    for f, a in ((photo_png, ()), (region_overlay, ())):
                        try:
                            f(s, e, v, c)
                        except Exception as exc:
                            print("skip", f.__name__, s, e, v, c, exc, flush=True)
                    for m in names:
                        if m == "vits" or (m in CORR_MESH and not (CACHE / CORR_SCORES[m[:-5]].parent.name / f"{s}_{e:02d}_{v}" / f"{c}.ply").exists()):
                            continue
                        try:
                            drift(m, s, e, v, c)
                        except Exception as exc:
                            print("skip drift", m, s, e, v, c, exc, flush=True)
                    n += 1
                print(f"{time.strftime('%H:%M')} {s}_{e:02d}_{v} done ({n} photo versions, {time.time() - t0:.0f}s)", flush=True)
    print("prebuild_small done", flush=True)


if __name__ == "__main__":
    if "--prebuild" in sys.argv:
        prebuild(int(os.environ.get("TRUEFACE3D_EXPLORER_WORKERS", "2")))
        sys.exit(0)
    if "--prebuild-small" in sys.argv:
        prebuild_small()
        sys.exit(0)
    threading.Thread(target=STATE.table, daemon=True).start()     # load the score tables before the first click
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"TrueFace3D explorer on http://localhost:{PORT}/", flush=True)
    srv.serve_forever()
