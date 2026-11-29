"""Helpers for the prepared_for_demo notebooks: open meshes in the browser viewer, load GT and predictions.

    from demo_tools import show, gt_item, prediction_item
    show([gt_item(344, 1, "front", colour="texture"), prediction_item("deca", "clean", "344_01_front")],
         title="Subject 344, neutral: scan vs DECA")

`show` writes binary PLY files + a manifest under prepared_for_demo/viewer/data/<name>/, starts a small local
web server (once per Python process, http://localhost:8765) and opens the viewer in the default browser:
drag to rotate, right-drag to pan, wheel to zoom. Everything stays on this machine (licensed FaceScape data;
the data/ folder is git-ignored). Only subjects 340 and 344 may be shown outside the team.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("FACESCAPE_C", "/mnt/DataBunker/facescape_c_full")

VIEWER = HERE / "viewer"
DATA = VIEWER / "data"
PORT = int(os.environ.get("TRUEFACE3D_VIEWER_PORT", "8765"))
FIT_ROOTS = {   # where each model's benchmark fits live (local runs, downloaded Kaggle outputs)
    "deca": ["/mnt/DataBunker/benchmark_local/k10/fits", "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "emoca": ["/mnt/DataBunker/benchmark_local/k10/fits", "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "mica": ["/mnt/DataBunker/benchmark_local/k10/fits", "/mnt/DataBunker/kaggle_outputs/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica/fits"],
    "smirk": ["/mnt/DataBunker/benchmark_local/k10_smirk/fits", "/mnt/DataBunker/kaggle_outputs/tf3d-k14-hrn-smirk/k14_hrn_smirk/fits"],
    "hrn": ["/mnt/DataBunker/kaggle_outputs/tf3d-k14-hrn-smirk/k14_hrn_smirk/fits"],
    "vits": ["/mnt/DataBunker/kaggle_outputs/tf3d-k10-vits-e1-2/k10_vits_e1-2/fits",
             "/mnt/DataBunker/kaggle_outputs/tf3d-k10-vits-e3-19/k10_vits_e3-19/fits",
             "/mnt/DataBunker/kaggle_outputs/tf3d-k13-vits-e1-2/k13_vits_e1-2/fits",
             "/mnt/DataBunker/kaggle_outputs/tf3d-k13-vits-e3-19/k13_vits_e3-19/fits"],
    "vitb": ["/mnt/DataBunker/kaggle_outputs/tf3d-k10-vitb-e3-19/k10_vitb_e3-19/fits"],
}
NAMES = {"vits": "RealDenseFace ViT-S", "vitb": "RealDenseFace ViT-B", "deca": "DECA", "emoca": "EMOCA v2",
         "mica": "MICA", "smirk": "SMIRK", "hrn": "HRN"}


# ---------------------------------------------------------------- dataset access
@functools.lru_cache(maxsize=1)
def dataset():
    from src.facescape.dataset import FaceScapeC
    return FaceScapeC.find()


def case(subject, expression, view="front", condition="clean"):
    return dataset().cases(subject=int(subject), expression=int(expression), view=view, condition=condition)[0]


@functools.lru_cache(maxsize=1)
def topology():
    t = np.load(dataset().root / "topology.npz")
    return {k: t[k] for k in t.files}


@functools.lru_cache(maxsize=1)
def face_mask():
    from src.facescape.score import face_mask_vertices
    return face_mask_vertices(str(dataset().root))


def face_region(vertices, faces, mask):
    """Keep only triangles whose three vertices are in the mask; reindex."""
    keep = mask[faces].all(1)
    used = np.unique(faces[keep])
    remap = -np.ones(len(vertices), int)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces[keep]], used


# ---------------------------------------------------------------- colours
def heat(values, vmax=5.0, cmap="turbo"):
    import matplotlib
    return matplotlib.colormaps[cmap](np.clip(np.asarray(values) / vmax, 0, 1))[:, :3]


# ---------------------------------------------------------------- items for the viewer
def gt_item(subject, expression, view="front", colour="texture", region="face", title=None):
    """The FaceScape ground-truth scan (TU mesh, mm). colour: 'texture' (true skin colour), 'plain'."""
    c = case(subject, expression, view)
    v, f = c.gt_vertices_tu(), topology()["faces"]
    col = None
    if colour == "texture":
        from src.appearance import tu_texture as tt
        col = tt.gt_vertex_colors(c)
        col = np.nan_to_num(col, nan=0.6)
    if region == "face":
        v, f, used = face_region(v, f, face_mask())
        col = None if col is None else col[used]
    return {"vertices": v, "faces": f, "colors": col, "photo": c.image(),
            "title": title or f"Scan {subject} · {c.expression_name}", "subtitle": f"ground truth · {len(v):,} vertices"}


def fit_folder(model, condition, image_id):
    for root in FIT_ROOTS.get(model, []):
        folder = Path(root) / model / condition / image_id
        if (folder / "record.json").is_file():
            return folder
    return None


def prediction_item(model, condition, image_id, protocol="posed", colour="error", vmax=5.0, title=None, region="face"):
    """A model's predicted mesh, aligned to the GT scan exactly as the benchmark scores it.
    colour='error': each predicted vertex coloured by its distance to the scan (blue 0 mm -> red vmax mm)."""
    from src.facescape import score as sc
    import trimesh
    folder = fit_folder(model, condition, image_id)
    if folder is None:
        raise FileNotFoundError(f"no {model} fit for {condition} {image_id} (not downloaded or not run)")
    subject, expression, view = image_id.split("_")
    c = case(subject, expression, view, condition)
    gt = c.gt_vertices_tu()
    ref = gt[face_mask()]
    ref_lmk = gt[topology()["landmarks68"][sc.IBUG7]]
    v, f, lmk, _ = sc.prediction(model, folder, protocol)
    dist, _, t = sc.align_and_measure(v, f, lmk, ref, ref_lmk)
    va = trimesh.transform_points(np.asarray(v, float), t)
    f = np.asarray(f)
    # Keep the part of the prediction that lies over the scored face region of the scan (the benchmark ignores
    # scalp, ears and neck, which the scan does not cover); colour each kept vertex by its distance to the scan.
    scan_faces = topology()["faces"]
    from src.fast_closest import closest_point        # exact, same result as trimesh's closest_point, faster
    _, d, tri = closest_point(gt, scan_faces, va)
    over_face = face_mask()[scan_faces[tri]].all(1) & (d < 15)
    if region == "face":
        va, f, used = face_region(va, f, over_face)
        d = d[used]
    col = heat(d, vmax) if colour == "error" else None
    return {"vertices": va, "faces": f, "colors": col, "photo": c.image(),
            "error_coloured": colour == "error", "vmax": vmax,
            "title": title or f"{NAMES.get(model, model)} · {condition}",
            "subtitle": f"scan error {dist.mean():.2f} mm (mean)", "mean_mm": float(dist.mean())}


# ---------------------------------------------------------------- PLY + server
def write_ply(path, vertices, faces, colors=None):
    v = np.asarray(vertices, "<f4")
    f = np.asarray(faces, "<i4")
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}",
            "property float x", "property float y", "property float z"]
    if colors is not None:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head += [f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        if colors is None:
            fh.write(v.tobytes())
        else:
            c = (np.clip(np.asarray(colors, float), 0, 1) * 255).round().astype("u1")
            rec = np.empty(len(v), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"], rec["c"] = v, c
            fh.write(rec.tobytes())
        rec = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, f
        fh.write(rec.tobytes())


_server = None


def _serve():
    global _server
    if _server is not None:
        return
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:      # already served by another notebook / process
            _server = "external"
            return
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIEWER))
    handler.log_message = lambda *a, **k: None
    _server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=_server.serve_forever, daemon=True).start()


def save_png(path, image, max_side=512):
    from PIL import Image
    im = Image.fromarray(np.asarray(image).astype(np.uint8))
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    im.save(path)


def colorbar(vmax=5.0, cmap="turbo", label="scan error (mm)", n=5):
    """A vertical colour bar for the viewer, matching heat(): stops bottom (0) to top (vmax)."""
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    stops = ["#%02x%02x%02x" % tuple(int(255 * c) for c in cm(x)[:3]) for x in np.linspace(0, 1, 11)]
    ticks = [f"{v:g}" for v in np.linspace(0, vmax, n)]
    ticks[-1] = f"≥{ticks[-1]}"
    return {"stops": stops, "ticks": ticks, "label": label}


def show(items, title="TrueFace3D", name=None, columns=None, legend="", open_browser=None, reference=None,
         bar=None):
    """Export the items and open them side by side in the browser viewer. Returns the URL.

    Each item may carry "photo" (the input image it came from): it is shown under that mesh's label.
    reference: list of (caption, image) shown in a strip on the LEFT (default: the first item's photo as
    "original"), so the original is always beside what is compared with it."""
    name = name or "".join(ch if ch.isalnum() else "_" for ch in title.lower())[:60]
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"title": title, "legend": legend, "columns": columns or min(len(items), 4), "items": [], "reference": []}
    if bar is None and any(it.get("error_coloured") for it in items):
        bar = colorbar(max(it.get("vmax", 5.0) for it in items if it.get("error_coloured")))
    if bar:
        manifest["colorbar"] = bar
    if reference is None and items and items[0].get("photo") is not None:
        reference = [("original photo (clean)", items[0]["photo"])]
    for k, (caption, image) in enumerate(reference or []):
        save_png(out / f"ref{k}.png", image, 768)
        manifest["reference"].append({"file": f"ref{k}.png", "title": caption})
    for i, it in enumerate(items):
        fname = f"{i:02d}.ply"
        write_ply(out / fname, it["vertices"], it["faces"], it.get("colors"))
        entry = {"file": fname, "title": it.get("title", ""), "subtitle": it.get("subtitle", "")}
        if it.get("photo") is not None:
            save_png(out / f"{i:02d}.png", it["photo"], 256)
            entry["photo"] = f"{i:02d}.png"
        manifest["items"].append(entry)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    _serve()
    url = f"http://localhost:{PORT}/index.html?m=data/{name}/manifest.json"
    if open_browser is None:       # batch execution (nbconvert) sets TRUEFACE3D_NO_BROWSER=1
        open_browser = os.environ.get("TRUEFACE3D_NO_BROWSER") != "1"
    if open_browser:
        webbrowser.open(url)
    try:                                           # a clickable link under the cell as well
        from IPython.display import HTML, display
        display(HTML(f'<a href="{url}" target="_blank">&#9654; open "{title}" in the 3D viewer</a> '
                     f'<span style="color:#888">(if it does not load, run <code>python prepared_for_demo/serve.py</code>)</span>'))
    except ImportError:
        pass
    return url


ERROR_LEGEND = ("Colour = distance from the predicted surface to the real scan: "
                "<b style='color:#30123b'>blue 0 mm</b> → green → <b style='color:#7a0403'>red ≥ 5 mm</b>")


if __name__ == "__main__":       # python prepared_for_demo/demo_tools.py 344 1 front
    s, e, v = (sys.argv[1:4] + ["344", "1", "front"][len(sys.argv[1:4]):])
    print(show([gt_item(s, e, v, "texture"), gt_item(s, e, v, "plain")], title=f"Scan {s} expression {e}"))
    input("viewer running; press Enter to stop\n")
