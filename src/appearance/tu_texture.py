"""FaceScape TU texture ground truth for Stage 2 (appearance).

The TU registered models (`<subject>/models_reg/<expression>.obj` + 4K `.jpg` in the FaceScape trainset zips)
share vertices, faces and UVs with our GT meshes and `topology.npz` (checked: vertex difference 7.6e-6 mm,
identical faces / UVs). So every GT vertex has a true colour: the TU texture sampled at that vertex's UV.

    gt = gt_vertex_colors(case)                 # (N, 3) float RGB 0..1 from the TU texture
    photo, visible = photo_vertex_colors(case)  # the photo sampled at each projected GT vertex (+ visibility)

Textures are extracted outside the benchmark folder (default /mnt/DataBunker/facescape_tu_textures;
override with FACESCAPE_TU_TEXTURES). They are licensed FaceScape data: never in git, never shown except for
the publishable subjects.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

TEXTURES = Path(os.environ.get("FACESCAPE_TU_TEXTURES", "/mnt/DataBunker/facescape_tu_textures"))


def texture_path(subject, expression_name: str, expression: int) -> Path:
    return TEXTURES / str(subject) / "models_reg" / f"{int(expression)}_{expression_name}.jpg"


@lru_cache(maxsize=4)
def vertex_uv(root: str) -> np.ndarray:
    """(N, 2) UV per TU vertex (seam vertices take one of their UV copies, as face_mask_vertices does)."""
    topo = np.load(Path(root) / "topology.npz")
    uv = np.full((int(topo["n_vertices"]), 2), np.nan)
    uv[topo["faces"].ravel()] = topo["uvs"][topo["face_uvs"].ravel()]
    return uv


def sample_bilinear(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of an (H, W, C) image at float pixel coordinates (x right, y down; pixel centres at
    integers). Points outside are clamped to the border."""
    h, w = image.shape[:2]
    x = np.clip(xy[:, 0], 0, w - 1.0)
    y = np.clip(xy[:, 1], 0, h - 1.0)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    img = image.astype(np.float64)
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def uv_to_pixel(uv: np.ndarray, size_hw) -> np.ndarray:
    h, w = size_hw
    return np.stack([uv[:, 0] * (w - 1), (1 - uv[:, 1]) * (h - 1)], axis=1)


@lru_cache(maxsize=8)
def _texture(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def gt_vertex_colors(case, root=None) -> np.ndarray:
    """(N, 3) RGB 0..1: the TU texture at every GT vertex of this case's subject and expression."""
    root = str(root or case.root)
    tex = _texture(str(texture_path(case.subject, case.expression_name, case.expression)))
    uv = vertex_uv(root)
    colors = sample_bilinear(tex, uv_to_pixel(np.nan_to_num(uv), tex.shape[:2])) / 255.0
    colors[np.isnan(uv[:, 0])] = np.nan
    return colors


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def visible_vertices(points_cam: np.ndarray, faces: np.ndarray, pixels: np.ndarray, size_hw,
                     min_cos=0.2, depth_tol_mm=2.0, grid=2) -> np.ndarray:
    """Vertices that face the camera (cos > min_cos), fall inside the image and are not hidden behind nearer
    surface (per-cell z-buffer on a `grid`-pixel lattice, tolerance depth_tol_mm)."""
    h, w = size_hw
    normals = vertex_normals(points_cam, faces)
    view = -points_cam / np.maximum(np.linalg.norm(points_cam, axis=1, keepdims=True), 1e-12)
    facing = (normals * view).sum(1) > min_cos
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] <= w - 1) & (pixels[:, 1] >= 0) & (pixels[:, 1] <= h - 1)
    cand = facing & inside & (points_cam[:, 2] > 0)
    cells = (np.floor(pixels[:, 1] / grid).astype(int) * (w // grid + 2) + np.floor(pixels[:, 0] / grid).astype(int))
    depth = points_cam[:, 2]
    zmin = np.full(cells.max() + 1 if len(cells) else 1, np.inf)
    np.minimum.at(zmin, cells[cand], depth[cand])
    return cand & (depth <= zmin[cells] + depth_tol_mm)


def photo_vertex_colors(case, image=None, faces=None):
    """The photo (default: this case's image) sampled at each projected GT vertex, and the visibility mask."""
    image = case.image() if image is None else image
    faces = np.asarray(faces) if faces is not None else np.load(Path(case.root) / "topology.npz")["faces"]
    pts = case.gt_vertices_camera()
    px = case.project(pts)
    vis = visible_vertices(pts, faces, px, image.shape[:2])
    return sample_bilinear(image, px) / 255.0, vis
