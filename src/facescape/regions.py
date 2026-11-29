"""Region-aware evaluation on the FaceScape TU topology, following REALY (Chai et al., ECCV 2022).

REALY scores four facial regions, nose, mouth, forehead and cheeks, and aligns each region separately
(region-wise ICP) because a single global alignment can hide or shift regional errors. REALY's masks live on its own
HIFI3D topology; here the same four regions (plus eyes, which REALY leaves out) are defined on the TU topology from the
68 facial landmarks of one reference scan. The TU topology is shared by every FaceScape scan, so the masks are vertex
sets that apply to every person and expression.

    masks = region_masks()                    # {name: bool over the 26,317 TU vertices}
    out = region_errors(pred_v, pred_f, pred_lmk, gt, face_mask, ref_lmk, masks)
    # out["global"][name], out["regional"][name]: mean mm per region
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh

from ..evaluation import fit_similarity
from .score import align_and_measure, closest_surface, face_mask_vertices

REGIONS = ("forehead", "nose", "mouth", "cheeks", "eyes")


@lru_cache(maxsize=1)
def region_masks(reference=(344, 1, "front")):
    """Boolean masks over all 26,317 TU vertices, built from the 68 landmarks of a reference neutral scan (mm; TU
    frame: x lateral, y up, z towards the camera). Rules (margins in mm):
    forehead  3-40 mm above the brow line, between the outer eye corners, front of the head (within 35 mm of the
              nasion's depth); taken from the full scan because FaceScape's scored face mask stops at the brows;
    nose      between the outer nostrils (+4 mm), from 2 mm under the nose base up to the nasion;
    mouth     mouth corners (+6 mm) wide, from 3 mm under the nose base to 6 mm under the lower lip;
    cheeks    left/right of the nose box (+6 mm), 6 mm below the lower eyelids down to 10 mm under mouth-corner height;
    eyes      within 8 mm of the 12 eye landmarks (not a REALY region; reported as an extra).
    All but the forehead are restricted to the scored face region."""
    from .dataset import FaceScapeC
    ds = FaceScapeC.find()
    gt = ds.cases(subject=reference[0], expression=reference[1], view=reference[2])[0].gt_vertices_tu()
    face = face_mask_vertices(str(ds.root))
    L = gt[ds.topology["landmarks68"]]
    x, y, z = gt[:, 0], gt[:, 1], gt[:, 2]
    xm = L[[27, 28, 29, 30, 33], 0].mean()
    half_nose = abs(L[35, 0] - L[31, 0]) / 2
    half_eyes = abs(L[45, 0] - L[36, 0]) / 2
    brow_y, nasion_y, base_y = L[17:27, 1].mean(), L[27, 1], L[33, 1]
    lower_lid_y = L[[40, 41, 46, 47], 1].mean()
    lip_low_y, corner_y = L[57, 1], L[[48, 54], 1].mean()
    mx0, mx1 = sorted((L[48, 0], L[54, 0]))
    m = {
        "forehead": (y > brow_y + 3) & (y < brow_y + 40) & (np.abs(x - xm) < half_eyes) & (z > L[27, 2] - 35),
        "nose": face & (np.abs(x - xm) < half_nose + 4) & (y > base_y - 2) & (y < nasion_y),
        "mouth": face & (x > mx0 - 6) & (x < mx1 + 6) & (y < base_y - 3) & (y > lip_low_y - 6),
        "cheeks": face & (np.abs(x - xm) > half_nose + 6) & (y < lower_lid_y - 6) & (y > corner_y - 10),
        "eyes": face & (np.min(np.linalg.norm(gt[:, None] - L[None, 36:48], axis=-1), 1) < 8),
    }
    m["cheeks"] &= ~m["mouth"] & ~m["nose"]
    return m


def _icp(mesh, sub, t, iterations=10):
    closest, dist, _ = closest_surface(mesh, sub)
    for _ in range(iterations):
        step = fit_similarity(closest, sub, scale=True)
        cand = mesh.copy(); cand.apply_transform(step)
        c2, d2, _ = closest_surface(cand, sub)
        gain = float(np.mean(dist ** 2) - np.mean(d2 ** 2))
        if gain < 0:
            break
        mesh, closest, dist, t = cand, c2, d2, step @ t
        if gain < 1e-4:
            break
    return mesh, t


def region_errors(pred_v, pred_f, pred_lmk, gt, face, ref_lmk, masks, icp_points=1000, seed=0):
    """Per-region mean error (mm) two ways: 'global' (the benchmark's whole-face alignment on the scored face points,
    then each region's scan points) and 'regional' (REALY-style: start from the global alignment, re-align on the
    region's points alone, then measure). gt: all TU vertices; face: the scored face mask; masks over all vertices."""
    full, _, t = align_and_measure(pred_v, pred_f, pred_lmk, gt[face], ref_lmk)
    out = aligned_region_errors(pred_v, pred_f, t, gt, masks, icp_points, seed)
    out["global"]["all"] = out["regional"]["all"] = float(full.mean())
    return out


def aligned_region_errors(pred_v, pred_f, t, gt, masks, icp_points=1000, seed=0):
    """Region errors given the whole-face alignment t (as returned by align_and_measure)."""
    out = {"global": {}, "regional": {}}
    base = trimesh.Trimesh(np.asarray(pred_v, np.float64), pred_f, process=False)
    base.apply_transform(t)
    rng = np.random.default_rng(seed)
    for name, mk in masks.items():
        pts = gt[mk]
        out["global"][name] = float(closest_surface(base, pts)[1].mean())
        sub = pts[rng.choice(len(pts), min(icp_points, len(pts)), replace=False)]
        mesh, _ = _icp(base.copy(), sub, t.copy())
        _, d, _ = closest_surface(mesh, pts)
        out["regional"][name] = float(d.mean())
    return out
