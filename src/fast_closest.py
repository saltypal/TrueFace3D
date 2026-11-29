"""Exact closest point on a triangle mesh, vectorised (replaces trimesh.proximity.closest_point in scoring).

Each triangle gets a bounding sphere (centroid c_t, radius r_t = farthest corner). For a query q, no point of a
triangle is closer than |q - c_t| - r_t. Triangles split into "small" (r_t <= r0) and "large" (the few long
ones, e.g. eyeballs, mouth interior):
- small: test the k triangles with the nearest centroids; the result is exact when the k-th centroid distance
  minus r0 is not below the best distance found (no untested small triangle can be closer); the rare points that
  fail this certificate are brute-forced over all small triangles;
- large: brute-forced for every point (few triangles).
Point-triangle distance follows Ericson, Real-Time Collision Detection, 5.1.5.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p; arrays (..., 3) broadcast together."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda x, y: (x * y).sum(-1)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v_in = np.where(denom != 0, vb / denom, 0.0)
        w_in = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v_in[..., None] + ac * w_in[..., None]          # interior (lowest precedence)
        regions = [  # lowest to highest precedence, so the earlier Ericson tests win
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
             b + (c - b) * np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(d2 / (d2 - d6))[..., None]),
            ((d6 >= 0) & (d5 <= d6), c + 0 * p),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(d1 / (d1 - d3))[..., None]),
            ((d3 >= 0) & (d4 <= d3), b + 0 * p),
            ((d1 <= 0) & (d2 <= 0), a + 0 * p),
        ]
    for mask, point in regions:
        out = np.where(mask[..., None], point, out)
    return out


def _brute(q, tri, ids, chunk_pairs=300_000):
    """Exact closest over triangles ``ids`` for every point of q: (points, sq distance, triangle id)."""
    best_p = np.empty_like(q); best_d = np.full(len(q), np.inf); best_t = np.zeros(len(q), np.int64)
    if len(ids) == 0:
        return best_p, best_d, best_t
    step = max(1, chunk_pairs // len(ids))
    a, b, c = tri[ids, 0], tri[ids, 1], tri[ids, 2]
    for i in range(0, len(q), step):
        p = q[i:i + step, None, :]
        cp = closest_on_triangles(p, a[None], b[None], c[None])
        d2 = ((cp - p) ** 2).sum(-1)
        k = d2.argmin(1); r = np.arange(len(k))
        best_p[i:i + step] = cp[r, k]; best_d[i:i + step] = d2[r, k]; best_t[i:i + step] = ids[k]
    return best_p, best_d, best_t


def closest_point(vertices, faces, points, k=16, chunk=4096, pct=75):
    """(closest (N, 3), distance (N,), triangle id (N,)) like trimesh.proximity.closest_point; exact."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    q = np.asarray(points, np.float64)
    tri = v[f]
    cen = tri.mean(1)
    rad = np.sqrt(((tri - cen[:, None]) ** 2).sum(-1)).max(1)
    r0 = float(np.percentile(rad, pct))
    small = np.flatnonzero(rad <= r0); large = np.flatnonzero(rad > r0)
    tree = cKDTree(cen[small])
    cen_l, rad_l = cen[large], rad[large]
    cen_l2 = (cen_l ** 2).sum(1)
    margin = 1e-6 * (1.0 + float(np.abs(q).max(initial=0.0)) + float(np.abs(v).max()))

    def knn(qq, kk):
        """Best over the kk nearest-centroid small triangles, and whether that is certified exact."""
        dc, idx = tree.query(qq, k=kk)
        dc = dc.reshape(len(qq), -1); idx = idx.reshape(len(qq), -1)
        cand = small[idx]
        bp, bd, bt = np.empty_like(qq), np.empty(len(qq)), np.empty(len(qq), np.int64)
        step = max(1, 200_000 // kk)
        for s in range(0, len(qq), step):
            c = cand[s:s + step]; p = qq[s:s + step, None]
            cp = closest_on_triangles(p, tri[c, 0], tri[c, 1], tri[c, 2])
            d2 = ((cp - p) ** 2).sum(-1)
            j = d2.argmin(1); r = np.arange(len(c))
            bp[s:s + step], bd[s:s + step], bt[s:s + step] = cp[r, j], d2[r, j], c[r, j]
        sure = (kk >= len(small)) | (np.maximum(dc[:, -1] - r0, 0) ** 2 >= bd)  # no untested small triangle closer
        return bp, bd, bt, sure

    out_p = np.empty_like(q); out_d = np.empty(len(q)); out_t = np.empty(len(q), np.int64)
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        bp, bd, bt, sure = knn(qq, min(k, len(small)))
        for kk in (64, 256, 1024):                                  # widen the search only where needed
            unsure = np.flatnonzero(~sure)
            if not len(unsure):
                break
            up, ud, ut, us = knn(qq[unsure], min(kk, len(small)))
            bp[unsure], bd[unsure], bt[unsure], sure[unsure] = up, ud, ut, us
        unsure = np.flatnonzero(~sure)
        if len(unsure):
            up, ud, ut = _brute(qq[unsure], tri, small)
            bp[unsure], bd[unsure], bt[unsure] = up, ud, ut
        if len(large):   # only (point, large triangle) pairs whose bounding sphere could beat the current best
            # |q - c|^2 via one matrix product; the margin keeps the bound conservative against rounding
            d2c = (qq ** 2).sum(1)[:, None] + cen_l2[None] - 2.0 * (qq @ cen_l.T)
            lb = np.sqrt(np.maximum(d2c, 0.0)) - rad_l[None] - margin
            pi, li = np.nonzero(lb < np.sqrt(bd)[:, None])
            if len(pi):
                ti = large[li]
                cp = closest_on_triangles(qq[pi], tri[ti, 0], tri[ti, 1], tri[ti, 2])
                d2 = ((cp - qq[pi]) ** 2).sum(-1)
                o = np.lexsort((d2, pi)); first = o[np.r_[True, pi[o][1:] != pi[o][:-1]]]
                rows = pi[first]; better = d2[first] < bd[rows]
                rows, first = rows[better], first[better]
                bp[rows], bd[rows], bt[rows] = cp[first], d2[first], ti[first]
        out_p[i:i + chunk], out_d[i:i + chunk], out_t[i:i + chunk] = bp, np.sqrt(bd), bt
    return out_p, out_d, out_t
