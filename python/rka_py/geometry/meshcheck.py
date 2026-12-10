"""Design validity checks for morphed surface meshes.

* :func:`self_intersections` - exact triangle / triangle intersection test (edge-pierces-triangle,
  Moeller-Trumbore) accelerated with a uniform grid on the triangle bounding boxes.  Triangles that share
  a vertex (neighbours) are excluded, as are pairs that merely touch within a small barycentric tolerance.
* :func:`quality_metrics` - minimum angle, aspect ratio, edge-length statistics, volume.
* :func:`check_design` - the combined verdict used by the data generator: topology unchanged, closed and
  consistently oriented, no (new) self-intersections, triangle quality not much worse than the base mesh,
  longest edge versus lambda_min / 8 (a *warning*, not a rejection: the CAD base mesh itself exceeds it
  slightly), volume positive.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .topology import check_orientation, mesh_stats, min_triangle_angle_deg, signed_volume

__all__ = ["self_intersections", "quality_metrics", "check_design", "DEFAULT_LIMITS"]

DEFAULT_LIMITS = {
    "min_angle_factor": 0.35,      # min angle of the design >= factor * min angle of the base mesh
    "p1_angle_factor": 0.6,        # 1st percentile of the minimum angles >= factor * the base value
    "aspect_p99_factor": 2.0,      # 99th percentile aspect ratio <= factor * the base value
    "max_edge_hard_lambda": 1 / 6,  # longest edge above lambda_min / 6: reject
    "max_edge_warn_lambda": 1 / 8,  # longest edge above lambda_min / 8: warn
    "extra_intersections": 0,      # allowed number of intersecting pairs beyond the base mesh
    "volume_change": 0.6,          # |V / V_base - 1| below this
}


# ---------------------------------------------------------------------------------------------
# self-intersection
# ---------------------------------------------------------------------------------------------
def _grid_pairs(lo: np.ndarray, hi: np.ndarray, cell: float) -> np.ndarray:
    """Candidate triangle pairs sharing at least one cell of a uniform grid (``(M, 2)``, i < j)."""
    nt = lo.shape[0]
    origin = lo.min(axis=0)
    i0 = np.floor((lo - origin) / cell).astype(np.int64)
    i1 = np.floor((hi - origin) / cell).astype(np.int64)
    dims = i1.max(axis=0) + 2
    span = (i1 - i0 + 1)
    ids, cells = [], []
    for dx in range(int(span[:, 0].max())):
        for dy in range(int(span[:, 1].max())):
            for dz in range(int(span[:, 2].max())):
                m = (dx < span[:, 0]) & (dy < span[:, 1]) & (dz < span[:, 2])
                if not m.any():
                    continue
                idx = np.nonzero(m)[0]
                c = ((i0[idx, 0] + dx) * dims[1] + (i0[idx, 1] + dy)) * dims[2] + (i0[idx, 2] + dz)
                ids.append(idx)
                cells.append(c)
    ids = np.concatenate(ids)
    cells = np.concatenate(cells)
    order = np.argsort(cells, kind="stable")
    ids, cells = ids[order], cells[order]
    pairs = []
    k = 1
    while True:
        same = cells[k:] == cells[:-k]
        if not same.any():
            break
        a, b = ids[:-k][same], ids[k:][same]
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1))
        k += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    p = np.concatenate(pairs)
    p = p[p[:, 0] != p[:, 1]]
    key = p[:, 0] * np.int64(nt) + p[:, 1]
    key = np.unique(key)
    return np.stack([key // nt, key % nt], axis=1)


def _seg_hits_tri(p0: np.ndarray, p1: np.ndarray, q: np.ndarray, eps: float) -> np.ndarray:
    """Does the open segment p0-p1 pierce the interior of triangle ``q`` (M, 3, 3)? (Moeller-Trumbore)."""
    d = p1 - p0
    e1 = q[:, 1] - q[:, 0]
    e2 = q[:, 2] - q[:, 0]
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ok = np.abs(a) > 1e-12 * np.maximum(scale, 1e-300)
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p0 - q[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    w = f * np.einsum("ij,ij->i", d, qv)
    t = f * np.einsum("ij,ij->i", e2, qv)
    return ok & (u > eps) & (w > eps) & (u + w < 1 - eps) & (t > eps) & (t < 1 - eps)


def self_intersections(vertices: np.ndarray, triangles: np.ndarray, *, eps: float = 1e-6,
                       cell_edges: float = 2.0, return_pairs: bool = False,
                       chunk: int = 400_000) -> Any:
    """Number of intersecting non-adjacent triangle pairs (or the pairs themselves, ``(K, 2)``).

    Two triangles intersect when an edge of one pierces the interior of the other (coplanar overlaps and
    touching within ``eps`` in barycentric units are not counted).  Pairs sharing a vertex are skipped.
    Candidate pairs come from a uniform grid of cell size ``cell_edges`` x the mean edge length.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    p = v[t]
    lo, hi = p.min(axis=1), p.max(axis=1)
    e = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    cell = max(cell_edges * float(e.mean()), 1e-12)
    cand = _grid_pairs(lo, hi, cell)
    found = []
    for s in range(0, cand.shape[0], chunk):
        c = cand[s:s + chunk]
        a, b = c[:, 0], c[:, 1]
        ov = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
        c = c[ov]
        a, b = c[:, 0], c[:, 1]
        share = (t[a][:, :, None] == t[b][:, None, :]).any(axis=(1, 2))
        c = c[~share]
        if c.size == 0:
            continue
        a, b = c[:, 0], c[:, 1]
        hit = np.zeros(c.shape[0], dtype=bool)
        for k in range(3):
            hit |= _seg_hits_tri(p[a][:, k], p[a][:, (k + 1) % 3], p[b], eps)
            hit |= _seg_hits_tri(p[b][:, k], p[b][:, (k + 1) % 3], p[a], eps)
        found.append(c[hit])
    pairs = np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)
    return pairs if return_pairs else int(pairs.shape[0])


# ---------------------------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------------------------
def quality_metrics(vertices: np.ndarray, triangles: np.ndarray) -> dict[str, float]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    p = v[t]
    el = np.stack([np.linalg.norm(p[:, (k + 1) % 3] - p[:, k], axis=1) for k in range(3)], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    aspect = el.max(axis=1) * el.sum(axis=1) / (4 * np.sqrt(3) * np.maximum(area, 1e-300))
    ang = min_triangle_angle_deg(v, t)
    return {
        "min_angle_deg": float(ang.min()),
        "p1_min_angle_deg": float(np.percentile(ang, 1)),
        "median_min_angle_deg": float(np.median(ang)),
        "aspect_max": float(aspect.max()),
        "aspect_p99": float(np.percentile(aspect, 99)),
        "min_edge_m": float(el.min()),
        "mean_edge_m": float(el.mean()),
        "max_edge_m": float(el.max()),
        "total_area_m2": float(area.sum()),
        "volume_m3": float(signed_volume(v, t)),
    }


def check_design(vertices: np.ndarray, triangles: np.ndarray, *, base: dict[str, Any] | None = None,
                 lambda_min_m: float | None = None, limits: dict[str, float] | None = None,
                 intersections: bool = True) -> dict[str, Any]:
    """Validity report of one design mesh.

    ``base`` is the report of the undeformed mesh (``check_design(base_v, t)``): quality and intersection
    limits are relative to it (the CAD mesh has a few sliver triangles of its own).  Result keys:
    ``valid`` (bool), ``reasons`` (list of rejection reasons), ``warnings``, and all metrics.
    """
    lim = dict(DEFAULT_LIMITS)
    lim.update(limits or {})
    t = np.asarray(triangles)
    q = quality_metrics(vertices, t)
    st = mesh_stats(vertices, t)
    ori = check_orientation(vertices, t)
    rep: dict[str, Any] = dict(q)
    rep.update({"closed": st["closed"], "non_manifold_edges": st["non_manifold_edges"],
                "orientation_consistent": ori["consistent"], "outward": ori["outward"],
                "n_unknowns": st["n_edges"]})
    reasons: list[str] = []
    warnings: list[str] = []
    if not rep["closed"]:
        reasons.append("mesh is not closed/manifold")
    if not rep["orientation_consistent"]:
        reasons.append("orientation inconsistent")
    elif rep["outward"] is False:
        reasons.append("normals point inward (negative volume)")
    if intersections:
        n_int = self_intersections(vertices, t)
        rep["n_self_intersections"] = n_int
    base_int = int(base.get("n_self_intersections", 0)) if base else 0
    if intersections and rep["n_self_intersections"] > base_int + lim["extra_intersections"]:
        reasons.append(f"self-intersections: {rep['n_self_intersections']} (base {base_int})")
    if base:
        if rep["min_angle_deg"] < lim["min_angle_factor"] * base["min_angle_deg"]:
            reasons.append(f"min angle {rep['min_angle_deg']:.2f} deg < {lim['min_angle_factor']} x base")
        if rep["p1_min_angle_deg"] < lim["p1_angle_factor"] * base["p1_min_angle_deg"]:
            reasons.append(f"1% min angle {rep['p1_min_angle_deg']:.2f} deg < {lim['p1_angle_factor']} x base")
        if rep["aspect_p99"] > lim["aspect_p99_factor"] * base["aspect_p99"]:
            reasons.append(f"aspect p99 {rep['aspect_p99']:.2f} > {lim['aspect_p99_factor']} x base")
        rel = rep["volume_m3"] / base["volume_m3"] - 1.0 if base["volume_m3"] else 0.0
        rep["volume_rel_change"] = float(rel)
        if abs(rel) > lim["volume_change"]:
            reasons.append(f"volume changes by {rel:+.0%}")
    if lambda_min_m:
        r = rep["max_edge_m"] / lambda_min_m
        rep["max_edge_lambda"] = float(r)
        rep["lambda_min_m"] = float(lambda_min_m)
        if r > lim["max_edge_hard_lambda"]:
            reasons.append(f"max edge {r:.3f} lambda > lambda/6")
        elif r > lim["max_edge_warn_lambda"]:
            warnings.append(f"max edge {r:.3f} lambda > lambda/8")
    rep["valid"] = not reasons
    rep["reasons"] = reasons
    rep["warnings"] = warnings
    return rep
