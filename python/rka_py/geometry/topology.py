"""Vectorized mesh topology utilities: statistics and orientation handling."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

__all__ = [
    "mesh_stats",
    "triangle_areas",
    "triangle_normals",
    "signed_volume",
    "check_orientation",
    "orient_consistent",
    "orient_outward",
    "min_triangle_angle_deg",
]

_EMPTY_BBOX = [0.0, 0.0, 0.0]


def _as_arrays(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles).reshape(-1, 3)
    return v, t


def _edge_keys(tri: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    """Undirected edge keys (3 per triangle, order (01),(12),(20)) and lo/hi vertex ids."""
    t = tri.astype(np.int64, copy=False)
    a = t[:, [0, 1, 2]].ravel()
    b = t[:, [1, 2, 0]].ravel()
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return lo * np.int64(n_vertices) + hi, np.stack([lo, hi], axis=1)


def mesh_stats(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    """Topological and metric statistics of a triangle mesh (fast, vectorized).

    Keys: n_vertices, n_triangles, n_edges (interior edges shared by exactly two triangles =
    RWG unknowns), n_boundary_edges, closed, non_manifold_edges, bbox_min, bbox_max,
    min_edge_m, mean_edge_m, max_edge_m.  Edge lengths are taken over all distinct edges.
    """
    v, t = _as_arrays(vertices, triangles)
    nv, nt = v.shape[0], t.shape[0]
    if nt == 0 or nv == 0:
        return {
            "n_vertices": int(nv), "n_triangles": int(nt), "n_edges": 0,
            "n_boundary_edges": 0, "closed": False, "non_manifold_edges": 0,
            "bbox_min": list(_EMPTY_BBOX), "bbox_max": list(_EMPTY_BBOX),
            "min_edge_m": 0.0, "mean_edge_m": 0.0, "max_edge_m": 0.0,
        }
    keys, _ = _edge_keys(t, nv)
    uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
    n_interior = int(np.count_nonzero(counts == 2))
    n_boundary = int(np.count_nonzero(counts == 1))
    n_nonman = int(np.count_nonzero(counts > 2))
    lo = uniq // nv
    hi = uniq - lo * nv
    d = v[hi] - v[lo]
    el = np.sqrt(np.einsum("ij,ij->i", d, d))
    used = np.zeros(nv, dtype=bool)
    used[t.ravel()] = True
    vu = v[used] if not used.all() else v
    return {
        "n_vertices": int(nv),
        "n_triangles": int(nt),
        "n_edges": n_interior,
        "n_boundary_edges": n_boundary,
        "closed": bool(n_boundary == 0 and n_nonman == 0),
        "non_manifold_edges": n_nonman,
        "bbox_min": [float(x) for x in vu.min(axis=0)],
        "bbox_max": [float(x) for x in vu.max(axis=0)],
        "min_edge_m": float(el.min()),
        "mean_edge_m": float(el.mean()),
        "max_edge_m": float(el.max()),
    }


def triangle_normals(vertices: np.ndarray, triangles: np.ndarray, unit: bool = True) -> np.ndarray:
    """Per-triangle normals (right-hand rule on vertex order); unit length unless ``unit=False``
    (then the vector length is twice the triangle area)."""
    v, t = _as_arrays(vertices, triangles)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    if unit:
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.where(ln > 0, ln, 1.0)
    return n


def triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Per-triangle areas."""
    return 0.5 * np.linalg.norm(triangle_normals(vertices, triangles, unit=False), axis=1)


def min_triangle_angle_deg(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Smallest interior angle (degrees) of every triangle (mesh quality indicator)."""
    v, t = _as_arrays(vertices, triangles)
    p = v[t]
    out = np.full(t.shape[0], 180.0)
    for i in range(3):
        e1 = p[:, (i + 1) % 3] - p[:, i]
        e2 = p[:, (i + 2) % 3] - p[:, i]
        c = np.einsum("ij,ij->i", e1, e2) / np.maximum(
            np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300
        )
        out = np.minimum(out, np.degrees(np.arccos(np.clip(c, -1, 1))))
    return out


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Signed volume enclosed by the surface (positive for outward-oriented closed surfaces)."""
    v, t = _as_arrays(vertices, triangles)
    p = v[t]
    return float(np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0)


def _directed_duplicates(tri: np.ndarray, nv: int) -> int:
    t = tri.astype(np.int64, copy=False)
    a = t[:, [0, 1, 2]].ravel()
    b = t[:, [1, 2, 0]].ravel()
    key = a * np.int64(nv) + b
    return int(key.size - np.unique(key).size)


def check_orientation(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    """Orientation diagnostics.

    ``consistent``: no directed edge is used twice (neighbouring triangles agree on orientation).
    ``signed_volume``: volume from the divergence theorem; for closed, consistently oriented
    surfaces ``outward = signed_volume > 0``.  For open surfaces ``outward`` is None.
    """
    v, t = _as_arrays(vertices, triangles)
    st = mesh_stats(v, t)
    dup = _directed_duplicates(t, v.shape[0]) if t.size else 0
    vol = signed_volume(v, t) if t.size else 0.0
    return {
        "consistent": bool(dup == 0),
        "n_inconsistent_edges": dup,
        "closed": st["closed"],
        "signed_volume": vol,
        "outward": (bool(vol > 0) if (st["closed"] and dup == 0) else None),
    }


def orient_consistent(triangles: np.ndarray) -> np.ndarray:
    """Return a copy of ``triangles`` with consistently oriented neighbours.

    Orientation is propagated by breadth-first search across manifold edges (shared by exactly two
    triangles).  The orientation of the first triangle of every connected component is kept.
    """
    t = np.asarray(triangles).reshape(-1, 3).copy()
    nt = t.shape[0]
    if nt == 0:
        return t
    nv = int(t.max()) + 1
    t64 = t.astype(np.int64)
    a = t64[:, [0, 1, 2]].ravel()
    b = t64[:, [1, 2, 0]].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * nv + hi
    fwd = (a < b)  # direction of the half-edge relative to the sorted edge
    tid = np.repeat(np.arange(nt), 3)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same_next = ks[1:] == ks[:-1]
    # edges with exactly two half-edges
    is_start = np.ones(ks.size, dtype=bool)
    is_start[1:] = ~same_next
    grp = np.cumsum(is_start) - 1
    counts = np.bincount(grp)
    pair_first = np.nonzero(is_start & (counts[grp] == 2))[0]
    i0, i1 = order[pair_first], order[pair_first + 1]
    ta, tb = tid[i0], tid[i1]
    flip_rel = (fwd[i0] == fwd[i1]).astype(np.int8)  # same direction -> inconsistent
    keep = ta != tb
    ta, tb, flip_rel = ta[keep], tb[keep], flip_rel[keep]
    w = sparse.coo_matrix(
        (np.concatenate([flip_rel, flip_rel]).astype(np.int8) + 1,
         (np.concatenate([ta, tb]), np.concatenate([tb, ta]))),
        shape=(nt, nt),
    ).tocsr()
    ncomp, labels = csgraph.connected_components(w, directed=False)
    flip = np.zeros(nt, dtype=np.int8)
    _, roots = np.unique(labels, return_index=True)
    fl = flip.tolist()
    for root in roots.tolist():
        nodes, pred = csgraph.breadth_first_order(w, root, directed=False, return_predecessors=True)
        if nodes.size > 1:
            ch = nodes[1:]
            pr = pred[ch]
            wt = np.asarray(w[pr, ch]).ravel().astype(np.int8) - 1
            for n_, p_, w_ in zip(ch.tolist(), pr.tolist(), wt.tolist()):
                fl[n_] = fl[p_] ^ w_
    flip = np.asarray(fl, dtype=np.int8)
    t[flip.astype(bool)] = t[flip.astype(bool)][:, [0, 2, 1]]
    return t


def orient_outward(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Make orientation consistent and, for every closed connected component, outward
    (positive signed volume).  Open components keep the orientation of their first triangle."""
    v, t = _as_arrays(vertices, triangles)
    t = orient_consistent(t)
    nt = t.shape[0]
    if nt == 0:
        return t
    nv = v.shape[0]
    keys, _ = _edge_keys(t, nv)
    tid = np.repeat(np.arange(nt), 3)
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bad_tri = np.zeros(nt, dtype=bool)  # triangles touching boundary / non-manifold edges
    bad_tri[tid[cnt[inv] != 2]] = True
    # connect triangles by shared vertices-edges to get components
    order = np.argsort(inv, kind="stable")
    s = inv[order]
    same = s[1:] == s[:-1]
    ia, ib = tid[order][:-1][same], tid[order][1:][same]
    g = sparse.coo_matrix((np.ones(ia.size, dtype=np.int8), (ia, ib)), shape=(nt, nt))
    ncomp, labels = csgraph.connected_components(g, directed=False)
    p = v[t]
    vol_t = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0
    vol = np.bincount(labels, weights=vol_t, minlength=ncomp)
    comp_open = np.bincount(labels, weights=bad_tri.astype(float), minlength=ncomp) > 0
    flip_c = (vol < 0) & ~comp_open
    f = flip_c[labels]
    t[f] = t[f][:, [0, 2, 1]]
    return t
