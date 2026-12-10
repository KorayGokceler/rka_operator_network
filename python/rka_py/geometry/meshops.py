"""Small conforming mesh operations used when building the fixed base mesh of a morphing family."""

from __future__ import annotations

import numpy as np

__all__ = ["refine_long_edges"]


def refine_long_edges(vertices: np.ndarray, triangles: np.ndarray, max_edge: float,
                      max_iter: int = 8) -> tuple[np.ndarray, np.ndarray, int]:
    """Split every edge longer than ``max_edge`` at its midpoint (conforming, orientation preserving).

    A triangle with 1, 2 or 3 split edges is cut into 2, 3 or 4 triangles; every triangle that contains a
    split edge splits it, so the mesh stays watertight.  Only the triangles around long edges change.
    Returns ``(vertices, triangles, n_new_vertices)``.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3).copy()
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3).copy()
    n_new = 0
    for _ in range(max_iter):
        nv = v.shape[0]
        a = t[:, [0, 1, 2]]
        b = t[:, [1, 2, 0]]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * np.int64(nv) + hi                       # (nt, 3): edge i = (v_i, v_{i+1})
        ln = np.linalg.norm(v[a] - v[b], axis=2)
        long_keys = np.unique(key[ln > max_edge])
        if long_keys.size == 0:
            break
        mid_idx = nv + np.arange(long_keys.size)
        klo, khi = long_keys // nv, long_keys % nv
        v = np.vstack([v, 0.5 * (v[klo] + v[khi])])
        n_new += long_keys.size
        marked = np.isin(key, long_keys)                   # (nt, 3)
        pos = np.searchsorted(long_keys, key)
        pos = np.clip(pos, 0, long_keys.size - 1)
        midv = np.where(marked, mid_idx[pos], -1)          # vertex id of the midpoint of edge i
        cnt = marked.sum(axis=1)
        out = [t[cnt == 0]]
        # 3 marked: 4 triangles
        s = np.nonzero(cnt == 3)[0]
        if s.size:
            p0, p1, p2 = t[s, 0], t[s, 1], t[s, 2]
            m01, m12, m20 = midv[s, 0], midv[s, 1], midv[s, 2]
            out += [np.stack([p0, m01, m20], 1), np.stack([m01, p1, m12], 1),
                    np.stack([m20, m12, p2], 1), np.stack([m01, m12, m20], 1)]
        # 1 marked: edge i marked -> rotate so that it is edge 0
        for i in range(3):
            s = np.nonzero((cnt == 1) & marked[:, i])[0]
            if s.size:
                p0, p1, p2 = t[s, i], t[s, (i + 1) % 3], t[s, (i + 2) % 3]
                m = midv[s, i]
                out += [np.stack([p0, m, p2], 1), np.stack([m, p1, p2], 1)]
        # 2 marked: the unmarked edge is edge j; rotate so that edges 1, 2 ... are marked
        for j in range(3):
            s = np.nonzero((cnt == 2) & ~marked[:, j])[0]
            if s.size:
                # vertices q0 = v_j, q1 = v_{j+1}, q2 = v_{j+2}; unmarked edge q0-q1; marked q1-q2, q2-q0
                q0, q1, q2 = t[s, j], t[s, (j + 1) % 3], t[s, (j + 2) % 3]
                m12, m20 = midv[s, (j + 1) % 3], midv[s, (j + 2) % 3]
                out += [np.stack([q0, q1, m12], 1), np.stack([q0, m12, m20], 1), np.stack([m20, m12, q2], 1)]
        t = np.concatenate(out)
    return v, t.astype(np.int32), n_new
