"""Remove the few needle and flat triangles that Gmsh leaves where two CAD surfaces meet at a very small distance.

``remove_slivers(v, t)`` works on a closed, oriented triangle mesh and keeps it closed with the same topology.  A triangle below
``min_quality`` (1: equilateral, 0: degenerate) loses its shortest edge if that edge is short (the two end points become one), or
its longest edge is flipped if it is flat.  A change is only made if it does not fold the surface and improves the worst triangle
of the place; everything else stays bit for bit the same.
"""

from __future__ import annotations

import numpy as np

__all__ = ["triangle_quality", "remove_slivers"]


def _nq(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and quality 4 sqrt(3) A / (sum of squared edges) of triangles p (n, 3, 3)."""
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = np.linalg.norm(n, axis=1)
    l2 = ((p - np.roll(p, -1, axis=1)) ** 2).sum((1, 2))
    return n / np.maximum(a, 1e-300)[:, None], 2.0 * np.sqrt(3.0) * a / np.maximum(l2, 1e-300)


def triangle_quality(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    return _nq(np.asarray(v, dtype=np.float64)[t])[1]


def _collapse(v, t, tris_of, i, short) -> dict[int, np.ndarray | None] | None:
    """Merge the ends of the shortest edge of triangle i; new corners of the changed triangles (None: triangle removed)."""
    c = t[i]
    l = np.linalg.norm(v[c] - v[np.roll(c, -1)], axis=1)
    k = int(l.argmin())
    if l[k] > short:
        return None
    best, best_q = None, triangle_quality(v, t[np.union1d(tris_of(c[k]), tris_of(c[(k + 1) % 3]))]).min()
    for keep, gone in ((c[k], c[(k + 1) % 3]), (c[(k + 1) % 3], c[k])):
        ring = tris_of(gone)
        both = ring[(t[ring] == keep).any(1)]
        common = np.intersect1d(t[ring], t[tris_of(keep)])
        if len(both) != 2 or len(common) != 4:                    # keep, gone and the two opposite corners: topology stays
            continue
        rest = np.setdiff1d(ring, both)
        new = np.where(t[rest] == gone, keep, t[rest])
        n0, q0 = _nq(v[t[rest]])
        n1, q1 = _nq(v[new])
        if ((n0 * n1).sum(1)[q0 > 0.1] < 0.9).any():
            continue
        q = min(q1.min(), triangle_quality(v, t[np.setdiff1d(tris_of(keep), both)]).min())
        if q > best_q:
            best_q, best = q, {**{int(j): None for j in both}, **{int(j): x for j, x in zip(rest, new)}}
    return best


def _flip(v, t, tris_of, i) -> dict[int, np.ndarray | None] | None:
    """Replace the longest edge of triangle i by the other diagonal of the two triangles that share it."""
    c = t[i]
    k = int(np.linalg.norm(v[c] - v[np.roll(c, -1)], axis=1).argmax())
    a, b, apex = c[k], c[(k + 1) % 3], c[(k + 2) % 3]
    j = [x for x in np.intersect1d(tris_of(a), tris_of(b)) if x != i]
    if len(j) != 1:
        return None
    d = [x for x in t[j[0]] if x not in (a, b)][0]
    if d == apex or len(np.intersect1d(tris_of(apex), tris_of(d))):
        return None
    new = np.array([[apex, a, d], [d, b, apex]])
    n0, q0 = _nq(v[t[[i, j[0]]]])
    n1, q1 = _nq(v[new])
    if q1.min() <= q0.min() or (n1 @ n0[1] < 0.9).any():
        return None
    return {int(i): new[0], int(j[0]): new[1]}


def remove_slivers(v: np.ndarray, t: np.ndarray, min_quality: float = 0.1, short: float | None = None,
                   passes: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """New (v, t); ``short``: longest edge that may be collapsed (default 0.3 x the median edge length)."""
    v, t = np.asarray(v, dtype=np.float64), np.array(t)
    if short is None:
        short = 0.3 * float(np.median(np.linalg.norm(v[t[:, 0]] - v[t[:, 1]], axis=1)))
    for _ in range(passes):
        q = triangle_quality(v, t)
        bad = np.flatnonzero(q < min_quality)
        if not bad.size:
            break
        order = np.argsort(t.ravel(), kind="stable")
        start = np.searchsorted(t.ravel()[order], np.arange(len(v) + 1))
        tris_of = lambda x: order[start[x]:start[x + 1]] // 3  # noqa: E731
        used, drop, changed = np.zeros(len(v), bool), [], False
        for i in bad[np.argsort(q[bad], kind="stable")]:
            near = np.unique(t[np.concatenate([tris_of(x) for x in t[i]])])
            if used[near].any():                                  # a neighbour was changed in this pass: next pass
                continue
            new = _collapse(v, t, tris_of, i, short) or _flip(v, t, tris_of, i)
            if new is None:
                continue
            used[near] = changed = True
            for j, x in new.items():
                if x is None:
                    drop.append(j)
                else:
                    t[j] = x
        if not changed:
            break
        t = np.delete(t, drop, axis=0)
        keep = np.unique(t)
        if len(keep) < len(v):
            t = np.searchsorted(keep, t).astype(t.dtype)
            v = v[keep]
    return v, t
