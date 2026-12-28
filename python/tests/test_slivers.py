import numpy as np

from rka_py.geometry.slivers import remove_slivers, triangle_quality
from rka_py.geometry.uav import generic_uav


def _split(v, t, tri, where):
    """Add a point near a corner (needles) or on an edge (flat triangle) of one triangle, keeping the mesh closed."""
    a, b, c = t[tri]
    j = next(k for k in range(len(t)) if k != tri and {a, b} <= set(t[k]))
    d = next(x for x in t[j] if x not in (a, b))
    p = len(v)
    v = np.vstack([v, v[a] + where * (v[b] - v[a])])
    t = np.vstack([np.delete(t, [tri, j], axis=0), [[a, p, c], [p, b, c], [b, p, d], [p, a, d]]])
    return v, t


def _closed(t):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    return len(np.unique(e, axis=0)) == len(e) and {tuple(x) for x in e.tolist()} == {(b, a) for a, b in e.tolist()}


def _volume(v, t):
    return float((v[t[:, 0]] * np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6)


def test_remove_slivers_keeps_surface():
    v0, t0 = generic_uav(0.016)
    good = np.argsort(-triangle_quality(v0, t0))
    v, t = _split(v0, t0, good[0], 1e-3)                    # two needles
    q = triangle_quality(v, t)
    assert _closed(t) and q.min() < 0.01
    v2, t2 = remove_slivers(v, t, min_quality=0.05)
    assert _closed(t2) and len(v2) - len(t2) // 2 == 2 and len(t2) <= len(t0)
    assert triangle_quality(v2, t2).min() > 0.05
    assert abs(_volume(v2, t2) / _volume(v0, t0) - 1) < 1e-3
    again = remove_slivers(v2, t2, min_quality=0.05)
    assert np.array_equal(again[0], v2) and np.array_equal(again[1], t2)


def test_flat_triangle_is_flipped():
    # unit square plate of thickness 0.5 with a flat triangle: point 8 lies on the diagonal of the top face, its triangle is flat
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, .5], [1, 0, .5], [1, 1, .5], [0, 1, .5], [.5, .5 + 1e-5, .5]], float)
    t = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 8], [6, 7, 8], [7, 4, 8], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
                  [3, 0, 4], [3, 4, 7]])
    assert _closed(t) and triangle_quality(v, t).min() < 1e-4
    v2, t2 = remove_slivers(v, t)
    assert _closed(t2) and len(t2) == len(t) and triangle_quality(v2, t2).min() > 0.5
    assert np.isclose(_volume(v2, t2), _volume(v, t), rtol=1e-4)
