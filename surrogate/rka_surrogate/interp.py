"""Model mesh != solver mesh: token selection and the sparse token -> fine-RWG interpolation operator.

With phase extraction the current envelope varies on the scale of the geometry, so the network runs on a coarse set
of T tokens (a subset of the N solver RWGs, chosen by farthest-point or voxel sampling of the edge midpoints, with
per-token area weights = the support area of the fine RWGs closest to the token). A fixed sparse operator maps the
token envelopes to all N fine RWGs (k-nearest-token inverse-distance weights, computed once per design); the far field
is then evaluated on the fine RWG quadrature with the exact phase. Distances are measured in the 6-D space
[x, s n] (n = mean RWG normal, s ~ token spacing) so that tokens on the opposite face of a thin body are not mixed.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _fps(p: np.ndarray, t: int, start: int) -> np.ndarray:
    n = p.shape[0]
    sel = np.empty(t, dtype=np.int64)
    d = np.full(n, np.inf)
    cur = start
    for i in range(t):
        sel[i] = cur
        diff = p - p[cur]
        d = np.minimum(d, np.einsum("ij,ij->i", diff, diff))
        cur = int(np.argmax(d))
    return sel


def _voxel(mid: np.ndarray, nrm: np.ndarray, budget: int) -> np.ndarray:
    lo, hi = mid.min(axis=0), mid.max(axis=0)
    ext = float(np.max(hi - lo)) + 1e-12
    octant = ((nrm > 0) * np.array([1, 2, 4])).sum(axis=1)

    def reps(h):
        ijk = np.floor((mid - lo) / h).astype(np.int64)
        key = ((ijk[:, 0] * 100003 + ijk[:, 1]) * 100003 + ijk[:, 2]) * 8 + octant
        uk, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        cen = np.stack([np.bincount(inv, weights=mid[:, i]) / cnt for i in range(3)], axis=1)
        dist = np.linalg.norm(mid - cen[inv], axis=1)
        order = np.lexsort((dist, inv))
        firsts = np.searchsorted(inv[order], np.arange(uk.size))
        return order[firsts]

    a, b = ext / 4096.0, ext          # h bracket: more voxels at small h
    best = reps(b)
    for _ in range(18):
        h = np.sqrt(a * b)
        r = reps(h)
        if r.size <= budget:
            best, b = r, h
        else:
            a = h
        if r.size <= budget and r.size > 0.9 * budget:
            break
    return np.sort(best)


def select_tokens(mid: np.ndarray, n_avg: np.ndarray, budget: int, method: str = "auto", seed: int = 0) -> np.ndarray:
    """Indices (T,) of the RWGs used as tokens; all of them if budget >= N. method: fps | voxel | auto."""
    n = mid.shape[0]
    if budget >= n:
        return np.arange(n)
    if method == "auto":
        method = "fps" if float(n) * budget <= 3e8 else "voxel"
    if method == "voxel":
        return _voxel(mid, n_avg, budget)
    area_h = np.sqrt(np.ptp(mid, axis=0).max() ** 2 / max(budget, 1))
    p = np.concatenate([mid, 0.5 * area_h * n_avg], axis=1)
    start = int(np.random.default_rng(seed).integers(n))
    return np.sort(_fps(p, budget, start))


def embed_points(mid: np.ndarray, n_avg: np.ndarray, spacing: float) -> np.ndarray:
    return np.concatenate([mid, spacing * n_avg], axis=1)


def build_interpolation(mid: np.ndarray, n_avg: np.ndarray, support: np.ndarray, tok_ids: np.ndarray, k: int = 4):
    """Returns idx (N, k) int32 [token index into tok_ids], w (N, k) float32 (rows sum to 1), tok_mass (T,) float32
    (sum = sum(support)), spacing (float, the length scale used for the normal embedding)."""
    n, t = mid.shape[0], tok_ids.size
    total = float(support.sum())
    spacing = float(np.sqrt(total / max(t, 1)))
    pts = embed_points(mid, n_avg, spacing)
    k = min(k, t)
    d, nn = cKDTree(pts[tok_ids]).query(pts, k=k)
    if k == 1:
        d, nn = d[:, None], nn[:, None]
    w = 1.0 / (d ** 2 + (1e-3 * spacing) ** 2)
    exact = d[:, 0] < 1e-12 * max(spacing, 1e-30)
    w[exact] = 0.0
    w[exact, 0] = 1.0
    w /= w.sum(axis=1, keepdims=True)
    mass = np.bincount(nn[:, 0], weights=support, minlength=t)
    return nn.astype(np.int32), w.astype(np.float32), mass.astype(np.float32), spacing


def interpolate_numpy(values: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """values (T, ...) -> (N, ...) = sum_j w_nj values[idx_nj]."""
    shape = (w.shape[0], w.shape[1]) + (1,) * (values.ndim - 1)
    return (values[idx] * w.reshape(shape)).sum(axis=1)


def fit_token_vectors(env: np.ndarray, nu: np.ndarray, idx: np.ndarray, w: np.ndarray, n_tokens: int, damp: float = 1e-4):
    """Least-squares token vector envelope J~_t (T, 3) with  nu_n . sum_j w_nj J~[idx_nj] ~= env_n  (env (N,) real or
    complex). Measures how well T tokens can represent a given coefficient envelope (representation error of the
    token budget; the network can at best reach this)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr

    n, k = idx.shape
    rows = np.repeat(np.arange(n), k * 3)
    cols = (idx[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(-1)
    vals = (w[:, :, None] * nu[:, None, :]).reshape(-1)
    A = csr_matrix((vals, (rows, cols)), shape=(n, 3 * n_tokens))
    solve = lambda b: lsqr(A, b, damp=damp, atol=1e-10, btol=1e-10, iter_lim=2000)[0].reshape(n_tokens, 3)   # noqa: E731
    if np.iscomplexobj(env):
        return solve(env.real) + 1j * solve(env.imag)
    return solve(env)
