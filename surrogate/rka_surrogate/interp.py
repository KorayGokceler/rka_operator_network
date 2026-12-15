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


def tangent_directions(n_avg: np.ndarray, n_dir: int = 8) -> np.ndarray:
    """(N, n_dir, 3) unit tangent directions at each point (n_dir angles in the local tangent plane)."""
    ax = np.where(np.abs(n_avg[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n_avg, ax)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(n_avg, t1)
    a = 2 * np.pi * np.arange(n_dir) / n_dir
    return np.cos(a)[None, :, None] * t1[:, None] + np.sin(a)[None, :, None] * t2[:, None]


def choose_token_wavevectors(env: np.ndarray, mid: np.ndarray, n_avg: np.ndarray, tok_ids: np.ndarray, idx: np.ndarray,
                             w: np.ndarray, k: float, n_dir: int = 8, mags=(0.5, 1.0), gain: float = 0.7,
                             residual: bool = False) -> np.ndarray:
    """Oracle local wave vector g_j (T, 3) [unit: k] of the phase-extracted envelope around every token j: among 0 and
    tangential directions x magnitudes, the candidate with the smallest weighted least-squares residual of
    env_n ~ a exp(-j k g . (c_n - x_j)) over every RWG that token j interpolates to (weights w_nj); a non-zero g is
    only taken if it lowers the residual below `gain` x the residual of g = 0. (Measures what a decoder with a
    per-token plane-wave enrichment could represent; the network would predict g.) residual=True: `env` is the residual
    of the plain decoder, a wave is taken if it explains a fraction (1 - gain) of the local residual norm."""
    T = tok_ids.size
    n, kk = idx.shape
    tok = idx.reshape(-1)
    rows_all = np.repeat(np.arange(n), kk)
    wt = w.reshape(-1)
    dirs = tangent_directions(n_avg[tok_ids], n_dir)                           # (T, n_dir, 3)
    cands = np.concatenate([m * dirs for m in mags], axis=1)                   # (T, C, 3)
    g = np.zeros((T, 3))
    order = np.argsort(tok, kind="stable")
    starts = np.searchsorted(tok[order], np.arange(T + 1))
    for j in range(T):
        sel = order[starts[j]:starts[j + 1]]
        if sel.size < 6:
            continue
        rows, ww = rows_all[sel], np.sqrt(wt[sel])
        d = mid[rows] - mid[tok_ids[j]]
        y = env[rows] * ww

        def resid(gv):
            b = np.exp(-1j * k * d @ gv) * ww
            a = np.vdot(b, y) / np.vdot(b, b)
            return np.linalg.norm(y - a * b)

        r0 = np.linalg.norm(y) if residual else resid(np.zeros(3))
        rs = [resid(cands[j, c]) for c in range(cands.shape[1])]
        c = int(np.argmin(rs))
        if rs[c] < gain * r0:
            g[j] = cands[j, c]
    return g


def fit_token_vectors_enriched(env: np.ndarray, nu: np.ndarray, mid: np.ndarray, tok_mid: np.ndarray, idx: np.ndarray,
                               w: np.ndarray, g: np.ndarray, k: float, damp: float = 1e-4):
    """Joint least squares of the enriched decoder: token j contributes w_nj [J0_j + J1_j exp(-j k g_j . (c_n - x_j))]
    (incident-phase envelope + one extra plane wave per token; tokens with g_j = 0 get no extra wave). Returns complex
    (J0 (T, 3), J1 (T, 3)). A superset of fit_token_vectors: never worse than the plain decoder."""
    from scipy.sparse import csr_matrix, hstack
    from scipy.sparse.linalg import lsqr

    n, kk = idx.shape
    T = tok_mid.shape[0]
    rows = np.repeat(np.arange(n), kk * 3)
    cols = (idx[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(-1)
    A0 = csr_matrix(((w[:, :, None] * nu[:, None, :]).reshape(-1).astype(np.complex128), (rows, cols)), shape=(n, 3 * T))
    ph = np.exp(-1j * k * np.einsum("nkx,nkx->nk", mid[:, None, :] - tok_mid[idx], g[idx]))     # (n, kk)
    on = (np.abs(g[idx]).sum(-1) > 0)                                                            # (n, kk)
    A1 = csr_matrix((((w * ph * on)[:, :, None] * nu[:, None, :]).reshape(-1), (rows, cols)), shape=(n, 3 * T))
    x = lsqr(hstack([A0, A1]).tocsr(), env.astype(np.complex128), damp=damp, atol=1e-10, btol=1e-10, iter_lim=4000)[0]
    return x[:3 * T].reshape(T, 3), x[3 * T:].reshape(T, 3)


def interpolate_enriched(J0: np.ndarray, J1: np.ndarray, mid: np.ndarray, tok_mid: np.ndarray, idx: np.ndarray,
                         w: np.ndarray, g: np.ndarray, k: float) -> np.ndarray:
    """(N, 3) complex: sum_j w_nj [J0_j + J1_j exp(-j k g_j . (c_n - x_j))]."""
    ph = np.exp(-1j * k * np.einsum("nkx,nkx->nk", mid[:, None, :] - tok_mid[idx], g[idx]))
    return (J0[idx] * w[:, :, None]).sum(axis=1) + (J1[idx] * (w * ph)[:, :, None]).sum(axis=1)
