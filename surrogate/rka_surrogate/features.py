"""Per-RWG token features and graph adjacency (numpy, computed once per design).

Feature columns (FEATURE_NAMES): normalised edge midpoint (3), edge length, unit normals of T+ and T- (6),
sqrt-areas of T+ / T- (2), signed dihedral angle between T+ and T- (convex > 0, concave < 0; 0 = flat), mean unit
normal (3), distance to the nearest sharp edge (dihedral beyond `sharp_deg`) and a sharp-edge flag. Lengths are
normalised by the half bounding-box diagonal L (so the features are scale free; the frequency enters the network
through k*L, which also gives the same distances in wavelengths: d/lambda = d/L * kL / 2 pi). `curv` = log1p of
L * (dihedral angle / centroid distance of T+ and T-) ~ L / R; `sqrtSupport` = sqrt(support area)/L, the support area
(A+ + A-)/3 is the mass weight of the token.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .rwg import rwg_geometry

FEATURE_NAMES = (["x", "y", "z", "len"] + [f"np{c}" for c in "xyz"] + [f"nm{c}" for c in "xyz"]
                 + ["sqrtA_p", "sqrtA_m", "dihedral"] + [f"n{c}" for c in "xyz"] + ["d_sharp", "is_sharp", "curv", "sqrtSupport"])
N_FEATURES = len(FEATURE_NAMES)


def bbox_scale(vertices: np.ndarray):
    """(centre (3,), L): L = half the bounding-box diagonal (>0)."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    return 0.5 * (lo + hi), max(0.5 * float(np.linalg.norm(hi - lo)), 1e-12)


def rwg_features(vertices: np.ndarray, triangles: np.ndarray, rwg: dict[str, np.ndarray], sharp_deg: float = 30.0):
    """Returns (features float32 (N, N_FEATURES), geo dict from rwg_geometry (+ 'L', 'center', 'dihedral', 'support'))."""
    v = np.asarray(vertices, dtype=np.float64)
    g = rwg_geometry(v, triangles, rwg)
    center, L = bbox_scale(v)
    cosang = np.clip(np.sum(g["n_p"] * g["n_m"], axis=1), -1.0, 1.0)
    ang = np.arccos(cosang)                                              # 0 flat ... pi folded back
    convex = np.sum((g["cen_m"] - g["cen_p"]) * g["n_p"], axis=1) < 0   # T- falls below the plane of T+
    dih = np.where(convex, ang, -ang)
    sharp = ang > np.deg2rad(sharp_deg)
    dist = np.linalg.norm(g["cen_m"] - g["cen_p"], axis=1)
    curv = np.log1p(np.minimum(L * ang / np.maximum(dist, 1e-12), 100.0))
    if sharp.any():
        d_sharp = cKDTree(g["mid"][sharp]).query(g["mid"], k=1)[0] / L
        d_sharp = np.minimum(d_sharp, 1.0)
    else:
        d_sharp = np.ones(g["mid"].shape[0])
    feat = np.column_stack([(g["mid"] - center) / L, g["length"] / L, g["n_p"], g["n_m"],
                            np.sqrt(g["area_p"]) / L, np.sqrt(g["area_m"]) / L, dih / np.pi, g["n_avg"],
                            d_sharp, sharp.astype(np.float64), curv,
                            np.sqrt((g["area_p"] + g["area_m"]) / 3.0) / L]).astype(np.float32)
    assert feat.shape[1] == N_FEATURES
    g = dict(g)
    g.update(L=L, center=center, dihedral=dih, support=(g["area_p"] + g["area_m"]) / 3.0, sharp=sharp)
    return feat, g


def rwg_adjacency(rwg: dict[str, np.ndarray], n_triangles: int) -> np.ndarray:
    """Directed edge list (2, E) int32 [src; dst] between RWGs that share a triangle (both directions)."""
    n = rwg["tri_plus"].size
    tri = np.concatenate([rwg["tri_plus"], rwg["tri_minus"]]).astype(np.int64)
    rid = np.concatenate([np.arange(n), np.arange(n)])
    order = np.argsort(tri, kind="stable")
    tri, rid = tri[order], rid[order]
    first = np.searchsorted(tri, np.arange(n_triangles))
    pos = np.arange(tri.size) - first[tri]
    tab = -np.ones((n_triangles, 3), dtype=np.int64)
    tab[tri, pos] = rid
    src, dst = [], []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            ok = (tab[:, i] >= 0) & (tab[:, j] >= 0)
            src.append(tab[ok, i])
            dst.append(tab[ok, j])
    ei = np.stack([np.concatenate(src), np.concatenate(dst)])
    # an RWG pair can share two triangles only on degenerate meshes; drop duplicates
    ei = np.unique(ei, axis=1)
    return ei.astype(np.int32)


def knn_graph(points: np.ndarray, k: int = 8) -> np.ndarray:
    """Directed kNN graph (2, E) int32 [src = neighbour; dst = centre] of `points` (T, d), without self loops."""
    t = points.shape[0]
    k = min(k, t - 1)
    if k < 1:
        return np.zeros((2, 0), dtype=np.int32)
    _, nn = cKDTree(points).query(points, k=k + 1)
    dst = np.repeat(np.arange(t), k)
    src = nn[:, 1:].ravel()
    return np.stack([src, dst]).astype(np.int32)
