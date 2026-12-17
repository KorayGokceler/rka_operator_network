"""RWG geometry: topology builder (same ordering as core/geometry/src/rwg.cpp), per-RWG quadrature (same triangle
rule as the solver's FarFieldEvaluator, core/quadrature/src/triangle_rules.cpp) in numpy and torch.

Conventions (docs/CONVENTIONS.md): f_n = +(l_n / 2A+) (r - p+) on T+, -(l_n / 2A-) (r - p-) on T-; the quadrature
data of one basis function are 2 * Q points (T+ first) with weights  wf = w_q A f_n(r_q) = +-(w_q l_n / 2) (r_q - p).
"""
from __future__ import annotations

import numpy as np
import torch

RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")

# Barycentric rules {l0, l1, l2, w} copied from core/quadrature/src/triangle_rules.cpp (weights sum to 1).
_A6, _B6 = 0.091576213509770785, 0.44594849091596478
_W6A, _W6B = 0.109951743655322, 0.22338158967801133
_RULES = {
    1: [(1 / 3, 1 / 3, 1 / 3, 1.0)],
    3: [(1 / 6, 1 / 6, 2 / 3, 1 / 3), (1 / 6, 2 / 3, 1 / 6, 1 / 3), (2 / 3, 1 / 6, 1 / 6, 1 / 3)],
    6: [(_A6, _A6, 0.8168475729804584, _W6A), (_A6, 0.8168475729804584, _A6, _W6A), (0.8168475729804584, _A6, _A6, _W6A),
        (_B6, _B6, 0.10810301816807044, _W6B), (_B6, 0.10810301816807044, _B6, _W6B), (0.10810301816807044, _B6, _B6, _W6B)],
    7: [(1 / 3, 1 / 3, 1 / 3, 0.22500000000000675),
        (0.10128650732345672, 0.10128650732345672, 0.79742698535308654, 0.12593918054482789),
        (0.10128650732345672, 0.79742698535308654, 0.10128650732345672, 0.12593918054482789),
        (0.79742698535308654, 0.10128650732345672, 0.10128650732345672, 0.12593918054482789),
        (0.47014206410511611, 0.47014206410511611, 0.059715871789767783, 0.13239415278850322),
        (0.47014206410511611, 0.059715871789767783, 0.47014206410511611, 0.13239415278850322),
        (0.059715871789767783, 0.47014206410511611, 0.47014206410511611, 0.13239415278850322)],
}


def triangle_rule(npoints: int) -> tuple[np.ndarray, np.ndarray]:
    """(bary (Q,3), w (Q,)) of the tabulated rule with `npoints` points (1, 3, 6, 7)."""
    if npoints not in _RULES:
        raise ValueError(f"unsupported triangle rule with {npoints} points (have {sorted(_RULES)})")
    tab = np.asarray(_RULES[npoints], dtype=np.float64)
    return tab[:, :3].copy(), tab[:, 3].copy()


# ------------------------------------------------------------------------------------------------ topology
def build_rwg_topology(triangles: np.ndarray) -> dict[str, np.ndarray]:
    """RWG topology of a triangle mesh with the SAME unknown ordering as the C++ solver (interior edges, numbered by
    first appearance when scanning (triangle, local edge) slots; T+ = first triangle of the edge). Non-manifold edges
    (> 2 triangles) carry no unknown. Returns int32 arrays keyed by RWG_KEYS."""
    tri = np.asarray(triangles, dtype=np.int64)
    nt = tri.shape[0]
    a = tri[:, [1, 2, 0]]            # local edge i is opposite vertex i: (v_{i+1}, v_{i+2})
    b = tri[:, [2, 0, 1]]
    lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
    slot = np.arange(3 * nt)
    order = np.lexsort((slot, hi, lo))
    lo_s, hi_s, slot_s = lo[order], hi[order], slot[order]
    new = np.ones(slot_s.size, dtype=bool)
    new[1:] = (lo_s[1:] != lo_s[:-1]) | (hi_s[1:] != hi_s[:-1])
    gstart = np.flatnonzero(new)
    gend = np.append(gstart[1:], slot_s.size)
    cnt = gend - gstart
    inter = np.flatnonzero(cnt == 2)
    s0, s1 = slot_s[gstart[inter]], slot_s[gstart[inter] + 1]     # ascending slots within the group
    seq = np.argsort(s0, kind="stable")                           # first appearance of the edge
    s0, s1 = s0[seq], s1[seq]
    tp, ip = s0 // 3, s0 % 3
    tm, im = s1 // 3, s1 % 3
    out = {
        "edge_v0": tri[tp, (ip + 1) % 3], "edge_v1": tri[tp, (ip + 2) % 3],
        "tri_plus": tp, "tri_minus": tm,
        "vert_plus": tri[tp, ip], "vert_minus": tri[tm, im],
    }
    return {k: v.astype(np.int32) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ numpy geometry
def triangle_geometry(vertices: np.ndarray, triangles: np.ndarray):
    """(areas (Nt,), unit normals (Nt,3), centroids (Nt,3)) of a triangle mesh (normal = (v1-v0) x (v2-v0))."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    nrm = np.linalg.norm(cr, axis=1)
    return 0.5 * nrm, cr / np.maximum(nrm, 1e-300)[:, None], (p0 + p1 + p2) / 3.0


def rwg_geometry(vertices: np.ndarray, triangles: np.ndarray, rwg: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-RWG geometric quantities (float64):
    mid (N,3) edge midpoint, length (N,), area_p/area_m, n_p/n_m (unit normals of T+/T-), nu (N,3) in-plane unit
    vector across the edge pointing T+ -> T- (the current component a coefficient measures: I_n ~ J . nu),
    tdir (N,3) edge direction, n_avg (N,3) normalised mean normal."""
    v = np.asarray(vertices, dtype=np.float64)
    area, nrm, cen = triangle_geometry(v, triangles)
    tp, tm = rwg["tri_plus"].astype(np.int64), rwg["tri_minus"].astype(np.int64)
    p0, p1 = v[rwg["edge_v0"]], v[rwg["edge_v1"]]
    mid = 0.5 * (p0 + p1)
    ed = p1 - p0
    length = np.linalg.norm(ed, axis=1)
    tdir = ed / np.maximum(length, 1e-300)[:, None]
    n_p, n_m = nrm[tp], nrm[tm]
    # flux direction across the edge: in the plane of T+, perpendicular to the edge, pointing away from T+'s free vertex
    pf = v[rwg["vert_plus"]]
    d = mid - pf
    d = d - np.sum(d * tdir, axis=1, keepdims=True) * tdir
    nu = d / np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
    n_avg = n_p + n_m
    n_avg = n_avg / np.maximum(np.linalg.norm(n_avg, axis=1), 1e-12)[:, None]
    n_avg = np.where(np.linalg.norm(n_p + n_m, axis=1, keepdims=True) < 1e-9, n_p, n_avg)
    return {"mid": mid, "length": length, "area_p": area[tp], "area_m": area[tm], "n_p": n_p, "n_m": n_m,
            "nu": nu, "tdir": tdir, "n_avg": n_avg, "cen_p": cen[tp], "cen_m": cen[tm]}


# ------------------------------------------------------------------------------------------------ torch quadrature
class RwgQuadrature:
    """Per-RWG quadrature data on a padded batch. pts, wf: (B, N, 2Q, 3); length/mid: (B, N, ...).
    Points are stored relative to `center` (B,1,1,3): r = pts + center. `mid` is in absolute coordinates, `nu` (B,N,3)
    is the in-plane unit vector across the edge pointing T+ -> T- (I_n ~ J . nu_n)."""

    def __init__(self, pts, wf, mid, length, center, nu=None):
        self.pts, self.wf, self.mid, self.length, self.center, self.nu = pts, wf, mid, length, center, nu

    @property
    def n(self) -> int:
        return self.pts.shape[1]


def rwg_frame(vertices, rwg):
    """Edge geometry for currents, without allocating any quadrature points."""
    v = vertices.double()
    ar = torch.arange(v.shape[0], device=v.device)[:, None]
    p0, p1 = v[ar, rwg["edge_v0"]], v[ar, rwg["edge_v1"]]
    length = (p1 - p0).norm(dim=-1)
    mid = 0.5 * (p0 + p1)
    tdir = (p1 - p0) / length.clamp(min=1e-300)[..., None]
    d = mid - v[ar, rwg["vert_plus"]]
    d = d - (d * tdir).sum(-1, keepdim=True) * tdir
    nu = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-300)
    return mid, nu, length


def rwg_quadrature(vertices: torch.Tensor, triangles: torch.Tensor, rwg: dict[str, torch.Tensor],
                   mask: torch.Tensor | None = None, npoints: int = 6, center: torch.Tensor | None = None,
                   dtype: torch.dtype | None = None) -> RwgQuadrature:
    """Quadrature of all RWG functions of a padded batch of designs (differentiable w.r.t. `vertices`).

    vertices (B,Nv,3), triangles (B,Nt,3) long, rwg: dict of (B,N) long tensors, mask (B,N) bool (padding -> wf = 0).
    The geometry is evaluated in float64 internally and cast to `dtype` (default: vertices.dtype) after subtracting
    `center` (default: the vertex bounding-box centre), so that float32 far-field phases stay accurate."""
    out_dtype = dtype or vertices.dtype
    v = vertices.to(torch.float64)
    B = v.shape[0]
    bary_np, w_np = triangle_rule(npoints)
    bary = torch.as_tensor(bary_np, dtype=torch.float64, device=v.device)       # (Q,3)
    w = torch.as_tensor(w_np, dtype=torch.float64, device=v.device)             # (Q,)
    ar = torch.arange(B, device=v.device)[:, None]
    if center is None:
        center = 0.5 * (v.amin(dim=1) + v.amax(dim=1))[:, None, None, :]        # (B,1,1,3)
    mid, nu, length = rwg_frame(v, rwg)
    pts_l, wf_l = [], []
    for tri_key, vert_key, sgn in (("tri_plus", "vert_plus", 1.0), ("tri_minus", "vert_minus", -1.0)):
        tv = triangles[ar, rwg[tri_key]]                                          # (B,N,3) vertex ids
        corners = v[ar[:, :, None], tv]                                           # (B,N,3,3)
        r = torch.einsum("qi,bnix->bnqx", bary, corners)                          # (B,N,Q,3)
        p = v[ar, rwg[vert_key]]                                                  # (B,N,3)
        wf_l.append(sgn * 0.5 * w[None, None, :, None] * length[:, :, None, None] * (r - p[:, :, None, :]))
        pts_l.append(r)
    pts = torch.cat(pts_l, dim=2) - center
    wf = torch.cat(wf_l, dim=2)
    if mask is not None:
        wf = wf * mask[:, :, None, None].to(wf.dtype)
    return RwgQuadrature(pts.to(out_dtype), wf.to(out_dtype), mid.to(out_dtype), length.to(out_dtype), center,
                         nu.to(out_dtype))
