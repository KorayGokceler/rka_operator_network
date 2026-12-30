"""Incident field, physical-optics (PO) currents in the RWG basis and phase extraction.

Phase extraction (decision, docs/arsiv/NEURAL_OPERATOR_PLAN.md 2.1). The current of a plane-wave problem oscillates with the
incident phase exp(-j k khat_i . r). We write the RWG coefficient of edge n as

        I_n = exp(-j k khat_i . c_n) * I~_n ,          c_n = midpoint of the shared edge of RWG n,

so I~_n (the "envelope") varies on the scale of the geometry rather than lambda/2; c_n is the point where the RWG
measures the current flux (I_n ~ J(c_n) . nu_n, nu_n = in-plane unit vector across the edge, T+ -> T-). Because the
envelope of a SIGNED flux depends on the arbitrary T+/T- labelling, the network predicts a Cartesian tangent vector
envelope J~(x) on its tokens and the coefficient envelope is I~_n = nu_n . J~(c_n) (see model.py / interp.py).

PO: J_PO = 2 n x H_inc on lit facets (n . khat_i < 0), 0 on shadowed ones, H_inc = (1/eta0) khat_i x E_inc.
`po_envelope` gives its phase-free amplitude (E0 = 1 V/m); `po_coefficients_collocation` the per-RWG coefficients
(pointwise, cheap, used as the network's baseline); `po_coefficients_galerkin` the least-squares (Galerkin) projection
onto the RWG space (used for validation, sparse solve, numpy).
"""
from __future__ import annotations

import numpy as np
import torch

from .constants import ETA0
from .farfield import sph_vectors
from .rwg import triangle_geometry, triangle_rule


def incident_vectors(theta: torch.Tensor, phi: torch.Tensor, pol: torch.Tensor):
    """(khat_i, e) each (..., 3). The wave comes FROM (theta, phi): khat_i = -rhat(theta, phi);
    pol 0 -> e = theta_hat, 1 -> e = phi_hat (angles in radians, pol integer tensor)."""
    rh, th, ph = sph_vectors(theta, phi)
    e = torch.where((pol == 0)[..., None], th, ph)
    return -rh, e


def po_envelope(normal: torch.Tensor, khat: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Phase-free PO current 2 n x H0 on lit facets (A/m, real): H0 = (khat x e)/eta0; shape of broadcast(normal, khat)."""
    h0 = torch.cross(khat, e, dim=-1) / ETA0
    h0, normal = torch.broadcast_tensors(h0, normal)
    lit = (normal * khat).sum(-1, keepdim=True) < 0
    return torch.where(lit, 2.0 * torch.cross(normal, h0, dim=-1), torch.zeros_like(h0))


def phase_factor(k: torch.Tensor, khat: torch.Tensor, x: torch.Tensor):
    """(cos, sin) of -k khat . x, i.e. exp(-j k khat . x) as a (re, im) pair. k broadcast against khat . x."""
    arg = -k * (khat * x).sum(-1)
    return torch.cos(arg), torch.sin(arg)


def po_coefficients_collocation(mid: torch.Tensor, nu: torch.Tensor, n_p: torch.Tensor, n_m: torch.Tensor,
                                k: torch.Tensor, khat: torch.Tensor, e: torch.Tensor, phase: bool = True):
    """Pointwise PO coefficients I_n = nu_n . J_PO(c_n) exp(-jk khat.c_n) (mean of the PO currents of T+ and T-).
    mid/nu/n_p/n_m (..., N, 3); khat, e (..., 1 or N, 3) broadcastable; k broadcastable. Returns (re, im) (..., N)."""
    j = 0.5 * (po_envelope(n_p, khat, e) + po_envelope(n_m, khat, e))
    env = (j * nu).sum(-1)
    if not phase:
        return env, torch.zeros_like(env)
    c, s = phase_factor(k, khat, mid)
    return env * c, env * s


# ------------------------------------------------------------------------------------------------ numpy / Galerkin
def _slot_table(rwg: dict, nt: int):
    """(Nt, 3) table of RWG ids touching each triangle (-1 padded) and the sign of the triangle in that RWG."""
    n = rwg["tri_plus"].size
    tri = np.concatenate([rwg["tri_plus"], rwg["tri_minus"]]).astype(np.int64)
    rid = np.concatenate([np.arange(n), np.arange(n)])
    sgn = np.concatenate([np.ones(n), -np.ones(n)])
    side = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    order = np.argsort(tri, kind="stable")
    tri, rid, sgn, side = tri[order], rid[order], sgn[order], side[order]
    first = np.searchsorted(tri, np.arange(nt))
    pos = np.arange(tri.size) - first[tri]
    assert pos.max() < 3, "more than 3 RWGs on a triangle"
    tab_r = -np.ones((nt, 3), dtype=np.int64)
    tab_s = np.zeros((nt, 3))
    tab_side = np.zeros((nt, 3), dtype=np.int64)
    tab_r[tri, pos], tab_s[tri, pos], tab_side[tri, pos] = rid, sgn, side
    return tab_r, tab_s, tab_side


def po_coefficients_galerkin(vertices: np.ndarray, triangles: np.ndarray, rwg: dict, k: float, theta_deg: float,
                             phi_deg: float, pol: int, npoints: int = 6, phase: bool = True) -> np.ndarray:
    """Least-squares (Galerkin) projection of the PO current 2 n x H_inc (lit facets) onto the RWG space:
    G I = b,  G_mn = int f_m . f_n dS,  b_m = int f_m . J_PO dS. Returns complex (N,); with phase=False the
    phase-free envelope projection (H_inc evaluated without exp(-jk khat.r))."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    nt = t.shape[0]
    n = rwg["tri_plus"].size
    area, nrm, _ = triangle_geometry(v, t)
    bary, w = triangle_rule(npoints)
    pts = np.einsum("qi,tix->tqx", bary, v[t])                                   # (Nt,Q,3)
    tab_r, tab_s, _ = _slot_table(rwg, nt)
    length = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    vplus = v[np.concatenate([rwg["vert_plus"], rwg["vert_minus"]])]
    free = np.zeros((nt, 3, 3))                                                  # free vertex of slot j of triangle t
    for j in range(3):
        ok = tab_r[:, j] >= 0
        r = tab_r[ok, j]
        sd = np.where(tab_s[ok, j] > 0, 0, n)                                    # + -> vert_plus[r], - -> vert_minus[r]
        free[ok, j] = vplus[r + sd]
    # f_j(r_q) on triangle t: (Nt,3,Q,3)
    f = np.zeros((nt, 3, pts.shape[1], 3))
    for j in range(3):
        ok = tab_r[:, j] >= 0
        c = tab_s[ok, j] * length[tab_r[ok, j]] / (2.0 * area[ok])
        f[ok, j] = c[:, None, None] * (pts[ok] - free[ok, j][:, None, :])
    wq = w[None, :] * area[:, None]                                              # (Nt,Q)
    rows, cols, vals = [], [], []
    for i in range(3):
        for j in range(3):
            ok = (tab_r[:, i] >= 0) & (tab_r[:, j] >= 0)
            rows.append(tab_r[ok, i]); cols.append(tab_r[ok, j])
            vals.append(np.einsum("tq,tqx,tqx->t", wq[ok], f[ok, i], f[ok, j]))
    G = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()

    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    rh = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    that = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
    phat = np.array([-np.sin(ph), np.cos(ph), 0.0])
    khat, e = -rh, (that if pol == 0 else phat)
    h0 = np.cross(khat, e) / ETA0
    lit = (nrm @ khat) < 0
    j0 = np.where(lit[:, None], 2.0 * np.cross(nrm, h0[None, :]), 0.0)           # (Nt,3) real amplitude, per triangle
    ph_q = np.exp(-1j * k * (pts @ khat)) if phase else np.ones(pts.shape[:2], dtype=complex)   # (Nt,Q)
    b = np.zeros(n, dtype=complex)
    for j in range(3):
        ok = tab_r[:, j] >= 0
        contrib = np.einsum("tq,tqx,tx,tq->t", wq[ok], f[ok, j], j0[ok], ph_q[ok])
        np.add.at(b, tab_r[ok, j], contrib)
    return spsolve(G, b)
