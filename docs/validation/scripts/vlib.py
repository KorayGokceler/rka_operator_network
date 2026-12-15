"""Shared helpers for the shard validation (numpy only, independent of the solver's own far-field code).

Conventions: docs/CONVENTIONS.md (exp(+jwt), incidence (theta_i, phi_i) = direction the wave comes from,
F(r) = -(j k eta0 / 4 pi) (I - rr) . int J exp(+jk r.r') dS, sigma = 4 pi |F|^2).
"""
from __future__ import annotations
import json
import numpy as np
import h5py

C0 = 299792458.0
MU0 = 1.25663706212e-6
ETA0 = MU0 * C0

# Dunavant quadrature on the reference triangle (barycentric coords, weights sum to 1)
_Q1 = (np.array([[1/3, 1/3, 1/3]]), np.array([1.0]))
_a1, _b1 = 0.059715871789770, 0.470142064105115
_a2, _b2 = 0.797426985353087, 0.101286507323456
_Q7 = (np.array([[1/3, 1/3, 1/3],
                 [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
                 [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2]]),
       np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3))


def _subdivided_rule(n: int):
    """Composite rule: split the triangle in n^2 sub-triangles, 7-point rule on each (high accuracy check)."""
    pts, wts = [], []
    L, W = _Q7
    for i in range(n):
        for j in range(n - i):
            # upward sub-triangle with corners (i,j),(i+1,j),(i,j+1) in (u,v)/n grid
            for corners in ([(i, j), (i + 1, j), (i, j + 1)],
                            [(i + 1, j), (i + 1, j + 1), (i, j + 1)] if i + j < n - 1 else None):
                if corners is None:
                    continue
                c = np.array([[1 - (u + v) / n, u / n, v / n] for (u, v) in corners])  # bary of sub corners
                pts.append(L @ c)
                wts.append(W / n ** 2)
    return np.vstack(pts), np.concatenate(wts)


def rule(name="q7"):
    if name == "q1":
        return _Q1
    if name == "q7":
        return _Q7
    if name.startswith("s"):
        return _subdivided_rule(int(name[1:]))
    raise ValueError(name)


def sph(theta_deg, phi_deg):
    th, ph = np.deg2rad(np.asarray(theta_deg, float)), np.deg2rad(np.asarray(phi_deg, float))
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    rh = np.stack([st * cp, st * sp, ct], -1)
    thv = np.stack([ct * cp, ct * sp, -st], -1)
    phv = np.stack([-sp, cp, np.zeros_like(sp)], -1)
    return rh, thv, phv


def tri_geom(v, t):
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / (2 * area[:, None])
    return area, n, (p0 + p1 + p2) / 3


def far_field_mono(v, t, rwg, coef, k, theta_deg, phi_deg, quad="q7", chunk=4096):
    """Monostatic far field of RWG coefficients. coef (E, N) complex, angles (E,) -> F (E, 2) [F_theta, F_phi]."""
    coef = np.atleast_2d(coef)
    L, W = rule(quad)
    area, _, _ = tri_geom(v, t)
    rh, thv, phv = sph(theta_deg, phi_deg)                       # (E,3)
    ln = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    Nvec = np.zeros((coef.shape[0], 3), complex)
    N = ln.size
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        for tri, fv, sgn in ((rwg["tri_plus"][a:b], rwg["vert_plus"][a:b], 1.0),
                             (rwg["tri_minus"][a:b], rwg["vert_minus"][a:b], -1.0)):
            P = v[t[tri]]                                        # (n,3,3)
            rq = np.einsum("qi,nix->nqx", L, P)                  # (n,Q,3)
            # f_n * dS = sgn * l/(2A) (r - p) * A * w = sgn * l/2 * w (r - p)
            vec = sgn * 0.5 * ln[a:b, None, None] * W[None, :, None] * (rq - v[fv][:, None, :])   # (n,Q,3)
            ph = np.exp(1j * k * np.einsum("nqx,ex->enq", rq, rh))      # (E,n,Q)
            Nvec += np.einsum("en,enq,nqx->ex", coef[:, a:b], ph, vec)
    Ft = -1j * k * ETA0 / (4 * np.pi) * np.einsum("ex,ex->e", Nvec, thv)
    Fp = -1j * k * ETA0 / (4 * np.pi) * np.einsum("ex,ex->e", Nvec, phv)
    return np.stack([Ft, Fp], -1)


def triangle_currents(I, v, t, rwg):
    """Complex J (Nt,3) at centroids (same formula as backend/app/datasets.triangle_currents)."""
    c = v[t].mean(1)
    ln = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    area, _, _ = tri_geom(v, t)
    J = np.zeros((t.shape[0], 3), complex)
    tp, tm = rwg["tri_plus"], rwg["tri_minus"]
    np.add.at(J, tp, (I * ln / (2 * area[tp]))[:, None] * (c[tp] - v[rwg["vert_plus"]]))
    np.add.at(J, tm, (I * ln / (2 * area[tm]))[:, None] * (v[rwg["vert_minus"]] - c[tm]))
    return J


def po_currents(v, t, k, theta_deg, phi_deg, pol):
    """Physical-optics current J_PO = 2 n x H_inc on lit triangles (n . r_i > 0), 0 in shadow (no occlusion test)."""
    area, n, c = tri_geom(v, t)
    rh, thv, phv = sph(theta_deg, phi_deg)
    e = thv if pol == "theta" else phv
    ki = -rh
    Einc = e[None, :] * np.exp(1j * k * (c @ rh))[:, None]
    Hinc = np.cross(ki, Einc) / ETA0
    J = 2 * np.cross(n, Hinc)
    lit = (n @ rh) > 0
    J[~lit] = 0
    return J, lit


def load_result(path):
    """rka-result file -> dict."""
    with h5py.File(path, "r") as f:
        d = dict(
            v=f["mesh/vertices"][()], t=f["mesh/triangles"][()],
            rwg={k: f["mesh/rwg/" + k][()] for k in f["mesh/rwg"]} if "mesh/rwg" in f else None,
            freq=float(f["meta"].attrs["frequency_hz"]),
            theta=f["excitations/theta_deg"][()], phi=f["excitations/phi_deg"][()],
            pols=[p.decode() if isinstance(p, bytes) else str(p) for p in f["excitations/polarizations"][()]],
            sigma=f["rcs/sigma_m2"][()],
            F=f["rcs/far_field_re"][()] + 1j * f["rcs/far_field_im"][()],
            cidx=f["currents/coefficient_excitation_index"][()] if "currents" in f else np.zeros(0, int),
            coef=(f["currents/coefficients_re"][()] + 1j * f["currents/coefficients_im"][()]) if "currents" in f else None,
            iters=f["convergence/iterations"][()],
            config=json.loads(f["meta"].attrs["config_json"]),
            meta={k: f["meta"].attrs[k] for k in f["meta"].attrs},
        )
        if "convergence/offsets" in f:
            off = f["convergence/offsets"][()]
            res = f["convergence/residuals"][()]
            d["final_res"] = np.array([res[off[i + 1] - 1] if off[i + 1] > off[i] else np.nan for i in range(off.size - 1)])
    return d


def exc_angles(d, e):
    """excitation e = i_angle * Np + i_pol -> (theta, phi, pol name, i_angle, i_pol)."""
    npol = len(d["pols"])
    ia, ip = divmod(int(e), npol)
    return d["theta"][ia], d["phi"][ia], d["pols"][ip], ia, ip


def db(x, floor=1e-30):
    return 10 * np.log10(np.maximum(np.abs(x), floor))


def visible(v, t, theta_deg, phi_deg, pix=0.4e-3, tol=None, sub="s4"):
    """Geometric-optics visibility of triangle centroids from the incidence direction (z-buffer along r_i).
    Returns bool (Nt,): facing the source (n . r_i > 0) AND not hidden behind another part of the body."""
    area, n, c = tri_geom(v, t)
    rh, _, _ = sph(theta_deg, phi_deg)
    # orthonormal screen basis (u, w) perpendicular to rh
    a = np.array([0, 0, 1.0]) if abs(rh[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(rh, a); u /= np.linalg.norm(u); w = np.cross(rh, u)
    L, _ = rule(sub)
    P = np.einsum("qi,nix->nqx", L, v[t]).reshape(-1, 3)
    pu, pw, depth = P @ u, P @ w, P @ rh                     # larger depth = closer to the source
    u0, w0 = pu.min(), pw.min()
    iu = ((pu - u0) / pix).astype(int); iw = ((pw - w0) / pix).astype(int)
    buf = np.full((iu.max() + 2, iw.max() + 2), -np.inf)
    np.maximum.at(buf, (iu, iw), depth)
    cu, cw, cd = c @ u, c @ w, c @ rh
    ju = ((cu - u0) / pix).astype(int); jw = ((cw - w0) / pix).astype(int)
    # neighbourhood max (3x3) guards against pixel aliasing at the centroid
    best = np.full(c.shape[0], -np.inf)
    for du in (-1, 0, 1):
        for dw in (-1, 0, 1):
            best = np.maximum(best, buf[np.clip(ju + du, 0, buf.shape[0] - 1), np.clip(jw + dw, 0, buf.shape[1] - 1)])
    if tol is None:
        tol = 3 * pix + 0.5e-3
    facing = (n @ rh) > 0
    return facing & (cd >= best - tol)


def po_far_field_mono(v, t, k, theta_deg, phi_deg, pol, quad="s3", occlusion=True):
    """PO monostatic far field (F_theta, F_phi) of one incidence: J = 2 n x H_inc on lit (visible) triangles."""
    area, n, c = tri_geom(v, t)
    rh, thv, phv = sph(theta_deg, phi_deg)
    e = thv if pol == "theta" else phv
    ki = -rh
    lit = visible(v, t, theta_deg, phi_deg) if occlusion else ((n @ rh) > 0)
    J0 = 2 * np.cross(n, np.cross(ki, e)[None, :]) / ETA0          # (Nt,3) amplitude (without phase)
    L, W = rule(quad)
    P = v[t[lit]]
    rq = np.einsum("qi,nix->nqx", L, P)
    ph = np.exp(2j * k * (rq @ rh))                                 # incident phase x radiation phase
    I = np.einsum("nq,q->n", ph, W) * area[lit]                     # int exp(2jk r.r) dS per triangle
    Nvec = (J0[lit] * I[:, None]).sum(0)
    s = -1j * k * ETA0 / (4 * np.pi)
    return np.array([s * Nvec @ thv, s * Nvec @ phv]), lit
