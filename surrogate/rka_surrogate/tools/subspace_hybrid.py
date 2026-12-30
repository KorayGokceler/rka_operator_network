"""Hybrid "solve k of M excitations exactly, reconstruct the rest" baselines (docs/research/hybrid-subspace.md).

The monostatic currents of a phi sweep at one frequency live in a low-dimensional space. Given the exact RWG
coefficients of k excitations (uniform in phi, both polarisations), the other M - k are reconstructed by

* interpolation in phi of the PHASE-EXTRACTED envelope I~_n = I_n exp(+j k khat . c_n) (physics.py), with
  `linear`, `cubic` (not-a-knot spline) or `trig` (least-squares Fourier series of period 360 deg);
  `linear-raw` interpolates the raw coefficients (no phase extraction) for reference;
* minimal-residual projection: x_e = B_e c,  c = argmin ||Z B_e c - v_e||_2  over a small basis B_e made of the exact
  solutions (Z x_j = v_j costs nothing), the model prediction for e, PO for e and the phase-shifted envelopes of the
  nearest exact neighbours. Each basis vector that is not an exact solution costs ONE operator application
  (rka_solve `outputs.apply_operator`, dense or MLFMA);
* GMRES(m) from a warm start (model or interpolation) for comparison at equal matvec count.

    # 1) reference solves (all 182 excitations, RHS, dense Z via apply_operator on the identity), per design x freq
    python -m rka_surrogate.tools.subspace_hybrid prepare --shard mini.h5 --designs d000180 d000181 --out refs/ \
        --solver /path/rka_solve
    # 2) study: interpolation / model / projection vs k, singular values, json + markdown tables
    python -m rka_surrogate.tools.subspace_hybrid study --shard mini.h5 --refs refs/ --run anchor_T256_long/s0 \
        --out study.json
    # production (MLFMA): RHS of all excitations (solver.type none + save_rhs), pick + solve the subset, reconstruct
    python -m rka_surrogate.tools.subspace_hybrid select --rhs rhs.h5 --tol 1e-3          # -> excitation list
    python -m rka_surrogate.tools.subspace_hybrid reconstruct --rhs rhs.h5 --exact exact.h5 --out all.h5 \
        [--vectors model_guess.h5 --applied applied.h5]

The far field / sigma of every reconstruction is computed with farfield.py and scored like evaluate.py (co-polar RMS
dB above -80 dBsm); the reference sigma is the far field of the exact coefficients through the same code.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from typing import Callable, Optional, Sequence

import h5py
import numpy as np
import torch

from ..farfield import far_field, sigma_from_far_field
from ..metrics import sigma_metrics
from ..rwg import RWG_KEYS, rwg_geometry, rwg_quadrature

C0 = 299_792_458.0
INTERP_METHODS = ("linear", "cubic", "trig", "linear-raw")


# ------------------------------------------------------------------------------------------------ geometry / phase
def incidence_khat(theta_deg: np.ndarray, phi_deg: np.ndarray) -> np.ndarray:
    """khat_i = -rhat(theta, phi) (the wave comes FROM (theta, phi)), (E, 3)."""
    th, ph = np.deg2rad(np.asarray(theta_deg, float)), np.deg2rad(np.asarray(phi_deg, float))
    return -np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)


def phase_to_envelope(k: float, theta_deg, phi_deg, mid: np.ndarray) -> np.ndarray:
    """(E, N) factor exp(+j k khat_e . c_n): envelope = coefficients * factor (physics.py phase extraction)."""
    return np.exp(1j * k * (incidence_khat(theta_deg, phi_deg) @ np.asarray(mid, float).T))


# ------------------------------------------------------------------------------------------------ exact-set choice
def uniform_indices(n: int, k: int) -> np.ndarray:
    """k indices of 0..n-1 uniformly spread, endpoints included (k >= n -> all)."""
    if k >= n:
        return np.arange(n)
    if k <= 1:
        return np.array([n // 2])
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def exact_excitations(n_phi: int, n_pol: int, k_per_pol: int) -> np.ndarray:
    """Excitation indices e = i_phi * n_pol + i_pol solved exactly: the same uniform phi set for every polarisation."""
    ip = uniform_indices(n_phi, k_per_pol)
    return np.sort((ip[:, None] * n_pol + np.arange(n_pol)[None, :]).ravel())


# ------------------------------------------------------------------------------------------------ interpolation
def _trig_basis(phi_deg: np.ndarray, m: int) -> np.ndarray:
    p = np.deg2rad(np.asarray(phi_deg, float))[:, None]
    cols = [np.ones_like(p)]
    for j in range(1, m + 1):
        cols += [np.cos(j * p), np.sin(j * p)]
    return np.concatenate(cols, axis=1)


def interpolate_rows(phi_known: np.ndarray, rows: np.ndarray, phi_target: np.ndarray, method: str) -> np.ndarray:
    """Interpolate complex rows (K, N) given at phi_known (K,) to phi_target (T,) -> (T, N)."""
    from scipy.interpolate import CubicSpline

    phi_known = np.asarray(phi_known, float)
    phi_target = np.asarray(phi_target, float)
    order = np.argsort(phi_known)
    phi_known, rows = phi_known[order], rows[order]
    K = phi_known.size
    if K == 1:
        return np.repeat(rows, phi_target.size, axis=0)
    if method in ("linear", "linear-raw") or (method == "cubic" and K < 4) or (method == "trig" and K < 3):
        i1 = np.clip(np.searchsorted(phi_known, phi_target), 1, K - 1)
        i0 = i1 - 1
        t = ((phi_target - phi_known[i0]) / (phi_known[i1] - phi_known[i0]))[:, None]
        return (1 - t) * rows[i0] + t * rows[i1]
    if method == "cubic":
        return CubicSpline(phi_known, rows, axis=0, bc_type="not-a-knot")(phi_target)
    if method == "trig":
        m = (K - 1) // 2                                       # 2m+1 <= K unknowns: (least-squares) interpolation
        A = _trig_basis(phi_known, m)
        coef, *_ = np.linalg.lstsq(A, rows, rcond=None)
        return _trig_basis(phi_target, m) @ coef
    raise ValueError(f"unknown interpolation method {method!r}")


def interpolate_coefficients(coef: np.ndarray, exact: np.ndarray, phi_deg: np.ndarray, pol: np.ndarray,
                             phase: Optional[np.ndarray], method: str) -> np.ndarray:
    """Coefficients (E, N) for every excitation from the exact rows coef[exact]: per polarisation, the envelope
    (coef * phase) is interpolated in phi and multiplied back by conj(phase). `phase` (E, N) from phase_to_envelope;
    method 'linear-raw' ignores it. Exact rows are copied."""
    out = np.array(coef, dtype=np.complex128, copy=True)
    use_phase = method != "linear-raw" and phase is not None
    for p in np.unique(pol):
        ex = exact[pol[exact] == p]
        tgt = np.setdiff1d(np.flatnonzero(pol == p), ex)
        if tgt.size == 0 or ex.size == 0:
            continue
        rows = coef[ex] * phase[ex] if use_phase else coef[ex]
        r = interpolate_rows(phi_deg[ex], rows, phi_deg[tgt], method)
        out[tgt] = r * np.conj(phase[tgt]) if use_phase else r
    return out


# ------------------------------------------------------------------------------------------------ low rank
def singular_values(rows: np.ndarray) -> np.ndarray:
    """Normalised singular values (s / s_0) of an (E, N) matrix."""
    s = np.linalg.svd(np.asarray(rows), compute_uv=False)
    return s / max(s[0], 1e-300)


def numerical_rank(sv: np.ndarray, tol: float) -> int:
    return int(np.sum(sv > tol))


def rhs_rank_proxy(vertices, triangles, rwg, freq_hz: float, phi_deg: np.ndarray, theta_deg: float = 90.0,
                   tols=(1e-1, 1e-2, 1e-3), npoints: int = 3) -> dict:
    """Numerical rank, per polarisation, of a cheap proxy of the plane-wave RHS matrix (no MoM fill):
    v_e[n] = sum_q wf_nq . e_pol exp(-j k khat_e . r_q) (the EFIE testing integral f_n . E_inc). It only depends on
    the body in wavelengths and the angle set, so it extrapolates the number of exact solves the projection needs
    (rank of the exact-solution space) to higher kL on the same geometry."""
    from ..rwg import triangle_rule
    v = np.asarray(vertices, float)
    t = np.asarray(triangles, np.int64)
    bary, w = triangle_rule(npoints)
    k = 2 * np.pi * freq_hz / C0
    ln = np.linalg.norm(v[rwg["edge_v1"]] - v[rwg["edge_v0"]], axis=1)
    pts, wf = [], []
    for tk, vk, sg in (("tri_plus", "vert_plus", 1.0), ("tri_minus", "vert_minus", -1.0)):
        r = np.einsum("qi,nix->nqx", bary, v[t[rwg[tk]]])
        pts.append(r)
        wf.append(sg * 0.5 * w[None, :, None] * ln[:, None, None] * (r - v[rwg[vk]][:, None, :]))
    pts, wf = np.concatenate(pts, 1), np.concatenate(wf, 1)                          # (N, 2Q, 3)
    out = {}
    th = np.deg2rad(theta_deg)
    for p in (0, 1):
        ph = np.deg2rad(np.asarray(phi_deg, float))
        if p == 0:
            e = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th) * np.ones_like(ph)], -1)
        else:
            e = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1)
        kh = incidence_khat(np.full(ph.size, theta_deg), phi_deg)
        ph_q = np.exp(-1j * k * np.einsum("ex,nqx->enq", kh, pts))                    # (E, N, 2Q)
        V = np.einsum("enq,nqx,ex->en", ph_q, wf, e)
        sv = singular_values(V)
        out[p] = {f"{tol:g}": numerical_rank(sv, tol) for tol in tols}
    return out


# ------------------------------------------------------------------------------------------------ projection
def min_residual(ZB: np.ndarray, v: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """c = argmin ||ZB c - v||_2 (columns of ZB = Z applied to the basis), SVD-truncated for dependent columns."""
    c, *_ = np.linalg.lstsq(ZB, v, rcond=rcond)
    return c


def gmres(apply: Callable[[np.ndarray], np.ndarray], b: np.ndarray, x0: np.ndarray, m: int) -> np.ndarray:
    """m steps of (unrestarted, unpreconditioned) GMRES from x0: the minimal-residual solution in x0 + K_m(Z, r0).
    Batched: b, x0 (N,) or (T, N) independent systems; apply maps (N, T) -> (N, T) (one gemm per step).
    Costs m + 1 operator applications per system (the +1 is Z x0)."""
    single = b.ndim == 1
    B, X0 = np.atleast_2d(b), np.atleast_2d(x0).astype(np.complex128)
    T, n = B.shape
    R0 = B - apply(X0.T).T
    beta = np.linalg.norm(R0, axis=1)
    if m <= 0 or not np.any(beta > 0):
        return X0[0].copy() if single else X0.copy()
    Q = np.zeros((T, m + 1, n), dtype=np.complex128)
    H = np.zeros((T, m + 1, m), dtype=np.complex128)
    Q[:, 0] = R0 / np.maximum(beta, 1e-300)[:, None]
    for j in range(m):
        W = apply(Q[:, j].T).T                                  # (T, N)
        for _ in range(2):                                     # classical Gram-Schmidt, twice
            h = np.einsum("tin,tn->ti", Q[:, : j + 1].conj(), W)
            H[:, : j + 1, j] += h
            W = W - np.einsum("ti,tin->tn", h, Q[:, : j + 1])
        H[:, j + 1, j] = np.linalg.norm(W, axis=1)
        Q[:, j + 1] = W / np.maximum(H[:, j + 1, j].real, 1e-300)[:, None]
    out = X0.copy()
    for t in range(T):
        if beta[t] == 0:
            continue
        e1 = np.zeros(m + 1, dtype=np.complex128)
        e1[0] = beta[t]
        y, *_ = np.linalg.lstsq(H[t], e1, rcond=1e-12)
        out[t] = X0[t] + y @ Q[t, :m]
    return out[0] if single else out


def qr_exact_excitations(V: np.ndarray, k: int) -> np.ndarray:
    """k excitations chosen by column-pivoted QR of the right-hand sides (E, N): needs only the RHS (no solve), and
    picks the excitations whose RHS best span all others (the set that minimises the projection residual greedily)."""
    from scipy.linalg import qr
    _, _, piv = qr(V.T, mode="economic", pivoting=True)
    return np.sort(piv[: min(k, V.shape[0])])


def projection_reconstruct(Z: np.ndarray, V: np.ndarray, coef_exact: np.ndarray, exact: np.ndarray,
                           extra: Sequence[np.ndarray], targets: np.ndarray,
                           neighbours: Optional[Callable[[int], np.ndarray]] = None,
                           global_basis: Optional[np.ndarray] = None,
                           anchor: Optional[np.ndarray] = None) -> tuple[np.ndarray, int]:
    """Minimal-residual reconstruction of the target excitations.

    Z (N, N) operator (only used for Z @ new basis vectors), V (E, N) right-hand sides, coef_exact (E, N) holding the
    exact rows at `exact`; extra: list of (E, N) per-excitation candidates (model prediction, PO, ...) whose row e is
    added to the basis of target e; neighbours(e) -> (m, N) further per-target vectors (e.g. phase-shifted exact
    envelopes); global_basis (G, N): vectors shared by every target (e.g. the model predictions of ALL excitations;
    Z is applied to them once); anchor (E, N): affine variant x_e = anchor_e + B c (e.g. the model prediction kept
    with weight 1 and only CORRECTED in the basis; one Z application per target). Returns (X (E, N) with exact rows copied and targets reconstructed, number of Z applications).
    With only exact solutions in the basis no Z application is needed: Z x_j = v_j, so the method only expresses v_e
    in span{v_j} (least squares) and takes the same combination of the x_j."""
    X = np.array(coef_exact, dtype=np.complex128, copy=True)
    targets = np.asarray(targets, int)
    Bx = coef_exact[exact].T                                   # (N, k): exact solutions, Z Bx = V[exact]^T
    ZBx = V[exact].T
    n_glob = 0
    if global_basis is not None and len(global_basis):
        G = np.asarray(global_basis, np.complex128)
        Bx, ZBx = np.concatenate([Bx, G.T], axis=1), np.concatenate([ZBx, Z @ G.T], axis=1)
        n_glob = G.shape[0]
    per = []                                                   # per-target new basis vectors (T, m, N)
    for e in targets:
        cols = [c[e][None] for c in extra]
        if neighbours is not None:
            cols.append(np.asarray(neighbours(int(e))).reshape(-1, coef_exact.shape[1]))
        per.append(np.concatenate(cols, axis=0) if cols else np.zeros((0, coef_exact.shape[1]), complex))
    m = max((p.shape[0] for p in per), default=0)
    n_apply = int(sum(p.shape[0] for p in per)) + n_glob
    rhs = V
    if anchor is not None:
        A = np.asarray(anchor, np.complex128)
        rhs = V.copy()
        rhs[targets] = V[targets] - (Z @ A[targets].T).T
        n_apply += targets.size
    if m:
        flat = np.concatenate(per, axis=0)                     # one gemm for all targets
        Zflat = (Z @ flat.T).T
        offs = np.cumsum([0] + [p.shape[0] for p in per])
    for i, e in enumerate(targets):
        if m and per[i].shape[0]:
            Bn, ZBn = per[i].T, Zflat[offs[i]:offs[i + 1]].T
            B, ZB = np.concatenate([Bx, Bn], axis=1), np.concatenate([ZBx, ZBn], axis=1)
        else:
            B, ZB = Bx, ZBx
        base = anchor[e] if anchor is not None else 0.0
        if B.shape[1] == 0:
            X[e] = base
            continue
        X[e] = base + B @ min_residual(ZB, rhs[e])
    return X, n_apply


# ------------------------------------------------------------------------------------------------ far field / metric
def current_rel_l2(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Surface-current error per excitation: ||I_pred - I_true||_2 / ||I_true||_2 over the RWG coefficients, (E,)."""
    return np.linalg.norm(pred - true, axis=-1) / np.maximum(np.linalg.norm(true, axis=-1), 1e-300)


class FarFieldScorer:
    """Monostatic sigma of coefficient sets (farfield.py) and the evaluate.py metric against a reference."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, rwg: dict, freq_hz: float, theta_deg: np.ndarray,
                 phi_deg: np.ndarray, pol: np.ndarray, npoints: int = 6):
        v = torch.as_tensor(np.asarray(vertices, np.float64))[None]
        t = torch.as_tensor(np.asarray(triangles, np.int64))[None]
        r = {key: torch.as_tensor(np.asarray(rwg[key], np.int64))[None] for key in RWG_KEYS}
        self.quad = rwg_quadrature(v, t, r, npoints=npoints, dtype=torch.float64)
        self.k = torch.tensor([2 * np.pi * freq_hz / C0], dtype=torch.float64)
        self.theta = torch.as_tensor(np.deg2rad(theta_deg), dtype=torch.float64)[None]
        self.phi = torch.as_tensor(np.deg2rad(phi_deg), dtype=torch.float64)[None]
        self.theta_deg, self.phi_deg, self.pol = np.asarray(theta_deg), np.asarray(phi_deg), np.asarray(pol)

    @torch.no_grad()
    def sigma(self, coef: np.ndarray) -> np.ndarray:
        c = torch.as_tensor(np.asarray(coef, np.complex128))[None]
        return sigma_from_far_field(far_field(c, self.quad, self.k, self.theta, self.phi))[0].numpy()

    def rms_db(self, sig_pred: np.ndarray, sig_ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        m = np.ones(sig_ref.shape[0], bool) if mask is None else mask
        return sigma_metrics(sig_pred[None], sig_ref[None], m[None], self.theta_deg, self.phi_deg, self.pol)["rms_db"]


def pooled_rms(sig_preds: Sequence[np.ndarray], sig_refs: Sequence[np.ndarray], pols: Sequence[np.ndarray],
               masks: Sequence[np.ndarray], thresh_dbsm: float = -80.0) -> float:
    """RMS dB pooled over several (design, frequency) items (same entries as sigma_metrics)."""
    from ..metrics import dbsm
    sq, n = 0.0, 0
    for sp, sr, p, m in zip(sig_preds, sig_refs, pols, masks):
        dp = np.take_along_axis(dbsm(sp), p[:, None].astype(int), 1)[:, 0]
        dr = np.take_along_axis(dbsm(sr), p[:, None].astype(int), 1)[:, 0]
        ok = m & (dr > thresh_dbsm)
        sq += float(np.sum((dp[ok] - dr[ok]) ** 2))
        n += int(ok.sum())
    return float(np.sqrt(sq / max(n, 1)))


# ------------------------------------------------------------------------------------------------ reference solves
def write_vectors(path: str, rows: np.ndarray, index: Optional[np.ndarray] = None) -> None:
    """Vector file for rka_solve `outputs.apply_operator` / `solver.initial_guess` (one chunk per row)."""
    rows = np.asarray(rows)
    n = rows.shape[1]
    with h5py.File(path, "w") as f:
        f["excitation_index"] = np.arange(rows.shape[0], dtype=np.int32) if index is None else np.asarray(index, np.int32)
        for part, arr in (("coeff_re", rows.real), ("coeff_im", rows.imag)):
            f.create_dataset(part, data=arr.astype(np.float64), chunks=(1, n), compression="gzip", compression_opts=1)


def shard_design(shard: str, design: str):
    """(vertices f64, triangles, rwg dict, freqs, theta, phi axis, pol names, sigma (Nf, E, 2), coeff_exc_index)."""
    with h5py.File(shard, "r") as f:
        g = f["designs"][design]
        topo = g if "triangles" in g else f["topology"]
        tri = np.asarray(topo["triangles"], np.int32)
        rwg = {k: np.asarray(topo[f"rwg/{k}"], np.int32) for k in RWG_KEYS}
        v = np.asarray(g["vertices"], np.float64)
        freqs = np.asarray(f.attrs["frequencies_hz"], float)
        theta = np.asarray(f.attrs["theta_deg"], float)
        phi = np.asarray(f.attrs["phi_deg"], float)
        pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f.attrs["polarizations"]]
        sig = np.asarray(g["sigma_m2"], np.float64)
        sig = sig.reshape(sig.shape[0], -1, 2)
    return v, tri, rwg, freqs, theta, phi, pols, sig


def prepare_reference(shard: str, design: str, freq_index: int, out_dir: str, solver: str, threads: int = 1,
                      apply_identity: bool = True) -> str:
    """Solve all excitations of (design, frequency) with dense MoM + LU and save coefficients, RHS and (optional) the
    dense matrix (Z applied to the identity: /operator/applied row m = Z e_m = column m). Returns the result path."""
    import sys
    v, tri, rwg, freqs, theta, phi, pols, _ = shard_design(shard, design)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{design}_f{freq_index}")
    obj = stem + ".obj"
    with open(obj, "w") as fh:
        np.savetxt(fh, v, fmt="v %.17g %.17g %.17g")
        np.savetxt(fh, tri.astype(np.int64) + 1, fmt="f %d %d %d")
    outputs = {"save_currents": "none", "save_coefficients": True, "save_rwg": True, "save_rhs": True}
    if apply_identity:
        ident = stem + "_identity.h5"
        write_vectors(ident, np.eye(rwg["edge_v0"].size))
        outputs["apply_operator"] = os.path.abspath(ident)
    job = {"mesh": {"file": os.path.abspath(obj), "scale": 1.0}, "frequency_hz": float(freqs[freq_index]),
           "formulation": {"type": "auto"}, "method": "mom", "solver": {"type": "direct"},
           "excitation": {"mode": "monostatic", "theta_deg": float(theta[0]), "phi_deg": [float(x) for x in phi],
                          "polarizations": pols}, "outputs": outputs}
    with open(stem + ".job.json", "w") as fh:
        json.dump(job, fh)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    res = subprocess.run([solver, "--config", stem + ".job.json", "--output", stem + ".h5", "--threads", str(threads)],
                         capture_output=True, text=True, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rka_solve failed ({res.returncode}): {res.stderr[-800:]}")
    with h5py.File(stem + ".h5", "r") as f:
        for key in RWG_KEYS:
            if not np.array_equal(np.asarray(f[f"mesh/rwg/{key}"]), rwg[key]):
                raise RuntimeError(f"RWG ordering of the solve differs from the shard ({key})")
    if apply_identity:
        os.remove(ident)
    print(f"[prepare] {design} f{freq_index}: {stem}.h5", file=sys.stderr)
    return stem + ".h5"


def load_reference(path: str, with_matrix: bool = True) -> dict:
    with h5py.File(path, "r") as f:
        coef = np.asarray(f["currents/coefficients_re"]) + 1j * np.asarray(f["currents/coefficients_im"])
        rhs = np.asarray(f["operator/rhs_re"]) + 1j * np.asarray(f["operator/rhs_im"])
        out = dict(coef=coef, rhs=rhs, freq_hz=float(f["meta"].attrs["frequency_hz"]))
        if with_matrix and "operator/applied_re" in f:
            idx = np.asarray(f["operator/applied_index"])
            n = coef.shape[1]
            Z = np.zeros((n, n), dtype=np.complex128)          # row m of the file = Z e_{idx[m]} = column idx[m]
            Z.real[:, idx] = np.asarray(f["operator/applied_re"]).T
            Z.imag[:, idx] = np.asarray(f["operator/applied_im"]).T
            out["Z"] = Z
    return out


# ------------------------------------------------------------------------------------------------ model / PO
def model_coefficients(run: str, vertices, triangles, rwg, freq_hz, theta, phi, pol) -> np.ndarray:
    from ..export_guess import _batch_for
    from ..inference import load_model
    model, cfg = load_model(run, "cpu")
    batch = _batch_for(None, dict(cfg["data"]), vertices, triangles, rwg, freq_hz, theta, phi, pol)
    with torch.no_grad():
        return model.predict_coefficients(batch)[0].numpy().astype(np.complex128)


def po_coefficients(vertices, triangles, rwg, freq_hz, theta, phi, pol) -> np.ndarray:
    """Galerkin projection of the PO current onto the RWG space for every excitation (E, N)."""
    from ..physics import po_coefficients_galerkin
    k = 2 * np.pi * freq_hz / C0
    return np.stack([po_coefficients_galerkin(vertices, triangles, rwg, k, float(t), float(p), int(q))
                     for t, p, q in zip(theta, phi, pol)])


# ------------------------------------------------------------------------------------------------ the study
def study_item(ref: dict, geo: dict, k_list: Sequence[int], model: Optional[np.ndarray] = None,
               po: Optional[np.ndarray] = None, gmres_steps: Sequence[int] = (2, 6), n_neigh: int = 1,
               log: Callable[[str], None] = print) -> dict:
    """All methods on one (design, frequency). geo: vertices, triangles, rwg, theta, phi (per excitation), pol.
    Returns per-k sigma arrays and counts (pooled later) + singular values + coefficient errors."""
    coef, V, Z = ref["coef"], ref["rhs"], ref.get("Z")
    E, N = coef.shape
    theta, phi, pol = geo["theta"], geo["phi"], geo["pol"]
    k = 2 * np.pi * ref["freq_hz"] / C0
    g = rwg_geometry(geo["vertices"], geo["triangles"], geo["rwg"])
    phase = phase_to_envelope(k, theta, phi, g["mid"])
    sc = FarFieldScorer(geo["vertices"], geo["triangles"], geo["rwg"], ref["freq_hz"], theta, phi, pol)
    sig_ref = sc.sigma(coef)
    n_pol = int(pol.max()) + 1
    n_phi = E // n_pol
    item = dict(freq_hz=ref["freq_hz"], kL=float(k * np.ptp(geo["vertices"], axis=0).max()), sig_ref=sig_ref, pol=pol,
                methods={}, sv={}, rel_coef_err={}, stored=geo.get("stored"))
    if Z is not None:
        item["max_rel_residual_exact"] = float(np.max(np.linalg.norm(coef @ Z.T - V, axis=1) / np.linalg.norm(V, axis=1)))
    env = coef * phase
    for p in range(n_pol):
        item["sv"][f"coef_pol{p}"] = singular_values(coef[pol == p])
        item["sv"][f"env_pol{p}"] = singular_values(env[pol == p])
        item["sv"][f"rhs_pol{p}"] = singular_values(V[pol == p])
    item["sv"]["coef_both"] = singular_values(coef)
    item["sv"]["rhs_both"] = singular_values(V)

    def record(name, kp, X, exact, n_apply=0):
        tgt = np.setdiff1d(np.arange(E), exact)
        s = sc.sigma(X) if tgt.size else sig_ref
        if tgt.size:
            s[exact] = sig_ref[exact]
        item["methods"].setdefault(name, {})[kp] = dict(sigma=s, exact=exact, n_apply=n_apply,
                                                        cur_err=current_rel_l2(X, coef))

    for kp in k_list:
        exact = exact_excitations(n_phi, n_pol, kp)
        tgt = np.setdiff1d(np.arange(E), exact)
        t0 = time.perf_counter()
        for m in INTERP_METHODS:
            record(f"interp-{m}", kp, interpolate_coefficients(coef, exact, phi, pol, phase, m), exact)
        Xi = interpolate_coefficients(coef, exact, phi, pol, phase, "cubic")
        if model is not None:
            Xm = model.copy()
            Xm[exact] = coef[exact]
            record("model", kp, Xm, exact)
        if Z is not None:
            Xp, na = projection_reconstruct(Z, V, coef, exact, [], tgt)
            record("proj-exact", kp, Xp, exact, na)
            exq = qr_exact_excitations(V, exact.size)          # same count, chosen from the RHS (no solve needed)
            tq = np.setdiff1d(np.arange(E), exq)
            Xp, na = projection_reconstruct(Z, V, coef, exq, [], tq)
            record("proj-exactQR", kp, Xp, exq, na)
            Xp, na = projection_reconstruct(Z, V, coef, exact, [Xi], tgt)
            record("proj-exact+interp", kp, Xp, exact, na)
            if po is not None:                                 # non-learned reduced basis: PO of every target
                Xp, na = projection_reconstruct(Z, V, coef, exact, [], tgt, global_basis=po[tgt])
                record("proj-exact+poall", kp, Xp, exact, na)

            def nbrs(e, exact=exact):
                """phase-shifted envelopes of the n_neigh nearest exact angles on each side, both polarisations."""
                ia = e // n_pol
                ex_phi = np.unique(exact // n_pol)
                lo = ex_phi[ex_phi < ia][-n_neigh:]
                hi = ex_phi[ex_phi > ia][:n_neigh]
                sel = np.concatenate([lo, hi])
                rows = []
                for a in sel:
                    for q in range(n_pol):
                        j = a * n_pol + q
                        rows.append(env[j] * np.conj(phase[e]))
                return np.array(rows).reshape(-1, N)
            Xp, na = projection_reconstruct(Z, V, coef, exact, [], tgt, nbrs)
            record("proj-exact+shifted", kp, Xp, exact, na)
            if model is not None:
                Xp, na = projection_reconstruct(Z, V, coef, exact, [model], tgt)
                record("proj-exact+model", kp, Xp, exact, na)
                Xp, na = projection_reconstruct(Z, V, coef, exq, [model], tq)
                record("proj-exactQR+model", kp, Xp, exq, na)
                Xp, na = projection_reconstruct(Z, V, coef, exact, [], tgt, global_basis=model[tgt])
                record("proj-exact+modelall", kp, Xp, exact, na)
                Xp, na = projection_reconstruct(Z, V, coef, exact, [], tgt, anchor=model)
                record("model+exact-correction", kp, Xp, exact, na)
                cands = [model] + ([po] if po is not None else [])
                Xp, na = projection_reconstruct(Z, V, coef, exact, cands, tgt)
                record("proj-exact+model+po", kp, Xp, exact, na)
                Xp, na = projection_reconstruct(Z, V, coef, exact, cands, tgt, nbrs)
                record("proj-exact+model+po+shifted", kp, Xp, exact, na)
                for m in gmres_steps:
                    Xg = model.copy()
                    Xg[exact] = coef[exact]
                    Xg[tgt] = gmres(lambda x: Z @ x, V[tgt], model[tgt], m)
                    record(f"gmres{m}-from-model", kp, Xg, exact, (m + 1) * tgt.size)
            for m in gmres_steps:
                Xg = Xi.copy()
                Xg[tgt] = gmres(lambda x: Z @ x, V[tgt], Xi[tgt], m)
                record(f"gmres{m}-from-interp", kp, Xg, exact, (m + 1) * tgt.size)
        log(f"  k/pol={kp:3d} ({exact.size}/{E} exact)  {time.perf_counter() - t0:.1f}s")
    if model is not None:
        record("model", 0, model, np.array([], int))
        item["rel_coef_err"]["model"] = float(np.mean(current_rel_l2(model, coef)))
        if Z is not None:
            Xp, na = projection_reconstruct(Z, V, coef, np.array([], int), [model] + ([po] if po is not None else []),
                                            np.arange(E))
            record("proj-model+po", 0, Xp, np.array([], int), na)
            Xp, na = projection_reconstruct(Z, V, coef, np.array([], int), [], np.arange(E), global_basis=model)
            record("proj-modelall", 0, Xp, np.array([], int), na)
            for m in gmres_steps:
                Xg = gmres(lambda x: Z @ x, V, model, m)
                record(f"gmres{m}-from-model", 0, Xg, np.array([], int), (m + 1) * E)
    if po is not None:
        record("po", 0, po, np.array([], int))
        if Z is not None:
            Xp, na = projection_reconstruct(Z, V, coef, np.array([], int), [], np.arange(E), global_basis=po)
            record("proj-poall", 0, Xp, np.array([], int), na)
        item["rel_coef_err"]["po"] = float(np.mean(current_rel_l2(po, coef)))
    return item


def summarize(items: Sequence[dict]) -> dict:
    """Pool over items, per method and k. PRIMARY: surface-current error (per-excitation relative L2 of the RWG
    coefficients) mean / median in % over the reconstructed excitations (cur_mean_all_pct: mean over all excitations,
    exact ones counting 0; cur_mean_stored_pct: mean over the reconstructed excitations among the shard's stored-coefficient
    ones, the set the model is scored on elsewhere). SECONDARY: sigma RMS dB over all excitations and over the reconstructed ones."""
    out = {}
    names = sorted({m for it in items for m in it["methods"]})
    for name in names:
        ks = sorted({kp for it in items for kp in it["methods"].get(name, {})})
        rows = []
        for kp in ks:
            sp, sr, pl, mk_all, mk_tgt, frac, na, cur_t, cur_a, cur_s = [], [], [], [], [], [], [], [], [], []
            for it in items:
                r = it["methods"].get(name, {}).get(kp)
                if r is None:
                    continue
                E = r["sigma"].shape[0]
                tgt = np.ones(E, bool)
                tgt[r["exact"]] = False
                sp.append(r["sigma"]); sr.append(it["sig_ref"]); pl.append(it["pol"])
                mk_all.append(np.ones(E, bool)); mk_tgt.append(tgt)
                frac.append(r["exact"].size / E); na.append(r["n_apply"] / E)
                cur_t.append(r["cur_err"][tgt]); cur_a.append(r["cur_err"])
                if it.get("stored") is not None:
                    st = np.zeros(E, bool)
                    st[it["stored"]] = True
                    cur_s.append(r["cur_err"][st & tgt])
            ct, ca = np.concatenate(cur_t), np.concatenate(cur_a)
            rows.append(dict(k_per_pol=kp, exact_fraction=float(np.mean(frac)), applies_per_exc=float(np.mean(na)),
                             cur_mean_pct=100 * float(ct.mean()) if ct.size else 0.0,
                             cur_median_pct=100 * float(np.median(ct)) if ct.size else 0.0,
                             cur_mean_all_pct=100 * float(ca.mean()),
                             cur_mean_stored_pct=100 * float(np.concatenate(cur_s).mean()) if cur_s and
                             np.concatenate(cur_s).size else float("nan"),
                             rms_db_all=pooled_rms(sp, sr, pl, mk_all), rms_db_reconstructed=pooled_rms(sp, sr, pl, mk_tgt),
                             n_items=len(sp)))
        out[name] = rows
    return out


def rank_table(items: Sequence[dict], tols=(1e-1, 1e-2, 1e-3)) -> list[dict]:
    rows = []
    for it in items:
        r = dict(design=it.get("design"), freq_hz=it["freq_hz"], kL=it["kL"])
        for key, sv in it["sv"].items():
            for t in tols:
                r[f"{key}@{t:g}"] = numerical_rank(sv, t)
        rows.append(r)
    return rows


def _markdown(summary: dict, ranks: list[dict]) -> str:
    lines = ["| method | k/pol | exact frac | Z-applies/exc | current err mean % (rec.) | median % (rec.) | mean % (rec., stored set) "
             "| mean % (all) | rms dB (all) | rms dB (rec.) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in summary.items():
        for r in rows:
            lines.append(f"| {name} | {r['k_per_pol']} | {r['exact_fraction']:.3f} | {r['applies_per_exc']:.2f} | "
                         f"{r['cur_mean_pct']:.2f} | {r['cur_median_pct']:.2f} | {r['cur_mean_stored_pct']:.2f} | "
                         f"{r['cur_mean_all_pct']:.2f} | "
                         f"{r['rms_db_all']:.3f} | {r['rms_db_reconstructed']:.3f} |")
    lines += ["", "| design | f GHz | kL | " + " | ".join(k for k in ranks[0] if "@" in k) + " |",
              "|---|---|---|" + "---|" * sum("@" in k for k in ranks[0])]
    for r in ranks:
        lines.append(f"| {r['design']} | {r['freq_hz'] / 1e9:.2f} | {r['kL']:.1f} | "
                     + " | ".join(str(v) for k, v in r.items() if "@" in k) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ production workflow
def _result_excitations(f: h5py.File) -> list[tuple[float, float, int]]:
    """(theta, phi, pol) of every excitation of an rka_solve result (e = i_angle * n_pol + i_pol)."""
    pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f["excitations/polarizations"][()]]
    th, ph = np.asarray(f["excitations/theta_deg"]), np.asarray(f["excitations/phi_deg"])
    return [(round(float(t), 6), round(float(p), 6), 0 if q == "theta" else 1) for t, p in zip(th, ph) for q in pols]


def select_exact(rhs_result: str, count: Optional[int] = None, tol: Optional[float] = None) -> list[int]:
    """Excitations of an RHS-only job (`save_rhs`, `solver.type none`) to solve exactly: pivoted QR of the RHS,
    `count` of them, or as many as the numerical rank at relative tolerance `tol`."""
    with h5py.File(rhs_result, "r") as f:
        V = np.asarray(f["operator/rhs_re"]) + 1j * np.asarray(f["operator/rhs_im"])
    if count is None:
        count = numerical_rank(singular_values(V), tol if tol is not None else 1e-3)
    return [int(e) for e in qr_exact_excitations(V, count)]


def reconstruct(rhs_result: str, exact_results: Sequence[str], out: str, applied: Optional[str] = None,
                vectors: Optional[str] = None) -> dict:
    """Coefficients of EVERY excitation of an RHS-only job from the exact solves of a subset (rka_solve results with
    save_coefficients + save_rwg on the same mesh): x_e = argmin over span{x_j (exact), y_e (optional vectors, e.g.
    model predictions, with their Z images from an apply_operator job)} of ||Z x - v_e||. Writes coefficients and
    the monostatic sigma (farfield.py) of all excitations; returns a summary."""
    with h5py.File(rhs_result, "r") as f:
        V = np.asarray(f["operator/rhs_re"]) + 1j * np.asarray(f["operator/rhs_im"])
        exc = _result_excitations(f)
        freq = float(f["meta"].attrs["frequency_hz"])
    lut = {x: i for i, x in enumerate(exc)}
    E, N = V.shape
    X = np.zeros((E, N), np.complex128)
    have = np.zeros(E, bool)
    geo = None
    for path in exact_results:
        with h5py.File(path, "r") as f:
            ex = _result_excitations(f)
            idx = np.asarray(f["currents/coefficient_excitation_index"])
            C = np.asarray(f["currents/coefficients_re"]) + 1j * np.asarray(f["currents/coefficients_im"])
            if geo is None and "mesh/rwg/edge_v0" in f:
                geo = (np.asarray(f["mesh/vertices"], np.float64), np.asarray(f["mesh/triangles"], np.int32),
                       {k: np.asarray(f[f"mesh/rwg/{k}"], np.int32) for k in RWG_KEYS})
        for row, e_local in enumerate(idx):
            e = lut[ex[int(e_local)]]
            X[e], have[e] = C[row], True
    exact = np.flatnonzero(have)
    tgt = np.flatnonzero(~have)
    extra, Zextra = None, None
    if vectors and applied:
        with h5py.File(vectors, "r") as f:
            lab = np.asarray(f["excitation_index"])
            Y = np.asarray(f["coeff_re"]) + 1j * np.asarray(f["coeff_im"])
        with h5py.File(applied, "r") as f:
            alab = np.asarray(f["operator/applied_index"])
            ZY = np.asarray(f["operator/applied_re"]) + 1j * np.asarray(f["operator/applied_im"])
        pos = {int(l): i for i, l in enumerate(alab)}
        extra = {int(l): (Y[i], ZY[pos[int(l)]]) for i, l in enumerate(lab) if int(l) in pos}
    Bx, ZBx = X[exact].T, V[exact].T
    res = np.zeros(E)
    for e in tgt:
        B, ZB = Bx, ZBx
        if extra is not None and int(e) in extra:
            y, zy = extra[int(e)]
            B, ZB = np.concatenate([Bx, y[:, None]], 1), np.concatenate([ZBx, zy[:, None]], 1)
        c = min_residual(ZB, V[e])
        X[e] = B @ c
        res[e] = np.linalg.norm(ZB @ c - V[e]) / np.linalg.norm(V[e])
    summary = dict(n_excitations=E, n_exact=int(exact.size), max_rel_residual=float(res.max()),
                   mean_rel_residual=float(res[tgt].mean()) if tgt.size else 0.0)
    with h5py.File(out, "w") as f:
        f["coeff_re"], f["coeff_im"] = X.real, X.imag
        f["exact"] = have.astype(np.uint8)
        f["rel_residual"] = res
        if geo is not None:
            th = np.array([x[0] for x in exc]); ph = np.array([x[1] for x in exc]); pl = np.array([x[2] for x in exc])
            f["sigma_m2"] = FarFieldScorer(*geo, freq, th, ph, pl).sigma(X)
        f.attrs["summary"] = json.dumps(summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="reference solves with rka_solve (coefficients, RHS, dense Z)")
    pp.add_argument("--shard", required=True)
    pp.add_argument("--designs", nargs="+", required=True)
    pp.add_argument("--freq-indices", nargs="*", type=int, default=None)
    pp.add_argument("--out", required=True)
    pp.add_argument("--solver", required=True)
    pp.add_argument("--threads", type=int, default=1)
    pp.add_argument("--no-matrix", action="store_true")
    sp = sub.add_parser("study", help="interpolation / model / projection vs number of exact excitations")
    sp.add_argument("--shard", required=True)
    sp.add_argument("--refs", required=True)
    sp.add_argument("--designs", nargs="*", default=None, help="default: every <design>_f<i>.h5 in --refs")
    sp.add_argument("--run", default=None, help="trained model (run dir / checkpoint) for the model-based variants")
    sp.add_argument("--k", nargs="*", type=int, default=[2, 3, 4, 6, 8, 12, 16, 23, 31, 46])
    sp.add_argument("--gmres-steps", nargs="*", type=int, default=[2, 6])
    sp.add_argument("--no-po", action="store_true")
    sp.add_argument("--out", required=True)
    sl = sub.add_parser("select", help="excitations to solve exactly (pivoted QR of the RHS of a save_rhs job)")
    sl.add_argument("--rhs", required=True)
    sl.add_argument("--count", type=int, default=None)
    sl.add_argument("--tol", type=float, default=1e-3)
    rc = sub.add_parser("reconstruct", help="all excitations from exact solves of a subset (+ optional model vectors)")
    rc.add_argument("--rhs", required=True, help="result of a save_rhs (solver none) job over all excitations")
    rc.add_argument("--exact", nargs="+", required=True, help="results with coefficients of the exactly solved subset")
    rc.add_argument("--vectors", default=None, help="model predictions (initial_guess layout, labels = rhs job index)")
    rc.add_argument("--applied", default=None, help="result of an apply_operator job on --vectors")
    rc.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        print(json.dumps(select_exact(a.rhs, a.count, a.tol)))
        return
    if a.cmd == "reconstruct":
        print(json.dumps(reconstruct(a.rhs, a.exact, a.out, a.applied, a.vectors)))
        return
    torch.set_num_threads(1)
    if a.cmd == "prepare":
        with h5py.File(a.shard, "r") as f:
            nf = len(f.attrs["frequencies_hz"])
        for d in a.designs:
            for fi in (a.freq_indices if a.freq_indices is not None else range(nf)):
                prepare_reference(a.shard, d, fi, a.out, a.solver, a.threads, apply_identity=not a.no_matrix)
        return
    files = sorted(fn for fn in os.listdir(a.refs) if fn.endswith(".h5") and "_f" in fn and "identity" not in fn)
    if a.designs:
        files = [fn for fn in files if fn.rsplit("_f", 1)[0] in a.designs]
    items = []
    for fn in files:
        design, fi = fn[:-3].rsplit("_f", 1)
        t0 = time.perf_counter()
        v, tri, rwg, freqs, theta_ax, phi_ax, pols, sig_shard = shard_design(a.shard, design)
        n_pol = len(pols)
        theta = np.repeat(theta_ax, n_pol)
        phi = np.repeat(phi_ax, n_pol)
        pol = np.tile(np.arange(n_pol), phi_ax.size)
        ref = load_reference(os.path.join(a.refs, fn))
        with h5py.File(a.shard, "r") as f:
            stored = np.asarray(f["designs"][design]["coeff_exc_index"], np.int64)
        geo = dict(vertices=v, triangles=tri, rwg=rwg, theta=theta, phi=phi, pol=pol, stored=stored)
        model = model_coefficients(a.run, v, tri, rwg, ref["freq_hz"], theta, phi, pol) if a.run else None
        po = None if a.no_po else po_coefficients(v, tri, rwg, ref["freq_hz"], theta, phi, pol)
        print(f"[study] {design} f{fi}: setup {time.perf_counter() - t0:.1f}s", flush=True)
        it = study_item(ref, geo, a.k, model, po, a.gmres_steps)
        it["design"] = design
        sc_ok = np.isfinite(sig_shard[int(fi)]).all(1)
        it["solver_vs_python_sigma_rms_db"] = pooled_rms([it["sig_ref"]], [sig_shard[int(fi)]], [pol], [sc_ok])
        items.append(it)
        del ref
        import pickle                                          # per-item results survive an interrupted run
        with open(os.path.splitext(a.out)[0] + ".items.pkl", "wb") as fh:
            pickle.dump([{k: v for k, v in x.items()} for x in items], fh)
    summ = summarize(items)
    ranks = rank_table(items)
    per_freq = {f"{fz / 1e9:g}GHz": summarize([it for it in items if it["freq_hz"] == fz])
                for fz in sorted({it["freq_hz"] for it in items})}
    res = dict(summary=summ, summary_per_freq=per_freq, ranks=ranks,
               items=[dict(design=it["design"], freq_hz=it["freq_hz"], kL=it["kL"], rel_coef_err=it["rel_coef_err"],
                           max_rel_residual_exact=it.get("max_rel_residual_exact"),
                           solver_vs_python_sigma_rms_db=it["solver_vs_python_sigma_rms_db"],
                           sv={k: v[:120].tolist() for k, v in it["sv"].items()}) for it in items])
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    md = _markdown(summ, ranks)
    with open(os.path.splitext(a.out)[0] + ".md", "w") as fh:
        fh.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
