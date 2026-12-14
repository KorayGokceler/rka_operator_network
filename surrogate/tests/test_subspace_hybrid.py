"""Hybrid exact + reconstructed excitations (tools/subspace_hybrid.py): interpolation, projection, GMRES, metric and
the rka_solve operator outputs (save_rhs / apply_operator)."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from rka_surrogate.tools import subspace_hybrid as sh


def test_exact_set_and_interpolation():
    assert list(sh.uniform_indices(91, 4)) == [0, 30, 60, 90]
    assert list(sh.uniform_indices(5, 9)) == [0, 1, 2, 3, 4]
    ex = sh.exact_excitations(91, 2, 4)
    assert list(ex) == [0, 1, 60, 61, 120, 121, 180, 181]
    rng = np.random.default_rng(0)
    E, N = 2 * 19, 7
    phi = np.repeat(np.arange(19) * 10.0, 2)
    pol = np.tile([0, 1], 19)
    mid = rng.standard_normal((N, 3)) * 0.1
    phase = sh.phase_to_envelope(30.0, np.full(E, 90.0), phi, mid)
    a, b, c = rng.standard_normal((3, N)) + 1j * rng.standard_normal((3, N))
    p = np.deg2rad(phi)[:, None]
    env_lin = a + b * phi[:, None] / 180.0                     # linear in phi  -> linear / cubic exact
    env_trig = a + b * np.cos(p) + c * np.sin(p)               # first harmonic -> trig exact
    for env, methods in ((env_lin, ("linear", "cubic")), (env_trig, ("trig",))):
        coef = env * np.conj(phase)                            # oscillating coefficients, smooth envelope
        exact = sh.exact_excitations(19, 2, 5)
        for m in methods:
            X = sh.interpolate_coefficients(coef, exact, phi, pol, phase, m)
            assert np.abs(X - coef).max() < 1e-10 * np.abs(coef).max(), m
        raw = sh.interpolate_coefficients(coef, exact, phi, pol, phase, "linear-raw")
        assert np.abs(raw - coef).max() > 1e-3                 # without phase extraction it is not exact
    err = sh.current_rel_l2(coef + 0.1 * coef, coef)
    np.testing.assert_allclose(err, 0.1)


def test_projection_and_gmres():
    rng = np.random.default_rng(1)
    N, E = 40, 10
    Z = np.eye(N) * 3 + 0.3 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(N)
    U = rng.standard_normal((N, 3)) + 1j * rng.standard_normal((N, 3))      # solutions in a 3-dim subspace
    X = (U @ (rng.standard_normal((3, E)) + 1j * rng.standard_normal((3, E)))).T
    V = X @ Z.T
    exact = np.array([0, 4, 9])
    tgt = np.setdiff1d(np.arange(E), exact)
    Xp, n_apply = sh.projection_reconstruct(Z, V, X, exact, [], tgt)
    assert n_apply == 0
    assert sh.current_rel_l2(Xp, X).max() < 1e-8               # exact solutions span the solution space
    noisy = X + 0.2 * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    Xp1, n1 = sh.projection_reconstruct(Z, V, X, exact[:1], [noisy], tgt)
    assert n1 == tgt.size
    assert np.mean(sh.current_rel_l2(Xp1[tgt], X[tgt])) < np.mean(sh.current_rel_l2(noisy[tgt], X[tgt]))
    x0 = noisy[1]
    errs = [np.linalg.norm(sh.gmres(lambda v: Z @ v, V[1], x0, m) - X[1]) for m in (0, 2, 8, N)]
    assert errs[1] < errs[0] and errs[2] < errs[1] and errs[3] < 1e-8 * np.linalg.norm(X[1])


def test_operator_outputs_and_study(solve, tmp_path):
    """rka_solve writes RHS and Z x (apply_operator); the study runs end to end on a small icosphere sweep."""
    from rka_surrogate.rwg import build_rwg_topology
    from rka_surrogate.tools.meshgen import icosphere

    v, t = icosphere(0.05, 2)
    n = build_rwg_topology(np.asarray(t, np.int32))["edge_v0"].size
    ident = tmp_path / "ident.h5"
    sh.write_vectors(str(ident), np.eye(n))
    phi = list(np.arange(0.0, 181.0, 10.0))
    cfg = {"frequency_hz": 1.5e9, "method": "mom", "solver": {"type": "direct"},
           "excitation": {"mode": "monostatic", "theta_deg": 90.0, "phi_deg": phi, "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True, "save_rhs": True,
                       "apply_operator": str(ident)}}
    out = solve(v, t, cfg)
    with h5py.File(out, "r") as f:
        if "operator" not in f:
            pytest.skip("rka_solve without outputs.apply_operator / save_rhs")
        tri = np.asarray(f["mesh/triangles"], np.int32)
        rwg = {k: np.asarray(f[f"mesh/rwg/{k}"], np.int32) for k in sh.RWG_KEYS}
        verts = np.asarray(f["mesh/vertices"], np.float64)
    ref = sh.load_reference(str(out))
    assert ref["Z"].shape == (n, n)
    res = np.linalg.norm(ref["coef"] @ ref["Z"].T - ref["rhs"], axis=1) / np.linalg.norm(ref["rhs"], axis=1)
    assert res.max() < 1e-8
    E = len(phi) * 2
    geo = dict(vertices=verts, triangles=tri, rwg=rwg, theta=np.full(E, 90.0), phi=np.repeat(phi, 2),
               pol=np.tile([0, 1], len(phi)), stored=np.arange(0, E, 4))
    model = ref["coef"] * 1.1                                   # stand-in "model": 10 % current error
    it = sh.study_item(ref, geo, [3], model=model, po=None, gmres_steps=(2,), log=lambda s: None)
    it["design"] = "sphere"
    summ = sh.summarize([it])
    assert summ["model"][0]["k_per_pol"] == 0 and abs(summ["model"][0]["cur_mean_pct"] - 10.0) < 1e-6
    # a uniform scaling error is removed exactly by the minimal-residual projection onto span{model}
    assert summ["proj-exact+model"][0]["cur_mean_pct"] < 1e-4
    assert summ["interp-cubic"][0]["exact_fraction"] == pytest.approx(6 / E)
    assert sh.rank_table([it])[0]["coef_pol0@0.01"] >= 1
    # production path: choose the subset from the RHS, solve only it, reconstruct every excitation
    sel = sh.select_exact(str(out), tol=1e-4)
    assert 0 < len(sel) < E
    angles = sorted({phi[e // 2] for e in sel})
    sub = solve(v, t, {**cfg, "excitation": {**cfg["excitation"], "phi_deg": angles},
                       "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True}})
    summ = sh.reconstruct(str(out), [str(sub)], str(tmp_path / "all.h5"))
    assert summ["n_exact"] == 2 * len(angles) and summ["max_rel_residual"] < 1e-3
    with h5py.File(tmp_path / "all.h5", "r") as f:
        X = np.asarray(f["coeff_re"]) + 1j * np.asarray(f["coeff_im"])
        assert f["sigma_m2"].shape == (E, 2)
    assert sh.current_rel_l2(X, ref["coef"]).max() < 1e-2


def test_affine_correction_keeps_anchor():
    rng = np.random.default_rng(2)
    N, E = 30, 6
    Z = np.eye(N) * 2 + 0.2 * rng.standard_normal((N, N))
    X = rng.standard_normal((E, N)) + 1j * rng.standard_normal((E, N))
    V = X @ Z.T
    exact, tgt = np.array([0]), np.arange(1, E)
    Xa, n = sh.projection_reconstruct(Z, V, X, exact, [], tgt, anchor=X)          # perfect anchor -> unchanged
    assert n == tgt.size and sh.current_rel_l2(Xa, X).max() < 1e-10
    Xa, _ = sh.projection_reconstruct(Z, V, X, exact, [], tgt, anchor=np.zeros_like(X))
    Xp, _ = sh.projection_reconstruct(Z, V, X, exact, [], tgt)
    np.testing.assert_allclose(Xa, Xp, atol=1e-10)                                 # zero anchor = plain projection
