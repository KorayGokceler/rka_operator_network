"""Frequency-hybrid helpers: interpolation weights / phasor interpolation, envelope round trip, residual base,
MLFMA cost plans, the variant study on a synthetic design series, rka-result series loading."""
from __future__ import annotations

import numpy as np
import pytest

from rka_surrogate import freqhybrid as fh
from rka_surrogate.constants import wavenumber
from rka_surrogate.rwg import build_rwg_topology
from rka_surrogate.tools.meshgen import icosphere


def test_interp_weights_bracket_extrapolate_nearest():
    fk = [3.0, 2.0, 2.5]
    w = dict(fh.interp_weights(fk, 2.25))
    assert set(w) == {1, 2} and w[1] == pytest.approx(0.5) and w[2] == pytest.approx(0.5)
    w = dict(fh.interp_weights(fk, 3.5))                     # linear extrapolation from the two highest
    assert set(w) == {2, 0} and w[0] == pytest.approx(2.0) and w[2] == pytest.approx(-1.0)
    assert fh.interp_weights(fk, 2.2, "nearest") == [(1, 1.0)]
    assert fh.interp_weights([5.0], 1.0) == [(0, 1.0)]


def test_polar_interpolation_keeps_rotating_phasor():
    a = np.array([2.0 + 1.0j, -0.5j])
    v0, v1 = a * np.exp(1j * 0.0), a * np.exp(1j * 2.0)       # rotation by 2 rad between the two frequencies
    mid_true = a * np.exp(1j * 1.0)
    pol = fh.interp_complex([v0, v1], [1.0, 2.0], 1.5, polar=True)
    lin = fh.interp_complex([v0, v1], [1.0, 2.0], 1.5)
    np.testing.assert_allclose(pol, mid_true, rtol=1e-12)
    np.testing.assert_allclose(np.abs(lin), np.abs(a) * np.cos(1.0), rtol=1e-12)


def test_envelope_round_trip_and_incident_phase_removed():
    rng = np.random.default_rng(0)
    mid = rng.normal(size=(7, 3))
    khat = fh.incidence_khat([90.0, 60.0], [0.0, 30.0])
    np.testing.assert_allclose(np.linalg.norm(khat, axis=-1), 1.0)
    A = rng.normal(size=(2, 7)) + 1j * rng.normal(size=(2, 7))
    for f in (2e9, 3e9):                                      # coefficient = frequency-free amplitude x incident phase
        k = wavenumber(f)
        coef = fh.with_phase(A, k, khat, mid)
        np.testing.assert_allclose(fh.envelope(coef, k, khat, mid), A, atol=1e-12)


def test_model_corrected_residual_base():
    m0, m1, mt = (np.full(3, x, dtype=complex) for x in (1.0, 2.0, 1.5))
    t0, t1 = m0 + 0.3j, m1 + 0.5j                             # residual 0.3j -> 0.5j, linear in f
    r = fh.model_corrected([t0, t1], [m0, m1], mt, [2.0, 3.0], 2.5)
    np.testing.assert_allclose(r, mt + 0.4j)
    rdb = fh.model_corrected([np.array([1.0]), np.array([3.0])], [np.array([0.0]), np.array([0.0])], np.array([10.0]),
                             [2.0, 3.0], 2.5, mode="nearest")
    assert rdb[0] == pytest.approx(11.0)                      # nearest residual (2.5 is equidistant -> first)


def test_mlfma_cost_plans():
    f = np.array([10.0 + 0.625 * i for i in range(9)]) * 1e9
    c = fh.mlfma_seconds_per_frequency(f)
    m = fh.MLFMA_MEASURED
    assert c[0] == pytest.approx(m[10e9]["setup_s"] + 362 * m[10e9]["s_per_exc"])
    assert c[-1] == pytest.approx(m[15e9]["setup_s"] + 362 * m[15e9]["s_per_exc"])
    assert np.all(np.diff(c) < 0)                             # fixed mesh: the LOW frequencies are the expensive ones
    full = fh.plan_cost(f, range(9))
    assert full["fraction"] == pytest.approx(1.0)
    lo, hi = fh.plan_cost(f, [0, 1, 2]), fh.plan_cost(f, [6, 7, 8])
    assert lo["fraction"] > hi["fraction"]
    hyp = fh.mlfma_seconds_per_frequency(f, exponent=2.0)     # the 'cost grows with f' assumption reverses it
    assert np.all(np.diff(hyp) > 0)


def _synthetic_series(freqs):
    """Icosphere design whose envelope is frequency independent (coefficients = A_n exp(-jk khat.c_n))."""
    v, t = icosphere(0.05, 1)
    rwg = {k: np.asarray(x, dtype=np.int64) for k, x in build_rwg_topology(t).items()}
    phi = np.array([0.0, 60.0, 120.0])
    exc_phi, exc_pol = np.repeat(phi, 2), np.tile([0, 1], 3)
    des = dict(id="syn", freqs=np.asarray(freqs, dtype=float), verts=v.astype(np.float64), tris=t.astype(np.int64), rwg=rwg,
               exc_theta=np.full(6, 90.0), exc_phi=exc_phi, exc_pol=exc_pol, coef_idx=np.arange(6))
    des["mid"] = 0.5 * (des["verts"][rwg["edge_v0"]] + des["verts"][rwg["edge_v1"]])
    des["khat"] = fh.incidence_khat(des["exc_theta"], des["exc_phi"])
    rng = np.random.default_rng(1)
    A = (rng.normal(size=(6, rwg["edge_v0"].size)) + 1j * rng.normal(size=(6, rwg["edge_v0"].size))) * 1e-3
    ff = fh.FarField(des)
    coef, F = [], []
    for f in freqs:
        c = fh.with_phase(A, wavenumber(f), des["khat"], des["mid"])
        coef.append(c)
        F.append(ff(c, f))
    des["coef"], des["F"] = np.stack(coef), np.stack(F)
    des["sigma"] = 4 * np.pi * np.abs(des["F"]) ** 2
    return des, ff


def test_study_series_exact_for_frequency_independent_envelope():
    des, ff = _synthetic_series([2e9, 2.5e9, 3e9])
    model = {"syn": dict(sigma=des["sigma"] * 1.1, coef=des["coef"] * 1.05, F=des["F"])}
    acc = fh.StudyAccumulator()
    fh.study_series(acc, des, 1, [0, 2], {"m": model}, ff)
    res = acc.result()
    assert res["exact_coef"]["coef/rms_db"] < 1e-6
    assert res["env_linear"]["coef/rms_db"] < 1e-6 and res["env_linear"]["cur_mean_pct"] < 1e-7
    assert res["env_linear_polar"]["coef/rms_db"] < 1e-6
    assert res["rawcoef_linear"]["cur_mean_pct"] > 0.1            # without phase extraction the interpolation is wrong
    assert res["model:m"]["all/rms_db"] == pytest.approx(10 * np.log10(1.1), rel=1e-6)
    assert res["modelcorr_sigma_db_linear:m"]["all/rms_db"] < 1e-9     # a constant bias is removed exactly
    assert res["modelcorr_env_linear:m"]["cur_median_pct"] < 1e-7
    assert res["_diagnostics"]["env_corr_to_target"] == pytest.approx(1.0)
    scan = fh.frequency_scan([des], {"m": model})
    assert set(scan["m"]) == {2e9, 2.5e9, 3e9}
    assert scan["m"][2.5e9]["cur_mean_pct"] == pytest.approx(5.0) and scan["m"][2e9]["cur_median_pct"] == pytest.approx(5.0)
    assert scan["m"][3e9]["sigma_rms_db"] == pytest.approx(10 * np.log10(1.1), rel=1e-6)
    g = fh.gap_study([des], {"m": model}, gaps=[2], offsets=[1])
    assert g["interp"][2]["env_linear"]["cur_mean_pct"] < 1e-7
    assert g["onesided"][1]["env_nearest"]["cur_mean_pct"] < 1e-7


def test_load_result_series(solve):
    v, t = icosphere(0.05, 2)
    paths = []
    for f in (2.0e9, 2.2e9):
        cfg = {"frequency_hz": f, "method": "mom", "solver": {"type": "direct"},
               "excitation": {"mode": "monostatic", "theta_deg": 90.0, "phi_deg": [0, 90], "polarizations": ["theta", "phi"]},
               "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True}}
        paths.append(str(solve(v, t, cfg)))
    s = fh.load_result_series(paths[::-1], "sph")
    assert list(s["freqs"]) == [2.0e9, 2.2e9]
    assert s["coef"].shape == (2, 4, s["rwg"]["edge_v0"].size)
    acc = fh.StudyAccumulator()
    fh.study_series(acc, s, 1, [0])
    assert acc.result()["exact_coef"]["coef/rms_db"] < 1e-3   # our far field reproduces the solver's sigma
