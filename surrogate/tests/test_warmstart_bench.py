"""Warm-start benchmark tool: pure helpers (always) + an end-to-end dense-GMRES run on the tiny shard (needs rka_solve)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rka_surrogate.tools import warmstart_bench as wb


def test_parse_phi_and_prev_index():
    assert wb.parse_phi("3:7").tolist() == [3, 4, 5, 6]
    assert wb.parse_phi("0:9:4").tolist() == [0, 4, 8]
    assert wb.parse_phi("1,5").tolist() == [1, 5]
    assert wb.prev_index(6, 2).tolist() == [-1, -1, 0, 1, 2, 3]


def test_synthetic_guess_has_requested_error():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 50)) + 1j * rng.standard_normal((4, 50))
    for lv in (0.1, 0.5):
        g = wb.synthetic_guess(x, lv, rng)
        np.testing.assert_allclose(wb.rel_err(g, x), lv, rtol=1e-12)
        d = rng.standard_normal(x.shape) + 0j
        g2 = wb.synthetic_guess(x, lv, rng, direction=d)
        np.testing.assert_allclose(wb.rel_err(g2, x), lv, rtol=1e-12)
        c = np.einsum("en,en->e", (g2 - x).conj(), d) / (np.linalg.norm(g2 - x, axis=1) * np.linalg.norm(d, axis=1))
        np.testing.assert_allclose(np.abs(c), 1.0, rtol=1e-12)          # error points along the given direction


def test_ls_combine_recovers_solution_in_span():
    rng = np.random.default_rng(1)
    n = 30
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) + 5 * np.eye(n)
    g1, g2 = rng.standard_normal(n) + 0j, rng.standard_normal(n) * 1j
    x = (0.3 - 0.2j) * g1 + 1.7 * g2
    G = np.stack([g1, g2])
    xc, c = wb.ls_combine(G @ Z.T, G, Z @ x)
    np.testing.assert_allclose(xc, x, atol=1e-10)
    np.testing.assert_allclose(c, [0.3 - 0.2j, 1.7], atol=1e-10)


def test_iteration_and_matvec_counting():
    assert wb.iterations_to(np.array([0.5, 0.1, 9e-4, 1e-5]), 1e-3) == 3
    assert wb.iterations_to(np.array([0.5, 0.1]), 1e-3) == 2
    assert wb.matvec_estimate(0, True) == 1 and wb.matvec_estimate(0, False) == 0
    assert wb.matvec_estimate(20, False) == 21          # + final true residual
    assert wb.matvec_estimate(60, True, restart=50) == 63


def test_sigma_rms_db():
    s = np.ones((3, 2, 2))
    r = s.copy()
    r[:, 0, 0] *= 10 ** 0.1                             # 1 dB on the theta co-pol only
    rms, mx = wb.sigma_rms_db(s, r)
    assert mx == pytest.approx(1.0) and rms == pytest.approx(np.sqrt(0.5))


def _rec(variant, its, r0, err, method="mlfma", tol=1e-3):
    n = len(its)
    return dict(method=method, tol=tol, variant=variant, n_exc=n, design="d0", freq_index=0, phi_idx=[0], stored=[True, False], iterations=its, matvecs=[i + 1 for i in its],
                guess_r0=r0, guess_rel_err=err, seconds=[0.1] * n, setup_seconds=1.0, sigma_rms_db=0.01)


def test_summarize_and_fit():
    recs = [_rec("cold", [30, 30], [1.0, 1.0], [1.0, 1.0]), _rec("builtin", [20, 20], [1.0, 0.5], [1.0, 0.5]),
            _rec("noise_10", [20, 20], [0.1, 0.1], [0.1, 0.1]), _rec("noise_01", [10, 10], [0.01, 0.01], [0.01, 0.01])]
    summ = {s["variant"]: s for s in wb.summarize(recs)}
    assert summ["noise_10"]["cur_err_mean"] == pytest.approx(10.0) and summ["noise_10"]["cur_err_median"] == pytest.approx(10.0)
    assert summ["cold"]["saving_vs_cold"] == 0.0
    assert summ["noise_01"]["saving_vs_cold"] == pytest.approx(1 - 22 / 62)
    assert summ["noise_10"]["saving_vs_builtin"] == pytest.approx(0.0)
    fit = wb.fit_saving(recs, "mlfma", 1e-3)
    assert fit["r0"]["its_per_decade"] == pytest.approx(10.0) and fit["r0"]["cold_its"] == pytest.approx(30.0)
    assert fit["err"]["n"] == 6
    assert "saving vs cold" in wb.markdown(wb.summarize(recs), {"mlfma tol 0.001": fit})


@pytest.mark.slow
def test_bench_case_dense_gmres(tiny_shard, solver_bin, tmp_path, monkeypatch):
    """Dense GMRES on a tiny shard design: RWG order matches, exact-ish guesses converge faster than the cold start."""
    import h5py
    with h5py.File(tiny_shard, "r") as f:
        design = sorted(f["designs"])[0]
    case = wb.load_case(str(tiny_shard), design, 0, wb.parse_phi("0:4"))
    zd = wb.build_zdump(None, tmp_path) if (wb.find_solver(str(solver_bin))) else None
    recs = wb.bench_case(case, str(solver_bin), tmp_path, run=None, methods=["mom"], tols=[1e-4], levels=[0.01, 0.5],
                         zdump=zd, dense_variants=["builtin", "cold", "po", "noise_01", "noise_50", "po_rs"],
                         threads=1, log=lambda *a: None)
    by = {r["variant"]: r for r in recs}
    assert sum(by["noise_01"]["iterations"]) < sum(by["cold"]["iterations"])
    assert sum(by["noise_01"]["iterations"]) <= sum(by["noise_50"]["iterations"])
    assert all(r["sigma_rms_db"] < 0.05 for r in recs)
    np.testing.assert_allclose(by["noise_50"]["guess_rel_err"], 0.5, rtol=1e-6)
    if zd:
        assert np.all(np.isfinite(by["po_rs"]["guess_r0"]))
        assert np.mean(by["po_rs"]["guess_r0"]) <= np.mean(by["po"]["guess_r0"]) + 1e-12
    json.dumps(recs)                                     # records are JSON-serialisable
