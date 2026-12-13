"""Physics refinement dial (tools/refine_bench.py): fixed small Krylov budgets from a start vector."""
from __future__ import annotations

import json

import numpy as np

from rka_surrogate.tools import refine_bench as rb


def test_excitation_order_and_matvec_count():
    th, ph, pol = rb.excitation_arrays([0.0, 12.0, 24.0], 90.0, 2)
    assert list(ph) == [0, 0, 12, 12, 24, 24] and list(pol) == [0, 1, 0, 1, 0, 1] and np.all(th == 90.0)
    assert rb.matvec_count("gmres", 0, True) == 0
    assert rb.matvec_count("gmres", 5, False) == 5 and rb.matvec_count("gmres", 5, True) == 6
    assert rb.matvec_count("bicgstab", 5, True) == 11


def test_metrics_zero_for_exact_and_one_for_zero():
    rng = np.random.default_rng(0)
    E, N = 6, 40
    x = rng.normal(size=(E, N)) + 1j * rng.normal(size=(E, N))
    F = rng.normal(size=(E, 2)) + 1j * rng.normal(size=(E, 2))
    lab = 4 * np.pi * np.abs(F) ** 2
    th, ph, pol = rb.excitation_arrays([0.0, 30.0, 60.0], 90.0, 2)
    m = rb.refine_metrics(x, F, x, F, lab, th, ph, pol)
    assert m["rms_db"] < 1e-9 and m["F_rel"] == 0 and m["coef_rel"] == 0
    m0 = rb.refine_metrics(np.zeros_like(x), np.zeros_like(F), x, F, lab, th, ph, pol)
    assert m0["F_rel"] == 1.0 and m0["coef_rel"] == 1.0 and m0["rms_db"] > 50


def test_refine_bench_end_to_end(tiny_shard, solver_bin, tmp_path):
    """LU reference reproduces the shard labels; the Python far field reproduces the solver's; exactly m iterations
    are spent; GMRES from a cold start lowers the residual and the coefficient error monotonically."""
    rows = rb.bench_design(str(tiny_shard), "d000003", 1, str(solver_bin), tmp_path, None, [0, 3, 6], [0, 1, 3],
                           ["mom"], ["gmres"], ["cold", "po"], threads=1, full_tol=1e-3, log=lambda *_: None)
    ref = rows[0]
    assert ref["krylov"] == "direct" and ref["rms_db"] < 1e-3
    get = lambda s, m: next(r for r in rows if r["start"] == s and r["m"] == m and r["krylov"] != "direct")
    assert get("cold", 0)["coef_rel"] == 1.0
    for s in ("cold", "po"):
        r1, r3, full = get(s, 1), get(s, 3), get(s, -1)
        assert r1["iterations"] == 1 and r3["iterations"] == 3
        assert r3["residual"] <= r1["residual"] + 1e-12
        assert full["coef_rel"] < 0.02 and full["rms_db"] < 0.2
    assert get("cold", 3)["coef_rel"] < get("cold", 1)["coef_rel"] < 1.0
    # the m = 0 row of a start uses the Python far field; check it against the solver on the LU solution
    d = rb.load_design(str(tiny_shard), "d000003", 1)
    th, ph, pol = rb.excitation_arrays(d["phi_deg"][[0, 3, 6]], 90.0, 2)
    job = rb.make_job(tmp_path / "d000003_f1" / "mesh.obj", d["freq_hz"], 90.0, d["phi_deg"][[0, 3, 6]], d["pols"], "mom",
                      "direct", 1, 0.0, None)
    sol = rb.run_solver(solver_bin, job, tmp_path / "lu.h5")
    F_py = rb.monostatic_far_field(d, sol["coef"], th, ph)
    np.testing.assert_allclose(F_py, sol["F"].reshape(-1, 2), rtol=1e-5, atol=1e-6 * np.abs(sol["F"]).max())
    summ = rb.summarize(rows)
    assert "| mom | gmres | po |" in rb.format_table(summ)
    json.dumps({"rows": rows, "summary": summ})


def test_iterations_to_threshold_and_merge():
    def row(design, start, m, errs, method="mlfma", krylov="gmres", **kw):
        return dict(design=design, method=method if m else "-", krylov=krylov if m else "-", start=start, m=m,
                    per_exc=dict(coef_rel=list(errs)), **kw)
    rows = [row("a", "model", 0, [0.3, 0.4]), row("a", "model", 2, [0.12, 0.2]), row("a", "model", 5, [0.04, 0.09]),
            row("a", "model", -1, [0.001, 0.001], iterations=25.0)]
    dup = [row("a", "model", 5, [0.9, 0.9]), row("a", "model", 8, [0.01, 0.03])]
    merged = rb.merge_rows(rows, dup)
    assert len(merged) == 5 and next(r for r in merged if r["m"] == 5)["per_exc"]["coef_rel"] == [0.04, 0.09]
    t = {(x["threshold"]): x for x in rb.iterations_to_threshold(merged, (0.10, 0.05, 0.001))}
    assert t[0.10]["m_mean"] == 5 and t[0.10]["m_p50"] == 5 and t[0.10]["m_max"] == 5 and t[0.10]["its_full"] == 25.0
    assert t[0.05]["m_mean"] == 8 and t[0.05]["m_p50"] == 8 and t[0.05]["m_max"] == 8
    assert t[0.001]["m_mean"] == float("inf") and t[0.001]["m_p90"] == float("inf")
