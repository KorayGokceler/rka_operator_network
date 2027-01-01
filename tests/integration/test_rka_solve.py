"""End-to-end tests of the real `rka_solve` executable (docs/contracts/solver_cli.md, result_hdf5.md)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from rka_py.analytic import mie_pec_rcs, po_plate_monostatic
from rka_py.io import ResultFile

ROOT = Path(__file__).resolve().parents[2]
F = 1e9
A_SPHERE = 0.15


def db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=float), 1e-300))


def job(mesh: Path, **kw) -> dict:
    cfg = {"mesh": {"file": str(mesh)}, "frequency_hz": F}
    cfg.update(kw)
    return cfg


def mono(theta, phi=0.0, pols=("theta", "phi")) -> dict:
    return {"mode": "monostatic", "theta_deg": theta, "phi_deg": phi, "polarizations": list(pols)}


# ------------------------------------------------------------------------------------------ events
def test_event_stream(run_solver, meshes):
    r = run_solver(job(meshes["sphere_ka3"], excitation=mono({"start": 0, "stop": 180, "step": 45})))
    assert r.rc == 0, r.stderr
    ev = r.events
    names = [e["event"] for e in ev]
    assert names[0] == "start" and names[-1] == "done"
    assert names[1] == "mesh" and names[2] == "setup"
    assert "error" not in names
    start = ev[0]
    assert start["version"] and start["threads"] == 2

    mesh = r.of("mesh")[0]
    for key in ("n_vertices", "n_triangles", "n_unknowns", "closed", "max_edge_wavelengths", "bbox_min", "bbox_max"):
        assert key in mesh
    assert mesh["closed"] is True and mesh["n_unknowns"] == 1.5 * mesh["n_triangles"]
    assert 0.05 < mesh["max_edge_wavelengths"] < 0.15
    assert mesh["bbox_max"] == pytest.approx([0.15] * 3, abs=1e-6)

    setup = r.of("setup")[0]
    assert setup["method"] == "mom" and setup["formulation"] == "CFIE"
    assert setup["levels"] == 0 and setup["memory_bytes"] > 0

    # stage order: fill, precondition, solve, farfield, write; progress fractions in [0,1]
    stages = [e["stage"] for e in r.of("stage")]
    assert stages == ["fill", "precondition", "solve", "farfield", "write"]
    for p in r.of("progress"):
        assert p["stage"] in stages and 0.0 <= p["fraction"] <= 1.0
    # each progress stage ends with fraction 1
    for s in ("fill", "precondition", "farfield"):
        assert [p["fraction"] for p in r.of("progress") if p["stage"] == s][-1] == 1.0

    # excitations: 5 angles x 2 polarisations, each reported once, in order
    done = r.of("excitation_done")
    assert [d["excitation"] for d in done] == list(range(10))
    for d in done:
        assert d["n_excitations"] == 10 and d["iterations"] >= 1 and d["residual"] <= 1e-3 and d["seconds"] >= 0
    for it in r.of("iteration"):
        assert it["n_excitations"] == 10 and it["iteration"] >= 1 and 0 <= it["excitation"] < 10
    # ordering: stage "solve" before the first excitation_done, "done" last, result exists
    assert names.index("excitation_done") > names.index("stage")
    d = r.done
    assert Path(d["output"]) == r.output.resolve() and r.output.is_file()
    assert d["seconds"] > 0 and d["peak_memory_bytes"] > 1e6
    assert not Path(str(r.output) + ".tmp").exists()


def test_iteration_events_throttled(run_solver, meshes):
    """gmres on 2*37 excitations: iteration events are limited to ~10/s."""
    t0 = time.monotonic()
    r = run_solver(job(meshes["sphere_ka3"], solver={"type": "gmres", "tol": 1e-6},
                       excitation=mono({"start": 0, "stop": 180, "step": 5})))
    el = time.monotonic() - t0
    assert r.rc == 0, r.stderr
    n_its = sum(d["iterations"] for d in r.of("excitation_done"))
    assert n_its > 50
    assert len(r.of("iteration")) <= 10 * el + 5
    assert len(r.of("iteration")) < n_its  # throttling really dropped events


# ---------------------------------------------------------------------------------- physics vs Mie
def test_sphere_monostatic_vs_mie(run_solver, meshes):
    thetas = np.arange(0, 181, 30.0)
    r = run_solver(job(meshes["sphere_ka3"], excitation=mono({"start": 0, "stop": 180, "step": 30})))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        sig = res.sigma_m2()
        assert sig.shape == (7, 2, 2)
        assert res.mode == "monostatic" and res.meta["method"] == "mom" and res.meta["formulation"] == "CFIE"
        assert res.meta["alpha"] == 0.5 and res.meta["n_unknowns"] == 1080
        assert res.frequency_hz == F and res.meta["wavelength_m"] == pytest.approx(299792458 / F)
        assert res.meta["peak_memory_bytes"] > 0 and 0 < res.meta["solve_seconds"] <= res.meta["total_seconds"]
        assert res.polarizations == ["theta", "phi"]
        np.testing.assert_allclose(res.theta_deg, thetas)
        np.testing.assert_allclose(res.phi_deg, 0.0)
        assert json.loads(res.meta["config_json"])["frequency_hz"] == F
        # sigma = 4 pi |F|^2
        np.testing.assert_allclose(sig, 4 * np.pi * np.abs(res.far_field()) ** 2, rtol=1e-12)
        errs = []
        for ia, th in enumerate(thetas):
            for ip, pol in enumerate(res.polarizations):
                ref = mie_pec_rcs(A_SPHERE, F, th, 0.0, pol, [th], [0.0])
                co = float(np.asarray(ref["sigma_co"]).ravel()[0])
                errs.append(db(sig[ia, ip, ip]) - db(co))
                # cross-polarised return of a sphere is (numerically) zero
                assert sig[ia, ip, 1 - ip] < 1e-3 * sig[ia, ip, ip]
        assert np.max(np.abs(errs)) < 0.5, errs  # lambda/10 mesh, ka = 3.1 (faceting error ~0.25 dB)


def test_sphere_bistatic_vs_mie(run_solver, meshes):
    r = run_solver(job(meshes["sphere_ka3"],
                       excitation={"mode": "bistatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta", "phi"]},
                       observation={"theta_deg": {"start": 0, "stop": 180, "step": 5}, "phi_deg": [0, 90]}))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        sig = res.sigma_m2()
        assert sig.shape == (1, 2, 74, 2) and res.mode == "bistatic"
        oth, oph = res.obs_angles()
        assert oth.shape == (74,) and np.allclose(oth[:37], np.arange(0, 181, 5)) and np.allclose(oph[:37], 0)
        assert np.allclose(oth[37:], np.arange(0, 181, 5)) and np.allclose(oph[37:], 90)  # theta fastest
        for ip, pol in enumerate(res.polarizations):
            ref = mie_pec_rcs(A_SPHERE, F, 0.0, 0.0, pol, oth, oph)
            for rx, key in enumerate(("sigma_theta", "sigma_phi")):
                ref_s = np.asarray(ref[key]).ravel()
                got = sig[0, ip, :, rx]
                mask = db(ref_s) > db(ref_s).max() - 30
                d = db(got[mask]) - db(ref_s[mask])
                assert np.sqrt(np.mean(d ** 2)) < 0.4, (pol, rx, np.sqrt(np.mean(d ** 2)))
                assert np.max(np.abs(d)) < 1.2, (pol, rx, np.max(np.abs(d)))
        # complex far field consistent with sigma
        np.testing.assert_allclose(sig, 4 * np.pi * np.abs(res.far_field()) ** 2, rtol=1e-12)


def test_sphere_ka1_efie_mfie_cfie(run_solver, meshes):
    """All formulations agree with Mie at ka ~ 1 (lambda/20)."""
    ka = 2 * np.pi * F / 299792458 * 0.05
    ref = float(np.asarray(mie_pec_rcs(0.05, F, 0, 0, "theta", [0.0], [0.0])["sigma_co"]).ravel()[0])
    for form in ("EFIE", "MFIE", "CFIE", "auto"):
        r = run_solver(job(meshes["sphere_ka1"], formulation={"type": form}, excitation=mono(0.0, pols=("theta",))))
        assert r.rc == 0, (form, r.stderr)
        with ResultFile(r.output) as res:
            assert db(res.sigma_m2()[0, 0, 0]) - db(ref) == pytest.approx(0, abs=0.6), (form, ka)
            assert res.meta["formulation"] == ("CFIE" if form == "auto" else form)


@pytest.mark.parametrize("solver", ["gmres", "fgmres", "bicgstab"])
@pytest.mark.parametrize("precond", ["auto", "none", "block_jacobi", "ilu0", "sai"])
def test_iterative_matches_direct(run_solver, meshes, solver, precond):
    exc = mono({"start": 0, "stop": 90, "step": 45}, pols=("theta", "phi"))
    ref = run_solver(job(meshes["sphere_ka3"], excitation=exc, solver={"type": "direct"}))
    r = run_solver(job(meshes["sphere_ka3"], excitation=exc, solver={"type": solver, "preconditioner": precond, "tol": 1e-5}))
    assert r.rc == 0, r.stderr
    assert all(d["residual"] <= 1e-5 for d in r.of("excitation_done"))
    assert all(d["iterations"] > 1 for d in r.of("excitation_done"))
    with ResultFile(ref.output) as a, ResultFile(r.output) as b:
        co = lambda x: np.stack([x.sigma_m2()[:, ip, ip] for ip in range(2)])  # noqa: E731
        assert np.max(np.abs(db(co(a)) - db(co(b)))) < 0.01
        conv = b.convergence([0, 1])
        assert conv[0]["iterations"] > 1 and len(conv[0]["residuals"]) >= 1
        assert conv[0]["residuals"][-1] <= 1e-4
        # direct solver: 1 "iteration", tiny sampled residual
        c0 = a.convergence([0])[0]
        assert c0["iterations"] == 1 and c0["residuals"][0] < 1e-10


def test_plate_po_broadside(run_solver, meshes):
    r = run_solver(job(meshes["plate"], excitation=mono(0.0, pols=("theta", "phi"))))
    assert r.rc == 0, r.stderr
    assert r.of("mesh")[0]["closed"] is False
    assert r.of("setup")[0]["formulation"] == "EFIE"
    with ResultFile(r.output) as res:
        sig = res.sigma_m2()
        po = po_plate_monostatic(0.9, 0.9, F, 0.0, 0.0, "theta")
        for ip in range(2):
            assert db(sig[0, ip, ip]) - db(po) == pytest.approx(0, abs=1.0), (db(sig[0, ip, ip]), db(po))
            assert db(sig[0, ip, 1 - ip]) < db(sig[0, ip, ip]) - 25  # cross pol << co pol


def test_plate_oblique_vs_po(run_solver, meshes):
    th = [2.0, 4.0, 6.0]  # inside the main lobe (first null of a 3-lambda plate at ~9.6 deg)
    r = run_solver(job(meshes["plate"], excitation=mono(th, 0.0, pols=("theta",))))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        sig = res.sigma_m2()[:, 0, 0]
        po = po_plate_monostatic(0.9, 0.9, F, np.array(th), 0.0, "theta")
        assert np.max(np.abs(db(sig) - db(po))) < 1.5, (db(sig), db(po))


# ---------------------------------------------------------------------------------------- file format
_LU: dict[str, np.ndarray] = {}


def _co_db(output) -> np.ndarray:
    with ResultFile(output) as f:
        return db(np.stack([f.sigma_m2()[:, ip, ip] for ip in range(2)]))


def _lu_db(run_solver, mesh, cfg) -> np.ndarray:
    """RCS of the all-automatic solve of a small open surface, which is LU (one solve per mesh and session)."""
    if mesh not in _LU:
        ref = run_solver(cfg)
        assert {e["iterations"] for e in ref.of("excitation_done")} == {1}
        _LU[mesh] = _co_db(ref.output)
    return _LU[mesh]


@pytest.mark.parametrize("mesh", ["plate", "plate_fine"])
@pytest.mark.parametrize("method, solver", [("mlfma", "auto"), ("mom", "gmres"), ("mom", "bicgstab")])
def test_open_surface_converges_with_auto_settings(run_solver, meshes, mesh, method, solver):
    """An iterative solver on an open surface (EFIE): the automatic preconditioner reaches tol 1e-3 and the RCS of LU."""
    if method == "mlfma" and not _mlfma_available(run_solver, meshes):
        pytest.skip("rka_solve was built without MLFMA")
    cfg = job(meshes[mesh], excitation=mono([0.0, 40.0, 80.0]), outputs={"save_currents": "none"})
    ref = _lu_db(run_solver, mesh, cfg)
    r = run_solver({**cfg, "method": method, "solver": {"type": solver}})
    assert r.rc == 0, r.stderr
    done = r.of("excitation_done")
    assert max(d["residual"] for d in done) <= 1.05e-3 and max(d["iterations"] for d in done) <= 70, done
    with ResultFile(r.output) as b:
        assert b.convergence_status()[0].all()
    assert np.max(np.abs(_co_db(r.output) - ref)) < 0.1


@pytest.mark.parametrize("method, solver", [("mlfma", "auto"), ("mom", "gmres")])
def test_close_open_sheets_change_to_ilu0(run_solver, meshes, method, solver):
    """Two sheets lambda/50 apart: SAI stalls; the automatic setting goes on with ILU(0) and keeps it for the next excitation."""
    if method == "mlfma" and not _mlfma_available(run_solver, meshes):
        pytest.skip("rka_solve was built without MLFMA")
    cfg = job(meshes["two_plates"], excitation=mono([0.0, 40.0]), outputs={"save_currents": "none"})
    ref = _lu_db(run_solver, "two_plates", cfg)
    r = run_solver({**cfg, "method": method, "solver": {"type": solver}})
    assert r.rc == 0 and r.stderr.count("changing to ilu0") == 1, r.stderr
    its = [d["iterations"] for d in r.of("excitation_done")]
    assert 200 < its[0] < 400 and max(its[1:]) < 200, its
    assert [e["iteration"] for e in r.of("iteration") if e["excitation"] == 0] == sorted({e["iteration"] for e in r.of("iteration") if e["excitation"] == 0})
    with ResultFile(r.output) as b:
        assert b.convergence_status()[0].all() and len(b.convergence([0])[0]["residuals"]) == its[0]
        assert b.fallback_from() == 0
    if method == "mom":
        assert np.max(np.abs(_co_db(r.output) - ref)) < 0.1
    # MLFMA: the cavity between the sheets amplifies the error of the product (up to 1.3 dB measured with the default 0.25
    # lambda leaf box); the result carries the mark checked above and the application warns ("sensitive").  A finer setting agrees:
    else:
        fine = run_solver({**cfg, "method": "mlfma", "mlfma": {"digits": 5, "leaf_box_wavelengths": 0.4}, "solver": {"tol": 1e-4}})
        assert np.max(np.abs(_co_db(fine.output) - ref)) < 0.1
    short = run_solver({**cfg, "method": method, "solver": {"type": solver, "max_iter": 20}})
    assert max(d["iterations"] for d in short.of("excitation_done")) <= 20


def test_ilu0_on_an_open_surface(run_solver, meshes):
    """ILU(0) without a shift diverges on the EFIE matrix of a plate; the solver adds one on open surfaces."""
    for method in ("mom", "mlfma"):
        r = run_solver(job(meshes["plate"], method=method, excitation=mono(40.0, pols=("theta",)),
                           solver={"type": "gmres", "preconditioner": "ilu0"}))
        assert r.of("excitation_done")[0]["residual"] <= 1.05e-3, r.stderr


def test_angle_ordering_and_outputs(run_solver, meshes):
    exc = {"mode": "monostatic", "theta_deg": [0, 90], "phi_deg": [0, 90, 180], "polarizations": ["phi", "theta"]}
    r = run_solver(job(meshes["sphere_ka1"], excitation=exc,
                       outputs={"save_currents": "all", "save_coefficients": True}))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        assert res.polarizations == ["phi", "theta"]
        np.testing.assert_allclose(res.theta_deg, [0, 90, 0, 90, 0, 90])
        np.testing.assert_allclose(res.phi_deg, [0, 0, 90, 90, 180, 180])
        assert res.n_angles == 6 and res.n_excitations == 12
        assert res.available_currents() == list(range(12))
        nt = res.n_triangles
        jre, jim = res.current_vectors(7)
        assert jre.shape == (nt, 3) and np.isfinite(jre).all()
        coef = res.coefficients(7)
        assert coef.shape == (r.of("mesh")[0]["n_unknowns"],) and np.abs(coef).max() > 0
        # sphere: copol sigma identical for every incidence direction (mesh is only approximately symmetric)
        sig = res.sigma_m2()
        for ip, pol in enumerate(res.polarizations):
            co = db(sig[:, ip, 0 if pol == "theta" else 1])  # rx axis is (theta, phi), independent of tx order
            assert co.max() - co.min() < 0.6
        # convergence bookkeeping
        it = res.iterations()
        assert it.shape == (12,)
        offs = np.asarray(res._f["convergence/offsets"])
        assert offs.shape == (13,) and offs[0] == 0 and np.all(np.diff(offs) >= 1)
        assert res._f["convergence/residuals"].shape == (offs[-1],)
        # triangles are 0-based and valid
        v, t = res.mesh()
        assert t.min() == 0 and t.max() == v.shape[0] - 1 and v.dtype == np.float64 and t.dtype == np.int32


@pytest.mark.parametrize("mode,expected", [("none", []), ("first", [0]), ("all", [0, 1, 2, 3])])
def test_save_currents_modes(run_solver, meshes, mode, expected):
    r = run_solver(job(meshes["sphere_ka1"], excitation=mono([0, 90], pols=("theta", "phi")),
                       outputs={"save_currents": mode}))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        assert res.available_currents() == expected
        assert ("currents" in res._f) == bool(expected)
        if expected:
            mag = res.current_magnitude(expected[0])
            assert mag.shape == (res.n_triangles,) and mag.max() > 0
            assert res.coefficients(expected[0]) is None


def test_current_physical_optics_pole(run_solver, meshes):
    """At the illuminated pole of a ka=3 sphere |J| ~ 2|H_inc| = 2/eta0 (PO), within ~10 %."""
    r = run_solver(job(meshes["sphere_ka3"], excitation=mono(0.0, pols=("theta",)), outputs={"save_currents": "first"}))
    assert r.rc == 0, r.stderr
    with ResultFile(r.output) as res:
        v, t = res.mesh()
        cen = v[t].mean(axis=1)
        mag = res.current_magnitude(0)
        pole = cen[:, 2] > 0.95 * np.linalg.norm(cen, axis=1) * 1.0
        assert pole.any()
        eta0 = 376.730313668
        assert np.mean(mag[pole]) * eta0 / 2 == pytest.approx(1.0, abs=0.15)
        shadow = cen[:, 2] < -0.95 * np.linalg.norm(cen, axis=1)
        assert np.mean(mag[shadow]) < 0.6 * np.mean(mag[pole])


def _mlfma_available(run_solver, meshes) -> bool:
    r = run_solver(job(meshes["sphere_ka1"], method="mlfma", excitation=mono(0.0, pols=("theta",))))
    if r.rc == 0:
        return True
    assert r.rc == 3 and r.events[-1]["event"] == "error" and "MLFMA" in r.events[-1]["message"]
    return False


def test_mlfma_unavailable_or_available(run_solver, meshes):
    """Without rka_mlfma in the build: clean error (exit 3). With it: result tagged "mlfma"."""
    if _mlfma_available(run_solver, meshes):
        r = run_solver(job(meshes["sphere_ka1"], method="mlfma", excitation=mono(0.0, pols=("theta",))))
        with ResultFile(r.output) as res:
            assert res.meta["method"] == "mlfma" and res.meta["formulation"] == "CFIE"


def test_mlfma_vs_dense_and_mie(run_solver, meshes):
    """MLFMA + GMRES + block-Jacobi against dense MoM (LU) and Mie (N ~ 4300, ka = 6.3)."""
    if not _mlfma_available(run_solver, meshes):
        pytest.skip("rka_solve was built without MLFMA")
    f = 2e9
    exc = mono([0.0, 60.0, 120.0], pols=("theta", "phi"))
    cfg = job(meshes["sphere_ka6"], frequency_hz=f, excitation=exc)
    ref = run_solver({**cfg, "method": "mom"})
    r = run_solver({**cfg, "method": "mlfma", "solver": {"tol": 1e-4}})
    assert r.rc == 0, r.stderr
    names = [e["event"] for e in r.events]
    assert names.index("setup") > names.index("progress")  # MLFMA: setup is sent once the operator exists
    setup = r.of("setup")[0]
    assert setup["method"] == "mlfma" and setup["levels"] >= 2 and setup["memory_bytes"] > 0
    assert {p.get("detail") for p in r.of("progress") if p["stage"] == "fill"} - {None} <= {"tree", "near_field", "translation", "patterns"}
    assert all(d["iterations"] > 3 and d["residual"] <= 1e-4 for d in r.of("excitation_done"))
    with ResultFile(ref.output) as a, ResultFile(r.output) as b:
        assert b.meta["method"] == "mlfma" and a.meta["method"] == "mom"
        sa, sb = a.sigma_m2(), b.sigma_m2()
        for ip, pol in enumerate(b.polarizations):
            rx = 0 if pol == "theta" else 1
            err_mom = db(sb[:, ip, rx]) - db(sa[:, ip, rx])
            assert np.max(np.abs(err_mom)) < 0.05, err_mom
            for ia, th in enumerate(b.theta_deg):
                co = float(np.asarray(mie_pec_rcs(A_SPHERE, f, th, 0.0, pol, [th], [0.0])["sigma_co"]).ravel()[0])
                assert abs(db(sb[ia, ip, rx]) - db(co)) < 0.5
        # convergence histories are real Krylov histories
        c = b.convergence([0])[0]
        assert c["iterations"] > 3 and c["residuals"][-1] <= 1e-4 and c["residuals"][0] > c["residuals"][-1]


def test_block_gmres_equals_single_solves(run_solver, meshes):
    """solver.block_size 8: 11 angles x 2 polarizations (blocks of 8, 8 and 6) give the RCS of the one-by-one solves; two
    equal angles make the right-hand sides of a block dependent (finished by plain GMRES)."""
    if not _mlfma_available(run_solver, meshes):
        pytest.skip("no MLFMA in this build")
    for phis in ([float(x) for x in range(0, 110, 10)], [0.0, 1e-7, 40.0, 80.0]):
        exc = {"mode": "monostatic", "theta_deg": 60.0, "phi_deg": phis, "polarizations": ["theta", "phi"]}
        base = dict(method="mlfma", excitation=exc, outputs={"save_currents": "none", "save_coefficients": True})
        one = run_solver(job(meshes["sphere_ka6"], solver={"type": "gmres", "tol": 1e-4}, **base))
        blk = run_solver(job(meshes["sphere_ka6"], solver={"type": "gmres", "tol": 1e-4, "block_size": 8}, **base))
        assert one.rc == 0 and blk.rc == 0, blk.stderr
        done = blk.of("excitation_done")
        assert [e["excitation"] for e in done] == list(range(2 * len(phis))) and max(e["residual"] for e in done) <= 1.05e-4
        with ResultFile(one.output) as a, ResultFile(blk.output) as b:
            assert np.allclose(a.sigma_m2(), b.sigma_m2(), rtol=1e-3, atol=1e-3 * a.sigma_m2().max())
            for e in range(2 * len(phis)):
                x, y = a.coefficients(e), b.coefficients(e)
                assert np.linalg.norm(x - y) < 2e-3 * np.linalg.norm(x)
    bad = run_solver(job(meshes["sphere_ka1"], solver={"block_size": 5}, excitation=mono(0.0)))
    assert bad.rc == 2


def test_mlfma_sigterm_cancellation(run_solver, solver_bin, meshes, tmp_path):
    if not _mlfma_available(run_solver, meshes):
        pytest.skip("rka_solve was built without MLFMA")
    cfgp = tmp_path / "job.json"
    out = tmp_path / "result.h5"
    cfgp.write_text(json.dumps(job(meshes["sphere_ka6"], frequency_hz=2e9, method="mlfma", solver={"tol": 1e-8},
                                   excitation=mono({"start": 0, "stop": 180, "step": 1}, pols=("theta",)))))
    proc = subprocess.Popen([str(solver_bin), "--config", str(cfgp), "--output", str(out), "--threads", "2"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in proc.stdout:
        if json.loads(line)["event"] == "excitation_done":
            break
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=10)
    assert proc.returncode == 143 and time.monotonic() - t0 < 3.0
    assert not out.exists() and not Path(str(out) + ".tmp").exists()


# ------------------------------------------------------------------------------ errors / signals
@pytest.mark.parametrize("patch,msg", [
    ({"mesh": {"file": "/nonexistent/geometry.msh"}}, "Ağ dosyası"),
    ({"frequency_hz": -5.0}, "frequency_hz"),
    ({"solver": {"type": "cg"}}, "solver.type"),
    ({"solver": {"tol": 2.0}}, "solver.tol"),
    ({"excitation": {"polarizations": ["rhcp"]}}, "polarizations"),
    ({"excitation": {"theta_deg": {"start": 0, "stop": 10, "step": 0}}}, "step"),
    ({"formulation": {"type": "XFIE"}}, "formulation.type"),
])
def test_invalid_config(run_solver, meshes, patch, msg):
    cfg = job(meshes["sphere_ka1"])
    cfg.update(patch)
    r = run_solver(cfg)
    assert r.rc == 2
    assert [e["event"] for e in r.events][0] == "start"
    assert r.events[-1]["event"] == "error" and msg in r.events[-1]["message"]
    assert not r.output.exists() and not Path(str(r.output) + ".tmp").exists()


def test_malformed_json_and_missing_config(run_solver, solver_bin, tmp_path):
    r = run_solver({}, raw="{ not json")
    assert r.rc == 2 and r.events[-1]["event"] == "error"
    p = subprocess.run([str(solver_bin), "--config", str(tmp_path / "nope.json"), "--output", str(tmp_path / "o.h5")],
                       capture_output=True, text=True)
    assert p.returncode == 2 and json.loads(p.stdout.splitlines()[-1])["event"] == "error"
    p = subprocess.run([str(solver_bin)], capture_output=True, text=True)
    assert p.returncode == 2 and json.loads(p.stdout.splitlines()[-1])["event"] == "error"


def test_unsupported_combinations(run_solver, meshes):
    r = run_solver(job(meshes["plate"], formulation={"type": "CFIE"}, excitation=mono(0.0)))
    assert r.rc == 3 and "kapalı" in r.events[-1]["message"]
    r = run_solver(job(meshes["plate"], formulation={"type": "MFIE"}, excitation=mono(0.0)))
    assert r.rc == 3
    r = run_solver(job(meshes["sphere_ka1"], method="mlfma", solver={"type": "direct"}, excitation=mono(0.0)))
    assert r.rc == 3 and r.events[-1]["event"] == "error"


def test_garbage_mesh(run_solver, tmp_path):
    bad = tmp_path / "bad.stl"
    bad.write_text("this is not a mesh")
    r = run_solver(job(bad))
    assert r.rc == 2 and "Ağ dosyası" in r.events[-1]["message"]


@pytest.mark.parametrize("sig,code", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
@pytest.mark.parametrize("solver", ["direct", "gmres"])
def test_signal_cancellation(solver_bin, meshes, tmp_path, solver, sig, code):
    """SIGTERM/SIGINT while solving: prompt exit, error event, no (partial) result file."""
    cfgp = tmp_path / "job.json"
    out = tmp_path / "result.h5"
    cfgp.write_text(json.dumps(job(meshes["sphere_ka3"], solver={"type": solver, "tol": 1e-8},
                                   excitation=mono({"start": 0, "stop": 180, "step": 0.25}))))
    proc = subprocess.Popen([str(solver_bin), "--config", str(cfgp), "--output", str(out), "--threads", "2"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    seen = []
    try:
        for line in proc.stdout:  # wait until the solve stage is under way
            ev = json.loads(line)
            seen.append(ev)
            if ev["event"] == "excitation_done" and ev["excitation"] >= 3:
                break
        t0 = time.monotonic()
        proc.send_signal(sig)
        rest = proc.stdout.read()
        proc.wait(timeout=10)
        dt = time.monotonic() - t0
    finally:
        if proc.poll() is None:
            proc.kill()
    for line in rest.splitlines():
        seen.append(json.loads(line))
    assert proc.returncode == code
    assert dt < 3.0, f"took {dt:.2f}s to stop"
    assert seen[-1]["event"] == "error"
    assert not out.exists() and not Path(str(out) + ".tmp").exists()
    assert not any(e["event"] == "done" for e in seen)


def test_sigterm_during_setup(solver_bin, meshes, tmp_path):
    """SIGTERM during the (uninterruptible) matrix fill is handled by the watchdog."""
    cfgp = tmp_path / "job.json"
    out = tmp_path / "result.h5"
    cfgp.write_text(json.dumps(job(meshes["sphere_ka3"], excitation=mono(0.0))))
    proc = subprocess.Popen([str(solver_bin), "--config", str(cfgp), "--output", str(out), "--threads", "1"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.02)
    proc.send_signal(signal.SIGTERM)
    stdout, _ = proc.communicate(timeout=10)
    # may already have finished (tiny job) or have been stopped: never a partial file
    if proc.returncode != 0:
        assert proc.returncode == 143
        assert json.loads(stdout.splitlines()[-1])["event"] == "error"
        assert not out.exists() and not Path(str(out) + ".tmp").exists()


# --------------------------------------------------------------------------- validation/compare.py
def test_validation_compare_sphere(run_solver, meshes, tmp_path):
    r = run_solver(job(meshes["sphere_ka3"], excitation=mono({"start": 0, "stop": 180, "step": 20})))
    assert r.rc == 0, r.stderr
    p = subprocess.run([sys.executable, str(ROOT / "validation" / "compare.py"), str(r.output), "--reference", "mie",
                        "--radius", str(A_SPHERE), "--tol-db", "0.5", "--out", str(tmp_path / "cmp.png")],
                       capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}"})
    print(p.stdout, p.stderr)
    assert p.returncode == 0, p.stdout + p.stderr


# ------------------------------------------------------------------ coefficients / RWG / initial guess
def _coef_job(mesh, coeff, currents="none", **kw):
    exc = {"mode": "monostatic", "theta_deg": [0, 90], "phi_deg": [0, 90], "polarizations": ["theta", "phi"]}
    return job(mesh, excitation=exc, outputs={"save_currents": currents, "save_coefficients": coeff, **kw})


def test_save_coefficients_subsets(run_solver, meshes):
    full = run_solver(_coef_job(meshes["sphere_ka1"], True))
    assert full.rc == 0, full.stderr
    with ResultFile(full.output) as rf:
        assert rf.available_currents() == []  # save_currents none: no triangle_J, coefficients still written
        assert rf.available_coefficients() == list(range(8))
        n = r_n = rf.meta["n_unknowns"]
        idx, C = rf.coefficient_subset()
        assert C.shape == (8, n) and list(idx) == list(range(8)) and np.abs(C).max() > 0
        assert not rf.has_rwg
        ref = {e: rf.coefficients(e) for e in range(8)}
    for spec, want in [({"every": 3}, [0, 3, 6]), ([5, 1, 5], [1, 5]), ({"every": 1}, list(range(8))), (False, [])]:
        r = run_solver(_coef_job(meshes["sphere_ka1"], spec))
        assert r.rc == 0, r.stderr
        with ResultFile(r.output) as rf:
            assert rf.available_coefficients() == want
            for e in want:
                np.testing.assert_allclose(rf.coefficients(e), ref[e], rtol=1e-10, atol=1e-14)
            if not want:
                assert "currents/coefficients_re" not in rf._f and rf.coefficients(0) is None
    # independent of the triangle_J slots: save_currents=first + coefficients of excitations 2 and 7
    r = run_solver(_coef_job(meshes["sphere_ka1"], [2, 7], currents="first"))
    with ResultFile(r.output) as rf:
        assert rf.available_currents() == [0] and rf.available_coefficients() == [2, 7]
        np.testing.assert_allclose(rf.coefficients(7), ref[7], rtol=1e-10, atol=1e-14)
    bad = run_solver(_coef_job(meshes["sphere_ka1"], [8]))
    assert bad.rc != 0 and bad.events[-1]["event"] == "error"


def test_save_rwg_consistent_with_triangles(run_solver, meshes):
    r = run_solver(_coef_job(meshes["plate"], [0], save_rwg=True))   # open surface: boundary edges carry no unknown
    assert r.rc == 0, r.stderr
    r2 = run_solver(_coef_job(meshes["sphere_ka1"], False, save_rwg=True))
    for run in (r, r2):
        with ResultFile(run.output) as rf:
            assert rf.has_rwg
            v, t = rf.mesh()
            g = rf.rwg()
            n = rf.meta["n_unknowns"]
            assert all(a.shape == (n,) and a.dtype == np.int32 for a in g.values())
            tp, tm = g["tri_plus"], g["tri_minus"]
            assert (tp != tm).all() and tp.min() >= 0 and tm.max() < len(t)
            for key, tri in (("vert_plus", tp), ("vert_minus", tm)):
                assert all(g[key][i] in t[tri[i]] for i in range(n))
            for i in range(n):
                e = {g["edge_v0"][i], g["edge_v1"][i]}
                assert e <= set(t[tp[i]]) and e <= set(t[tm[i]])
                assert g["vert_plus"][i] not in e and g["vert_minus"][i] not in e
            # every interior edge appears exactly once, in a unique unknown
            keys = {tuple(sorted((int(a), int(b)))) for a, b in zip(g["edge_v0"], g["edge_v1"])}
            assert len(keys) == n
            counts: dict = {}
            for tri in t:
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    k = tuple(sorted((int(tri[a]), int(tri[b]))))
                    counts[k] = counts.get(k, 0) + 1
            assert keys == {k for k, c in counts.items() if c == 2}
            # orientation: edge v0->v1 runs counter-clockwise in T+
            for i in range(0, n, max(1, n // 50)):
                tri = list(t[tp[i]])
                a = tri.index(g["edge_v0"][i])
                assert tri[(a + 1) % 3] == g["edge_v1"][i]


def _write_guess(path, idx, C):
    import h5py
    with h5py.File(path, "w") as f:
        f["excitation_index"] = np.asarray(idx, dtype=np.int32)
        f["coeff_re"] = np.ascontiguousarray(C.real)
        f["coeff_im"] = np.ascontiguousarray(C.imag)


def test_initial_guess(run_solver, meshes, tmp_path):
    mesh = meshes["sphere_ka1"]
    base = dict(excitation=mono(0.0, pols=("theta",)), solver={"type": "gmres", "tol": 1e-8, "preconditioner": "none"})
    exact = run_solver(job(mesh, method="mom", outputs={"save_currents": "none", "save_coefficients": True}, **base))
    assert exact.rc == 0, exact.stderr
    with ResultFile(exact.output) as rf:
        x = rf.coefficients(0)
        sig_ref = rf.sigma_m2()
    cold_cfg = dict(solver={"type": "gmres", "tol": 1e-3, "preconditioner": "none"}, excitation=base["excitation"])
    cold = run_solver(job(mesh, method="mom", **cold_cfg))
    n_cold = cold.of("excitation_done")[0]["iterations"]
    assert n_cold >= 5

    gp = tmp_path / "exact.h5"
    _write_guess(gp, [0], x[None, :])
    cfg = {**cold_cfg, "solver": {**cold_cfg["solver"], "initial_guess": str(gp)}}
    warm = run_solver(job(mesh, method="mom", **cfg))
    assert warm.rc == 0, warm.stderr
    assert warm.of("excitation_done")[0]["iterations"] == 0
    with ResultFile(warm.output) as rf:
        np.testing.assert_allclose(rf.sigma_m2(), sig_ref, rtol=1e-5)

    rng = np.random.default_rng(0)
    pert = x * (1.0 + 0.05 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)))
    gp2 = tmp_path / "pert.h5"
    _write_guess(gp2, [0], pert[None, :])
    cfg["solver"]["initial_guess"] = str(gp2)
    pr = run_solver(job(mesh, method="mom", **cfg))
    assert pr.rc == 0, pr.stderr
    n_pert = pr.of("excitation_done")[0]["iterations"]
    print("\nDENSE GMRES iterations: cold", n_cold, "| exact guess 0 | 5% perturbed guess", n_pert)
    assert 0 < n_pert < n_cold, (n_pert, n_cold)

    # excitation not listed in the file -> normal cold start; wrong width / missing file -> input error
    gp3 = tmp_path / "other.h5"
    _write_guess(gp3, [5], x[None, :])
    cfg["solver"]["initial_guess"] = str(gp3)
    other = run_solver(job(mesh, method="mom", **cfg))
    assert other.of("excitation_done")[0]["iterations"] == n_cold
    gp4 = tmp_path / "short.h5"
    _write_guess(gp4, [0], x[None, :10])
    cfg["solver"]["initial_guess"] = str(gp4)
    bad = run_solver(job(mesh, method="mom", **cfg))
    assert bad.rc == 2 and bad.events[-1]["event"] == "error"
    cfg["solver"]["initial_guess"] = str(tmp_path / "nope.h5")
    assert run_solver(job(mesh, method="mom", **cfg)).rc == 2


def test_initial_guess_mlfma(run_solver, meshes, tmp_path):
    """The Krylov warm start also works through the MLFMA operator: a guess close to the solution needs fewer iterations."""
    if not _mlfma_available(run_solver, meshes):
        pytest.skip("MLFMA not built")
    mesh = meshes["sphere_ka3"]
    base = dict(method="mlfma", excitation=mono(0.0, pols=("theta",)),
                solver={"type": "gmres", "tol": 1e-3, "preconditioner": "none", "restart": 100})
    ref = run_solver(job(mesh, outputs={"save_currents": "none", "save_coefficients": True},
                         **{**base, "solver": {**base["solver"], "tol": 1e-6}}))
    assert ref.rc == 0, ref.stderr
    with ResultFile(ref.output) as rf:
        x = rf.coefficients(0)
    cold = run_solver(job(mesh, **base))
    n_cold = cold.of("excitation_done")[0]["iterations"]
    rng = np.random.default_rng(1)
    gp = tmp_path / "g.h5"
    _write_guess(gp, [0], (x * (1.0 + 0.05 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))))[None, :])
    warm = run_solver(job(mesh, **{**base, "solver": {**base["solver"], "initial_guess": str(gp)}}))
    assert warm.rc == 0, warm.stderr
    n_warm = warm.of("excitation_done")[0]["iterations"]
    print("\nMLFMA GMRES iterations: cold", n_cold, "| 5% perturbed guess", n_warm)
    assert n_warm < n_cold


def _operator_rows(path, name):
    import h5py
    with h5py.File(path, "r") as f:
        g = f["operator"]
        return np.asarray(g[f"{name}_index"]), np.asarray(g[f"{name}_re"]) + 1j * np.asarray(g[f"{name}_im"])


def test_operator_outputs(run_solver, meshes, tmp_path):
    """outputs.save_rhs / outputs.apply_operator / solver.type none: Z x_exact reproduces the RHS (dense and MLFMA)."""
    mesh = meshes["sphere_ka1"]
    exc = mono([0.0, 60.0], pols=("theta", "phi"))
    ref = run_solver(job(mesh, method="mom", excitation=exc, solver={"type": "direct"},
                         outputs={"save_currents": "none", "save_coefficients": True, "save_rhs": True}))
    assert ref.rc == 0, ref.stderr
    with ResultFile(ref.output) as rf:
        X = np.stack([rf.coefficients(e) for e in range(4)])
    ridx, V = _operator_rows(ref.output, "rhs")
    assert list(ridx) == [0, 1, 2, 3] and V.shape == X.shape
    vp = tmp_path / "x.h5"
    _write_guess(vp, [7, 3, 5, 1], X)                          # labels are free
    r = run_solver(job(mesh, method="mom", excitation=exc, solver={"type": "none"},
                       outputs={"save_currents": "none", "apply_operator": str(vp)}))
    assert r.rc == 0, r.stderr
    aidx, Y = _operator_rows(r.output, "applied")
    assert list(aidx) == [7, 3, 5, 1]
    assert np.max(np.linalg.norm(Y - V, axis=1) / np.linalg.norm(V, axis=1)) < 1e-8
    assert not r.of("excitation_done")
    with ResultFile(r.output) as rf:
        assert np.all(np.isnan(rf.sigma_m2()))
    bad = tmp_path / "short.h5"
    _write_guess(bad, [0], X[:1, :10])
    assert run_solver(job(mesh, method="mom", excitation=exc, solver={"type": "none"},
                          outputs={"apply_operator": str(bad)})).rc == 2
    if _mlfma_available(run_solver, meshes):
        m = run_solver(job(mesh, method="mlfma", excitation=exc, solver={"type": "none"},
                           outputs={"save_currents": "none", "apply_operator": str(vp), "save_rhs": True}))
        assert m.rc == 0, m.stderr
        _, Ym = _operator_rows(m.output, "applied")
        _, Vm = _operator_rows(m.output, "rhs")
        np.testing.assert_allclose(Vm, V, rtol=0, atol=1e-10 * np.abs(V).max())
        assert np.max(np.linalg.norm(Ym - V, axis=1) / np.linalg.norm(V, axis=1)) < 2e-2
