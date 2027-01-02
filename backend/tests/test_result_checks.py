"""Warnings on results: not converged, coarse mesh, open surface, stand-in solver, old files."""
from __future__ import annotations

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.results_checks import boundary_edges, result_warnings, texts
from rka_py.geometry.shapes import icosphere
from rka_py.io import ResultFile, write_result

from .conftest import MONO_CFG, find_real_solver, make_settings, wait_for

SOLVER = find_real_solver()


def _result(tmp_path, *, residuals, freq=3e7, triangles=None, config=None, version="0.0.0"):
    v, t = icosphere(0.5, 2)
    t = t if triangles is None else triangles(t)
    na = len(residuals) // 2
    return write_result(tmp_path / "r.h5", vertices=v, triangles=t, theta_deg=np.arange(na) * 10.0,
                        phi_deg=np.zeros(na), polarizations=["theta", "phi"], sigma_m2=np.ones((na, 2, 2)),
                        frequency_hz=freq, mode="monostatic", residuals=residuals, config=config,
                        solver_version=version)


def test_converged_closed_fine_result_has_no_warning(tmp_path):
    p = _result(tmp_path, residuals=[[0.5, 1e-4]] * 4, config={"solver": {"tol": 1e-3}})
    assert result_warnings(p) == []


def test_not_converged_is_judged_against_the_job_tolerance(tmp_path):
    p = _result(tmp_path, residuals=[[1e-4], [0.2], [5e-3], [1e-4]], config={"solver": {"tol": 1e-2}})
    (w,) = result_warnings(p)
    assert w["code"] == "not_converged" and w["count"] == 1 and w["total"] == 4 and w["indices"] == [1]
    assert w["excitations"][0]["polarization"] == "phi" and w["worst_residual"] == pytest.approx(0.2)
    assert "yakınsamadı" in texts(w, "tr") and "did not converge" in texts(w, "en")


@pytest.mark.parametrize("method, n, solver, advice", [
    ("mom", 9000, {"type": "auto"}, "mesh"),                                     # dense "auto" is the direct solver
    ("mom", 9000, {"type": "gmres", "preconditioner": "block_jacobi"}, "direct"),
    ("mlfma", 9000, {"type": "auto"}, "direct"),
    ("mlfma", 90000, {"type": "auto", "preconditioner": "none"}, "auto_precond"),
    ("mlfma", 90000, {"type": "auto", "preconditioner": "auto"}, "max_iter"),
])
def test_not_converged_says_what_to_do(tmp_path, method, n, solver, advice):
    p = _result(tmp_path, residuals=[[0.2], [1e-4]], config={"solver": {"tol": 1e-3, **solver}})
    with h5py.File(p, "a") as f:
        f["meta"].attrs["method"], f["meta"].attrs["n_unknowns"] = method, n
    (w,) = result_warnings(p)
    assert w["advice"] == advice
    assert texts(w, "tr") != texts({**w, "advice": "other"}, "tr") or advice == "max_iter"
    assert "{" not in texts(w, "tr") + texts(w, "en")


def test_fallback_preconditioner_with_mlfma_is_reported(tmp_path):
    p = _result(tmp_path, residuals=[[1e-4]] * 2)
    with h5py.File(p, "a") as f:
        f["convergence"].attrs["fallback_from_excitation"] = 0
        f["meta"].attrs["method"] = "mom"
    assert result_warnings(p) == []                                  # dense: no MLFMA error to amplify
    with h5py.File(p, "a") as f:
        f["meta"].attrs["method"] = "mlfma"
    (w,) = result_warnings(p)
    assert w["code"] == "sensitive" and "MLFMA" in texts(w, "tr") and "MLFMA" in texts(w, "en")


def test_solver_flag_and_tolerance_attribute_win(tmp_path):
    p = _result(tmp_path, residuals=[[1e-4], [1e-4]])
    with h5py.File(p, "a") as f:
        f["convergence"].create_dataset("converged", data=np.array([1, 0], np.uint8))
        f["meta"].attrs["tolerance"] = 1e-5
    (w,) = result_warnings(p)
    assert w["indices"] == [1] and w["tolerance"] == 1e-5


def test_coarse_open_and_stand_in(tmp_path):
    p = _result(tmp_path, residuals=[[1e-4]] * 2, freq=3e9, triangles=lambda t: t[1:], version="0.0.0-mock")
    codes = [w["code"] for w in result_warnings(p)]
    assert codes == ["mock_solver", "mesh_coarse", "open_mesh"]
    assert boundary_edges(icosphere(0.5, 1)[1]) == 0


def test_unreadable_file_says_it_was_not_checked(tmp_path):
    bad = tmp_path / "x.h5"
    bad.write_bytes(b"not a result")
    assert result_warnings(bad) == [{"code": "check_failed"}]


def test_provenance_of_an_old_file_is_empty_not_invented(tmp_path):
    p = _result(tmp_path, residuals=[[1e-4]] * 2)
    with ResultFile(p) as rf:
        prov = rf.provenance()
    assert prov["solver_version"] == "0.0.0" and prov["git_commit"] is None and prov["mesh_sha256"] is None


def test_job_carries_warnings_and_old_jobs_get_them_once(tmp_path):
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        g = client.post("/api/geometries/generate", json={
            "shape": "sphere", "params": {"radius": 0.5}, "mesh": {"edge_length_m": 0.1}}).json()
        r = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG})
        job = wait_for(client, r.json()["id"])
        assert job["status"] == "completed", job
        assert [w["code"] for w in job["warnings"]] == ["mock_solver"]
        checks = client.get(f"/api/jobs/{job['id']}/results/checks").json()
        assert checks["warnings"] == job["warnings"] and checks["provenance"]["solver_version"].endswith("-mock")
        rcs = client.get(f"/api/jobs/{job['id']}/results/rcs").json()
        assert rcs["unconverged"] == []
        del client.app.state.rka.store.jobs[job["id"]]["warnings"]     # as stored by an earlier version
        assert client.get("/api/jobs").json()[0]["warnings"] == job["warnings"]


@pytest.mark.real_solver
@pytest.mark.skipif(SOLVER is None, reason="rka_solve binary not built")
def test_two_iterations_warn_and_a_normal_sphere_does_not(tmp_path):
    settings = make_settings(tmp_path, solver_path=SOLVER, threads=2)
    with TestClient(create_app(settings)) as client:
        g = client.post("/api/geometries/generate", json={
            "shape": "sphere", "params": {"radius": 0.15},
            "mesh": {"frequency_hz": 1e9, "elements_per_wavelength": 10}}).json()
        cfg = {"frequency_hz": 1e9, "excitation": {"mode": "monostatic", "theta_deg": [0, 90], "phi_deg": 0,
                                                   "polarizations": ["theta"]}}
        short = {**cfg, "method": "mom", "solver": {"type": "gmres", "preconditioner": "none", "max_iter": 2}}
        jobs = [wait_for(client, client.post("/api/jobs", json={"geometry_id": g["id"], "config": c}).json()["id"],
                         timeout=300) for c in (short, cfg)]
        assert [j["status"] for j in jobs] == ["completed", "completed"], jobs
        (w,) = jobs[0]["warnings"]
        assert w["code"] == "not_converged" and w["count"] == 2 and w["advice"] == "direct"
        assert jobs[1]["warnings"] == []
        rcs = client.get(f"/api/jobs/{jobs[0]['id']}/results/rcs").json()
        assert rcs["unconverged"] == [0, 1]
