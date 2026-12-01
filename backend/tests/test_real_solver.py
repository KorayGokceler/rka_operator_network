"""Opt-in end-to-end test with the real C++ solver: `python -m pytest backend/tests -m real_solver`."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from .conftest import find_real_solver, make_settings, wait_for

pytestmark = pytest.mark.real_solver

SOLVER = find_real_solver()


@pytest.mark.skipif(SOLVER is None, reason="rka_solve binary not built")
def test_real_solver_sphere_matches_mie(tmp_path):
    settings = make_settings(tmp_path, solver_path=SOLVER, threads=2, gen_timeout_s=120.0)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").json()["solver"] == "real"
        radius, freq = 0.15, 1e9
        g = client.post("/api/geometries/generate", json={
            "shape": "sphere", "params": {"radius": radius},
            "mesh": {"frequency_hz": freq, "elements_per_wavelength": 10}}).json()
        cfg = {"frequency_hz": freq,
               "excitation": {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 180, "step": 30},
                              "phi_deg": 0, "polarizations": ["theta"]}}
        r = client.post("/api/jobs", json={"geometry_id": g["id"], "name": "real", "config": cfg})
        assert r.status_code == 200, r.text
        job = wait_for(client, r.json()["id"], timeout=300)
        assert job["status"] == "completed", job
        res = client.get(f"/api/jobs/{job['id']}/results/rcs",
                         params={"tx": "theta", "rx": "theta", "excitation_phi_deg": 0}).json()
        assert res["theta_deg"] == [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
        mie = client.get("/api/reference/mie", params={
            "radius_m": radius, "frequency_hz": freq, "mode": "monostatic"}).json()["sigma_dbsm"]
        for th, db in zip(res["theta_deg"], res["sigma_dbsm"]):
            assert db == pytest.approx(mie, abs=0.5), f"theta={th}"
        conv = client.get(f"/api/jobs/{job['id']}/results/convergence").json()["excitations"]
        assert len(conv) == 7 and all(e["iterations"] == 1 for e in conv)
