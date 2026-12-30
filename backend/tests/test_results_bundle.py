"""Results bundle: checksums, no local path, optional geometry, and the solver reproduces it."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app

from .conftest import find_real_solver, make_settings, wait_for

SOLVER = find_real_solver()


def _solve(client):
    g = client.post("/api/geometries/generate", json={"shape": "sphere", "params": {"radius": 0.5},
                                                       "mesh": {"edge_length_m": 0.1}}).json()
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "name": "küre", "config": {
        "frequency_hz": 3e8, "excitation": {"mode": "monostatic", "theta_deg": [0, 90], "phi_deg": 0,
                                            "polarizations": ["theta", "phi"]}}})
    assert job.status_code == 200, job.text
    assert wait_for(client, job.json()["id"])["status"] == "completed"
    return job.json()["id"]


def _unpack(client, jid, folder, **params):
    r = client.get(f"/api/jobs/{jid}/bundle", params=params)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(folder)
        names = set(z.namelist())
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    assert {p.name for p in folder.iterdir()} == names
    return names


def _no_local_path(folder, root):
    for p in folder.iterdir():
        assert str(root).encode() not in p.read_bytes(), p.name


def test_bundle_with_and_without_geometry(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "app"))) as client:
        jid = _solve(client)
        names = _unpack(client, jid, tmp_path / "full")
        mesh = next(n for n in names if n.startswith("mesh."))
        assert {"job.json", "result.h5", "rcs.csv", "provenance.json", "warnings.json", "OKUBENI.txt"} <= names
        _no_local_path(tmp_path / "full", tmp_path)
        assert json.loads((tmp_path / "full" / "job.json").read_text())["mesh"]["file"] == mesh
        with h5py.File(tmp_path / "full" / "result.h5") as f:
            assert "mesh" in f and str(tmp_path) not in str(dict(f["meta"].attrs))
        head, *rows = (tmp_path / "full" / "rcs.csv").read_text().splitlines()
        assert head.startswith("frequency_hz,incidence_theta_deg") and len(rows) == 2 * 2 * 2
        provenance = json.loads((tmp_path / "full" / "provenance.json").read_text())
        assert provenance["mesh_included"] and len(provenance["mesh_file_sha256"]) == 64
        assert "PEC" in (tmp_path / "full" / "OKUBENI.txt").read_text(encoding="utf-8")

        names = _unpack(client, jid, tmp_path / "bare", mesh=False)
        assert not any(n.startswith("mesh.") for n in names)
        with h5py.File(tmp_path / "bare" / "result.h5") as f:
            assert "mesh" not in f and "rcs" in f
        _no_local_path(tmp_path / "bare", tmp_path)
        assert client.get("/api/jobs/j_missing/bundle").status_code == 404


@pytest.mark.real_solver
@pytest.mark.skipif(SOLVER is None, reason="rka_solve binary not built")
def test_the_solver_reproduces_the_bundle(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "app", solver_path=SOLVER, threads=2))) as client:
        _unpack(client, _solve(client), tmp_path / "b")
    subprocess.run([str(SOLVER), "--config", "job.json", "--output", "again.h5"], cwd=tmp_path / "b", check=True,
                   capture_output=True, timeout=100)
    with h5py.File(tmp_path / "b" / "result.h5") as a, h5py.File(tmp_path / "b" / "again.h5") as b:
        s1, s2 = a["rcs/sigma_m2"][...], b["rcs/sigma_m2"][...]
    strong = s1 > s1.max() * 1e-3
    assert np.abs(10 * np.log10(s1[strong] / s2[strong])).max() < 0.01
