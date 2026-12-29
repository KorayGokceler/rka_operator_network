"""The mock solver runs only when it is asked for; without any solver the UI opens and a solve says why it fails."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.settings import MOCK_SOLVER, Settings, SolverMissing
from backend.tests.conftest import MONO_CFG, make_settings, wait_for


def test_environment_decides(monkeypatch, tmp_path):
    exe = tmp_path / "rka_solve"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("RKA_SOLVER_PATH", str(exe))
    monkeypatch.delenv("RKA_MOCK_SOLVER")
    s = Settings.from_env()
    assert s.solver_kind == "real" and s.solver_command() == [str(exe)]
    monkeypatch.setenv("RKA_SOLVER_PATH", str(tmp_path / "missing"))
    s = Settings.from_env()
    assert s.solver_kind == "none"
    with pytest.raises(SolverMissing, match="missing.*RKA_MOCK_SOLVER=1"):
        s.solver_command()
    for path in (exe, tmp_path / "missing"):                         # asked for: also when a real one exists
        monkeypatch.setenv("RKA_SOLVER_PATH", str(path))
        monkeypatch.setenv("RKA_MOCK_SOLVER", "1")
        s = Settings.from_env()
        assert s.solver_kind == "mock" and s.solver_command()[-1] == str(MOCK_SOLVER)


def test_without_a_solver_the_ui_opens_and_a_solve_fails(tmp_path, make_sphere, monkeypatch):
    monkeypatch.delenv("RKA_SOLVER_PATH")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>app</html>")
    with TestClient(create_app(make_settings(tmp_path, mock_solver=False, frontend_dist=dist))) as c:
        assert "app" in c.get("/").text
        assert c.get("/api/health").json()["solver"] == "none"
        gid = make_sphere(c)["id"]
        r = c.post("/api/jobs", json={"geometry_id": gid, "config": MONO_CFG})
        assert r.status_code in (200, 201), r.text
        job = wait_for(c, r.json()["id"])
        assert job["status"] == "failed"
        assert "Çözücü programı (rka_solve) bulunamadı" in job["error"] and "RKA_SOLVER_PATH" in job["error"]
