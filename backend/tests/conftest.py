"""Shared fixtures: an isolated app (own data dir, mock solver) driven by TestClient."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.app.main import create_app  # noqa: E402
from backend.app.settings import Settings  # noqa: E402

TERMINAL = ("completed", "failed", "cancelled")


def make_settings(tmp_path: Path, **kw: Any) -> Settings:
    base = dict(data_dir=tmp_path / "data", solver_path=None, max_jobs=1, threads=1, kill_timeout_s=2.0,
                frontend_dist=None, gen_timeout_s=120.0)
    base["mock_solver"] = kw.get("solver_path") is None
    base.update(kw)
    return Settings(**base)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "real_solver: runs the real rka_solve binary (opt-in: `pytest -m real_solver`)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """real_solver tests only run when selected with `-m real_solver`; default runs are mock-only."""
    if "real_solver" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="opt-in: run with `-m real_solver`")
    for item in items:
        if "real_solver" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _fast_mock(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    monkeypatch.setenv("RKA_MOCK_SPEED", "50")
    monkeypatch.delenv("RKA_MOCK_FAIL", raising=False)
    if "real_solver" not in request.keywords:
        # Settings.from_env() must never auto-discover build/**/rka_solve in the mock-based suite.
        # Tests that build Settings explicitly use make_settings(solver_path=None) -> mock as well.
        monkeypatch.setenv("RKA_MOCK_SOLVER", "1")
        monkeypatch.setenv("RKA_SOLVER_PATH", "/nonexistent/rka_solve")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def wait_for(client: TestClient, job_id: str, statuses: tuple[str, ...] = TERMINAL,
             timeout: float = 60.0) -> dict[str, Any]:
    t0 = time.time()
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        if time.time() - t0 > timeout:
            raise AssertionError(f"timeout waiting for {statuses}; last job state: {job}")
        time.sleep(0.05)


def wait_geometry(client: TestClient, gid: str, statuses: tuple[str, ...] = ("ready", "failed"),
                  timeout: float = 120.0) -> dict[str, Any]:
    """Poll GET /api/geometries/{id} until its status is one of ``statuses``."""
    t0 = time.time()
    while True:
        g = client.get(f"/api/geometries/{gid}").json()
        if g["status"] in statuses:
            return g
        if time.time() - t0 > timeout:
            raise AssertionError(f"timeout waiting for {statuses}; last geometry state: {g}")
        time.sleep(0.05)


def find_real_solver() -> Path | None:
    """The real rka_solve binary (RKA_SOLVER_PATH or build/**), or None."""
    from backend.app.settings import find_solver
    return find_solver()


@pytest.fixture
def make_sphere() -> Callable[..., dict[str, Any]]:
    def _make(client: TestClient, radius: float = 0.5, edge: float = 0.1) -> dict[str, Any]:
        r = client.post("/api/geometries/generate", json={
            "shape": "sphere", "params": {"radius": radius}, "mesh": {"edge_length_m": edge}})
        assert r.status_code == 200, r.text
        return r.json()
    return _make


MONO_CFG = {
    "frequency_hz": 3e8,
    "excitation": {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 10, "step": 5}, "phi_deg": 0,
                   "polarizations": ["theta", "phi"]},
}
