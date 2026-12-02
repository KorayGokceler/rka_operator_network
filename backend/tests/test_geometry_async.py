"""Asynchronous geometry processing: upload returns at once, polling, re-mesh, 409 rules, recovery."""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import geometry_service as gs
from backend.app.main import create_app
from rka_py.geometry import edge_length_for

from .conftest import MONO_CFG, make_settings, wait_geometry


def _cad_bytes(tmp_path: Path, ext: str = ".step") -> bytes:
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(0, 0, 0, 100, 150, 200)    # mm
        gmsh.model.occ.synchronize()
        gmsh.write(str(tmp_path / f"box{ext}"))
    finally:
        gmsh.finalize()
    return (tmp_path / f"box{ext}").read_bytes()


def _upload(client: TestClient, data: bytes, name: str = "box.step", edge: str = "0.05", **form: str) -> dict[str, Any]:
    r = client.post("/api/geometries/upload", files={"file": (name, data)}, data={"edge_length_m": edge, **form})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Hold every CAD worker run (after a fake "heal 2/6" progress line) until the gate is opened."""
    ev = threading.Event()
    real = gs.run_worker_raw

    async def slow(settings: Any, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        if request["op"] in ("cad", "cad_remesh"):
            cb = kw.get("on_progress")
            if cb:
                cb({"stage": "heal", "message": "Onarım denemesi 2/6", "fraction": 0.4, "attempt": 2, "n_attempts": 6})
            while not ev.is_set():          # cancellable wait (server shutdown / delete)
                await asyncio.sleep(0.02)
        return await real(settings, request, **kw)

    monkeypatch.setattr(gs, "run_worker_raw", slow)
    return ev


def _wait_stage(client: TestClient, gid: str, stage: str, timeout: float = 10.0) -> dict[str, Any]:
    t0 = time.time()
    while True:
        g = client.get(f"/api/geometries/{gid}").json()
        if (g["progress"] or {}).get("stage") == stage:
            return g
        assert time.time() - t0 < timeout, g
        time.sleep(0.02)


def test_cad_upload_returns_processing_then_ready(client, tmp_path, gate):
    t0 = time.time()
    g = _upload(client, _cad_bytes(tmp_path))
    assert time.time() - t0 < 5
    assert g["status"] == "processing" and g["error"] is None
    assert g["source"] == "uploaded" and g["edge_length_m"] == 0.05 and g["n_triangles"] == 0
    assert set(g["progress"]) == {"stage", "message", "fraction", "attempt", "n_attempts"}
    # the geometry is listed immediately and exposes the streamed worker progress
    assert [x["status"] for x in client.get("/api/geometries").json()] == ["processing"]
    p = _wait_stage(client, g["id"], "heal")["progress"]
    assert p["attempt"] == 2 and p["n_attempts"] == 6 and p["fraction"] == pytest.approx(0.4)
    # mesh dependent endpoints: 409 with a Turkish message
    for path in ("mesh", "mesh.bin", "estimate?frequency_hz=1e9"):
        r = client.get(f"/api/geometries/{g['id']}/{path}")
        assert r.status_code == 409 and "işleniyor" in r.json()["detail"], path
    r = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG})
    assert r.status_code == 409 and "işleniyor" in r.json()["detail"]
    r = client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.02})
    assert r.status_code == 409
    gate.set()
    done = wait_geometry(client, g["id"])
    assert done["status"] == "ready" and done["progress"]["stage"] == "done" and done["progress"]["fraction"] == 1.0
    assert done["closed"] and done["n_triangles"] > 0 and done["cad_report"]["closed"] is True
    assert client.get(f"/api/geometries/{g['id']}/mesh.bin").status_code == 200
    assert client.get(f"/api/geometries/{g['id']}/estimate", params={"frequency_hz": 1e9}).status_code == 200
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG})
    assert job.status_code == 200, job.text


def test_real_worker_streams_progress(client, tmp_path):
    g = _upload(client, _cad_bytes(tmp_path))
    seen = set()
    t0 = time.time()
    while time.time() - t0 < 120:
        cur = client.get(f"/api/geometries/{g['id']}").json()
        seen.add((cur["progress"] or {}).get("stage"))
        if cur["status"] != "processing":
            break
        time.sleep(0.02)
    assert cur["status"] == "ready", cur
    assert "done" in seen and len(seen - {"done"}) >= 1    # at least one intermediate stage was observed
    # persisted in meta.json as well
    store = client.app.state.rka.store
    assert store.geometries[g["id"]]["progress"]["stage"] == "done"


def test_remesh_cad_uses_cached_healed_shape(client, tmp_path):
    g = _upload(client, _cad_bytes(tmp_path), edge="0.05")
    g = wait_geometry(client, g["id"])
    gdir = client.app.state.rka.store.geometry_dir(g["id"])
    assert (gdir / "healed.brep").is_file() and (gdir / "healed.json").is_file()
    n_coarse = g["n_triangles"]
    # by edge length: returns immediately, processing, then ready with a finer mesh and no healing ladder
    t0 = time.time()
    r = client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.02})
    assert r.status_code == 200, r.text
    assert time.time() - t0 < 5 and r.json()["status"] == "processing"
    assert client.get(f"/api/geometries/{g['id']}/mesh").status_code == 409
    g2 = wait_geometry(client, g["id"])
    assert g2["status"] == "ready" and g2["edge_length_m"] == 0.02 and g2["n_triangles"] > 1.3 * n_coarse
    assert g2["cad_report"]["from_cache"] is True and g2["cad_report"]["timings"]["heal"] == 0.0
    assert g2["cad_report"]["closed"] and g2["max_edge_m"] <= 1.35 * 0.02  # gmsh max edge ≈ 1.3× requested
    assert client.get(f"/api/geometries/{g['id']}/mesh").status_code == 200
    # by frequency
    r = client.post(f"/api/geometries/{g['id']}/remesh", json={"frequency_hz": 5e9, "elements_per_wavelength": 8})
    assert r.status_code == 200
    g3 = wait_geometry(client, g["id"])
    assert g3["status"] == "ready" and g3["mesh_frequency_hz"] == 5e9 and g3["elements_per_wavelength"] == 8
    assert g3["edge_length_m"] == pytest.approx(edge_length_for(5e9, 8))
    # forced re-heal runs the whole ladder again
    r = client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.03, "reheal": True})
    assert r.status_code == 200
    g4 = wait_geometry(client, g["id"])
    assert g4["cad_report"]["from_cache"] is False and g4["cad_report"]["timings"]["heal"] >= 0.0
    # a job on the re-meshed geometry uses the new mesh
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG})
    assert job.status_code == 200


def test_remesh_generated_and_validation(client, tmp_path, make_sphere):
    sph = make_sphere(client, radius=0.5, edge=0.2)
    r = client.post(f"/api/geometries/{sph['id']}/remesh", json={"edge_length_m": 0.1})
    assert r.status_code == 200 and r.json()["status"] == "processing"
    g = wait_geometry(client, sph["id"])
    assert g["status"] == "ready" and g["edge_length_m"] == pytest.approx(0.1) and g["n_triangles"] > sph["n_triangles"]
    assert g["params"] == {"radius": 0.5} and g["mesh_frequency_hz"] is None
    r = client.post(f"/api/geometries/{sph['id']}/remesh", json={"frequency_hz": 1e9, "elements_per_wavelength": 3})
    g = wait_geometry(client, sph["id"])
    assert g["mesh_frequency_hz"] == 1e9 and g["status"] == "ready"
    # validation
    assert client.post(f"/api/geometries/{sph['id']}/remesh", json={}).status_code == 422
    assert client.post(f"/api/geometries/{sph['id']}/remesh", json={"edge_length_m": -1}).status_code == 422
    assert client.post("/api/geometries/g_nope/remesh", json={"edge_length_m": 0.1}).status_code == 404
    # plain mesh uploads cannot be re-meshed
    from rka_py.geometry import generate, write_obj, load_mesh
    src = tmp_path / "c.msh"
    generate("cube", {}, 0.25, str(src))
    v, t = load_mesh(str(src))
    write_obj(str(tmp_path / "c.obj"), v, t)
    up = client.post("/api/geometries/upload", files={"file": ("c.obj", (tmp_path / "c.obj").read_bytes())}).json()
    assert up["status"] in ("processing", "ready")
    up = wait_geometry(client, up["id"])
    r = client.post(f"/api/geometries/{up['id']}/remesh", json={"edge_length_m": 0.1})
    assert r.status_code == 422 and "yeniden" in r.json()["detail"]


def test_remesh_blocked_while_jobs_use_the_geometry(client, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    g = make_sphere(client)
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    r = client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.2})
    assert r.status_code == 409 and job["id"] in r.json()["detail"]
    client.delete(f"/api/jobs/{job['id']}")


def test_failed_remesh_keeps_previous_mesh(client, tmp_path, monkeypatch):
    g = wait_geometry(client, _upload(client, _cad_bytes(tmp_path))["id"])
    real = gs.run_worker_raw

    async def boom(settings: Any, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        raise gs.WorkerError("Geometri işlenemedi: deneme hatası")

    monkeypatch.setattr(gs, "run_worker_raw", boom)
    assert client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.02}).status_code == 200
    bad = wait_geometry(client, g["id"])
    assert bad["status"] == "failed" and "deneme hatası" in bad["error"]
    monkeypatch.setattr(gs, "run_worker_raw", real)
    # a failed geometry can be re-meshed again; the old mesh files were never touched
    assert client.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.01}).status_code == 200
    ok = wait_geometry(client, g["id"])
    assert ok["status"] == "ready" and ok["error"] is None


def test_one_heavy_geometry_job_at_a_time(client, tmp_path, gate):
    data = _cad_bytes(tmp_path)
    a = _upload(client, data)
    b = _upload(client, data)
    _wait_stage(client, a["id"], "heal")
    time.sleep(0.2)
    assert client.get(f"/api/geometries/{b['id']}").json()["progress"]["stage"] == "queued"
    # small mesh uploads and shape generation do not wait behind CAD jobs
    r = client.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.3}})
    assert r.status_code == 200 and r.json()["status"] == "ready"
    gate.set()
    assert wait_geometry(client, a["id"])["status"] == "ready"
    assert wait_geometry(client, b["id"])["status"] == "ready"


def test_delete_while_processing(client, tmp_path, settings, gate):
    g = _upload(client, _cad_bytes(tmp_path))
    _wait_stage(client, g["id"], "heal")
    assert client.delete(f"/api/geometries/{g['id']}").json()["deleted"] is True
    assert client.get(f"/api/geometries/{g['id']}").status_code == 404
    assert not (settings.data_dir / "geometries" / g["id"]).exists()
    gate.set()


def test_restart_recovery_of_processing_geometries(settings, tmp_path, gate):
    data = _cad_bytes(tmp_path)
    with TestClient(create_app(settings)) as c1:
        g = _upload(c1, data)
        _wait_stage(c1, g["id"], "heal")
        ready = c1.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.3}}).json()
        assert c1.get(f"/api/geometries/{g['id']}").json()["status"] == "processing"
    # "server restart": the interrupted geometry is marked failed, ready ones are untouched
    gate.set()
    with TestClient(create_app(settings)) as c2:
        got = c2.get(f"/api/geometries/{g['id']}").json()
        assert got["status"] == "failed" and "sunucu yeniden başlatıldı" in got["error"]
        assert c2.get(f"/api/geometries/{g['id']}/mesh").status_code == 409
        assert c2.get(f"/api/geometries/{ready['id']}").json()["status"] == "ready"
        # the original file is still there: re-mesh retries the import
        assert c2.post(f"/api/geometries/{g['id']}/remesh", json={"edge_length_m": 0.01}).status_code == 200
        assert wait_geometry(c2, g["id"])["status"] == "ready"


def test_legacy_geometry_without_status_is_ready(client):
    g = client.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.3}}).json()
    store = client.app.state.rka.store
    meta = dict(store.geometries[g["id"]])
    for k in ("status", "progress", "error"):
        meta.pop(k, None)
    store.geometries[g["id"]] = meta
    got = client.get(f"/api/geometries/{g['id']}").json()
    assert got["status"] == "ready" and got["progress"] is None and got["error"] is None
    assert client.get(f"/api/geometries/{g['id']}/mesh").status_code == 200


def test_remesh_falls_back_to_the_full_ladder_when_the_cache_is_not_closed():
    """The cached tolerance can leave gaps at a much finer size: the worker then redoes the ladder."""
    from backend.app import geom_worker

    calls: list[str] = []

    class Geo:
        @staticmethod
        def remesh_cad(healed, edge, scale, progress=None):
            calls.append("remesh")
            return "v0", "t0", {"closed": False, "warnings": []}

        @staticmethod
        def import_cad(path, edge, scale, heal=True, time_budget_s=None, progress=None, healed_path=None):
            calls.append(f"import:{path}:{healed_path}")
            return "v1", "t1", {"closed": True, "warnings": ["x"], "from_cache": False}

    req = {"healed_path": "h.brep", "edge_length_m": 0.01, "scale": 1.0, "expect_closed": True,
           "fallback_path": "orig.igs", "healed_new_path": "healed_new.brep"}
    v, t, rep = geom_worker.remesh_with_fallback(Geo, req)
    assert (v, t) == ("v1", "t1") and calls == ["remesh", "import:orig.igs:healed_new.brep"]
    assert rep["closed"] and "yeniden çalıştırıldı" in rep["warnings"][0]
    # previously open surfaces (or no original) are never re-healed on every re-mesh
    calls.clear()
    v, t, rep = geom_worker.remesh_with_fallback(Geo, {**req, "expect_closed": False})
    assert (v, t) == ("v0", "t0") and calls == ["remesh"]


def test_upload_wait_true_blocks_until_ready(client, tmp_path):
    r = client.post("/api/geometries/upload", files={"file": ("box.step", _cad_bytes(tmp_path))},
                    data={"edge_length_m": "0.05", "wait": "true"})
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["status"] == "ready" and g["n_triangles"] > 0 and g["cad_report"]["closed"]
