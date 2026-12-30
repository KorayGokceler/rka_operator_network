"""End-to-end API tests against the mock solver."""
from __future__ import annotations

import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.targets import procs
from backend.app.main import create_app
from rka_py.analytic import mie_pec_bistatic, mie_pec_monostatic
from rka_py.io import ResultFile

from .conftest import MONO_CFG, TERMINAL, make_settings, wait_for, wait_geometry


def collect_events(client: TestClient, job_id: str) -> list[dict]:
    events = []
    with client.websocket_connect(f"/api/jobs/{job_id}/events") as ws:
        while True:
            try:
                ev = ws.receive_json()
            except WebSocketDisconnect:
                break
            events.append(ev)
            if ev.get("event") == "status" and ev["status"] in TERMINAL:
                break
    return events


def test_health_system_shapes(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["solver"] == "mock" and h["version"] == "0.2.0"
    s = client.get("/api/system").json()
    assert s["cpu_count"] >= 1 and s["memory_total_bytes"] > 0
    shapes = client.get("/api/geometries/shapes").json()
    names = {x["shape"] for x in shapes}
    assert {"sphere", "plate", "cube", "cylinder", "ogive"} <= names
    assert client.get("/api/geometries").json() == []


def test_monostatic_flow(client, make_sphere):
    g = make_sphere(client, 0.5, 0.1)
    assert g["id"].startswith("g_") and g["source"] == "generated" and g["closed"] is True
    assert g["n_triangles"] > 100 and abs(g["bbox_max"][2] - 0.5) < 1e-3
    assert g["params"]["radius"] == 0.5

    est = client.get(f"/api/geometries/{g['id']}/estimate", params={"frequency_hz": 3e8}).json()
    assert est["n_unknowns"] > 0 and est["mesh_ok"] in (True, False) and "warnings" in est

    # mesh endpoints
    m = client.get(f"/api/geometries/{g['id']}/mesh").json()
    assert len(m["vertices"]) == 3 * g["n_vertices"] and len(m["triangles"]) == 3 * g["n_triangles"]
    b = client.get(f"/api/geometries/{g['id']}/mesh.bin").content
    nv, nt = struct.unpack("<II", b[:8])
    assert (nv, nt) == (g["n_vertices"], g["n_triangles"]) and len(b) == 8 + 12 * nv + 12 * nt

    r = client.post("/api/jobs", json={"geometry_id": g["id"], "name": "mono", "config": MONO_CFG})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] in ("queued", "running") and job["name"] == "mono"
    # defaults were filled
    assert job["config"]["solver"]["tol"] == 1e-3 and job["config"]["formulation"]["type"] == "auto"
    assert "mesh" not in job["config"]

    events = collect_events(client, job["id"])
    kinds = [e["event"] for e in events]
    assert kinds[0] == "status" and events[0]["status"] == "queued"
    for k in ("start", "mesh", "setup", "stage", "progress", "excitation_done", "done"):
        assert k in kinds, k
    assert kinds.count("excitation_done") == 6
    assert events[-1] == {"event": "status", "status": "completed"}
    assert [e["status"] for e in events if e["event"] == "status"] == ["queued", "running", "completed"]

    job = wait_for(client, job["id"])
    assert job["status"] == "completed", job
    assert job["progress"]["fraction"] == 1.0
    assert job["mesh_info"]["n_triangles"] == g["n_triangles"]
    assert job["setup_info"]["method"] == "mom"
    assert job["summary"]["seconds"] > 0 and job["summary"]["peak_memory_bytes"] > 0
    assert job["started_at"] and job["finished_at"]

    # late subscriber: full replay then close
    replay = collect_events(client, job["id"])
    assert [e["event"] for e in replay] == kinds

    jid = job["id"]
    res = client.get(f"/api/jobs/{jid}/results/rcs", params={"tx": "theta", "rx": "theta",
                                                              "excitation_phi_deg": 0}).json()
    assert res["mode"] == "monostatic" and res["theta_deg"] == [0.0, 5.0, 10.0]
    mie = float(mie_pec_monostatic(0.5, 3e8))
    assert res["sigma_m2"] == pytest.approx([mie] * 3, rel=2e-3)
    assert res["sigma_dbsm"][0] == pytest.approx(10 * math.log10(mie), abs=0.01)
    cross = client.get(f"/api/jobs/{jid}/results/rcs", params={"tx": "theta", "rx": "phi"}).json()
    assert max(cross["sigma_dbsm"]) <= -300

    allr = client.get(f"/api/jobs/{jid}/results/rcs/all").json()
    assert set(allr["series"]) == {"theta_theta", "phi_theta", "theta_phi", "phi_phi"}
    assert len(allr["series"]["phi_phi"]["sigma_dbsm"]) == 3

    cur = client.get(f"/api/jobs/{jid}/results/currents").json()
    assert cur["excitation"] == 0 and cur["available"] == [0]
    assert len(cur["magnitude"]) == g["n_triangles"] and cur["max"] > 0 and cur["min"] == 0.0  # shadow side = 0
    assert cur["max"] == pytest.approx(2 / 376.730313, rel=0.05)
    curv = client.get(f"/api/jobs/{jid}/results/currents", params={"excitation": 0, "vectors": "true"}).json()
    assert len(curv["real"]) == 3 * g["n_triangles"] == len(curv["imag"])
    assert client.get(f"/api/jobs/{jid}/results/currents", params={"excitation": 3}).status_code == 404

    conv = client.get(f"/api/jobs/{jid}/results/convergence").json()["excitations"]
    assert len(conv) == 6 and conv[1]["polarization"] == "phi" and conv[2]["theta_deg"] == 5.0
    assert conv[0]["iterations"] == len(conv[0]["residuals"]) > 3
    assert conv[0]["residuals"][-1] < 1e-3 < conv[0]["residuals"][0]

    dl = client.get(f"/api/jobs/{jid}/results/download")
    assert dl.status_code == 200
    p = Path(client.app.state.rka.store.job_dir(jid)) / "dl.h5"
    p.write_bytes(dl.content)
    with ResultFile(p) as rf:
        assert rf.frequency_hz == 3e8 and rf.n_excitations == 6 and rf.config["frequency_hz"] == 3e8

    assert [j["id"] for j in client.get("/api/jobs").json()] == [jid]
    # delete finished job and geometry
    assert client.delete(f"/api/jobs/{jid}").json()["deleted"] is True
    assert client.get(f"/api/jobs/{jid}").status_code == 404
    assert client.delete(f"/api/geometries/{g['id']}").json()["deleted"] is True
    assert client.get(f"/api/geometries/{g['id']}").status_code == 404


def test_bistatic_flow(client, make_sphere):
    g = make_sphere(client, 0.5, 0.1)
    cfg = {"frequency_hz": 3e8,
           "excitation": {"mode": "bistatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]},
           "observation": {"theta_deg": {"start": 0, "stop": 180, "step": 10}, "phi_deg": 0},
           "outputs": {"save_currents": "none"}}
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": cfg}).json()
    job = wait_for(client, job["id"])
    assert job["status"] == "completed", job
    r = client.get(f"/api/jobs/{job['id']}/results/rcs", params={"tx": "theta", "rx": "theta"}).json()
    assert r["mode"] == "bistatic" and r["incidence"] == {"theta_deg": 0.0, "phi_deg": 0.0}
    assert len(r["theta_deg"]) == 19
    ref = mie_pec_bistatic(0.5, 3e8, np.array(r["theta_deg"]), np.zeros(19))["sigma_theta_theta"]
    assert r["sigma_m2"] == pytest.approx(list(ref), rel=5e-2, abs=1e-3)
    # co-/cross-pol for tx=phi is not in the file
    assert client.get(f"/api/jobs/{job['id']}/results/rcs", params={"tx": "phi"}).status_code == 422
    assert client.get(f"/api/jobs/{job['id']}/results/rcs", params={"incidence_index": 3}).status_code == 422
    allr = client.get(f"/api/jobs/{job['id']}/results/rcs/all").json()
    assert allr["mode"] == "bistatic" and "phi_theta" in allr["series"]
    # no currents saved
    assert client.get(f"/api/jobs/{job['id']}/results/currents").status_code == 404


def test_non_sphere_po_and_coefficients(client):
    r = client.post("/api/geometries/generate", json={
        "shape": "plate", "params": {}, "mesh": {"edge_length_m": 0.1}})
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["closed"] is False
    cfg = {"frequency_hz": 3e8, "excitation": {"theta_deg": [0, 30], "polarizations": ["theta"]},
           "outputs": {"save_currents": "all", "save_coefficients": True}}
    job = wait_for(client, client.post("/api/jobs", json={"geometry_id": g["id"], "config": cfg}).json()["id"])
    assert job["status"] == "completed", job
    assert job["setup_info"]["formulation"] == "EFIE"
    res = client.get(f"/api/jobs/{job['id']}/results/rcs").json()
    s = np.array(res["sigma_m2"])
    assert s[0] > s[1] > 0     # broadside return is the strongest
    cur = client.get(f"/api/jobs/{job['id']}/results/currents", params={"excitation": 1}).json()
    assert cur["available"] == [0, 1] and cur["max"] > 0


@pytest.mark.parametrize("ext", ["stl", "obj", "msh"])
def test_upload(client, tmp_path, ext):
    from rka_py.geometry import generate, load_mesh, write_msh, write_obj, write_stl
    src = tmp_path / "cube.msh"
    generate("cube", {"side": 1.0} if False else {}, 0.25, str(src))
    v, t = load_mesh(str(src))
    f = tmp_path / f"cube.{ext}"
    {"stl": write_stl, "obj": write_obj, "msh": write_msh}[ext](str(f), v, t)
    with open(f, "rb") as fh:
        r = client.post("/api/geometries/upload", files={"file": (f.name, fh)}, data={"scale": "2.0", "name": "kutu"})
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["source"] == "uploaded" and g["name"] == "kutu" and g["scale"] == 2.0
    assert g["n_triangles"] == t.shape[0] and g["closed"] is True
    assert g["bbox_max"][0] == pytest.approx(2 * v[:, 0].max(), rel=1e-5)
    mesh = client.get(f"/api/geometries/{g['id']}/mesh").json()
    assert len(mesh["triangles"]) == 3 * t.shape[0]
    assert client.get(f"/api/geometries/{g['id']}/estimate", params={"frequency_hz": 1e8}).status_code == 200
    # a job on an uploaded geometry passes the scale on to the solver
    job = wait_for(client, client.post("/api/jobs", json={"geometry_id": g["id"], "config": {
        "excitation": {"theta_deg": 0, "polarizations": ["theta"]}}}).json()["id"])
    assert job["status"] == "completed", job
    assert job["mesh_info"]["bbox_max"][0] == pytest.approx(2 * v[:, 0].max(), rel=1e-5)


def test_upload_errors(client):
    r = client.post("/api/geometries/upload", files={"file": ("x.txt", b"hello")})
    assert r.status_code == 422 and "Desteklenmeyen" in r.json()["detail"]
    r = client.post("/api/geometries/upload", files={"file": ("bad.stl", b"this is not an stl file")})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    r = client.post("/api/geometries/upload", files={"file": ("a.obj", b"v 0 0 0\n")}, data={"scale": "-1"})
    assert r.status_code == 422
    assert client.get("/api/geometries").json() == []   # nothing left behind


def test_cancel_running_job(client, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")   # very slow solver
    g = make_sphere(client)
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    wait_for(client, job["id"], ("running",))
    time.sleep(0.5)
    t0 = time.time()
    r = client.delete(f"/api/jobs/{job['id']}")
    assert r.status_code == 200 and r.json()["cancelled"] is True
    assert time.time() - t0 < 6
    j = client.get(f"/api/jobs/{job['id']}").json()
    assert j["status"] == "cancelled" and j["error"] is None
    assert client.get(f"/api/jobs/{job['id']}/results/rcs").status_code == 409
    assert not (Path(client.app.state.rka.store.job_dir(job["id"])) / "result.h5").exists()
    # the job record is kept and can be deleted afterwards
    assert client.delete(f"/api/jobs/{job['id']}").json()["deleted"] is True


def test_queue_serialises_jobs(client, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.2")
    g = make_sphere(client)
    j1 = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    j2 = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    wait_for(client, j1["id"], ("running",))
    assert client.get(f"/api/jobs/{j2['id']}").json()["status"] == "queued"
    # newest first
    assert [j["id"] for j in client.get("/api/jobs").json()] == [j2["id"], j1["id"]]
    # cancelling a queued job
    r = client.delete(f"/api/jobs/{j2['id']}").json()
    assert r["cancelled"] is True and r["status"] == "cancelled"
    client.delete(f"/api/jobs/{j1['id']}")
    assert client.get(f"/api/jobs/{j1['id']}").json()["status"] == "cancelled"


def test_solver_failure(client, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_FAIL", "solve")
    g = make_sphere(client)
    job = wait_for(client, client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()["id"])
    assert job["status"] == "failed"
    assert "yakınsamadı" in job["error"] and "1 koduyla" in job["error"]
    events = collect_events(client, job["id"])
    assert events[-1]["status"] == "failed" and "yakınsamadı" in events[-1]["error"]
    assert client.get(f"/api/jobs/{job['id']}/results/convergence").status_code == 409


def test_validation_errors(client, make_sphere):
    g = make_sphere(client)
    gid = g["id"]
    # bad types / ranges -> 422 with string detail
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": {"solver": {"tol": -1}}})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str) and "solver.tol" in r.json()["detail"]
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": {"frequency_hz": 0}})
    assert r.status_code == 422
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": {"solverr": {}}})
    assert r.status_code == 422 and "solverr" in r.json()["detail"]
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": {"excitation": {"polarizations": ["x"]}}})
    assert r.status_code == 422
    r = client.post("/api/jobs", json={"geometry_id": gid,
                                       "config": {"excitation": {"theta_deg": {"start": 0, "stop": 10, "step": -1}}}})
    assert r.status_code == 422
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": {"solver": {"type": "direct"},
                                                                       "method": "mlfma"}})
    assert r.status_code == 422
    assert client.post("/api/jobs", json={"geometry_id": "g_nope"}).status_code == 404
    assert client.post("/api/jobs", json={}).status_code == 422
    # open surface + CFIE
    plate = client.post("/api/geometries/generate", json={"shape": "plate", "params": {},
                                                          "mesh": {"edge_length_m": 0.2}}).json()
    r = client.post("/api/jobs", json={"geometry_id": plate["id"], "config": {"formulation": {"type": "CFIE"}}})
    assert r.status_code == 422 and "kapalı" in r.json()["detail"]
    # geometry validation
    r = client.post("/api/geometries/generate", json={"shape": "blob", "params": {}, "mesh": {"edge_length_m": 0.1}})
    assert r.status_code == 422 and "Bilinmeyen şekil" in r.json()["detail"]
    r = client.post("/api/geometries/generate", json={"shape": "sphere", "params": {"radius": -1},
                                                      "mesh": {"edge_length_m": 0.1}})
    assert r.status_code == 422
    r = client.post("/api/geometries/generate", json={"shape": "sphere", "params": {"foo": 1},
                                                      "mesh": {"edge_length_m": 0.1}})
    assert r.status_code == 422 and "foo" in r.json()["detail"]
    r = client.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {}})
    assert r.status_code == 422
    assert client.get(f"/api/geometries/{gid}/estimate").status_code == 422
    assert client.get("/api/geometries/g_nope").status_code == 404
    assert client.get("/api/jobs/j_nope").status_code == 404
    assert client.get("/api/jobs/j_nope/results/rcs").status_code == 404
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/jobs/j_nope/events"):
            pass


def test_generate_by_frequency_and_defaults(client):
    r = client.post("/api/geometries/generate", json={
        "shape": "sphere", "params": {"radius": 0.3}, "mesh": {"frequency_hz": 3e8, "elements_per_wavelength": 8},
        "name": "küre"})
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["name"] == "küre" and g["edge_length_m"] == pytest.approx(0.125, rel=0.01)
    g2 = client.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.2}}).json()
    assert g2["params"]["radius"] == 1.0   # default filled
    assert [x["id"] for x in client.get("/api/geometries").json()] == [g2["id"], g["id"]]


def test_geometry_in_use_cannot_be_deleted(client, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    g = make_sphere(client)
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    wait_for(client, job["id"], ("running",))
    r = client.delete(f"/api/geometries/{g['id']}")
    assert r.status_code == 409
    client.delete(f"/api/jobs/{job['id']}")


def test_restart_recovery(settings, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    with TestClient(create_app(settings)) as c1:
        g = make_sphere(c1)
        done_job = None
        monkeypatch.setenv("RKA_MOCK_SPEED", "100")
        done = c1.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
        done_job = wait_for(c1, done["id"])
        assert done_job["status"] == "completed"
        monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
        running = c1.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
        queued = c1.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
        wait_for(c1, running["id"], ("running",))
        assert c1.get(f"/api/jobs/{queued['id']}").json()["status"] == "queued"
    # server "restarted": new app over the same data dir
    monkeypatch.setenv("RKA_MOCK_SPEED", "100")
    with TestClient(create_app(settings)) as c2:
        assert [x["id"] for x in c2.get("/api/geometries").json()] == [g["id"]]
        jobs = {j["id"]: j for j in c2.get("/api/jobs").json()}
        assert set(jobs) == {done["id"], running["id"], queued["id"]}
        assert jobs[done["id"]]["status"] == "completed"
        assert c2.get(f"/api/jobs/{done['id']}/results/rcs").status_code == 200
        r = jobs[running["id"]]
        assert r["status"] == "failed" and "sunucu yeniden başlatıldı" in r["error"]
        ev = collect_events(c2, running["id"])
        assert ev[-1]["status"] == "failed"
        # the queued job is picked up again and finishes
        qj = wait_for(c2, queued["id"])
        assert qj["status"] == "completed", qj["error"]


def test_server_stop_while_a_job_is_being_started(settings, make_sphere, monkeypatch):
    """The solver process appears after the shutdown looked for running ones: it must not go on without a server."""
    from backend.app.targets.local import LocalTarget
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    submit, handles = LocalTarget.submit, []

    def slow(self, spec):
        time.sleep(0.6)
        handles.append(submit(self, spec))
        return handles[-1]
    monkeypatch.setattr(LocalTarget, "submit", slow)
    with TestClient(create_app(settings)) as c:
        g = make_sphere(c)
        job = c.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
        wait_for(c, job["id"], ("running",))
    t_end = time.monotonic() + 10
    while time.monotonic() < t_end and (not handles or procs.pid_alive(handles[0]["pid"], handles[0]["pid_start"])):
        time.sleep(0.05)
    assert handles and not procs.pid_alive(handles[0]["pid"], handles[0]["pid_start"])
    with TestClient(create_app(settings)) as c:
        assert c.get(f"/api/jobs/{job['id']}").json()["status"] == "failed"


def test_reference_endpoints(client):
    r = client.get("/api/reference/mie", params={"radius_m": 0.5, "frequency_hz": 3e8, "mode": "monostatic"}).json()
    assert r["sigma_m2"] == pytest.approx(float(mie_pec_monostatic(0.5, 3e8)))
    assert r["sigma_dbsm"] == pytest.approx(10 * math.log10(r["sigma_m2"]))
    b = client.get("/api/reference/mie", params={
        "radius_m": 0.5, "frequency_hz": 3e8, "mode": "bistatic", "phi_deg": 0,
        "theta_start": 0, "theta_stop": 180, "theta_step": 5}).json()
    assert len(b["theta_deg"]) == 37 == len(b["sigma_theta_theta_dbsm"]) == len(b["sigma_phi_phi_dbsm"])
    assert b["sigma_theta_theta_dbsm"][0] == pytest.approx(r["sigma_dbsm"])   # theta=0 is backscatter
    s = client.get("/api/reference/mie/sweep", params={"radius_m": 1, "f_start": 1e7, "f_stop": 1e9, "n": 50}).json()
    assert len(s["frequency_hz"]) == len(s["ka"]) == len(s["sigma_dbsm"]) == 50
    assert s["ka"][0] == pytest.approx(2 * math.pi * 1e7 / 299792458.0)
    assert client.get("/api/reference/mie", params={"radius_m": -1, "frequency_hz": 3e8}).status_code == 422
    assert client.get("/api/reference/mie/sweep", params={"radius_m": 1, "f_start": 5e8, "f_stop": 1e8}).status_code == 422


def test_serves_frontend_dist(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>SPA</html>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    with TestClient(create_app(make_settings(tmp_path, frontend_dist=dist))) as c:
        assert "SPA" in c.get("/").text
        assert "SPA" in c.get("/some/client/route").text
        assert c.get("/assets/a.js").text == "console.log(1)"
        assert "root:" not in c.get("/%2e%2e/%2e%2e/etc/passwd").text
        assert c.get("/api/nope").status_code == 404 and "detail" in c.get("/api/nope").json()
        assert c.get("/api/health").json()["status"] == "ok"


def test_cors_headers(client):
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


# --------------------------------------------------------------------------------------------
# RCS slicing: θ sweep, φ sweep and θ×φ grid (monostatic) + φ observation sweep (bistatic)
# --------------------------------------------------------------------------------------------

def _run_job(client, gid: str, excitation: dict, **extra) -> str:
    cfg = {"frequency_hz": 3e8, "excitation": excitation, "outputs": {"save_currents": "none"}, **extra}
    r = client.post("/api/jobs", json={"geometry_id": gid, "config": cfg})
    assert r.status_code == 200, r.text
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "completed", job
    return job["id"]


@pytest.fixture
def plate(client):
    """A non-axisymmetric target so that sigma depends on both angles."""
    r = client.post("/api/geometries/generate", json={
        "shape": "plate", "params": {}, "mesh": {"edge_length_m": 0.1}})
    assert r.status_code == 200, r.text
    return r.json()


def _raw(client, jid: str):
    with ResultFile(Path(client.app.state.rka.store.job_dir(jid)) / "result.h5") as rf:
        return rf.theta_deg.copy(), rf.phi_deg.copy(), rf.sigma_m2().copy()


def test_rcs_monostatic_theta_sweep(client, plate):
    jid = _run_job(client, plate["id"], {"mode": "monostatic", "theta_deg": {"start": 0, "stop": 60, "step": 20},
                                         "phi_deg": 30, "polarizations": ["theta"]})
    th, ph, sig = _raw(client, jid)
    r = client.get(f"/api/jobs/{jid}/results/rcs", params={"tx": "theta", "rx": "theta"}).json()
    assert r["theta_deg"] == [0.0, 20.0, 40.0, 60.0] and r["phi_deg"] == [30.0] * 4
    assert r["sigma_m2"] == pytest.approx(list(sig[:, 0, 0]), rel=1e-6)
    assert r["excitation_phi_deg"] == 30.0 and r["excitation_theta_deg"] is None
    # explicit θ-cut at one θ -> a single sample
    one = client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_theta_deg": 20}).json()
    assert one["theta_deg"] == [20.0] and one["phi_deg"] == [30.0]
    assert client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_theta_deg": 21}).status_code == 422
    assert client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_phi_deg": 31}).status_code == 422


def test_rcs_monostatic_phi_sweep_returns_all_phi(client, plate):
    """Azimuth sweep at fixed theta (45 deg: a plate at grazing 90 deg has sigma = 0): the default (no query params) must return every phi."""
    jid = _run_job(client, plate["id"], {"mode": "monostatic", "theta_deg": 45,
                                         "phi_deg": {"start": 0, "stop": 180, "step": 30},
                                         "polarizations": ["theta", "phi"]})
    th, ph, sig = _raw(client, jid)
    assert list(ph) == [0, 30, 60, 90, 120, 150, 180] and set(th) == {45.0}
    r = client.get(f"/api/jobs/{jid}/results/rcs", params={"tx": "theta", "rx": "theta"}).json()
    assert r["theta_deg"] == [45.0] * 7 and r["phi_deg"] == [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    assert r["sigma_m2"] == pytest.approx(list(sig[:, 0, 0]), rel=1e-6)
    assert len(set(np.round(r["sigma_m2"], 12))) > 1          # really angle dependent
    assert r["excitation_theta_deg"] == 45.0 and r["excitation_phi_deg"] is None
    # same through the explicit symmetric parameter, and through /rcs/all
    r2 = client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_theta_deg": 45}).json()
    assert r2["phi_deg"] == r["phi_deg"] and r2["sigma_m2"] == r["sigma_m2"]
    allr = client.get(f"/api/jobs/{jid}/results/rcs/all").json()
    assert allr["phi_deg"] == r["phi_deg"] and all(len(s["sigma_dbsm"]) == 7 for s in allr["series"].values())
    assert allr["series"]["phi_theta"]["sigma_m2"] == pytest.approx(list(sig[:, 0, 1]), abs=1e-12)
    # φ-cut still selects one sample; unknown θ is rejected
    one = client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_phi_deg": 60}).json()
    assert one["phi_deg"] == [60.0] and one["sigma_m2"] == pytest.approx([sig[2, 0, 0]], rel=1e-6)
    assert client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_theta_deg": 20}).status_code == 422


def test_rcs_monostatic_grid_phi_and_theta_cuts(client, plate):
    jid = _run_job(client, plate["id"], {"mode": "monostatic", "theta_deg": {"start": 30, "stop": 90, "step": 30},
                                         "phi_deg": {"start": 0, "stop": 90, "step": 45}, "polarizations": ["theta"]})
    th, ph, sig = _raw(client, jid)
    assert len(th) == 9                                           # 3 theta x 3 phi, theta fastest
    base = f"/api/jobs/{jid}/results"
    # default (backward compatible): φ-cut at the first φ, all θ
    d = client.get(f"{base}/rcs").json()
    assert d["theta_deg"] == [30.0, 60.0, 90.0] and d["phi_deg"] == [0.0] * 3
    assert d["sigma_m2"] == pytest.approx(list(sig[0:3, 0, 0]), rel=1e-6)
    # φ-cut
    c = client.get(f"{base}/rcs", params={"excitation_phi_deg": 45}).json()
    assert c["theta_deg"] == [30.0, 60.0, 90.0] and c["phi_deg"] == [45.0] * 3
    assert c["sigma_m2"] == pytest.approx(list(sig[3:6, 0, 0]), rel=1e-6)
    # θ-cut: all φ at that θ
    t = client.get(f"{base}/rcs", params={"excitation_theta_deg": 60}).json()
    assert t["theta_deg"] == [60.0] * 3 and t["phi_deg"] == [0.0, 45.0, 90.0]
    assert t["sigma_m2"] == pytest.approx([sig[1, 0, 0], sig[4, 0, 0], sig[7, 0, 0]], rel=1e-6)
    assert t["excitation_theta_deg"] == 60.0 and t["excitation_phi_deg"] is None
    ta = client.get(f"{base}/rcs/all", params={"excitation_theta_deg": 60}).json()
    assert ta["phi_deg"] == [0.0, 45.0, 90.0] and len(ta["series"]["theta_theta"]["sigma_dbsm"]) == 3
    # both -> one sample
    b = client.get(f"{base}/rcs", params={"excitation_theta_deg": 90, "excitation_phi_deg": 90}).json()
    assert b["theta_deg"] == [90.0] and b["phi_deg"] == [90.0]
    assert b["sigma_m2"] == pytest.approx([sig[8, 0, 0]], rel=1e-6)
    assert client.get(f"{base}/rcs", params={"excitation_theta_deg": 10}).status_code == 422


def test_rcs_bistatic_phi_observation_sweep(client, plate):
    jid = _run_job(client, plate["id"], {"mode": "bistatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]},
                   observation={"theta_deg": 90, "phi_deg": {"start": 0, "stop": 180, "step": 45}})
    r = client.get(f"/api/jobs/{jid}/results/rcs").json()
    assert r["mode"] == "bistatic" and r["theta_deg"] == [90.0] * 5
    assert r["phi_deg"] == [0.0, 45.0, 90.0, 135.0, 180.0] and len(r["sigma_dbsm"]) == 5
    allr = client.get(f"/api/jobs/{jid}/results/rcs/all").json()
    assert allr["phi_deg"] == r["phi_deg"] and len(allr["series"]["theta_theta"]["sigma_m2"]) == 5
    # the extra query parameter is accepted and ignored for bistatic results
    r2 = client.get(f"/api/jobs/{jid}/results/rcs", params={"excitation_theta_deg": 12}).json()
    assert r2["phi_deg"] == r["phi_deg"]


def test_geometry_remembers_mesh_frequency(client, settings):
    g = client.post("/api/geometries/generate", json={
        "shape": "sphere", "params": {"radius": 0.3}, "mesh": {"frequency_hz": 1.5e9, "elements_per_wavelength": 8}}).json()
    assert g["mesh_frequency_hz"] == 1.5e9 and g["elements_per_wavelength"] == 8
    assert client.get(f"/api/geometries/{g['id']}").json()["mesh_frequency_hz"] == 1.5e9
    assert [x["mesh_frequency_hz"] for x in client.get("/api/geometries").json()] == [1.5e9]
    meta = json.loads((settings.data_dir / "geometries" / g["id"] / "meta.json").read_text())
    assert meta["mesh_frequency_hz"] == 1.5e9 and meta["elements_per_wavelength"] == 8
    # default elements_per_wavelength is recorded too
    g2 = client.post("/api/geometries/generate", json={
        "shape": "sphere", "params": {"radius": 0.3}, "mesh": {"frequency_hz": 2e9}}).json()
    assert g2["mesh_frequency_hz"] == 2e9 and g2["elements_per_wavelength"] == 10
    # edge-length generation and uploads: null
    g3 = client.post("/api/geometries/generate", json={
        "shape": "sphere", "params": {"radius": 0.3}, "mesh": {"edge_length_m": 0.2}}).json()
    assert g3["mesh_frequency_hz"] is None and g3["elements_per_wavelength"] is None
    g4 = client.post("/api/geometries/generate", json={
        "shape": "sphere", "mesh": {"edge_length_m": 0.2, "frequency_hz": 1e9, "elements_per_wavelength": 5}}).json()
    assert g4["mesh_frequency_hz"] is None and g4["elements_per_wavelength"] is None   # edge length wins
    stl = (settings.data_dir / "geometries" / g3["id"] / "mesh.msh")
    assert stl.is_file()
    up = client.post("/api/geometries/upload", files={"file": ("m.msh", stl.read_bytes())}).json()
    assert up["source"] == "uploaded" and up["mesh_frequency_hz"] is None and up["elements_per_wavelength"] is None


def test_geometry_without_stored_frequency_fields_reads_as_null(client, settings):
    """meta.json written by an older backend has no mesh_frequency_hz key."""
    g = client.post("/api/geometries/generate", json={
        "shape": "sphere", "mesh": {"edge_length_m": 0.2}}).json()
    store = client.app.state.rka.store
    meta = dict(store.geometries[g["id"]])
    meta.pop("mesh_frequency_hz"), meta.pop("elements_per_wavelength")
    store.geometries[g["id"]] = meta
    got = client.get(f"/api/geometries/{g['id']}").json()
    assert got["mesh_frequency_hz"] is None and got["elements_per_wavelength"] is None


def test_step_upload(client, tmp_path):
    import gmsh

    source = tmp_path / "block.STP"
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.model.occ.addBox(0, 0, 0, 20, 30, 40)
        gmsh.model.occ.synchronize()
        gmsh.write(str(source.with_suffix(".step")))
    finally:
        gmsh.finalize()
    files = {"file": (source.name, source.with_suffix(".step").read_bytes())}
    assert client.post("/api/geometries/upload", files=files).status_code == 422
    r = client.post("/api/geometries/upload", files=files, data={"edge_length_m": "0.005"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] in ("processing", "ready")      # the upload does not wait for the import
    g = wait_geometry(client, r.json()["id"])
    assert g["status"] == "ready", g
    assert g["closed"] and g["edge_length_m"] == 0.005
    assert g["bbox_max"] == pytest.approx([0.02, 0.03, 0.04])
    rep = g["cad_report"]
    assert rep["format"] == "STEP" and rep["closed"] is True and rep["n_filled_holes"] == 0
    assert {"import", "heal", "mesh", "repair", "write", "stats", "total", "threads"} <= set(rep["timings"])
    assert rep["from_cache"] is False
    assert isinstance(rep["warnings"], list) and isinstance(rep["attempts"], list)
    assert client.get(f"/api/geometries/{g['id']}").json()["cad_report"] == rep
    preview = client.get(f"/api/geometries/{g['id']}/mesh").json()
    assert len(preview["triangles"]) == 3 * g["n_triangles"]
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    result = wait_for(client, job["id"])
    assert result["status"] == "completed", result
    assert result["mesh_info"]["bbox_max"] == pytest.approx(g["bbox_max"])


def _write_cad(path, ext, size=(20, 30, 40)):
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addBox(0, 0, 0, *size)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path.with_suffix(ext)))
    finally:
        gmsh.finalize()
    return path.with_suffix(ext).read_bytes()


@pytest.mark.parametrize("ext", [".igs", ".IGES"])
def test_iges_upload(client, tmp_path, ext):
    data = _write_cad(tmp_path / "block", ".igs")
    r = client.post("/api/geometries/upload", files={"file": (f"block{ext}", data)})
    assert r.status_code == 422 and "kenar" in r.json()["detail"]
    r = client.post("/api/geometries/upload", files={"file": (f"block{ext}", data)}, data={"edge_length_m": "0.01"})
    assert r.status_code == 200, r.text
    g = wait_geometry(client, r.json()["id"])
    assert g["status"] == "ready", g
    assert g["closed"] and g["filename"] == f"block{ext}"
    assert g["bbox_max"] == pytest.approx([0.02, 0.03, 0.04], abs=1e-6)
    assert g["cad_report"]["format"] == "IGES" and g["cad_report"]["closed"] is True


def test_cad_upload_scale_and_report(client, tmp_path):
    data = _write_cad(tmp_path / "model", ".step")
    r = client.post("/api/geometries/upload", files={"file": ("model.step", data)},
                    data={"edge_length_m": "0.05", "scale": "10"})
    assert r.status_code == 200, r.text
    g = wait_geometry(client, r.json()["id"])
    assert g["status"] == "ready", g
    assert g["scale"] == 10.0 and g["closed"]
    assert g["bbox_max"] == pytest.approx([0.2, 0.3, 0.4], abs=1e-6)
    rep = g["cad_report"]
    assert rep["scale"] == 10.0 and "mm" in rep["units_note"] and rep["warnings"] == []
    for bad in ("0", "-2", "nan"):
        assert client.post("/api/geometries/upload", files={"file": ("model.step", data)},
                           data={"edge_length_m": "0.05", "scale": bad}).status_code == 422
    # the job reads the (already scaled) mesh with scale 1
    job = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()
    assert wait_for(client, job["id"])["status"] == "completed"
    cfg = json.loads((client.app.state.rka.store.job_dir(job["id"]) / "job.json").read_text())
    assert cfg["mesh"]["scale"] == 1.0
    # plain meshes carry no CAD report
    sph = client.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.3}}).json()
    assert sph["cad_report"] is None


def test_invalid_step(client):
    """A CAD file that cannot be imported fails in the background: status "failed" with the reason."""
    r = client.post("/api/geometries/upload", files={"file": ("bad.step", b"invalid")},
                    data={"edge_length_m": "0.01"})
    assert r.status_code == 200, r.text
    g = wait_geometry(client, r.json()["id"])
    assert g["status"] == "failed" and "işlenemedi" in g["error"] and g["progress"]["stage"] == "failed"
    assert g["n_triangles"] == 0
    assert [x["status"] for x in client.get("/api/geometries").json()] == ["failed"]
    # failed geometries have no mesh: mesh endpoints and jobs answer 409
    for path in ("mesh", "mesh.bin"):
        assert client.get(f"/api/geometries/{g['id']}/{path}").status_code == 409
    r = client.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG})
    assert r.status_code == 409 and "işlenemedi" in r.json()["detail"]
    assert client.delete(f"/api/geometries/{g['id']}").json()["deleted"] is True
    assert client.get("/api/geometries").json() == []
