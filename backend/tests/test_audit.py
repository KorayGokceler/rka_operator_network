"""The local record of actions: one JSON line per event, no key, no injected lines, rotation, private files."""
from __future__ import annotations

import json
import logging
import os

from fastapi.testclient import TestClient

from backend.app.audit import AuditLog
from backend.app.main import create_app
from backend.tests.conftest import make_settings, wait_for

KEY = "s3cret-token-of-the-test"
AUTH = {"Authorization": f"Bearer {KEY}"}


def lines(folder) -> list[dict]:
    return [json.loads(x) for f in sorted(folder.glob("audit.jsonl*")) for x in f.read_text("ascii").splitlines()]


def test_events_of_a_session(tmp_path):
    settings = make_settings(tmp_path, tunnel_token=KEY)
    with TestClient(create_app(settings), client=("192.168.1.20", 5), base_url="http://192.168.1.5:8000") as c:
        assert c.get("/api/geometries").status_code == 401
        assert c.post(f"/api/jobs?token=wrong-{KEY}", json={}).status_code == 401
        assert c.get("/api/geometries", headers=AUTH).status_code == 200
        assert c.get("/api/geometries", headers=AUTH).status_code == 200            # reading is not recorded
        g = c.post("/api/geometries/generate", headers=AUTH,
                   json={"shape": "sphere", "mesh": {"edge_length_m": 0.3}}).json()
        c.post("/api/geometries/upload", headers=AUTH, files={"file": ('a\nb{"event":"x"}.stl', b"junk")})
        r = c.post("/api/jobs", headers=AUTH, json={"geometry_id": g["id"], "config": {
            "frequency_hz": 3e8, "excitation": {"mode": "monostatic", "theta_deg": 90, "phi_deg": 0}}})
        jid = r.json()["id"]
        c.headers.update(AUTH)
        wait_for(c, jid)
        assert c.get(f"/api/jobs/{jid}/results/download").status_code == 200
        assert c.delete(f"/api/jobs/{jid}").status_code == 200
        assert c.delete(f"/api/geometries/{g['id']}").status_code == 200
        c.post(f"/api/training/runs/x{KEY}/stop")                                    # the key in a path
        logging.getLogger("rka.audit").info("model_load", extra={"audit": {"object": "m.ckpt"}})

    folder = tmp_path / "data" / "audit"
    got = lines(folder)
    assert [e["event"] for e in got] == [
        "server_start", "access_refused", "access_refused", "key_first_use", "geometry_create", "upload", "job_start",
        "export", "delete_job", "delete_geometry", "training_stop", "model_load"]
    assert all(e["time"].endswith("Z") for e in got)
    by = {e["event"]: e for e in got}
    assert by["key_first_use"]["addr"] == "192.168.1.20" and by["key_first_use"]["auth"] == "key"
    assert by["job_start"]["object"] == jid and by["job_start"]["result"] == 200 and by["job_start"]["auth"] == "key"
    assert by["delete_geometry"]["object"] == g["id"]
    assert by["upload"]["result"] >= 400 or by["upload"]["name"]
    text = (folder / "audit.jsonl").read_text("ascii")
    assert KEY not in text and "junk" not in text and len(text.splitlines()) == len(got)
    if os.name != "nt":
        assert (folder / "audit.jsonl").stat().st_mode & 0o077 == 0


def test_rotation_refusal_limit_and_write_errors(tmp_path):
    a = AuditLog(tmp_path / "a", max_bytes=1000, keep=3)
    for i in range(100):
        a.write("delete", object=f"g{i}", name="x\r\n\u2028y")
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == ["audit.jsonl", "audit.jsonl.1", "audit.jsonl.2", "audit.jsonl.3"]
    assert all(p.stat().st_size <= 1000 for p in (tmp_path / "a").iterdir())
    assert all(e["event"] == "delete" for e in lines(tmp_path / "a"))
    b = AuditLog(tmp_path / "b")
    for _ in range(200):
        b.refused("10.0.0.9", result=401)
    assert len(lines(tmp_path / "b")) == 21
    (tmp_path / "file").write_text("")
    AuditLog(tmp_path / "file" / "below").write("upload")          # cannot be written: no exception
