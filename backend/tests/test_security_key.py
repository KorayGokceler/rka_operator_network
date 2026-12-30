"""The access key stays out of logs, the address bar and child processes; data files are private."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.tests.conftest import ROOT, make_settings

KEY = "s3cret-token-of-the-test"
BROWSER = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}


def client(tmp_path, peer=("192.168.1.20", 4), server="http://192.168.1.5:8000", **kw) -> TestClient:
    kw.setdefault("tunnel_token", KEY)
    return TestClient(create_app(make_settings(tmp_path, **kw)), base_url=server, client=peer)


@pytest.mark.parametrize("peer,server", [(("192.168.1.20", 4), "http://192.168.1.5:8000"),
                                         (("127.0.0.1", 4), "http://127.0.0.1:8000")])
def test_a_browser_is_redirected_to_the_address_without_the_key(tmp_path, peer, server):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<nav>")
    with client(tmp_path, peer, server, frontend_dist=dist) as c:
        r = c.get(f"/?token={KEY}&x=1", headers=BROWSER, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "./?x=1" and f"rka_token={KEY}" in r.headers["set-cookie"]
        r = c.get(f"/docs?token={KEY}", headers=BROWSER, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "./docs" and KEY not in r.headers["location"]
        assert c.get("/", headers=BROWSER).status_code == 200                     # with the cookie
    with client(tmp_path, peer, server, frontend_dist=dist) as c:
        r = c.get(f"/?token={KEY}", headers=BROWSER)                              # follows the redirect
        assert r.status_code == 200 and "token" not in str(r.url)
        c.cookies.clear()
        r = c.get(f"/api/health?token={KEY}", follow_redirects=False)             # a program: answered directly
        assert r.status_code == 200
        assert c.get("/?token=wrong", headers=BROWSER, follow_redirects=False).status_code in (200, 401)


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_real_server_log_files_and_children(tmp_path):
    """``python -m backend`` as it is: no key in the log, private files, no key for the solver."""
    port = _port()
    seen = tmp_path / "env.txt"
    solver = tmp_path / "solver.py"
    solver.write_text(f"#!{sys.executable}\nimport os\nopen({str(seen)!r}, 'w').write(repr(dict(os.environ)))\nprint('rka_solve 0')\n")
    solver.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RKA_")}
    env.update(RKA_DATA_DIR=str(tmp_path / "data"), RKA_SOLVER_PATH=str(solver), RKA_TUNNEL_TOKEN=KEY)
    log = tmp_path / "log"
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, "-m", "backend", "--port", str(port)], cwd=ROOT, env=env, stdout=fh, stderr=fh)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            try:
                opener.open(f"{base}/api/health?token={KEY}", timeout=5)
                break
            except OSError:
                assert p.poll() is None, log.read_text()
                time.sleep(0.25)
        auth = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

        def post(path: str, body: bytes) -> dict:
            import json
            with opener.open(urllib.request.Request(base + path, data=body, headers=auth), timeout=60) as r:
                return json.load(r)
        g = post("/api/geometries/generate", b'{"shape": "sphere", "mesh": {"edge_length_m": 0.3}}')
        if os.name != "nt":
            job = ('{"geometry_id": "%s", "config": {"frequency_hz": 3e8, "excitation": {"mode": "monostatic", '
                   '"theta_deg": 90, "phi_deg": 0}}}' % g["id"]).encode()
            post("/api/jobs", job)
            for _ in range(200):
                if seen.is_file():
                    break
                time.sleep(0.1)
            assert "RKA_DATA_DIR" in seen.read_text() and KEY not in seen.read_text()
    finally:
        p.terminate()
        p.wait(20)
    text = log.read_text()
    assert "/api/health?token=***" in text and KEY not in text, text
    if os.name != "nt":
        data = tmp_path / "data"
        assert data.stat().st_mode & 0o777 == 0o700
        assert all(f.stat().st_mode & 0o077 == 0 for f in data.rglob("*"))


def test_short_key_warns(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RKA_")}
    env.update(RKA_TUNNEL_TOKEN="short", RKA_DATA_DIR=str(tmp_path / "d"), RKA_SOLVER_PATH="/nonexistent/x")
    r = subprocess.run([sys.executable, "-m", "backend", "--help"], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=60)
    assert "16 karakterden az" in r.stderr
