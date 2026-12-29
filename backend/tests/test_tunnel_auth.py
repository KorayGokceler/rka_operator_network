"""The access key is asked for on every request that is not direct loopback (tunnel, proxy, local network)."""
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
from starlette.websockets import WebSocketDisconnect

from backend.__main__ import check_bind
from backend.app.main import create_app
from backend.app.tunnel_auth import loopback
from backend.tests.conftest import ROOT, make_settings

KEY = "s3cret-token"
CF = {"CF-Ray": "8abc-IST", "CF-Connecting-IP": "203.0.113.7"}
LAN = ("192.168.1.20", 40000)
LOCAL = ("127.0.0.1", 40000)


def client(tmp_path, peer=LOCAL, server="http://127.0.0.1:8000", **kw) -> TestClient:
    kw.setdefault("tunnel_token", KEY)
    return TestClient(create_app(make_settings(tmp_path, **kw)), base_url=server, client=peer)


def test_tunnel_requests_need_the_token(tmp_path):
    with client(tmp_path) as c:
        assert c.get("/api/health").status_code == 200                       # direct loopback
        r = c.get("/api/health", headers=CF)
        assert r.status_code == 401 and "anahtar" in r.json()["detail"]
        assert c.get("/api/health", headers=dict(CF, Authorization="Bearer wrong")).status_code == 401
        assert c.get("/api/health", headers=dict(CF, Authorization="Bearer s3cret-token")).status_code == 200
        # browser: ?token= once sets the cookie, later requests carry it
        r = c.get("/api/health?token=s3cret-token", headers=CF)
        assert r.status_code == 200 and "rka_token=s3cret-token" in r.headers["set-cookie"]
        assert "; Secure" in r.headers["set-cookie"] and "HttpOnly" in r.headers["set-cookie"]
        c.cookies.clear()
        assert c.get("/api/health", headers=dict(CF, Cookie="rka_token=s3cret-token")).status_code == 200
        assert c.get("/api/health", headers=dict(CF, Cookie="rka_token=nope")).status_code == 401


@pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded", "X-Real-IP",
                                    "Via", "CF-Ray", "CF-Connecting-IP", "CF-Visitor"])
def test_any_forwarding_header_means_proxied(tmp_path, header):
    with client(tmp_path) as c:
        assert c.get("/api/health", headers={header: "127.0.0.1"}).status_code == 401
        assert c.get("/api/health", headers={header: "127.0.0.1", "Authorization": f"Bearer {KEY}"}).status_code == 200


def test_other_computers_need_the_token_and_get_a_usable_cookie(tmp_path):
    with client(tmp_path, peer=LAN, server="http://192.168.1.5:8000") as c:
        assert c.get("/api/health").status_code == 401
        r = c.get(f"/api/health?token={KEY}")
        assert r.status_code == 200 and "Secure" not in r.headers["set-cookie"]     # plain http: Secure would be dropped
        assert c.get("/api/health").status_code == 200                              # the client kept the cookie


def test_unknown_client_address_is_not_loopback(tmp_path):
    with client(tmp_path, peer=("testclient", 1)) as c:
        assert c.get("/api/health").status_code == 401
    assert loopback("::1") and loopback("127.0.0.5") and loopback("::ffff:127.0.0.1") and loopback("localhost")
    assert loopback("::ffff:10.0.0.1") is False and loopback("0.0.0.0") is False and loopback("::") is False
    assert loopback("/run/rka.sock") is None and loopback(None) is None


def test_key_with_special_characters_survives_the_cookie(tmp_path):
    with client(tmp_path, peer=LAN, server="http://192.168.1.5:8000", tunnel_token="a;b c%=\"é") as c:
        assert c.get("/api/health", params={"token": "a;b c%=\"é"}).status_code == 200
        assert c.get("/api/health").status_code == 200


def test_key_on_loopback_too(tmp_path):
    with client(tmp_path, require_token=True) as c:
        assert c.get("/api/health").status_code == 401
        assert c.get("/api/health", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    with client(tmp_path, require_token=True, trust_local_proxy=True) as c:         # the stricter setting wins
        assert c.get("/api/health").status_code == 401
    with pytest.raises(RuntimeError, match="RKA_TUNNEL_TOKEN"):
        create_app(make_settings(tmp_path, require_token=True))


def test_trusted_local_proxy_passes_but_the_tunnel_does_not(tmp_path):
    """Colab with GENEL_BAGLANTI: the owner's port proxy needs no key, the Cloudflare tunnel does."""
    fwd = {"X-Forwarded-For": "203.0.113.7", "X-Forwarded-Proto": "https"}
    with client(tmp_path, trust_local_proxy=True) as c:
        assert c.get("/api/health", headers=fwd).status_code == 200
        assert c.get("/api/health", headers=dict(fwd, **CF)).status_code == 401
    with client(tmp_path, peer=("203.0.113.7", 0), trust_local_proxy=True) as c:    # uvicorn rewrote the client address
        assert c.get("/api/health", headers=fwd).status_code == 200
    with client(tmp_path, peer=LAN, server="http://192.168.1.5:8000", trust_local_proxy=True) as c:
        assert c.get("/api/health", headers=fwd).status_code == 401


def test_websocket_and_static_files_are_covered(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "a.js").write_text("1")
    ws = "/api/jobs/j_none/events"
    with client(tmp_path, peer=LAN, server="http://192.168.1.5:8000", frontend_dist=dist) as c:
        for path in ("/", "/assets/a.js", "/docs", "/openapi.json"):
            assert c.get(path).status_code == 401, path
            assert c.get(path, headers={"Authorization": f"Bearer {KEY}"}).status_code == 200, path

        def close_code(url: str, **kw) -> int:
            with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(url, **kw) as s:
                s.receive_json()
            return e.value.code
        assert close_code(ws) == 1008
        ok = {close_code(ws, headers={"Authorization": f"Bearer {KEY}"}), close_code(f"{ws}?token={KEY}"),
              close_code(ws, headers={"Cookie": f"rka_token={KEY}"})}
        assert ok == {4404}                                                         # reached the route: unknown job


def test_no_token_configured(tmp_path):
    with client(tmp_path, tunnel_token="") as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/health", headers=CF).status_code == 200
    with client(tmp_path, tunnel_token="", peer=LAN, server="http://192.168.1.5:8000") as c:   # started with bare uvicorn
        r = c.get("/api/health", headers={"X-Forwarded-For": "127.0.0.1"})
        assert r.status_code == 403 and "RKA_TUNNEL_TOKEN" in r.json()["detail"]
    with client(tmp_path, tunnel_token="", peer=LAN, server="http://192.168.1.5:8000", allow_no_token=True) as c:
        assert c.get("/api/health").status_code == 200


def test_bind_check(monkeypatch):
    for v in ("RKA_TUNNEL_TOKEN", "RKA_ALLOW_NO_TOKEN", "RKA_REQUIRE_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    assert check_bind("127.0.0.1") is None and check_bind("::1") is None and check_bind("localhost") is None
    for host in ("0.0.0.0", "::", "192.168.1.5", "example.org"):
        assert "RKA_TUNNEL_TOKEN" in check_bind(host)
    monkeypatch.setenv("RKA_ALLOW_NO_TOKEN", "1")
    assert check_bind("0.0.0.0") is None
    monkeypatch.delenv("RKA_ALLOW_NO_TOKEN")
    monkeypatch.setenv("RKA_TUNNEL_TOKEN", KEY)
    assert check_bind("0.0.0.0") is None


def _env(tmp_path, **kw) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RKA_")}
    return dict(env, RKA_DATA_DIR=str(tmp_path / "data"), RKA_SOLVER_PATH="/nonexistent/rka_solve", **kw)


def test_server_refuses_a_public_address_without_a_key(tmp_path):
    for args, kw in (([], {"RKA_HOST": "0.0.0.0"}), (["--host", "0.0.0.0"], {}), (["--host=0.0.0.0"], {})):
        r = subprocess.run([sys.executable, "-m", "backend", *args], cwd=ROOT, env=_env(tmp_path, **kw),
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "erişim anahtarı yok" in r.stderr


def _lan_ip() -> str | None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))                     # no packet is sent; only picks the outgoing interface
            ip = s.getsockname()[0]
        except OSError:
            return None
    return ip if loopback(ip) is False else None


def test_real_server_addresses(tmp_path):
    """uvicorn itself (with its proxy_headers rewriting): loopback, forwarded, and through the network interface."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "backend", "--host", "0.0.0.0", "--port", str(port)], cwd=ROOT,
                         env=_env(tmp_path, RKA_TUNNEL_TOKEN=KEY), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def status(host: str, **headers: str) -> int:
        req = urllib.request.Request(f"http://{host}:{port}/api/health", headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            return opener.open(req, timeout=5).status
        except urllib.error.HTTPError as e:
            return e.code
    try:
        for _ in range(120):
            try:
                status("127.0.0.1")
                break
            except OSError:
                assert p.poll() is None, "server exited"
                time.sleep(0.25)
        assert status("127.0.0.1") == 200
        assert status("127.0.0.1", **{"X-Forwarded-For": "127.0.0.1"}) == 401
        assert status("127.0.0.1", **{"X-Forwarded-For": "127.0.0.1", "Authorization": f"Bearer {KEY}"}) == 200
        ip = _lan_ip()
        if ip:
            assert status(ip) == 401
            assert status(ip, **{"X-Forwarded-For": "127.0.0.1"}) == 401
            assert status(ip, Authorization=f"Bearer {KEY}") == 200
    finally:
        p.terminate()
        p.wait(15)
