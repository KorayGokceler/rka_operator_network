"""What a web page in the user's browser can and cannot do, response headers, and size limits."""
from __future__ import annotations

import re
import sys

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.main import create_app
from backend.app.settings import Settings
from backend.tests.conftest import make_settings

KEY = "s3cret-token-of-the-test"
OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
EVIL = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
OLD_BROWSER = {"Origin": "https://evil.example"}                       # no Sec-Fetch-Site


def client(tmp_path, peer=("127.0.0.1", 40000), server="http://127.0.0.1:8000", **kw) -> TestClient:
    return TestClient(create_app(make_settings(tmp_path, **kw)), base_url=server, client=peer)


def close_code(c: TestClient, **headers) -> int:
    # a full address: the test client would otherwise connect to "testserver", which is no TCP address
    url = f"ws://{c.base_url.netloc.decode()}/api/jobs/j_none/events"
    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(url, headers=headers) as s:
        s.receive_json()
    return e.value.code


# ------------------------------------------------------------------------------------------------ Host
@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "localhost.evil.example:8000",
                                  "evil.example@127.0.0.1", "[evil.example]"])
def test_foreign_host_is_refused_without_a_key(tmp_path, host):
    with client(tmp_path) as c:
        assert c.get("/api/health", headers={"Host": host}).status_code == 403
        assert close_code(c, Host=host) == 1008
    with client(tmp_path, tunnel_token=KEY) as c:
        assert c.get("/api/health", headers={"Host": host}).status_code == 401
        assert c.get("/api/health", headers={"Host": host, "Authorization": f"Bearer {KEY}"}).status_code == 200


@pytest.mark.parametrize("host", ["localhost:9999", "[::1]:8000", "127.0.0.1", "192.168.1.9:8000", "rka.localhost",
                                  "LOCALHOST.:8000", "station.example:8000"])
def test_addresses_localhost_and_allowed_names(tmp_path, host):
    with client(tmp_path, allowed_hosts=["station.example"]) as c:
        assert c.get("/api/health", headers={"Host": host}).status_code == 200


def test_host_is_not_checked_behind_the_trusted_proxy(tmp_path):
    with client(tmp_path, trust_local_proxy=True, tunnel_token=KEY) as c:
        assert c.get("/api/health", headers={"Host": "abc.colab.example", "X-Forwarded-For": "10.0.0.1"}).status_code == 200


def test_variables(monkeypatch):
    monkeypatch.setenv("RKA_ALLOWED_HOSTS", "a.example, b.example")
    monkeypatch.setenv("RKA_FRAME_ANCESTORS", "https://a.example")
    monkeypatch.setenv("RKA_DESKTOP", "1")
    s = Settings.from_env()
    assert s.allowed_hosts == ["a.example", "b.example"] and s.frame_ancestors == "https://a.example" and s.desktop


def test_cors_wildcard_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="RKA_CORS_ORIGINS"):
        create_app(make_settings(tmp_path, cors_origins=["*"]))


# ------------------------------------------------------------------------------------------------ Origin
@pytest.mark.parametrize("key", ["", KEY])
@pytest.mark.parametrize("headers", [EVIL, OLD_BROWSER, {"Origin": "null"},
                                     {"Origin": "http://127.0.0.1:3000"},
                                     {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"}])
def test_other_pages_cannot_change_anything(tmp_path, key, headers):
    with client(tmp_path, tunnel_token=key, export_dir=tmp_path / "exports") as c:
        if key:
            c.cookies.set("rka_token", key)
        r = c.post("/api/geometries/upload", files={"file": ("a.obj", OBJ)}, headers=headers)
        assert r.status_code == 403, r.text
        assert not list((tmp_path / "data" / "geometries").iterdir())
        r = c.post("/api/exports/png", content=PNG, headers={**headers, "Content-Type": "text/plain"})
        assert r.status_code == 403 and not (tmp_path / "exports").exists()
        assert c.delete("/api/geometries/g_none", headers=headers).status_code == 403
        assert close_code(c, **headers) == 1008
        assert c.get("/api/health", headers=headers).status_code == 200        # reading is left to the browser (CORS)


@pytest.mark.parametrize("headers", [
    {},                                                                                  # curl, scripts
    {"Origin": "http://127.0.0.1:8000", "Sec-Fetch-Site": "same-origin"},                # the interface itself
    {"Origin": "http://127.0.0.1:8000"},                                                 # ... in an older browser
    {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-site"},                  # development server
    {"Sec-Fetch-Site": "none"},                                                          # typed by the user
])
def test_the_interface_and_programs_pass(tmp_path, headers):
    with client(tmp_path, export_dir=tmp_path / "exports") as c:
        assert c.post("/api/exports/png", content=PNG, headers=headers).status_code == 200
        assert close_code(c, **headers) == 4404                                          # reached the route


def test_bearer_key_passes_and_default_port_matches(tmp_path):
    with client(tmp_path, tunnel_token=KEY, export_dir=tmp_path / "x") as c:
        r = c.post("/api/exports/png", content=PNG, headers={**EVIL, "Authorization": f"Bearer {KEY}"})
        assert r.status_code == 200
    with client(tmp_path, peer=("10.0.0.5", 1), server="http://rka.example", tunnel_token=KEY, export_dir=tmp_path / "y") as c:
        c.cookies.set("rka_token", KEY)
        for origin in ("http://rka.example", "http://rka.example:80"):
            assert c.post("/api/exports/png", content=PNG, headers={"Origin": origin}).status_code == 200
        assert c.post("/api/exports/png", content=PNG, headers={"Origin": "http://rka.example:81"}).status_code == 403
        # a reverse proxy that rewrites Host and says so
        assert c.post("/api/exports/png", content=PNG,
                      headers={"Origin": "https://public.example", "X-Forwarded-Host": "public.example"}).status_code == 200


# ------------------------------------------------------------------------------------------------ headers, /docs
def test_security_headers_on_every_answer(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>app</html>")
    with client(tmp_path, frontend_dist=dist) as c, client(tmp_path, tunnel_token=KEY, require_token=True) as locked:
        answers = [c.get("/"), c.get("/api/health"), c.get("/api/none"), locked.get("/api/health"),
                   c.get("/api/health", headers={"Host": "evil.example"})]
        assert [a.status_code for a in answers] == [200, 200, 404, 401, 403]
        for r in answers:
            csp = r.headers["content-security-policy"]
            assert "script-src 'self';" in csp and "frame-ancestors 'none'" in csp and "unsafe-eval" not in csp
            assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer"
            assert r.headers["cross-origin-resource-policy"] == "same-origin"
        assert answers[0].headers["cache-control"] == "no-cache" and answers[1].headers["cache-control"] == "no-store"


def test_desktop_window_and_frame_settings(tmp_path):
    with client(tmp_path, desktop=True, frame_ancestors="https://a.example https://b.example") as c:
        csp = c.get("/api/health").headers["content-security-policy"]
        assert "script-src 'self' 'unsafe-eval';" in csp
        assert csp.endswith("frame-ancestors https://a.example https://b.example")
    with client(tmp_path, frame_ancestors="https://a.example; script-src *") as c:       # cannot add a directive
        assert c.get("/api/health").headers["content-security-policy"].endswith("frame-ancestors 'none'")


def test_docs_page_is_local(tmp_path):
    with client(tmp_path) as c:
        r = c.get("/docs")
        assert r.status_code == 200 and "/api/geometries/upload" in r.text
        assert "<script" not in r.text and not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", r.text)
        assert c.get("/redoc").status_code == 404 and c.get("/openapi.json").status_code == 200


# ------------------------------------------------------------------------------------------------ body limits
def _chunks(n: int, size: int = 1 << 20):
    for _ in range(n):
        yield b"x" * size


def test_oversized_bodies_get_413(tmp_path):
    with client(tmp_path, max_upload_bytes=1 << 20, export_dir=tmp_path / "exports") as c:
        head = {"Content-Type": "application/json"}
        assert c.post("/api/jobs", content=b" " * (10 * 2**20 + 1), headers=head).status_code == 413    # declared
        assert c.post("/api/jobs", content=_chunks(11), headers=head).status_code == 413               # chunked
        assert c.post("/api/exports/png", content=_chunks(41)).status_code == 413
        assert c.post("/api/exports/png", content=PNG + b"0" * (11 * 2**20)).status_code == 200       # up to 40 MB
        form = {"Content-Type": "multipart/form-data; boundary=BB"}

        def body():
            yield b'--BB\r\nContent-Disposition: form-data; name="file"; filename="a.obj"\r\n\r\n'
            yield from _chunks(4)
            yield b"\r\n--BB--\r\n"
        for content in (body(), b"".join(body())):
            r = c.post("/api/geometries/upload", content=content, headers=form)
            assert r.status_code == 413, r.text
        assert not list((tmp_path / "data" / "geometries").iterdir())
        assert c.get("/api/health").status_code == 200


def test_mie_size_limit(tmp_path):
    with client(tmp_path) as c:
        big = {"radius_m": 100.0, "frequency_hz": 3e9}
        r = c.get("/api/reference/mie", params=big)
        assert r.status_code == 422 and "ka" in r.json()["detail"]
        r = c.get("/api/reference/mie/sweep", params={"radius_m": 100.0, "f_start": 1e8, "f_stop": 3e9})
        assert r.status_code == 422
        assert c.get("/api/reference/mie", params={"radius_m": 1.0, "frequency_hz": 1.4e10}).status_code == 200
        r = c.get("/api/reference/mie", params={"radius_m": 1.0, "frequency_hz": 9e10, "mode": "bistatic",
                                                "theta_step": 0.002})
        assert r.status_code == 422


# ------------------------------------------------------------------------------------------------ geometry worker
@pytest.mark.skipif(sys.platform != "linux", reason="address space limit: Linux")
def test_worker_over_its_memory_limit_fails_readably(tmp_path, monkeypatch):
    monkeypatch.setenv("RKA_GEOM_MEM_GB", "0.25")
    with client(tmp_path) as c:
        r = c.post("/api/geometries/generate", json={"shape": "sphere", "mesh": {"edge_length_m": 0.002}})
        assert r.status_code in (422, 500), r.text
        assert "bellek" in r.json()["detail"] or "başarısız" in r.json()["detail"]
        assert c.get("/api/health").status_code == 200 and c.get("/api/geometries").json() == []
