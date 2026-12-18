"""Requests through a Cloudflare tunnel (CF-Ray header) need the token; direct requests do not."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.tests.conftest import make_settings

CF = {"CF-Ray": "8abc-IST", "CF-Connecting-IP": "203.0.113.7"}


def test_tunnel_requests_need_the_token(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, tunnel_token="s3cret-token"))) as c:
        assert c.get("/api/health").status_code == 200                       # direct (Colab proxy, localhost)
        r = c.get("/api/health", headers=CF)
        assert r.status_code == 401 and "anahtar" in r.json()["detail"]
        assert c.get("/api/health", headers=dict(CF, Authorization="Bearer wrong")).status_code == 401
        assert c.get("/api/health", headers=dict(CF, Authorization="Bearer s3cret-token")).status_code == 200
        # browser: ?token= once sets the cookie, later requests carry it
        r = c.get("/api/health?token=s3cret-token", headers=CF)
        assert r.status_code == 200 and "rka_token=s3cret-token" in r.headers["set-cookie"]
        assert c.get("/api/health", headers=dict(CF, Cookie="rka_token=s3cret-token")).status_code == 200
        assert c.get("/api/health", headers=dict(CF, Cookie="rka_token=nope")).status_code == 401


def test_no_token_configured_means_no_check(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get("/api/health", headers=CF).status_code == 200
