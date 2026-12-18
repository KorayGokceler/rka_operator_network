"""Token check for requests that arrive through a Cloudflare tunnel (the notebook's GENEL_BAGLANTI option).

Cloudflare adds ``CF-Ray`` / ``CF-Connecting-IP`` to every request it forwards and clients cannot remove them, so a
request without them reached the server directly (localhost, the Colab port proxy) and passes untouched. A tunnelled
request needs the token as ``Authorization: Bearer <token>``, the ``rka_token`` cookie or a ``?token=`` query
parameter; a correct query parameter also sets the cookie, so a browser opened at ``https://…/?token=…`` keeps working.
"""
from __future__ import annotations

import hmac
import json
from http.cookies import SimpleCookie
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qs

COOKIE = "rka_token"
Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[dict]], Callable[[dict], Awaitable[None]]], Awaitable[None]]


class TunnelAuthMiddleware:
    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token = token

    def _ok(self, value: str) -> bool:
        return bool(value) and hmac.compare_digest(value.encode(), self.token.encode())

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket") or not self.token:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if "cf-ray" not in headers and "cf-connecting-ip" not in headers:
            return await self.app(scope, receive, send)          # direct: localhost / Colab proxy
        auth = headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get("cookie", ""))
        except Exception:  # noqa: BLE001 - a malformed cookie header is simply no cookie
            pass
        from_cookie = cookie[COOKIE].value if COOKIE in cookie else ""
        query = (parse_qs(scope.get("query_string", b"").decode("latin-1")).get("token") or [""])[0]
        if self._ok(bearer) or self._ok(from_cookie):
            return await self.app(scope, receive, send)
        if self._ok(query):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)

            async def send_with_cookie(msg: dict) -> None:
                if msg["type"] == "http.response.start":
                    msg = dict(msg, headers=list(msg.get("headers", [])) + [(
                        b"set-cookie", f"{COOKIE}={self.token}; Path=/; HttpOnly; Secure; SameSite=Lax".encode())])
                await send(msg)
            return await self.app(scope, receive, send_with_cookie)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": "Genel bağlantı anahtarı gerekli (Authorization: Bearer … ya da ?token=…)."}).encode()
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": body})
