"""Access key check of every request that does not come straight from this computer.

Without the key a request passes only when it is *direct loopback*: both ends of the connection are loopback addresses
and it carries no forwarding header (``X-Forwarded-*``, ``Forwarded``, ``X-Real-IP``, ``Via``, ``CF-*``, ...). A tunnel
or reverse proxy on this machine also connects from 127.0.0.1, but adds such headers. uvicorn's ``proxy_headers`` may
rewrite ``scope["client"]`` from X-Forwarded-For; that cannot open the door, because the header itself stays visible.
A local forwarder that adds no header (bare nginx ``proxy_pass``, ``ssh -R``) looks direct: use RKA_REQUIRE_TOKEN there.

All other requests (HTTP, WebSocket, static files) need the key as ``Authorization: Bearer <key>``, the ``rka_token``
cookie or a ``?token=`` query parameter; a correct query parameter also sets the cookie, so a browser opened at
``https://.../?token=...`` keeps working.

* ``RKA_TUNNEL_TOKEN``       the key ("" -> no key)
* ``RKA_REQUIRE_TOKEN=1``    ask for it on direct loopback requests too (servers with several users)
* ``RKA_TRUST_LOCAL_PROXY=1`` loopback requests forwarded by a proxy that has its own login pass without the key, unless
  they carry Cloudflare headers. Set by the Colab notebook: the Colab port proxy is bound to the owner's Google login.
* ``RKA_ALLOW_NO_TOKEN=1``   without a key: serve other computers too (otherwise only connections to a loopback address)
"""
from __future__ import annotations

import hmac
import ipaddress
import json
from http.cookies import SimpleCookie
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import parse_qs, quote, unquote

COOKIE = "rka_token"
FORWARD_HEADERS = {"forwarded", "via", "x-real-ip", "true-client-ip", "x-client-ip", "x-cluster-client-ip",
                   "x-original-forwarded-for", "x-envoy-external-address", "tailscale-user-login"}
FORWARD_PREFIXES = ("x-forwarded-", "cf-")
Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[dict]], Callable[[dict], Awaitable[None]]], Awaitable[None]]


def loopback(host: Optional[str]) -> Optional[bool]:
    """True / False for an IP address or "localhost"; None if ``host`` is not an address (unix socket, test client)."""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    except ValueError:
        return None
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def is_forwarded(headers: dict[str, str]) -> bool:
    return any(h in FORWARD_HEADERS or h.startswith(FORWARD_PREFIXES) for h in headers)


def _host(addr: Any) -> Optional[str]:
    return str(addr[0]) if addr else None


class TunnelAuthMiddleware:
    def __init__(self, app: ASGIApp, token: str, require_always: bool = False, trust_local_proxy: bool = False,
                 allow_no_token: bool = False) -> None:
        self.app = app
        self.token = token
        self.require_always = require_always
        self.trust_local_proxy = trust_local_proxy
        self.allow_no_token = allow_no_token

    def _ok(self, value: str) -> bool:
        return bool(value) and hmac.compare_digest(value.encode(), self.token.encode())

    def _exempt(self, scope: Scope, headers: dict[str, str]) -> bool:
        """May this request pass without the key?"""
        if self.require_always:
            return False
        # scope["server"] is the local address of the accepted connection: no header can change it
        local = loopback(_host(scope.get("server")))
        if self.trust_local_proxy and local:
            return not any(h.startswith("cf-") for h in headers)
        return bool(loopback(_host(scope.get("client")))) and local is not False and not is_forwarded(headers)

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if not self.token:
            if not self.allow_no_token and loopback(_host(scope.get("server"))) is False:
                return await self._refuse(scope, send, 403, "Bu sunucu erişim anahtarı olmadan başlatıldı ve yalnız "
                                          "çalıştığı bilgisayardan açılabilir (RKA_TUNNEL_TOKEN ile anahtar verin).")
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if self._exempt(scope, headers):
            return await self.app(scope, receive, send)
        auth = headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get("cookie", ""))
        except Exception:  # noqa: BLE001 - a malformed cookie header is simply no cookie
            pass
        from_cookie = unquote(cookie[COOKIE].value) if COOKIE in cookie else ""
        query = (parse_qs(scope.get("query_string", b"").decode("latin-1")).get("token") or [""])[0]
        if self._ok(bearer) or self._ok(from_cookie):
            return await self.app(scope, receive, send)
        if self._ok(query):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)
            # "Secure" only behind https: a browser drops such a cookie on plain http (http://192.168.x.x:8000)
            https = (scope.get("scheme") == "https" or "cf-ray" in headers
                     or headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https")
            value = (f"{COOKIE}={quote(self.token, safe='')}; Path=/; HttpOnly; {'Secure; ' if https else ''}"
                     "SameSite=Lax").encode()

            async def send_with_cookie(msg: dict) -> None:
                if msg["type"] == "http.response.start":
                    msg = dict(msg, headers=list(msg.get("headers", [])) + [(b"set-cookie", value)])
                await send(msg)
            return await self.app(scope, receive, send_with_cookie)
        await self._refuse(scope, send, 401, "Erişim anahtarı gerekli (Authorization: Bearer … ya da ?token=…).")

    @staticmethod
    async def _refuse(scope: Scope, send, status: int, detail: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
