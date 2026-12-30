"""Access key check of every request that does not come straight from this computer, and checks against other web pages
open in the user's browser.

Without the key a request passes only when it is *direct loopback*: both ends of the connection are loopback addresses
and it carries no forwarding header (``X-Forwarded-*``, ``Forwarded``, ``X-Real-IP``, ``Via``, ``CF-*``, ...). A tunnel
or reverse proxy on this machine also connects from 127.0.0.1, but adds such headers. uvicorn's ``proxy_headers`` may
rewrite ``scope["client"]`` from X-Forwarded-For; that cannot open the door, because the header itself stays visible.
A local forwarder that adds no header (bare nginx ``proxy_pass``, ``ssh -R``) looks direct: use RKA_REQUIRE_TOKEN there.

All other requests (HTTP, WebSocket, static files) need the key as ``Authorization: Bearer <key>``, the ``rka_token``
cookie or a ``?token=`` query parameter; a correct query parameter also sets the cookie, so a browser opened at
``https://.../?token=...`` keeps working. A page opened that way is redirected to the same address without the
parameter, so the key does not stay in the address bar or the history; server logs show ``token=***``.

Two checks protect a server that does not ask for the key:

* *Host*: a request passes without the key only if it names the server by an IP address, ``localhost``,
  ``*.localhost`` or a name in ``RKA_ALLOWED_HOSTS``. A web page that points its own domain name at this computer (DNS
  rebinding) is refused. Not checked for the proxy of ``RKA_TRUST_LOCAL_PROXY``.
* *Origin* (every POST / PUT / PATCH / DELETE and WebSocket, with or without a key): a browser request from another
  page is refused. Programs that send no ``Origin`` (curl, scripts) and requests with a valid ``Authorization: Bearer``
  key are not affected; ``RKA_CORS_ORIGINS`` are accepted.

* ``RKA_TUNNEL_TOKEN``       the key ("" -> no key)
* ``RKA_REQUIRE_TOKEN=1``    ask for it on direct loopback requests too (servers with several users)
* ``RKA_TRUST_LOCAL_PROXY=1`` loopback requests forwarded by a proxy that has its own login pass without the key, unless
  they carry Cloudflare headers. Set by the Colab notebook: the Colab port proxy is bound to the owner's Google login.
* ``RKA_ALLOW_NO_TOKEN=1``   without a key: serve other computers too (otherwise only connections to a loopback address)
* ``RKA_ALLOWED_HOSTS``      further host names that need no key (comma separated, without port)
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
from http.cookies import SimpleCookie
from typing import Any, Awaitable, Callable, Iterable, Optional
from urllib.parse import parse_qs, quote, unquote, urlsplit

log = logging.getLogger("rka.auth")

SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
_KEY_IN_URL = re.compile(r"([?&]token=)[^&\s\"']+")
_HOST_RE = re.compile(r"(?:\[(?P<v6>[^\]@/]*)\]|(?P<name>[^:@/\[\]]*))(?::\d*)?\Z")
COOKIE = "rka_token"
FORWARD_HEADERS = {"forwarded", "via", "x-real-ip", "true-client-ip", "x-client-ip", "x-cluster-client-ip",
                   "x-original-forwarded-for", "x-envoy-external-address", "tailscale-user-login"}
FORWARD_PREFIXES = ("x-forwarded-", "cf-")
Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[dict]], Callable[[dict], Awaitable[None]]], Awaitable[None]]


class _HideKey(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        def hide(x: Any) -> Any:
            return _KEY_IN_URL.sub(r"\1***", x) if isinstance(x, str) else x
        record.msg = hide(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(hide(a) for a in record.args)
        return True


def hide_key_in_logs() -> None:
    """The request lines uvicorn logs carry the query, and with it a ``?token=``."""
    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        if not any(isinstance(f, _HideKey) for f in logger.filters):
            logger.addFilter(_HideKey())


def loopback(host: Optional[str]) -> Optional[bool]:
    """True / False for an IP address or "localhost"; None if ``host`` is not an address (unix socket, test client)."""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address((host or "").strip("[]").split("%")[0])
    except ValueError:
        return None
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def host_name(value: str) -> Optional[str]:
    """The name part of a ``Host`` value (lower case, no port, no brackets); None if it is not a valid one."""
    m = _HOST_RE.match(value.strip())
    if m is None:
        return None
    return (m["v6"] if m["v6"] is not None else m["name"]).lower().rstrip(".")


def _authority(value: str, scheme: str = "") -> Optional[tuple[str, int]]:
    """(host, port) of an origin or of a ``Host`` value; the default port of ``scheme`` if none is written."""
    try:
        u = urlsplit(value if "://" in value else f"{scheme}://{value}")
        port = u.port or (443 if u.scheme in ("https", "wss") else 80)
        return (u.hostname.rstrip("."), port) if u.hostname else None
    except ValueError:
        return None


def is_forwarded(headers: dict[str, str]) -> bool:
    return any(h in FORWARD_HEADERS or h.startswith(FORWARD_PREFIXES) for h in headers)


def _host(addr: Any) -> Optional[str]:
    return str(addr[0]) if addr else None


class TunnelAuthMiddleware:
    def __init__(self, app: ASGIApp, token: str, require_always: bool = False, trust_local_proxy: bool = False,
                 allow_no_token: bool = False, allowed_hosts: Iterable[str] = (),
                 allowed_origins: Iterable[str] = (), audit: Any = None) -> None:
        self.app = app
        self.audit = audit                       # backend/app/audit.py
        self.allowed_hosts = {h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip()}
        self.allowed_origins = {o.strip().lower().rstrip("/") for o in allowed_origins}
        self.token = token
        self.require_always = require_always
        self.trust_local_proxy = trust_local_proxy
        self.allow_no_token = allow_no_token

    def _let_in(self, scope: Scope, how: str) -> None:
        scope["rka.auth"] = how
        if self.audit and how != "local":
            self.audit.key_used(_host(scope.get("client")) or "", how)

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

    def _host_ok(self, scope: Scope, headers: dict[str, str]) -> bool:
        """May this name be used without the key? (An address cannot be re-pointed by DNS; a domain name can.)"""
        local = loopback(_host(scope.get("server")))
        if local is None or (local and self.trust_local_proxy):      # not a TCP connection / the proxy sets the name
            return True
        if "host" not in headers:                                    # no browser leaves it out
            return True
        name = host_name(headers["host"])
        if name is None:
            return False
        if name == "localhost" or name.endswith(".localhost") or name in self.allowed_hosts:
            return True
        try:
            ipaddress.ip_address(name.split("%")[0])
        except ValueError:
            return False
        return True

    def _origin_ok(self, scope: Scope, headers: dict[str, str]) -> bool:
        """Does a state-changing request or a WebSocket come from a page of this application (or from no page)?"""
        origin = headers.get("origin")
        site = headers.get("sec-fetch-site", "").lower()
        if origin is None and not site:
            return True                                              # not a browser
        if origin is not None and origin.lower().rstrip("/") in self.allowed_origins:
            return True
        if site:                                                     # set by the browser, a page cannot forge it
            return site in ("same-origin", "none")
        scheme = "https" if scope.get("scheme") in ("https", "wss") else "http"
        theirs = _authority(origin or "")
        for name in (headers.get("host"), headers.get("x-forwarded-host", "").split(",")[0].strip()):
            if theirs and name and theirs == _authority(name, urlsplit(origin or "").scheme or scheme):
                return True
        if self.trust_local_proxy and loopback(_host(scope.get("server"))):
            log.info("Origin %s does not match the Host the proxy passed on; accepted (RKA_TRUST_LOCAL_PROXY)", origin)
            return True
        return False

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        changes = scope["type"] == "websocket" or scope.get("method", "GET").upper() not in SAFE_METHODS
        foreign_origin = "İstek başka bir web sayfasından geldiği için reddedildi."
        if not self.token:
            if not self.allow_no_token and loopback(_host(scope.get("server"))) is False:
                return await self._refuse(scope, send, 403, "Bu sunucu erişim anahtarı olmadan başlatıldı ve yalnız "
                                          "çalıştığı bilgisayardan açılabilir (RKA_TUNNEL_TOKEN ile anahtar verin).")
            if not self._host_ok(scope, headers):
                return await self._refuse(scope, send, 403, "Bu adla anahtarsız erişim yok: IP adresi ya da localhost "
                                          "kullanın (başka adlar: RKA_ALLOWED_HOSTS).")
            if changes and not self._origin_ok(scope, headers):
                return await self._refuse(scope, send, 403, foreign_origin)
            self._let_in(scope, "local")
            return await self.app(scope, receive, send)
        auth = headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if self._ok(bearer):                                          # a page cannot add this header to another site
            self._let_in(scope, "key")
            return await self.app(scope, receive, send)
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get("cookie", ""))
        except Exception:  # noqa: BLE001 - a malformed cookie header is simply no cookie
            pass
        from_cookie = unquote(cookie[COOKIE].value) if COOKIE in cookie else ""
        query = (parse_qs(scope.get("query_string", b"").decode("latin-1")).get("token") or [""])[0]
        exempt = self._exempt(scope, headers) and self._host_ok(scope, headers)
        if not (exempt or self._ok(from_cookie) or self._ok(query)):
            return await self._refuse(scope, send, 401,
                                      "Erişim anahtarı gerekli (Authorization: Bearer … ya da ?token=…).")
        if changes and not self._origin_ok(scope, headers):
            return await self._refuse(scope, send, 403, foreign_origin)
        self._let_in(scope, "cookie" if self._ok(from_cookie) else "link" if self._ok(query) else "local")
        page = (scope["type"] == "http" and scope.get("method") == "GET" and self._ok(query)
                and "text/html" in headers.get("accept", ""))         # a browser opening ?token=..., not a program
        if not page and (exempt or self._ok(from_cookie) or scope["type"] != "http"):
            return await self.app(scope, receive, send)
        # "Secure" only behind https: a browser drops such a cookie on plain http (http://192.168.x.x:8000)
        https = (scope.get("scheme") == "https" or "cf-ray" in headers
                 or headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https")
        value = (f"{COOKIE}={quote(self.token, safe='')}; Path=/; HttpOnly; {'Secure; ' if https else ''}"
                 "SameSite=Lax").encode()

        if page:
            return await self._redirect_without_key(scope, send, value)

        async def send_with_cookie(msg: dict) -> None:
            if msg["type"] == "http.response.start":
                msg = dict(msg, headers=list(msg.get("headers", [])) + [(b"set-cookie", value)])
            await send(msg)
        return await self.app(scope, receive, send_with_cookie)

    @staticmethod
    async def _redirect_without_key(scope: Scope, send, cookie: bytes) -> None:
        # relative to the requested page, so that it also works below a prefix of a proxy
        path = scope.get("raw_path") or quote(scope.get("path", "/")).encode()
        location = b"./" + path.split(b"?", 1)[0].rsplit(b"/", 1)[-1]
        rest = [p for p in scope.get("query_string", b"").split(b"&") if p and unquote(p.split(b"=")[0].decode("latin-1")) != "token"]
        if rest:
            location += b"?" + b"&".join(rest)
        await send({"type": "http.response.start", "status": 303, "headers": [
            (b"location", location), (b"set-cookie", cookie), (b"content-length", b"0"), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": b""})

    async def _refuse(self, scope: Scope, send, status: int, detail: str) -> None:
        if self.audit:
            self.audit.refused(_host(scope.get("client")) or "", path=scope.get("path", ""),
                               method=scope.get("method", "WEBSOCKET"), result=status)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
