"""Response headers for the browser and size limits of request bodies (pure ASGI middleware)."""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[dict]], Callable[[dict], Awaitable[None]]], Awaitable[None]]

MIB = 1024 * 1024
MAX_BODY = 10 * MIB                       # every other request: JSON settings, lists of files and angles


class SecurityHeaders:
    """Headers on every HTTP response, refusals included (outermost middleware).

    Everything the interface loads comes from the application itself. ``RKA_FRAME_ANCESTORS`` names pages that may show
    it in a frame (default: none). The desktop window needs ``'unsafe-eval'``: pywebview hands the results of its
    bridge calls to the page with ``eval``; only the server the desktop application starts gets it (RKA_DESKTOP)."""

    def __init__(self, app: ASGIApp, frame_ancestors: str = "", desktop: bool = False) -> None:
        self.app = app
        ancestors = " ".join(frame_ancestors.replace(",", " ").split())
        if not ancestors or ";" in ancestors or not (ancestors.isascii() and ancestors.isprintable()):
            ancestors = "'none'"                 # a ";" would add a directive of its own
        script = "'self' 'unsafe-eval'" if desktop else "'self'"
        csp = ("default-src 'self'; "
               f"script-src {script}; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
               "font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
               f"base-uri 'none'; form-action 'self'; frame-ancestors {ancestors}")
        self.headers = [(b"content-security-policy", csp.encode()), (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"), (b"cross-origin-resource-policy", b"same-origin")]

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        api = scope.get("path", "").startswith("/api/")

        async def send_with_headers(msg: dict) -> None:
            if msg["type"] == "http.response.start":
                headers = list(msg.get("headers", []))
                names = {k.lower() for k, _ in headers}
                headers += [h for h in self.headers if h[0] not in names]
                if api and b"cache-control" not in names:
                    headers.append((b"cache-control", b"no-store"))
                msg = dict(msg, headers=headers)
            await send(msg)
        await self.app(scope, receive, send_with_headers)


class BodyLimit:
    """413 for a request body over the limit of its path: at once when ``Content-Length`` says so, else as soon as the
    received bytes pass it (chunked bodies), so that an oversized upload is not written to disk first."""

    def __init__(self, app: ASGIApp, limits: dict[str, int], default: int = MAX_BODY) -> None:
        self.app = app
        self.limits = sorted(limits.items(), key=lambda kv: -len(kv[0]))     # longest prefix first
        self.default = default

    def limit_of(self, path: str) -> int:
        return next((n for prefix, n in self.limits if path.startswith(prefix)), self.default)

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.limit_of(scope.get("path", ""))
        for k, v in scope.get("headers", []):
            if k.lower() == b"content-length" and v.isdigit() and int(v) > limit:
                return await self._too_large(send, limit)
        received = 0
        over = started = False

        async def limited_receive() -> dict:
            nonlocal received, over
            if over:
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > limit:
                    over = True
                    return {"type": "http.disconnect"}       # the application stops reading
            return msg

        async def guarded_send(msg: dict) -> None:
            nonlocal started
            if over and not started:
                return                                       # its answer to the cut-off body is replaced below
            started = True
            await send(msg)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not over:
                raise
        if over and not started:
            await self._too_large(send, limit)

    @staticmethod
    async def _too_large(send, limit: int) -> None:
        body = json.dumps({"detail": f"İstek çok büyük (en fazla {limit / MIB:.0f} MB)."}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})
