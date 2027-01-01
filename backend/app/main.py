"""FastAPI application factory.

    python -m backend            # or: uvicorn backend.app.main:app --port 8000
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api_docs import docs_page
from .audit import AuditActions, open_audit
from .catalog import get_catalog
from .demo_uav import close_uav
from .geom_jobs import GeometryManager
from .http_security import MIB, BodyLimit, SecurityHeaders
from .optimize import close_optimizer
from .jobs import JobManager
from .library import get_library
from .routers import datasets, geometries, jobs, reference, results, system
from .routers import training as training_router
from .sysmon import get_monitor
from .routers import demo as demo_router
from .routers import demo_uav as demo_uav_router
from .routers import exports as exports_router
from .routers import library as library_router
from .routers import optimize as optimize_router
from .routers import reports as reports_router
from .routers import targets as targets_router
from .settings import Settings, private_umask
from .state import AppState
from .storage import Store
from .tunnel_auth import TunnelAuthMiddleware, hide_key_in_logs

log = logging.getLogger("rka")


def _loc_str(loc: tuple[Any, ...]) -> str:
    parts = [str(p) for p in loc if p not in ("body", "query", "path")]
    return ".".join(parts)


def format_validation_error(exc: RequestValidationError) -> dict[str, Any]:
    """HTTP 422 body: ``detail`` is a single human-readable string (docs/contracts/rest_api.md)."""
    msgs = []
    errors = []
    for e in exc.errors():
        loc = _loc_str(tuple(e.get("loc", ())))
        msg = str(e.get("msg", "geçersiz değer"))
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        msgs.append(f"{loc}: {msg}" if loc else msg)
        errors.append({"loc": [str(x) for x in e.get("loc", ())], "msg": msg, "type": e.get("type")})
    return {"detail": "Geçersiz istek — " + "; ".join(msgs), "errors": errors}


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    hide_key_in_logs()
    get_library(settings)                        # adds the folders of the user's data library to the settings
    store = Store(settings.data_dir)
    audit = open_audit(settings.data_dir, secret=settings.tunnel_token)
    manager = JobManager(settings, store)
    geoms = GeometryManager(settings, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await geoms.start()
        await manager.start()
        get_monitor().start()                    # CPU / GPU usage history of the training page
        if settings.dataset_dirs or settings.model_dirs:
            get_catalog(settings).ensure()       # scan the (Drive) dataset folders in the background right away
        if settings.solver_kind == "none":
            log.warning("çözücü bulunamadı: arayüz açılır, çözüm işleri başlatılamaz (RKA_SOLVER_PATH / RKA_MOCK_SOLVER)")
        audit.write("server_start", version=settings.version, solver=settings.solver_kind,
                    key="set" if settings.tunnel_token else "none")
        log.info("Crest Studio backend hazır — çözücü: %s (%s)", settings.solver_kind, settings.solver_path or "-")
        try:
            yield
        finally:
            get_monitor().stop()
            close_optimizer(settings)            # before the mesh processes and the solver jobs
            close_uav(settings)                  # jobs and mesh processes of the UAV page
            await manager.stop()
            await geoms.stop()

    # /docs is served below: FastAPI's own pages load scripts from a CDN
    app = FastAPI(title="Crest Studio API", version=settings.version, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.rka = AppState(settings=settings, store=store, manager=manager, geoms=geoms)

    if "*" in settings.cors_origins:     # with credentials every web page could use the API
        raise RuntimeError("RKA_CORS_ORIGINS=* kullanılamaz: izin verilen adresleri tek tek yazın.")
    # innermost: request body limits (the upload and the image export have their own)
    app.add_middleware(BodyLimit, limits={"/api/geometries/upload": settings.max_upload_bytes + MIB,
                                          "/api/exports/": exports_router.MAX_BYTES})
    app.add_middleware(AuditActions, audit=audit)          # sees the status that the limit above gives too
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    # JSON (meshes, currents, RCS sweeps) compresses 3-5x; it matters behind the Colab / tunnel proxies.
    # Responses that already carry Content-Encoding (the pre-compressed SPA assets below) pass through untouched.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
    if settings.require_token and not settings.tunnel_token:
        raise RuntimeError("RKA_REQUIRE_TOKEN=1 için RKA_TUNNEL_TOKEN ile bir erişim anahtarı verin.")
    # outermost: checked before anything else runs (static files and WebSockets included)
    app.add_middleware(TunnelAuthMiddleware, token=settings.tunnel_token, require_always=settings.require_token,
                       trust_local_proxy=settings.trust_local_proxy, allow_no_token=settings.allow_no_token,
                       allowed_hosts=settings.allowed_hosts, allowed_origins=settings.cors_origins, audit=audit)
    # around everything, so that refusals carry the headers too
    app.add_middleware(SecurityHeaders, frame_ancestors=settings.frame_ancestors, desktop=settings.desktop)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(format_validation_error(exc), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    @app.get("/docs", include_in_schema=False)
    def docs() -> HTMLResponse:
        return HTMLResponse(docs_page(app.openapi()))

    for r in (system.router, geometries.router, jobs.router, results.router, reference.router, datasets.router):
        app.include_router(r)
    app.include_router(training_router.router)
    app.include_router(demo_router.router)
    app.include_router(demo_uav_router.router)
    app.include_router(library_router.router)
    app.include_router(optimize_router.router)
    app.include_router(exports_router.router)
    app.include_router(reports_router.router)
    app.include_router(targets_router.router)

    _mount_frontend(app, settings.frontend_dist)
    return app


_GZIP_TYPES = (".js", ".css", ".html", ".svg", ".json", ".txt", ".map", ".wasm")


def _precompress(root: Path) -> None:
    """Write <asset>.gz next to every compressible file of the built SPA once (plotly alone is 4.7 MB -> 1.4 MB)."""
    import gzip
    for p in root.rglob("*"):
        if p.suffix not in _GZIP_TYPES or not p.is_file() or p.stat().st_size < 1024:
            continue
        gz = p.with_name(p.name + ".gz")
        try:
            if not gz.exists() or gz.stat().st_mtime < p.stat().st_mtime:
                tmp = gz.with_name(gz.name + ".tmp")
                tmp.write_bytes(gzip.compress(p.read_bytes(), compresslevel=9, mtime=0))
                tmp.replace(gz)
        except OSError as exc:            # read-only dist: assets are then gzipped per request by the middleware
            log.warning("ön sıkıştırma yapılamadı (%s): %s", p.name, exc)
            return


def _mount_frontend(app: FastAPI, dist: Optional[Path]) -> None:
    """Serve the built SPA from ``dist`` at "/" (SPA fallback to index.html).

    Hashed files under assets/ never change -> cached for a year; index.html is revalidated every time so a new
    build is picked up at once. A pre-compressed <file>.gz is sent when the browser accepts gzip."""
    if dist is None or not (dist / "index.html").is_file():
        return
    root = dist.resolve()
    _precompress(root)

    def send(path: Path, request: Request) -> Response:
        immutable = path.parent.name == "assets"
        headers = {"Cache-Control": "public, max-age=31536000, immutable" if immutable else "no-cache"}
        gz = path.with_name(path.name + ".gz")
        if "gzip" in request.headers.get("accept-encoding", "") and gz.is_file():
            import mimetypes
            headers.update({"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
            mt = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if mt.startswith("text/") or mt in ("application/javascript", "application/json"):
                mt += "; charset=utf-8"
            return FileResponse(gz, media_type=mt, headers=headers)
        return FileResponse(path, headers=headers)

    @app.get("/{full_path:path}", include_in_schema=False, response_model=None)
    def spa(full_path: str, request: Request) -> Response:
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse({"detail": "Bulunamadı"}, status_code=404)
        if full_path:
            cand = (root / full_path).resolve()
            if cand.is_file() and (cand == root or root in cand.parents) and not cand.name.endswith(".gz"):
                return send(cand, request)
        return send(root / "index.html", request)


private_umask()
app = create_app()
# the key stays in this process: solver, meshing and training processes do not inherit it
os.environ.pop("RKA_TUNNEL_TOKEN", None)
