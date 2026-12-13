"""FastAPI application factory.

    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .geom_jobs import GeometryManager
from .jobs import JobManager
from .routers import datasets, geometries, jobs, reference, results, system
from .settings import Settings
from .state import AppState
from .storage import Store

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
    store = Store(settings.data_dir)
    manager = JobManager(settings, store)
    geoms = GeometryManager(settings, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await geoms.start()
        await manager.start()
        log.info("RKA backend hazır — çözücü: %s (%s)", settings.solver_kind, settings.solver_path or "mock")
        try:
            yield
        finally:
            await manager.stop()
            await geoms.stop()

    app = FastAPI(title="RKA RCS Backend", version=settings.version, lifespan=lifespan)
    app.state.rka = AppState(settings=settings, store=store, manager=manager, geoms=geoms)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(format_validation_error(exc), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    for r in (system.router, geometries.router, jobs.router, results.router, reference.router, datasets.router):
        app.include_router(r)

    _mount_frontend(app, settings.frontend_dist)
    return app


def _mount_frontend(app: FastAPI, dist: Optional[Path]) -> None:
    """Serve the built SPA from ``dist`` at "/" (SPA fallback to index.html)."""
    if dist is None or not (dist / "index.html").is_file():
        return
    root = dist.resolve()

    @app.get("/{full_path:path}", include_in_schema=False, response_model=None)
    def spa(full_path: str) -> FileResponse | JSONResponse:
        if full_path == "api" or full_path.startswith("api/"):
            return JSONResponse({"detail": "Bulunamadı"}, status_code=404)
        if full_path:
            cand = (root / full_path).resolve()
            if cand.is_file() and (cand == root or root in cand.parents):
                return FileResponse(cand)
        return FileResponse(root / "index.html")


app = create_app()
