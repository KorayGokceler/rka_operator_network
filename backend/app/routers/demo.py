"""Live demo routes: /api/demo/* — morph a dataset family's aircraft and predict its current with a surrogate.

GET  /api/demo/families                 families (shard based) with parameter specs, grids and compatible models
GET  /api/demo/families/{id}/mesh.bin   base mesh (u32 Nv, u32 Nt, f32[3Nv], u32[3Nt]); immutable per family
POST /api/demo/morph                    {family, params} -> morphed vertices (binary, see demo.pack)
POST /api/demo/predict                  {family, model, params, frequency_hz, phi_deg, pol, want_rcs, reference}
                                        -> vertices + per-triangle |J| (float16 / max) + σ(φ) cut + timings
POST /api/demo/warmup                   {family, model} loads the base mesh and the model (first predict is fast)
GET  /api/demo/families/{id}/val?model= validation designs of the model's training data (data.val_fraction hash
                                        carve-out of its shards + stored "val" designs) with params and frequencies
GET  /api/demo/families/{id}/confidence?model=   state of the confidence calibration of a model
POST /api/demo/confidence               calibrated confidence of a prediction: error bars, RMS bound, score
POST /api/demo/confidence/calibrate     {family, model} starts the calibration in the background

Predictions run one at a time; a request whose client has gone away while it waited (the UI aborts stale requests
when a slider moves on) is dropped before it starts computing.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .. import demo as dm
from ..catalog import get_catalog
from ..datasets import inside
from ..geometry_service import mesh_bin_bytes
from ..state import AppState, get_state
from .datasets import _catalog, _models

log = logging.getLogger("rka.demo")
router = APIRouter(prefix="/api/demo", tags=["demo"])

BIN_HEADERS = {"Cache-Control": "no-store", "Content-Encoding": "identity"}   # floats barely compress: skip gzip


class MorphRequest(BaseModel):
    family: str
    params: dict[str, float] = Field(default_factory=dict)


class PredictRequest(MorphRequest):
    model: Optional[str] = None
    frequency_hz: float = Field(gt=0, le=1e12)
    phi_deg: float = Field(ge=-360, le=720)
    pol: Literal["theta", "phi"] = "theta"
    want_rcs: bool = True
    want_vertices: bool = True
    reference: bool = False


class BenchmarkRequest(MorphRequest):
    model: Optional[str] = None
    frequency_hz: float = Field(gt=0, le=1e12)
    repeats: int = Field(3, ge=1, le=10)


class ConfidenceRequest(MorphRequest):
    model: str
    frequency_hz: float = Field(gt=0, le=1e12)
    phi_deg: float = Field(ge=-360, le=720)
    pol: Literal["theta", "phi"] = "theta"


class CalibrateRequest(BaseModel):
    family: str
    model: str


class WarmupRequest(BaseModel):
    family: str
    model: Optional[str] = None


def _lock(request: Request) -> asyncio.Lock:
    """One prediction at a time per app (created lazily inside the app's event loop)."""
    lk = getattr(request.app.state, "demo_lock", None)
    if lk is None:
        lk = request.app.state.demo_lock = asyncio.Lock()
    return lk


def _service(st: AppState) -> dm.DemoService:
    return dm.get_service(st.settings)


def _refresh(st: AppState, wait: bool = True) -> tuple[dm.DemoService, list[dm.Family], list[dict[str, Any]]]:
    cat = _catalog(st) if wait else get_catalog(st.settings)
    svc = _service(st)
    fams = svc.refresh(cat.files, cat.designs)
    return svc, fams, _models(st, cat)


def _families_or_refresh(st: AppState, fid: str) -> dm.DemoService:
    svc = _service(st)
    if fid not in svc.families:
        _refresh(st)
    return svc


def _model_path(st: AppState, model: Optional[str]) -> Optional[str]:
    if not model:
        return None
    mp = Path(model).expanduser()
    if not inside(mp, st.settings.model_dirs) or not (mp / "config.json").is_file():
        raise HTTPException(403, "Model klasörü model klasörlerinin dışında ya da geçersiz")
    return str(mp.resolve())


def _err(exc: dm.DemoError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


@router.get("/families")
async def families(request: Request, refresh: bool = False) -> dict[str, Any]:
    st = get_state(request)

    def work() -> dict[str, Any]:
        if refresh:
            get_catalog(st.settings).refresh(wait=True)
        svc, fams, runs = _refresh(st)
        all_runs = runs
        cat = get_catalog(st.settings)
        return {"families": [svc.describe(f, runs, all_runs) for f in sorted(fams, key=lambda f: f.name)],
                "n_models": len(runs), "device": st.settings.surrogate_device, "catalog": cat.status()}

    return await asyncio.to_thread(work)


@router.get("/families/{fid}/mesh.bin")
async def base_mesh(fid: str, request: Request) -> Response:
    st = get_state(request)

    def work() -> bytes:
        fam = _families_or_refresh(st, fid).family(fid)
        return mesh_bin_bytes(fam.v0, fam.tri)

    try:
        data = await asyncio.to_thread(work)
    except dm.DemoError as exc:
        raise _err(exc) from exc
    return Response(data, media_type="application/octet-stream",
                    headers={"Cache-Control": "private, max-age=3600", "X-Demo-Family": fid})


@router.get("/families/{fid}/val")
async def val_designs(fid: str, request: Request, model: Optional[str] = None) -> dict[str, Any]:
    """The demo's "Doğrulama örneği aç" list: the validation designs of the selected model's training data."""
    st = get_state(request)
    run = _model_path(st, model)

    def work() -> dict[str, Any]:
        return _families_or_refresh(st, fid).val_examples(fid, run)

    try:
        return await asyncio.to_thread(work)
    except dm.DemoError as exc:
        raise _err(exc) from exc


@router.post("/morph")
async def morph(body: MorphRequest, request: Request) -> Response:
    st = get_state(request)

    def work() -> bytes:
        svc = _families_or_refresh(st, body.family)
        fam, vec, v, ms = svc.morph(body.family, body.params)
        return dm.morph_payload(fam, vec, v, ms)

    try:
        data = await asyncio.to_thread(work)
    except dm.DemoError as exc:
        raise _err(exc) from exc
    return Response(data, media_type="application/octet-stream", headers=BIN_HEADERS)


async def _yielding(request: Request, fast: bool, work: Callable[[Callable[[], bool]], Any]) -> Any:
    """``work(cancelled)`` under the prediction lock; None when it was dropped (HTTP 204, the page asks again). Work
    that is not ``fast`` yields to waiting fast requests, so moving the incidence angle stays responsive."""
    state = request.app.state
    if fast:
        state.demo_fast_waiting = getattr(state, "demo_fast_waiting", 0) + 1
    counted = fast
    try:
        async with _lock(request):
            if fast:
                state.demo_fast_waiting -= 1
                counted = False
            if await request.is_disconnected():          # superseded by a newer slider position while it waited
                return None
            gone = threading.Event()

            async def watch() -> None:
                while not gone.is_set():
                    if await request.is_disconnected():
                        gone.set()
                        return
                    await asyncio.sleep(0.03)

            def cancelled() -> bool:
                return gone.is_set() or (not fast and getattr(state, "demo_fast_waiting", 0) > 0)

            watcher = asyncio.create_task(watch())
            try:
                return await asyncio.to_thread(work, cancelled)
            except dm.Cancelled:
                return None
            except dm.DemoError as exc:
                raise _err(exc) from exc
            except (OSError, KeyError) as exc:
                raise HTTPException(422, f"Tahmin yapılamadı: {exc}") from exc
            finally:
                gone.set()
                watcher.cancel()
    finally:
        if counted:
            state.demo_fast_waiting -= 1


@router.post("/predict")
async def predict(body: PredictRequest, request: Request) -> Response:
    """A σ-cut request (want_rcs) yields to waiting current-only requests between its excitation chunks: it answers
    204 and the page asks again, so moving the incidence angle stays responsive while a cut is being computed."""
    st = get_state(request)
    run = _model_path(st, body.model)

    def work(cancelled: Callable[[], bool]) -> bytes:
        svc = _families_or_refresh(st, body.family)
        return svc.predict(body.family, run, body.params, body.frequency_hz, body.phi_deg, body.pol,
                           want_rcs=body.want_rcs, want_vertices=body.want_vertices, reference=body.reference,
                           cancelled=cancelled)

    data = await _yielding(request, not body.want_rcs, work)
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="application/octet-stream", headers=BIN_HEADERS)


@router.post("/confidence")
async def confidence(body: ConfidenceRequest, request: Request) -> Response:
    """Yields to current requests like a σ cut (204: ask again)."""
    st = get_state(request)
    run = _model_path(st, body.model)

    def work(cancelled: Callable[[], bool]) -> dict[str, Any]:
        svc = _families_or_refresh(st, body.family)
        return svc.confidence(body.family, run, body.params, body.frequency_hz, body.phi_deg, body.pol, cancelled)

    out = await _yielding(request, False, work)
    return Response(status_code=204) if out is None else JSONResponse(out)


def _jobs(request: Request) -> dict[tuple[str, str], dict[str, Any]]:
    """Calibration runs of this process: (family, run) -> {status, done, total, error}."""
    if not hasattr(request.app.state, "demo_calibrations"):
        request.app.state.demo_calibrations = {}
    return request.app.state.demo_calibrations


@router.get("/families/{fid}/confidence")
async def confidence_status(fid: str, model: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    run = _model_path(st, model)
    # the job is read before the file: a run that ends in between is still "running" here, never "done" without a result
    job = _jobs(request).get((fid, run))
    job = {k: v for k, v in job.items() if k != "task"} if job else None
    try:
        out = await asyncio.to_thread(lambda: _families_or_refresh(st, fid).confidence_status(fid, run))
    except dm.DemoError as exc:
        raise _err(exc) from exc
    return {**out, "job": job}


@router.post("/confidence/calibrate", status_code=202)
async def calibrate(body: CalibrateRequest, request: Request) -> dict[str, Any]:
    """The prediction lock is taken per (design, frequency): the page stays usable while the calibration runs."""
    st = get_state(request)
    run = _model_path(st, body.model)
    jobs, key = _jobs(request), (body.family, run)
    job = jobs.get(key)
    if job is None or job["status"] != "running":
        job = jobs[key] = {"status": "running", "done": 0, "total": 0, "error": None}
        lock = _lock(request)

        async def go() -> None:
            try:
                steps = await asyncio.to_thread(lambda: _families_or_refresh(st, body.family).calibrate_steps(body.family, run))
                while True:
                    async with lock:
                        p = await asyncio.to_thread(next, steps, None)
                    if p is None:
                        break
                    job["done"], job["total"] = p
                job["status"] = "done"
            except dm.DemoError as exc:
                job.update(status="failed", error=str(exc))
            except Exception as exc:  # noqa: BLE001 - shown on the page
                log.exception("demo: güven kalibrasyonu")
                job.update(status="failed", error=f"Kalibrasyon yapılamadı: {exc}")

        job["task"] = asyncio.create_task(go())
    return {k: v for k, v in job.items() if k != "task"}


@router.post("/benchmark")
async def benchmark(body: BenchmarkRequest, request: Request) -> dict[str, Any]:
    """Cold, all-excitation timing of one (geometry, frequency) for a fair comparison with the solver."""
    st = get_state(request)
    run = _model_path(st, body.model)
    if not run:
        raise HTTPException(422, "Süre ölçümü için bir model seçin.")

    def work() -> dict[str, Any]:
        svc = _families_or_refresh(st, body.family)
        return svc.benchmark(body.family, run, body.params, body.frequency_hz, body.repeats)

    async with _lock(request):
        try:
            return await asyncio.to_thread(work)
        except dm.DemoError as exc:
            raise _err(exc) from exc


@router.post("/warmup")
async def warmup(body: WarmupRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    run = _model_path(st, body.model)

    def work() -> dict[str, Any]:
        svc = _families_or_refresh(st, body.family)
        fam = svc.family(body.family)
        out: dict[str, Any] = {"family": fam.id, "base": fam.base_info, "model": None}
        if run:
            p = svc.predictor(run)
            with p.lock:
                plan = p.plan(fam)
            out["model"] = {"path": p.run, "device": p.device, "load_seconds": round(p.load_seconds, 3),
                            "plan_seconds": round(plan.seconds, 3), "n_tokens": int(plan.ids.size)}
        return out

    async with _lock(request):
        try:
            return await asyncio.to_thread(work)
        except dm.DemoError as exc:
            raise _err(exc) from exc
