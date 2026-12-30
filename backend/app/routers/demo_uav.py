"""Live design routes of the parametric UAV: /api/demo/uav/* (backend/app/demo_uav.py). Families come from /api/demo/families
(``kind`` "remesh").

GET  /families/{id}/designs?model=   designs of the data set to start from (id, split, parameters)
GET  /families/{id}/designs/{did}    solver results of one of them: solved angles, RCS, which currents are stored
GET  /families/{id}/random           parameters of a random buildable design
GET  /families/{id}/finished         designs in memory
POST /warm     {family, model}            starts the mesh processes and loads the model
POST /shape    {family, params, client}   coarse mesh for the screen (demo.pack: vertices f32, triangles u32)
POST /check    {family, params, client}   {ok: true | false | null, error}
POST /compute  {family, params, model, frequency_hz, pol, step_deg, client}   starts or adjusts a job -> its status
GET  /jobs/{id}, POST /jobs/{id}/cancel
GET  /meshes/{key}.bin               real mesh of a finished design (demo_uav.encode_mesh, gzip)
POST /current  {key, model, frequency_hz, phi_deg, pol, reference}   current and RCS of one wave, solver result, difference

A shape / check request is dropped (204 / ok = null) when the same ``client`` asks for a newer one or goes away.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .. import demo as dm
from ..demo_uav import UavDemo, get_uav
from ..state import AppState, get_state
from .demo import BIN_HEADERS, _err, _families_or_refresh, _model_path

router = APIRouter(prefix="/api/demo/uav", tags=["demo"])


class ShapeRequest(BaseModel):
    family: str
    params: dict[str, float] = Field(default_factory=dict)
    client: str = Field("", max_length=64)


class ComputeRequest(ShapeRequest):
    model: Optional[str] = None
    frequency_hz: float = Field(gt=0, le=1e12)
    pol: Literal["theta", "phi"] = "theta"
    step_deg: float = Field(1.0, ge=0, le=90)
    allow_extrapolation: bool = False


class WarmRequest(BaseModel):
    family: str
    model: Optional[str] = None


class CurrentRequest(BaseModel):
    key: str
    model: Optional[str] = None
    frequency_hz: float = Field(gt=0, le=1e12)
    phi_deg: float = Field(ge=-360, le=720)
    pol: Literal["theta", "phi"] = "theta"
    reference: bool = True
    allow_extrapolation: bool = False


def _uav(st: AppState, fid: Optional[str] = None) -> UavDemo:
    return get_uav(_families_or_refresh(st, fid) if fid else dm.get_service(st.settings))


async def _call(fn: Callable[[], Any]) -> Any:
    try:
        return await asyncio.to_thread(fn)
    except dm.DemoError as exc:
        raise _err(exc) from exc
    except OSError as exc:
        raise HTTPException(422, f"Dosya okunamadı: {exc}") from exc


async def _watched(request: Request, fn: Callable[[Callable[[], bool]], Any]) -> Any:
    """``fn(cancelled)`` in a thread; ``cancelled()`` turns true when the client goes away. None: dropped."""
    gone = threading.Event()

    async def watch() -> None:
        while not gone.is_set():
            if await request.is_disconnected():
                gone.set()
                return
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(watch())
    try:
        return await _call(lambda: fn(gone.is_set))
    except dm.Cancelled:
        return None
    finally:
        gone.set()
        watcher.cancel()


@router.get("/families/{fid}/designs")
async def designs(fid: str, request: Request, model: Optional[str] = None) -> dict[str, Any]:
    st = get_state(request)
    run = _model_path(st, model)
    return await _call(lambda: _uav(st, fid).design_list(fid, run))


@router.get("/families/{fid}/designs/{did}")
async def design_results(fid: str, did: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    return await _call(lambda: _uav(st, fid).results(fid, did))


@router.get("/families/{fid}/random")
async def random_design(fid: str, request: Request, seed: Optional[int] = None) -> dict[str, Any]:
    st = get_state(request)
    return {"params": await _call(lambda: _uav(st, fid).random(fid, seed))}


@router.get("/families/{fid}/finished")
async def finished(fid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    return {"designs": await _call(lambda: _uav(st, fid).finished(fid))}


@router.post("/warm")
async def warm(body: WarmRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    run = _model_path(st, body.model)
    return await _call(lambda: _uav(st, body.family).warm(body.family, run))


@router.post("/shape")
async def shape(body: ShapeRequest, request: Request) -> Response:
    st = get_state(request)
    data = await _watched(request, lambda gone: _uav(st, body.family).shape(body.family, body.params, body.client, gone))
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="application/octet-stream", headers=BIN_HEADERS)


@router.post("/check")
async def check(body: ShapeRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    out = await _watched(request, lambda gone: _uav(st, body.family).check(body.family, body.params, body.client, gone))
    return out or {"ok": None, "error": None}


@router.post("/compute")
async def compute(body: ComputeRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    run = _model_path(st, body.model)

    def work() -> dict[str, Any]:
        u = _uav(st, body.family)
        return u.status(u.compute(body.family, body.params, run, body.frequency_hz, body.pol, body.step_deg, body.client,
                                  body.allow_extrapolation))

    return await _call(work)


@router.get("/jobs/{jid}")
async def job(jid: str, request: Request) -> dict[str, Any]:
    u = _uav(get_state(request))
    return await _call(lambda: u.status(u.job(jid)))


@router.post("/jobs/{jid}/cancel")
async def cancel(jid: str, request: Request) -> dict[str, Any]:
    u = _uav(get_state(request))

    def work() -> dict[str, Any]:
        j = u.job(jid)
        j.cancel.set()
        if j.thread is not None:
            j.thread.join(timeout=1.0)
        return u.status(j)

    return await _call(work)


@router.get("/meshes/{key}.bin")
async def mesh(key: str, request: Request) -> Response:
    u = _uav(get_state(request))
    data = await _call(lambda: u.mesh(key))
    return Response(data, media_type="application/octet-stream",
                    headers={"Cache-Control": "private, max-age=3600", "Content-Encoding": "gzip"})


@router.post("/current")
async def current(body: CurrentRequest, request: Request) -> Response:
    st = get_state(request)
    run = _model_path(st, body.model)
    data = await _watched(request, lambda gone: _uav(st).current(body.key, run, body.frequency_hz, body.phi_deg, body.pol,
                                                                 body.reference, gone, body.allow_extrapolation))
    if data is None:
        return Response(status_code=204)
    return Response(data, media_type="application/octet-stream", headers=BIN_HEADERS)
