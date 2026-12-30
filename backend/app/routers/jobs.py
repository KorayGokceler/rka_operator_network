"""Job routes: /api/jobs/* and the event WebSocket."""
from __future__ import annotations

import asyncio
import contextlib
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from rka_py.io import expand_angles

from .. import geometry_service as gs
from ..jobs import initial_progress
from ..results_bundle import write_bundle
from ..models import MAX_EXCITATIONS, MAX_RCS_SAMPLES, JobConfig, JobCreate
from ..state import AppState, get_state
from ..storage import write_json_atomic

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

MOM_AUTO_LIMIT = 15000


def _get(st: AppState, jid: str) -> dict[str, Any]:
    j = st.store.jobs.get(jid)
    if j is None:
        raise HTTPException(404, f"İş bulunamadı: {jid}")
    return j


def _plain(spec: Any) -> Any:
    return spec.model_dump() if hasattr(spec, "model_dump") else spec


def check_config(cfg: JobConfig, geom: dict[str, Any]) -> dict[str, int]:
    """Semantic validation against the geometry; raises 422 (Turkish). Returns counts."""
    if cfg.formulation.type in ("MFIE", "CFIE") and not geom.get("closed", False):
        raise HTTPException(
            422, f"{cfg.formulation.type} yalnızca kapalı yüzeyler için kullanılabilir; bu geometri açık "
                 f"({geom.get('n_boundary_edges', '?')} sınır kenarı var). EFIE seçin.")
    n_unknowns = int(geom["n_edges"]) - int(geom.get("n_boundary_edges", 0))
    if cfg.solver.type == "direct" and cfg.method == "auto" and n_unknowns > MOM_AUTO_LIMIT:
        raise HTTPException(
            422, f"'direct' çözücü yalnızca yoğun MoM ile kullanılabilir; bu geometri yaklaşık {n_unknowns} "
                 f"bilinmeyen içeriyor (auto yöntemi MLFMA seçer). Yöntemi 'mom' yapın veya çözücü türünü değiştirin.")
    try:
        n_inc = expand_angles(_plain(cfg.excitation.theta_deg)).size * expand_angles(_plain(cfg.excitation.phi_deg)).size
        n_obs = 1
        if cfg.excitation.mode == "bistatic":
            n_obs = (expand_angles(_plain(cfg.observation.theta_deg)).size
                     * expand_angles(_plain(cfg.observation.phi_deg)).size)
    except ValueError as exc:
        raise HTTPException(422, f"Geçersiz açı tanımı: {exc}") from exc
    n_exc = n_inc * len(cfg.excitation.polarizations)
    if n_exc > MAX_EXCITATIONS:
        raise HTTPException(422, f"Uyarım sayısı çok fazla: {n_exc} (en fazla {MAX_EXCITATIONS})")
    if n_exc * n_obs > MAX_RCS_SAMPLES:
        raise HTTPException(422, f"Gözlem sayısı çok fazla: {n_exc} uyarım × {n_obs} gözlem")
    return {"n_excitations": n_exc, "n_observations": n_obs, "n_unknowns": n_unknowns}


@router.post("")
async def create_job(body: JobCreate, request: Request) -> dict[str, Any]:
    st = get_state(request)
    geom = st.store.geometries.get(body.geometry_id)
    if geom is None:
        raise HTTPException(404, f"Geometri bulunamadı: {body.geometry_id}")
    gs.require_ready(geom)
    cfg = body.config
    check_config(cfg, geom)
    if st.manager.targets.get(body.target) is None:
        raise HTTPException(422, f"Hedef tanımlı değil: {body.target}")
    jid = st.store.new_id("j")
    jdir = st.store.job_dir(jid)
    jdir.mkdir(parents=True)
    mesh_file = (st.store.geometry_dir(geom["id"]) / geom["_file"]).resolve()
    cfg_dict = cfg.to_json_dict()
    write_json_atomic(jdir / "job.json", {"mesh": {"file": str(mesh_file), "scale": geom.get("_mesh_scale", geom.get("scale", 1.0))},
                                          **cfg_dict})
    name = body.name or f"{geom['name']} · {cfg.frequency_hz / 1e6:g} MHz · {cfg.excitation.mode}"
    job: dict[str, Any] = {
        "id": jid, "geometry_id": geom["id"], "name": name, "status": "queued", "created_at": gs.now_iso(),
        "started_at": None, "finished_at": None, "config": cfg_dict, "progress": initial_progress(),
        "mesh_info": None, "setup_info": None, "error": None, "summary": None,
        "target": body.target,
    }
    await st.manager.submit(job)
    return job


@router.get("")
async def list_jobs(request: Request) -> list[dict[str, Any]]:
    st = get_state(request)
    for job in list(st.store.jobs.values()):
        await st.manager.add_warnings(job)
    return sorted(st.store.jobs.values(), key=lambda j: j["created_at"], reverse=True)


@router.get("/{jid}")
async def get_job(jid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    return await st.manager.add_warnings(_get(st, jid))


@router.get("/{jid}/bundle")
async def bundle(jid: str, request: Request, mesh: bool = True) -> FileResponse:
    """Results bundle (zip) of a completed job; ``mesh=false`` leaves the geometry out (results_bundle.py)."""
    st = get_state(request)
    job = await st.manager.add_warnings(_get(st, jid))
    jdir = st.store.job_dir(jid)
    if job["status"] != "completed" or not (jdir / "result.h5").is_file():
        raise HTTPException(409, "Sonuç paketi yalnız tamamlanmış işler için var")
    tmp = Path(tempfile.mkdtemp(prefix="bundle-"))
    try:
        path = await asyncio.to_thread(write_bundle, job, jdir, tmp / f"{jid}.zip", mesh, st.settings.version)
    except (OSError, KeyError, ValueError) as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(500, f"Sonuç paketi yazılamadı ({type(exc).__name__})") from exc
    name = f"crest-studio-{jid}{'' if mesh else '-geometrisiz'}.zip"
    return FileResponse(path, media_type="application/zip", filename=name,
                        background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True))


@router.delete("/{jid}")
async def delete_job(jid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    job = _get(st, jid)
    if job["status"] in ("queued", "running"):
        job = await st.manager.cancel(jid)
        return {"id": jid, "deleted": False, "cancelled": job["status"] == "cancelled", "status": job["status"]}
    await asyncio.to_thread(st.manager.delete, jid)
    return {"id": jid, "deleted": True, "cancelled": False, "status": job["status"]}


@router.websocket("/{jid}/events")
async def job_events(ws: WebSocket, jid: str) -> None:
    st = get_state(ws)
    if jid not in st.store.jobs:
        await ws.close(code=4404)
        return
    await ws.accept()
    mgr = st.manager
    # synchronous: snapshot + subscribe must not be separated by an await (no gaps)
    backlog = mgr.snapshot(jid)
    q = mgr.subscribe(jid)

    async def watch_disconnect() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
        except (WebSocketDisconnect, RuntimeError):
            return

    watcher = asyncio.create_task(watch_disconnect())
    try:
        for ev in backlog:
            await ws.send_json(ev)
        if q is not None:
            while True:
                getter = asyncio.ensure_future(q.get())
                done, _ = await asyncio.wait({getter, watcher}, return_when=asyncio.FIRST_COMPLETED)
                if getter not in done:
                    getter.cancel()
                    return
                ev = getter.result()
                if ev is None:
                    break
                await ws.send_json(ev)
        await ws.close(code=1000)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await watcher
        if q is not None:
            mgr.unsubscribe(jid, q)


