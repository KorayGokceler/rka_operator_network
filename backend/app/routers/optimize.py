"""/api/optimize: automatic design search (backend/app/optimize.py).

GET    /runs                     all searches, newest first (without their designs)
POST   /runs   OptimizeRequest   starts one -> the run (409 while another one runs)
GET    /runs/{id}                progress, history, the best different designs, solver checks
POST   /runs/{id}/stop           what was found stays
DELETE /runs/{id}
POST   /runs/{id}/verify {designs: [n, ...], target, refine}   solver jobs for these designs (n = 0: the start design);
                       refine: the first of them (not the start) is solved on a mesh with half the edge length too
"""
from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .. import demo as dm
from .. import optimize as op
from ..datasets import add_geometry
from ..geometry_service import now_iso
from ..jobs import initial_progress
from ..models import JobConfig
from ..state import AppState, get_state
from ..storage import write_json_atomic
from .demo import _err, _families_or_refresh, _model_path
from .jobs import check_config

router = APIRouter(prefix="/api/optimize", tags=["optimize"])


class VerifyRequest(BaseModel):
    designs: list[int] = Field(min_length=1, max_length=10)
    target: str = Field("local", max_length=32)
    refine: bool = False


def _view(st: AppState, run: op.Run) -> dict[str, Any]:
    out = op.get_optimizer(st.settings).view(run)
    out["verifications"] = op.verification_view(run, st.store.jobs, st.store.job_dir)
    return out


async def _do(fn: Any) -> Any:
    try:
        return await asyncio.to_thread(fn)
    except dm.DemoError as exc:
        raise _err(exc) from exc


@router.get("/runs")
async def runs(request: Request) -> dict[str, Any]:
    st = get_state(request)
    return {"runs": await _do(op.get_optimizer(st.settings).list)}


@router.post("/runs")
async def start(body: op.OptimizeRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    body.model = _model_path(st, body.model) or ""
    return await _do(lambda: op.get_optimizer(st.settings).start(_families_or_refresh(st, body.family), body))


@router.get("/runs/{rid}")
async def run(rid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    return await _do(lambda: _view(st, op.get_optimizer(st.settings).get(rid)))


@router.post("/runs/{rid}/stop")
async def stop(rid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    return await _do(lambda: op.get_optimizer(st.settings).stop(rid))


@router.delete("/runs/{rid}")
async def delete(rid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    await _do(lambda: op.get_optimizer(st.settings).delete(rid))
    return {"id": rid, "deleted": True}


@router.post("/runs/{rid}/verify")
async def verify(rid: str, body: VerifyRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    opt = op.get_optimizer(st.settings)
    if st.settings.solver_kind == "none":
        raise HTTPException(422, "Bu kurulumda çözücü yok; doğrulama yapılamaz")
    if st.manager.targets.get(body.target) is None:
        raise HTTPException(422, f"Hedef tanımlı değil: {body.target}")

    def prepare(n: int, refine: bool = False) -> dict[str, Any]:
        """Mesh and geometry entry of one design; the jobs are submitted on the event loop."""
        r = opt.get(rid)
        d = r.data
        x = opt.design(rid, n)
        svc = _families_or_refresh(st, d["request"]["family"])
        fam = svc.families.get(d["request"]["family"])
        if fam is None:
            raise dm.DemoError("Bu aramanın veri seti artık yok")
        theta = np.unique(np.round(fam.meta.theta, 6))
        if theta.size != 1:
            raise dm.DemoError("Doğrulama yalnız tek yükseliş açılı veri setlerinde var")
        v, t = op.design_mesh(svc, fam.id, np.array([x["params"][k] for k in fam.meta.param_names]))
        name = f"{d['name'] or d['family_name']} · " + ("başlangıç" if n == 0 else f"tasarım {n}")
        key = {"optimization": rid, "design": n}
        if refine:
            v, t = op.subdivide(v, t)
            name, key = f"{name} · ince ağ", dict(key, refined=True)
        gid = add_geometry(st.store, key, name, v, t, x["params"])
        return {"n": n, "x": x, "theta": float(theta[0]), "gid": gid, "name": name}

    async def submit(p: dict[str, Any], req: dict[str, Any], phi_deg: list[float]) -> list[str]:
        geom, ids = st.store.geometries[p["gid"]], []
        for f in req["frequencies_hz"]:
            cfg = JobConfig(frequency_hz=f, excitation={"mode": "monostatic", "theta_deg": [p["theta"]],
                                                        "phi_deg": phi_deg, "polarizations": req["polarizations"]})
            check_config(cfg, geom)
            jid = st.store.new_id("j")
            jdir = st.store.job_dir(jid)
            jdir.mkdir(parents=True)
            c = cfg.to_json_dict()
            write_json_atomic(jdir / "job.json", {"mesh": {"file": str(st.store.geometry_dir(p["gid"]) / geom["_file"]),
                                                           "scale": geom.get("scale", 1.0)}, **c})
            await st.manager.submit({
                "id": jid, "geometry_id": p["gid"], "name": f"{p['name']} · {f / 1e9:g} GHz", "status": "queued",
                "created_at": now_iso(), "started_at": None, "finished_at": None, "config": c, "progress": initial_progress(),
                "mesh_info": None, "setup_info": None, "error": None, "summary": None, "target": body.target})
            ids.append(jid)
        return ids

    r = await _do(lambda: opt.get(rid))
    done = {v["n"]: v for v in r.data["verifications"]}
    for n in dict.fromkeys(body.designs):
        if n in done:
            continue
        p = await _do(lambda n=n: prepare(n))
        ids = await submit(p, r.data["request"], r.data["phi_deg"])
        with r.lock:
            r.data["verifications"].append({"n": n, "geometry_id": p["gid"], "jobs": ids, "model_dbsm": p["x"]["value_dbsm"]})
        await asyncio.to_thread(r.save)
    n_best = next((n for n in body.designs if n), None)
    if body.refine and n_best is not None:
        entry = next(v for v in r.data["verifications"] if v["n"] == n_best)
        if "refined" not in entry:
            p = await _do(lambda: prepare(n_best, True))
            ids = await submit(p, r.data["request"], r.data["phi_deg"])
            with r.lock:
                entry["refined"] = {"geometry_id": p["gid"], "jobs": ids}
            await asyncio.to_thread(r.save)
    return await _do(lambda: _view(st, r))
