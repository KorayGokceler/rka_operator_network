"""Geometry routes: /api/geometries/*"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile

from .. import geometry_service as gs
from ..models import GenerateRequest
from ..state import AppState, get_state
from ..storage import jsonable

router = APIRouter(prefix="/api/geometries", tags=["geometries"])


def _get(st: AppState, gid: str) -> dict[str, Any]:
    g = st.store.geometries.get(gid)
    if g is None:
        raise HTTPException(404, f"Geometri bulunamadı: {gid}")
    return g


@router.get("")
def list_geometries(request: Request) -> list[dict[str, Any]]:
    st = get_state(request)
    items = sorted(st.store.geometries.values(), key=lambda g: g["created_at"], reverse=True)
    return [gs.public_geometry(g) for g in items]


@router.get("/shapes")
def list_shapes() -> list[dict[str, Any]]:
    return jsonable(gs.shapes())


@router.post("/upload")
async def upload(request: Request, file: UploadFile = File(...), scale: float = Form(1.0),
                 name: Optional[str] = Form(None), edge_length_m: Optional[float] = Form(None)) -> dict[str, Any]:
    st = get_state(request)
    fname = Path(file.filename or "mesh").name
    ext = Path(fname).suffix.lower()
    if ext not in gs.UPLOAD_EXTS:
        raise HTTPException(422, f"Desteklenmeyen dosya türü '{ext or fname}'. Desteklenenler: {', '.join(gs.UPLOAD_EXTS)}")
    if not (scale > 0 and np.isfinite(scale)):
        raise HTTPException(422, "scale 0'dan büyük sonlu bir sayı olmalı")
    is_cad = ext in gs.CAD_EXTS
    if is_cad and (edge_length_m is None or not np.isfinite(edge_length_m) or edge_length_m <= 0):
        raise HTTPException(422, "STEP/IGES için metre cinsinden pozitif bir hedef kenar uzunluğu girin")
    gid = st.store.new_id("g")
    gdir = st.store.geometry_dir(gid)
    gdir.mkdir(parents=True)
    dest = gdir / f"original{ext}"
    try:
        size = 0
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > st.settings.max_upload_bytes:
                    raise HTTPException(413, "Dosya çok büyük")
                out.write(chunk)
        if size == 0:
            raise HTTPException(422, "Dosya boş")
        res = await gs.run_worker(st.settings, {"op": "cad" if is_cad else "inspect", "path": str(dest), "scale": scale,
                                                "edge_length_m": edge_length_m, "out_path": str(gdir / "mesh.msh"),
                                                "time_budget_s": 0.6 * st.settings.gen_timeout_s,
                                                "cache_path": str(gdir / "mesh_cache.npz")})
    except BaseException:
        shutil.rmtree(gdir, ignore_errors=True)
        raise
    meta: dict[str, Any] = {
        "id": gid, "name": (name or Path(fname).stem)[:200], "source": "uploaded", "created_at": gs.now_iso(),
        "params": {}, "scale": scale, "filename": fname, "_file": "mesh.msh" if is_cad else dest.name,
        # CAD: mesh.msh is already in metres incl. the user scale, so jobs read it with scale 1
        **({"edge_length_m": edge_length_m, "cad_report": res.get("cad_report"), "_mesh_scale": 1.0} if is_cad else {}),
        **gs.stats_to_meta(res["stats"]),
    }
    st.store.save_geometry(meta)
    return gs.public_geometry(meta)


@router.post("/generate")
async def generate(body: GenerateRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    params = gs.validate_params(body.shape, body.params)
    spec = next(s for s in gs.shapes() if s["shape"] == body.shape)
    gid = st.store.new_id("g")
    gdir = st.store.geometry_dir(gid)
    gdir.mkdir(parents=True)
    try:
        res = await gs.run_worker(st.settings, {
            "op": "generate", "shape": body.shape, "params": params, "mesh": body.mesh.model_dump(),
            "out_path": str(gdir / "mesh.msh"), "cache_path": str(gdir / "mesh_cache.npz")})
    except BaseException:
        shutil.rmtree(gdir, ignore_errors=True)
        raise
    by_freq = body.mesh.edge_length_m is None   # frequency-driven mesh (edge_length_m takes precedence otherwise)
    label = spec.get("label", body.shape)
    default_name = f"{label} " + ", ".join(f"{k}={v:g}" for k, v in params.items())
    meta: dict[str, Any] = {
        "id": gid, "name": body.name or default_name, "source": "generated", "created_at": gs.now_iso(),
        "params": params, "shape": body.shape, "scale": 1.0, "edge_length_m": res.get("edge_length_m"),
        "mesh_frequency_hz": body.mesh.frequency_hz if by_freq else None,
        "elements_per_wavelength": body.mesh.elements_per_wavelength if by_freq else None,
        "_file": "mesh.msh", **gs.stats_to_meta(res["stats"]),
    }
    st.store.save_geometry(meta)
    return gs.public_geometry(meta)


@router.get("/{gid}")
def get_geometry(gid: str, request: Request) -> dict[str, Any]:
    return gs.public_geometry(_get(get_state(request), gid))


@router.get("/{gid}/mesh")
def get_mesh(gid: str, request: Request) -> Response:
    st = get_state(request)
    _get(st, gid)
    v, t = gs.load_cached_mesh(st.store.geometry_dir(gid))
    return Response(gs.mesh_json_bytes(v, t), media_type="application/json",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{gid}/mesh.bin")
def get_mesh_bin(gid: str, request: Request) -> Response:
    st = get_state(request)
    _get(st, gid)
    v, t = gs.load_cached_mesh(st.store.geometry_dir(gid))
    return Response(gs.mesh_bin_bytes(v, t), media_type="application/octet-stream",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{gid}/estimate")
def estimate(gid: str, request: Request, frequency_hz: float = Query(..., gt=0.0, le=1e13)) -> dict[str, Any]:
    st = get_state(request)
    _get(st, gid)
    geo = gs.geometry_module()
    v, t = gs.load_cached_mesh(st.store.geometry_dir(gid))
    return jsonable(geo.estimate(v, t, frequency_hz))


@router.delete("/{gid}")
async def delete_geometry(gid: str, request: Request) -> dict[str, Any]:
    st = get_state(request)
    _get(st, gid)
    busy = [j["id"] for j in st.store.jobs.values()
            if j["geometry_id"] == gid and j["status"] in ("queued", "running")]
    if busy:
        raise HTTPException(409, f"Geometri çalışan/bekleyen işler tarafından kullanılıyor: {', '.join(busy)}")
    await asyncio.to_thread(st.store.delete_geometry, gid)
    return {"id": gid, "deleted": True}
