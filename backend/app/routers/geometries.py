"""Geometry routes: /api/geometries/*"""
from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile

from .. import geom_jobs as gm
from .. import geometry_service as gs
from ..models import GenerateRequest, RemeshRequest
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


def looks_like_cad(path: Path) -> bool:
    """The file starts like the STEP / IGES format its name claims."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8192)
    except OSError:
        return False
    if path.suffix.lower() in (".step", ".stp"):
        head = re.sub(rb"/\*.*?\*/", b"", head.removeprefix(b"\xef\xbb\xbf"), flags=re.S)
        return head.lstrip().startswith(b"ISO-10303-21")
    return head.split(b"\n", 1)[0][72:73] == b"S"            # IGES: section letter in column 73


MESH_INLINE_WAIT_S = 2.0   # plain mesh uploads are returned already "ready" when processed within this time


def _cad_job(st: AppState, meta: dict[str, Any], *, edge: float, scale: float, heal: Optional[bool], reheal: bool,
             freq: Optional[float], epw: Optional[float]) -> None:
    """Queue the CAD import (first import or full re-heal) or the cached-shape re-mesh for ``meta``."""
    gdir = st.store.geometry_dir(meta["id"])
    originals = sorted(gdir.glob("original.*"))
    healed = gdir / "healed.brep"
    prev_heal = bool((meta.get("cad_report") or {}).get("healed", True))
    heal = prev_heal if heal is None else heal
    cached = (not reheal and heal == prev_heal and healed.is_file() and healed.with_suffix(".json").is_file())
    paths = gm.new_paths(gdir)
    promote = (("mesh_new.msh", "mesh.msh"), ("mesh_cache_new.npz", "mesh_cache.npz"),
               ("healed_new.brep", "healed.brep"), ("healed_new.json", "healed.json"))
    if cached:
        request = {"op": "cad_remesh", "healed_path": str(healed), "edge_length_m": edge, "scale": scale, **paths,
                   # not closed although it used to be -> the worker redoes the whole ladder from the original
                   "expect_closed": bool((meta.get("cad_report") or {}).get("closed")),
                   "fallback_path": str(originals[0]) if originals else None, "heal": heal,
                   "time_budget_s": 0.6 * st.settings.cad_timeout_s, "healed_new_path": str(gdir / "healed_new.brep")}
    else:
        if not originals:
            raise HTTPException(409, "Özgün CAD dosyası bulunamadı; yeniden ağ örülemez")
        request = {"op": "cad", "path": str(originals[0]), "edge_length_m": edge, "scale": scale, "heal": heal,
                   "time_budget_s": 0.6 * st.settings.cad_timeout_s,
                   "healed_path": str(gdir / "healed_new.brep"), **paths}

    def done(m: dict[str, Any], res: dict[str, Any]) -> None:
        m.update(gs.stats_to_meta(res["stats"]))
        m.update(cad_report=res.get("cad_report"), edge_length_m=edge, scale=scale, _file="mesh.msh", _mesh_scale=1.0,
                 mesh_frequency_hz=freq, elements_per_wavelength=epw if freq else None)

    def rejected() -> None:
        # first import of a file that is not STEP / IGES at all: nothing to try again with, do not keep it
        if meta.get("n_triangles"):
            return
        for p in originals:
            if not looks_like_cad(p):
                p.unlink(missing_ok=True)

    st.geoms.submit(meta["id"], request, heavy=True, on_success=done, timeout=st.settings.cad_timeout_s,
                    promote=promote, on_failure=rejected)


@router.post("/upload")
async def upload(request: Request, file: UploadFile = File(...), scale: float = Form(1.0),
                 name: Optional[str] = Form(None), edge_length_m: Optional[float] = Form(None),
                 wait: bool = Form(False)) -> dict[str, Any]:
    """Store the file and return at once; import / healing / meshing continue in the background
    (``status`` "processing" -> "ready" | "failed", poll ``GET /api/geometries/{id}``).  ``wait=true``
    (scripts) keeps the old blocking behaviour: the final geometry is returned once processing ended."""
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
    except BaseException:
        shutil.rmtree(gdir, ignore_errors=True)
        raise
    meta: dict[str, Any] = {
        "id": gid, "name": (name or Path(fname).stem)[:200], "source": "uploaded", "created_at": gs.now_iso(),
        "params": {}, "scale": scale, "filename": fname, "_file": "mesh.msh" if is_cad else dest.name,
        "status": gs.PROCESSING, "progress": None, "error": None,
        # CAD: mesh.msh is already in metres incl. the user scale, so jobs read it with scale 1
        **({"edge_length_m": edge_length_m, "cad_report": None, "_mesh_scale": 1.0} if is_cad else {}),
    }
    st.store.save_geometry(meta)
    if is_cad:
        _cad_job(st, meta, edge=float(edge_length_m), scale=scale, heal=True, reheal=False, freq=None, epw=None)
    else:
        paths = gm.new_paths(gdir)

        def done(m: dict[str, Any], res: dict[str, Any]) -> None:
            m.update(gs.stats_to_meta(res["stats"]))

        st.geoms.submit(gid, {"op": "inspect", "path": str(dest), "scale": scale, "cache_path": paths["cache_path"]},
                        heavy=False, on_success=done, timeout=st.settings.gen_timeout_s,
                        promote=(("mesh_cache_new.npz", "mesh_cache.npz"),),
                        on_failure=lambda: dest.unlink(missing_ok=True))
        if await st.geoms.wait(gid, MESH_INLINE_WAIT_S) and meta["status"] == gs.FAILED:
            # quick failure of a plain mesh upload: report it directly, leave nothing behind
            err = meta.get("error") or "Geometri işlenemedi"
            await asyncio.to_thread(st.store.delete_geometry, gid)
            raise HTTPException(422, err)
    if wait:
        await st.geoms.wait(gid, st.settings.cad_timeout_s + 60)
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
        "_file": "mesh.msh", "status": gs.READY, "progress": None, "error": None, **gs.stats_to_meta(res["stats"]),
    }
    st.store.save_geometry(meta)
    return gs.public_geometry(meta)


@router.post("/{gid}/remesh")
async def remesh(gid: str, body: RemeshRequest, request: Request) -> dict[str, Any]:
    """Re-mesh a CAD or generated geometry at a new size without re-uploading; returns at once (processing)."""
    st = get_state(request)
    meta = _get(st, gid)
    if meta.get("status") == gs.PROCESSING:
        raise HTTPException(409, "Geometri hâlâ işleniyor; bitince yeniden ağ örebilirsiniz")
    is_cad = Path(meta.get("filename") or "").suffix.lower() in gs.CAD_EXTS
    is_generated = meta.get("source") == "generated" and meta.get("shape")
    if not (is_cad or is_generated):
        raise HTTPException(422, "Yalnızca CAD (STEP/IGES) ve üretilmiş geometriler yeniden ağlanabilir; "
                                 "düz ağ dosyası için dosyayı yeniden yükleyin")
    busy = [j["id"] for j in st.store.jobs.values()
            if j["geometry_id"] == gid and j["status"] in ("queued", "running")]
    if busy:
        raise HTTPException(409, f"Geometri çalışan/bekleyen işler tarafından kullanılıyor: {', '.join(busy)}")
    geo = gs.geometry_module()
    by_freq = body.edge_length_m is None
    edge = float(body.edge_length_m) if not by_freq else float(
        geo.edge_length_for(float(body.frequency_hz), float(body.elements_per_wavelength)))
    freq = float(body.frequency_hz) if by_freq else None
    epw = float(body.elements_per_wavelength) if by_freq else None
    if is_cad:
        _cad_job(st, meta, edge=edge, scale=float(body.scale or meta.get("scale") or 1.0), heal=body.heal,
                 reheal=body.reheal, freq=freq, epw=epw)
    else:
        paths = gm.new_paths(st.store.geometry_dir(gid))

        def done(m: dict[str, Any], res: dict[str, Any]) -> None:
            m.update(gs.stats_to_meta(res["stats"]))
            m.update(edge_length_m=res.get("edge_length_m", edge), mesh_frequency_hz=freq, elements_per_wavelength=epw,
                     _file="mesh.msh")

        st.geoms.submit(gid, {"op": "generate", "shape": meta["shape"], "params": meta["params"],
                              "mesh": {"edge_length_m": edge}, **paths}, heavy=True, on_success=done,
                        timeout=st.settings.gen_timeout_s,
                        promote=(("mesh_new.msh", "mesh.msh"), ("mesh_cache_new.npz", "mesh_cache.npz")))
    return gs.public_geometry(meta)


@router.get("/{gid}")
def get_geometry(gid: str, request: Request) -> dict[str, Any]:
    return gs.public_geometry(_get(get_state(request), gid))


@router.get("/{gid}/mesh")
def get_mesh(gid: str, request: Request) -> Response:
    st = get_state(request)
    gs.require_ready(_get(st, gid))
    v, t = gs.load_cached_mesh(st.store.geometry_dir(gid))
    return Response(gs.mesh_json_bytes(v, t), media_type="application/json",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{gid}/mesh.bin")
def get_mesh_bin(gid: str, request: Request) -> Response:
    st = get_state(request)
    gs.require_ready(_get(st, gid))
    v, t = gs.load_cached_mesh(st.store.geometry_dir(gid))
    return Response(gs.mesh_bin_bytes(v, t), media_type="application/octet-stream",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{gid}/estimate")
def estimate(gid: str, request: Request, frequency_hz: float = Query(..., gt=0.0, le=1e13)) -> dict[str, Any]:
    st = get_state(request)
    gs.require_ready(_get(st, gid))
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
    await st.geoms.cancel(gid)
    await asyncio.to_thread(st.store.delete_geometry, gid)
    return {"id": gid, "deleted": True}
