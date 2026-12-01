"""Geometry operations: generation / inspection via worker subprocess, mesh serving helpers."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException

from . import PYTHON_DIR, REPO_ROOT
from .settings import Settings

PUBLIC_KEYS = (
    "id", "name", "source", "created_at", "n_vertices", "n_triangles", "n_edges", "closed",
    "bbox_min", "bbox_max", "max_edge_m", "mean_edge_m", "params",
    "min_edge_m", "n_boundary_edges", "non_manifold_edges", "scale", "shape", "edge_length_m", "filename",
)
STEP_EXTS = (".step", ".stp")
UPLOAD_EXTS = (".msh", ".stl", ".obj", *STEP_EXTS)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def public_geometry(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: meta[k] for k in PUBLIC_KEYS if k in meta}


def geometry_module() -> Any:
    try:
        from rka_py import geometry
        return geometry
    except ImportError as exc:
        raise HTTPException(503, f"Geometri modülü (rka_py.geometry) yüklenemedi: {exc}") from exc


def shapes() -> list[dict[str, Any]]:
    return list(geometry_module().SHAPES)


def validate_params(shape: str, params: dict[str, float]) -> dict[str, float]:
    """Check the shape name and parameter values; fill defaults. Raises 422 (Turkish)."""
    spec = next((s for s in shapes() if s["shape"] == shape), None)
    if spec is None:
        names = ", ".join(s["shape"] for s in shapes())
        raise HTTPException(422, f"Bilinmeyen şekil: '{shape}'. Geçerli şekiller: {names}")
    known = {p["name"]: p for p in spec["params"]}
    unknown = sorted(set(params) - set(known))
    if unknown:
        raise HTTPException(422, f"'{shape}' için bilinmeyen parametre(ler): {', '.join(unknown)}. "
                                 f"Geçerli parametreler: {', '.join(known)}")
    out: dict[str, float] = {}
    for name, p in known.items():
        v = float(params.get(name, p.get("default", 0.0)))
        if not np.isfinite(v):
            raise HTTPException(422, f"'{name}' sonlu bir sayı olmalı")
        lo = p.get("min")
        if lo is not None:
            if (lo == 0 and v <= 0) or v < lo:
                cmp = "0'dan büyük" if lo == 0 else f"en az {lo}"
                raise HTTPException(422, f"'{p.get('label', name)}' ({name}) {cmp} olmalı (girilen: {v})")
        hi = p.get("max")
        if hi is not None and v > hi:
            raise HTTPException(422, f"'{p.get('label', name)}' ({name}) en fazla {hi} olmalı (girilen: {v})")
        out[name] = v
    return out


async def run_worker(settings: Settings, request: dict[str, Any]) -> dict[str, Any]:
    """Run backend.app.geom_worker in a subprocess and return its JSON result."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(PYTHON_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "backend.app.geom_worker",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        cwd=str(REPO_ROOT), env=env)
    try:
        out, err = await asyncio.wait_for(proc.communicate(json.dumps(request).encode()),
                                          timeout=settings.gen_timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(422, "Ağ üretimi/okuma zaman aşımına uğradı (çok ince ağ boyutu olabilir)")
    try:
        res = json.loads(out.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        tail = err.decode(errors="replace").strip().splitlines()[-3:]
        raise HTTPException(500, "Geometri işlemi başarısız: " + " | ".join(tail))
    if "error" in res:
        raise HTTPException(422, f"Geometri işlenemedi: {res['error']}")
    return res


def load_cached_mesh(geom_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    cache = geom_dir / "mesh_cache.npz"
    if not cache.is_file():
        raise HTTPException(404, "Ağ verisi bulunamadı")
    with np.load(cache) as z:
        return z["vertices"], z["triangles"]


def mesh_json_bytes(v: np.ndarray, t: np.ndarray) -> bytes:
    vf = np.round(v.astype(np.float32).astype(np.float64), 7).ravel()
    return json.dumps({"vertices": vf.tolist(), "triangles": t.astype(np.int64).ravel().tolist()},
                      separators=(",", ":")).encode()


def mesh_bin_bytes(v: np.ndarray, t: np.ndarray) -> bytes:
    """u32 Nv, u32 Nt, f32[3Nv], u32[3Nt], little-endian."""
    head = np.array([v.shape[0], t.shape[0]], dtype="<u4").tobytes()
    return head + v.astype("<f4").tobytes() + t.astype("<u4").tobytes()


def stats_to_meta(stats: dict[str, Any]) -> dict[str, Any]:
    keys = ("n_vertices", "n_triangles", "n_edges", "n_boundary_edges", "non_manifold_edges", "closed",
            "bbox_min", "bbox_max", "min_edge_m", "mean_edge_m", "max_edge_m")
    return {k: stats[k] for k in keys if k in stats}
