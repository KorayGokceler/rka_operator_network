"""Dataset routes: /api/datasets/* — TRUBA shards (e.g. a Google Drive folder mounted in Colab) in the UI."""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .. import datasets as ds
from ..catalog import Catalog, get_catalog
from ..state import AppState, get_state

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

_IMPORT_LOCK = threading.Lock()   # one import at a time (the store's index is a plain dict)
FIRST_SCAN_WAIT_S = 20.0          # the first request waits this long for the first folder scan, then gets partial rows


class ImportRequest(BaseModel):
    file: str
    designs: list[str] = Field(min_length=1, max_length=64)
    freq_indices: Optional[list[int]] = None
    model: Optional[str] = None


def _shard(st: AppState, file: str) -> Path:
    p = Path(file).expanduser()
    if not p.is_absolute():
        p = st.settings.dataset_dirs[0] / p if st.settings.dataset_dirs else p
    if not inside(p, st.settings.dataset_dirs):
        raise HTTPException(403, "Dosya veri seti klasörlerinin dışında")
    if not p.is_file():
        raise HTTPException(404, f"Dosya bulunamadı: {file}")
    return p.resolve()


def inside(p: Path, roots: list[Path]) -> bool:
    return ds.inside(p, roots)


def _catalog(st: AppState, refresh: bool = False) -> Catalog:
    cat = get_catalog(st.settings)
    if refresh:
        cat.refresh()
    if cat.scanned_at is None:
        cat.ensure()
        t = cat._thread
        if t is not None:
            t.join(FIRST_SCAN_WAIT_S)
    return cat


def _models(st: AppState, cat: Catalog) -> list[dict[str, Any]]:
    """Cached runs of all model folders + a fresh look at the first one (where the UI's trainings are written)."""
    out = {m["path"]: m for m in cat.models}
    if st.settings.model_dirs:
        for m in ds.list_model_runs(st.settings.model_dirs[:1]):
            out.setdefault(m["path"], m)
    return sorted(out.values(), key=lambda m: m["name"])


@router.get("")
def list_datasets(request: Request, refresh: bool = False) -> dict[str, Any]:
    st = get_state(request)
    cat = _catalog(st, refresh)
    return {
        "roots": [{"path": str(r), "exists": r.is_dir()} for r in st.settings.dataset_dirs],
        "files": cat.files,
        "model_roots": [{"path": str(r), "exists": r.is_dir()} for r in st.settings.model_dirs],
        "models": _models(st, cat),
        "catalog": cat.status(),
    }


@router.get("/catalog")
def catalog(request: Request, refresh: bool = False) -> dict[str, Any]:
    """Every design of every shard file under the dataset folders (one table in the UI)."""
    st = get_state(request)
    cat = _catalog(st, refresh)
    idx = ds.imported_index(st.store)
    names = {f["path"]: f["name"] for f in cat.files}
    rows = []
    for path, designs in list(cat.designs.items()):
        for r in designs:
            rows.append({**r, "file_name": names.get(path, Path(path).name),
                         "imported": idx.get((r["file"], r["id"]), [])})
    rows.sort(key=lambda r: (r["id"], r["file_name"]))
    return {"designs": rows, "n_files": len(cat.files), "models": _models(st, cat), **cat.status()}


@router.get("/designs")
def list_designs(request: Request, file: str = Query(...)) -> dict[str, Any]:
    st = get_state(request)
    p = _shard(st, file)
    rows = get_catalog(st.settings).rows_of(str(p))
    if rows is None:
        try:
            with ds.Shards([p]) as sh:
                rows = sh.describe()
        except OSError as exc:
            raise HTTPException(422, f"Veri seti okunamadı ({p.name}): {exc}") from exc
    idx = ds.imported_index(st.store)
    rows = [dict(r) for r in rows]
    for r in rows:
        r["imported"] = idx.get((r["file"], r["id"]), [])
    return {"file": str(p), "designs": rows}


@router.post("/import")
async def import_designs(body: ImportRequest, request: Request) -> dict[str, Any]:
    st = get_state(request)
    p = _shard(st, body.file)
    model = None
    if body.model:
        mp = Path(body.model).expanduser()
        if not inside(mp, st.settings.model_dirs) or not (mp / "config.json").is_file():
            raise HTTPException(403, "Model klasörü model klasörlerinin dışında ya da geçersiz")
        model = str(mp.resolve())

    def work() -> list[dict[str, Any]]:
        with _IMPORT_LOCK, ds.Shards([p], preload_mb=ds.IMPORT_PRELOAD_MB) as sh:
            return ds.import_designs(st.store, sh, body.designs, body.freq_indices, model,
                                     device=st.settings.surrogate_device)

    try:
        jobs = await asyncio.to_thread(work)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\"")) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ds.SurrogateUnavailable as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(422, f"Veri seti okunamadı ({p.name}): {exc}") from exc
    return {"jobs": jobs}
