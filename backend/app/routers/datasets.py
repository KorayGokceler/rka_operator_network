"""Dataset routes: /api/datasets/* — TRUBA shards (e.g. a Google Drive folder mounted in Colab) in the UI."""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .. import datasets as ds
from ..state import AppState, get_state

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

_IMPORT_LOCK = threading.Lock()   # one import at a time (the store's index is a plain dict)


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


@router.get("")
def list_datasets(request: Request) -> dict[str, Any]:
    st = get_state(request)
    roots = st.settings.dataset_dirs
    return {
        "roots": [{"path": str(r), "exists": r.is_dir()} for r in roots],
        "files": ds.list_shard_files(roots),
        "model_roots": [{"path": str(r), "exists": r.is_dir()} for r in st.settings.model_dirs],
        "models": ds.list_model_runs(st.settings.model_dirs),
    }


@router.get("/designs")
def list_designs(request: Request, file: str = Query(...)) -> dict[str, Any]:
    st = get_state(request)
    p = _shard(st, file)
    try:
        with ds.Shards([p]) as sh:
            rows = sh.describe()
    except OSError as exc:
        raise HTTPException(422, f"Shard okunamadı ({p.name}): {exc}") from exc
    idx = ds.imported_index(st.store)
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
        with _IMPORT_LOCK, ds.Shards([p]) as sh:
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
        raise HTTPException(422, f"Shard okunamadı ({p.name}): {exc}") from exc
    return {"jobs": jobs}
