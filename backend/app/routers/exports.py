"""Image exports of the UI: /api/exports/*

GET  /api/exports            {"dir": export folder}
POST /api/exports/png?name=  body: a PNG (image/png) -> written to the export folder (Colab: Drive MyDrive/rka/exports)
                             as <name>.png (a free name: <name>-2.png, ... when it exists); returns {"path", "name"}
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from ..state import get_state

router = APIRouter(prefix="/api/exports", tags=["exports"])

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 40 * 1024 * 1024


def _dir(request: Request) -> Path:
    s = get_state(request).settings
    return Path(s.export_dir or (s.data_dir / "exports"))


def safe_name(name: str) -> str:
    """A file name stem without path parts or odd characters (letters of any script, digits, - _ . = kept)."""
    stem = re.sub(r"\.png$", "", (name or "").strip(), flags=re.I)
    stem = re.sub(r"[^\w.=-]+", "_", stem).strip("._")[:120]
    return stem or "rka"


@router.get("")
def export_info(request: Request) -> dict:
    return {"dir": str(_dir(request))}


@router.post("/png")
async def save_png(request: Request, name: str = "rka") -> dict:
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, f"görüntü çok büyük ({len(body) / 1e6:.0f} MB)")
    if not body.startswith(PNG_MAGIC):
        raise HTTPException(400, "PNG değil")
    d = _dir(request)
    try:
        d.mkdir(parents=True, exist_ok=True)
        stem = safe_name(name)
        p = d / f"{stem}.png"
        k = 2
        while p.exists():
            p = d / f"{stem}-{k}.png"
            k += 1
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(body)
        tmp.replace(p)
    except OSError as e:
        raise HTTPException(500, f"yazılamadı: {d}: {e}") from e
    return {"path": str(p), "name": p.name, "dir": str(d), "bytes": len(body)}
