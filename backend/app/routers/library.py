"""Data library: folders of data sets and the Google Drive connection (/api/library/*)."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..drive import get_drive
from ..library import Library, LibraryError, get_library
from ..state import get_state
from ..tunnel_auth import is_forwarded, loopback

router = APIRouter(prefix="/api/library", tags=["library"])


class FolderBody(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class ClientBody(BaseModel):
    text: str = Field(min_length=2, max_length=20_000)


def _lib(request: Request) -> Library:
    return get_library(get_state(request).settings)


def _guard(exc: LibraryError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


def _same_computer(request: Request) -> bool:
    return loopback(request.client.host if request.client else None) is not False and not is_forwarded(dict(request.headers))


@router.get("")
def view(request: Request) -> dict[str, Any]:
    lib = _lib(request)
    return {**lib.view(), "drive": {**get_drive(lib).view(), "same_computer": _same_computer(request)}}


@router.get("/browse")
def browse(request: Request, path: Optional[str] = None) -> dict[str, Any]:
    try:
        return _lib(request).browse(path)
    except LibraryError as exc:
        raise _guard(exc) from exc


@router.post("/folders")
def add_folder(body: FolderBody, request: Request) -> dict[str, Any]:
    try:
        _lib(request).add(body.path)
    except LibraryError as exc:
        raise _guard(exc) from exc
    return view(request)


@router.post("/folders/remove")
def remove_folder(body: FolderBody, request: Request) -> dict[str, Any]:
    try:
        _lib(request).remove(body.path)
    except LibraryError as exc:
        raise _guard(exc) from exc
    return view(request)


@router.post("/drive/client")
def drive_client(body: ClientBody, request: Request) -> dict[str, Any]:
    try:
        get_drive(_lib(request)).set_client(body.text)
    except LibraryError as exc:
        raise _guard(exc) from exc
    return view(request)


@router.post("/drive/connect")
def drive_connect(request: Request) -> dict[str, str]:
    """Address of Google's page; it sends its answer to this computer, so the browser must run here."""
    if not _same_computer(request):
        raise HTTPException(409, "Google Drive bağlantısı yalnızca uygulamanın çalıştığı bilgisayardan kurulabilir")
    try:
        return {"url": get_drive(_lib(request)).connect()}
    except LibraryError as exc:
        raise _guard(exc) from exc


@router.post("/drive/cancel")
def drive_cancel(request: Request) -> dict[str, Any]:
    get_drive(_lib(request)).cancel()
    return view(request)
