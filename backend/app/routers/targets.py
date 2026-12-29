"""GET /api/targets: the machines a job can run on. Read-only: targets are defined in a file on the server
(docs/HESAP_HEDEFLERI.md)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from ..state import get_state

router = APIRouter(prefix="/api/targets", tags=["targets"])


@router.get("")
def list_targets(request: Request) -> dict[str, Any]:
    st = get_state(request)
    reg = st.manager.targets
    targets = reg.status()
    for t in targets:
        mine = [j["status"] for j in list(st.store.jobs.values()) if (j.get("target") or reg.local.id) == t["id"]]
        t["jobs"] = {"running": mine.count("running"), "queued": mine.count("queued")}
    return {"default": reg.local.id, "targets": targets, "errors": list(reg.errors)}
