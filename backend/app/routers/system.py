"""GET /api/health, /api/system, /api/system/usage."""
from __future__ import annotations

import os

from fastapi import APIRouter, Request

from ..state import get_state

router = APIRouter(prefix="/api", tags=["system"])


def _meminfo() -> tuple[int, int]:
    total = avail = 0
    try:
        with open("/proc/meminfo", "r") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if not total:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        except (ValueError, OSError):
            pass
    return total, avail


@router.get("/health")
def health(request: Request) -> dict:
    st = get_state(request).settings
    return {"status": "ok", "version": st.version, "solver": st.solver_kind,
            "solver_path": str(st.solver_path) if st.solver_path else None,
            "max_jobs": st.max_jobs}


@router.get("/system")
def system() -> dict:
    total, avail = _meminfo()
    return {"cpu_count": os.cpu_count() or 1, "memory_total_bytes": total, "memory_available_bytes": avail}


@router.get("/system/usage")
def usage(history: bool = True) -> dict:
    """Total / per-core CPU %, RAM, every GPU (utilisation, memory, temperature, power) + the last ~5 min (ring buffer
    sampled every ~2 s on the server, so a reloaded page shows the history at once)."""
    from ..sysmon import get_monitor
    return get_monitor().snapshot(history=history)
