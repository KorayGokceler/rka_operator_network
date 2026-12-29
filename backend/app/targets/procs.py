"""Processes that outlive the server: identity (pid + start time) and signals."""
from __future__ import annotations

import os
import socket
from typing import Optional


def start_time(pid: int) -> Optional[float]:
    try:
        import psutil  # type: ignore[import-untyped]
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return None
        return float(p.create_time())
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - NoSuchProcess / AccessDenied
        return None
    try:
        with open(f"/proc/{pid}/stat", "r") as fh:
            parts = fh.read().rsplit(")", 1)[1].split()
        if parts[0] == "Z":
            return None
        return float(parts[19])                      # starttime (clock ticks since boot): only compared for equality
    except (OSError, IndexError, ValueError):
        pass
    try:
        os.kill(pid, 0)
        return -1.0                                  # alive, start time unknown
    except (OSError, ValueError):
        return None


def pid_alive(pid: Optional[int], start: Optional[float]) -> bool:
    if not pid:
        return False
    st = start_time(int(pid))
    if st is None:
        return False
    if start is None or st == -1.0 or start == -1.0:
        return True
    return abs(st - float(start)) < 1.0


def host_name() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def send(pid: int, sig: int, group: bool = False) -> None:
    try:
        if group and hasattr(os, "killpg"):
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (OSError, ProcessLookupError):
        pass
