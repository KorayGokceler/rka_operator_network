"""Processes that outlive the server: start, identity (pid + start time), end. POSIX and Windows.

Windows has no SIGKILL, killpg or sessions, and os.kill(pid, 0) sends Ctrl+C there: nothing of that is used when
``WINDOWS`` is set. It has no polite signal for a process without a console either, so ``end`` always kills the tree.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
from typing import Any, Optional, Sequence

WINDOWS = os.name == "nt"


def spawn(cmd: Sequence[str], **kw: Any) -> subprocess.Popen:
    """Popen detached from our terminal / console, so that Ctrl+C on the server does not reach the job."""
    if WINDOWS:
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200) \
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        kw["start_new_session"] = True
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.Popen(list(cmd), **kw)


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
    if WINDOWS:
        return _tasklist(pid)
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


def _tasklist(pid: int) -> Optional[float]:
    """Windows without psutil: -1.0 when the pid exists (start time unknown), else None."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], stdin=subprocess.DEVNULL,
                             capture_output=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return -1.0 if f'"{pid}"'.encode() in out else None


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


def end(pid: int, force: bool = False) -> None:
    """SIGTERM to the process; ``force``: SIGKILL to its group (Windows: the process tree is killed either way)."""
    try:
        if WINDOWS:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=15)
        elif force:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
