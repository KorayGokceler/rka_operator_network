"""This machine: jobs are child processes in their own session."""
from __future__ import annotations

import asyncio
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .. import REPO_ROOT
from . import procs
from .base import Handle, JobSpec, JobState, Target


class LocalTarget(Target):
    id = "local"
    kind = "local"
    label = "Bu bilgisayar"

    def __init__(self, settings: Any):
        self.settings = settings
        self._children: dict[int, subprocess.Popen] = {}       # pid -> our child, reaped by poll()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------------------------------------- hardware
    def probe(self) -> dict[str, Any]:
        import shutil

        from ..sysmon import get_monitor
        s = get_monitor().snapshot(history=False)
        try:
            free = shutil.disk_usage(self.settings.data_dir).free
        except OSError:
            free = None
        return {"hostname": procs.host_name(), "os": f"{platform.system()} {platform.release()} {platform.machine()}",
                "cpu_count": s["cpu_count"], "memory_total_bytes": s["memory"].get("total_bytes"),
                "memory_available_bytes": s["memory"].get("available_bytes"), "disk_free_bytes": free,
                "gpus": [{k: g.get(k) for k in ("name", "memory_total_bytes", "memory_used_bytes")} for g in s["gpus"]]}

    # ---------------------------------------------------------------------------------------------- commands
    def solver_command(self, spec: JobSpec) -> list[str]:
        return self.settings.solver_command() + ["--config", str(spec.dir / "job.json"), "--output",
                                                 str(spec.dir / "result.h5"), "--threads", str(spec.threads)]

    @staticmethod
    def _train_command(spec: JobSpec) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        paths = [str(REPO_ROOT), str(REPO_ROOT / "surrogate"), str(REPO_ROOT / "python")]
        env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["PYTHONUNBUFFERED"] = "1"
        env["RKA_TRAIN_THREADS"] = str(spec.threads)
        if spec.device == "cpu":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(spec.threads)
        cmd = [sys.executable, "-m", "backend.app.train_worker", str(spec.dir)]
        return cmd + (["--resume", spec.resume] if spec.resume else []), env

    # ---------------------------------------------------------------------------------------------- jobs
    async def open_solver(self, spec: JobSpec) -> asyncio.subprocess.Process:
        """The solver with piped stdout (events) / stderr (log), read by JobManager."""
        return await asyncio.create_subprocess_exec(
            *self.solver_command(spec), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024, start_new_session=True)

    def submit(self, spec: JobSpec) -> Handle:
        if spec.kind != "train":
            raise ValueError(f"bilinmeyen iş türü: {spec.kind}")
        cmd, env = self._train_command(spec)
        with open(spec.dir / "train.log", "ab") as logf:
            if spec.resume:
                logf.write(f"\n===== devam: {time.strftime('%Y-%m-%d %H:%M:%S')} ({Path(spec.resume).name}) =====\n".encode())
                logf.flush()
            proc = subprocess.Popen(cmd, cwd=str(spec.dir), env=env, stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        with self._lock:
            self._children[proc.pid] = proc
        return {"dir": str(spec.dir), "pid": proc.pid, "pid_start": procs.start_time(proc.pid), "command": cmd,
                "host": procs.host_name()}

    def poll(self, handle: Handle) -> JobState:
        pid = handle.get("pid")
        with self._lock:
            proc = self._children.get(pid)              # type: ignore[arg-type]
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                with self._lock:
                    self._children.pop(proc.pid, None)          # reaped (no zombie)
                return JobState(False, rc)
        return JobState(procs.pid_alive(pid, handle.get("pid_start")))

    def stop(self, handle: Handle, force: bool = False) -> None:
        if force:
            procs.send(int(handle["pid"]), signal.SIGKILL, group=True)
        else:
            procs.send(int(handle["pid"]), signal.SIGTERM)

    def kill_children(self) -> None:
        with self._lock:
            children, self._children = list(self._children.values()), {}
        for proc in children:
            if proc.poll() is None:
                procs.send(proc.pid, signal.SIGKILL, group=True)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
