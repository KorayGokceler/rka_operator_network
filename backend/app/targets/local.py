"""This machine: jobs are child processes in their own session."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .. import REPO_ROOT
from . import procs
from .base import SOLVER_LOG, SOLVER_OUT, Handle, JobSpec, JobState, Target


class LocalTarget(Target):
    id = "local"
    kind = "local"
    label = "Bu bilgisayar"
    poll_s = 0.1
    kinds = ("solve", "train")

    def __init__(self, settings: Any):
        self.settings = settings
        # a solver is stopped together with the server unless RKA_KEEP_JOBS=1; training runs always go on
        self.detached = os.environ.get("RKA_KEEP_JOBS", "").strip() in ("1", "true", "yes")
        self._children: dict[int, tuple[subprocess.Popen, Optional[float]]] = {}       # pid -> (our child, start time)
        self._lock = threading.Lock()
        self.max_jobs = settings.max_jobs
        self.threads = settings.solver_threads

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
    def submit(self, spec: JobSpec) -> Handle:
        if spec.kind == "solve":
            # files instead of pipes: the solver neither fails nor loses events when the server goes away
            cmd = self.solver_command(spec)
            with open(spec.dir / SOLVER_OUT, "wb") as out, open(spec.dir / SOLVER_LOG, "ab") as err:
                proc = procs.spawn(cmd, stdout=out, stderr=err)
        elif spec.kind == "train":
            cmd, env = self._train_command(spec)
            with open(spec.dir / "train.log", "ab") as logf:
                if spec.resume:
                    t = time.strftime("%Y-%m-%d %H:%M:%S")
                    logf.write(f"\n===== devam: {t} ({Path(spec.resume).name}) =====\n".encode())
                    logf.flush()
                proc = procs.spawn(cmd, cwd=str(spec.dir), env=env, stdout=logf, stderr=subprocess.STDOUT)
        else:
            raise ValueError(f"bilinmeyen iş türü: {spec.kind}")
        start = procs.start_time(proc.pid)
        with self._lock:
            self._children[proc.pid] = (proc, start)
        return {"pid": proc.pid, "pid_start": start, "command": cmd, "host": procs.host_name()}

    def attach(self, handle: Handle) -> bool:
        return handle.get("host") == procs.host_name() and bool(handle.get("pid"))

    def poll(self, handle: Handle) -> JobState:
        pid, start = handle.get("pid"), handle.get("pid_start")
        with self._lock:
            proc, started = self._children.get(pid, (None, None))              # type: ignore[arg-type]
        if proc is not None:
            if start != started:                         # a job of an earlier process with the same pid
                return JobState(False)
            rc = proc.poll()                             # reaps the child (no zombie)
            return JobState(rc is None, rc)
        return JobState(procs.pid_alive(pid, start))

    def stop(self, handle: Handle, force: bool = False) -> None:
        if self.poll(handle).running:
            procs.end(int(handle["pid"]), force)

    def kill_children(self) -> None:
        with self._lock:
            children, self._children = [p for p, _ in self._children.values()], {}
        for proc in children:
            if proc.poll() is None:
                procs.end(proc.pid, force=True)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
