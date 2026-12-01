"""Job queue, solver subprocess supervision and WebSocket event fan-out."""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import signal
from pathlib import Path
from typing import Any, Optional, TextIO

from .geometry_service import now_iso
from .settings import Settings
from .storage import Store, read_json, write_json_atomic

log = logging.getLogger("rka.jobs")

TERMINAL = ("completed", "failed", "cancelled")
# overall progress fraction range of each solver stage
STAGE_RANGE = {
    "fill": (0.0, 0.10), "precondition": (0.10, 0.15), "solve": (0.15, 0.95),
    "farfield": (0.95, 0.98), "write": (0.98, 1.0),
}
RESTART_MESSAGE = "İş yarıda kesildi: sunucu yeniden başlatıldı"


def initial_progress() -> dict[str, Any]:
    return {"stage": "queued", "fraction": 0.0, "excitation": None, "n_excitations": None,
            "iteration": None, "residual": None}


class JobManager:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self._queue: Optional[asyncio.Queue[str]] = None
        self._workers: list[asyncio.Task[None]] = []
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._cancel: set[str] = set()
        self._finished: dict[str, asyncio.Event] = {}
        self._subs: dict[str, set[asyncio.Queue[Optional[dict[str, Any]]]]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._fh: dict[str, TextIO] = {}
        self._stderr_tail: dict[str, collections.deque[str]] = {}
        self._closing = False
        self._last_err: dict[str, Optional[str]] = {}
        self._bg: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._queue = asyncio.Queue()
        self._closing = False
        pending: list[dict[str, Any]] = []
        for job in list(self.store.jobs.values()):
            if job["status"] == "running":
                self._mark_failed_on_restart(job)
            elif job["status"] == "queued":
                pending.append(job)
        for job in sorted(pending, key=lambda j: j["created_at"]):
            self._queue.put_nowait(job["id"])
        for i in range(self.settings.max_jobs):
            self._workers.append(asyncio.create_task(self._worker(), name=f"rka-job-worker-{i}"))

    def _mark_failed_on_restart(self, job: dict[str, Any]) -> None:
        job["status"] = "failed"
        job["error"] = RESTART_MESSAGE
        job["finished_at"] = now_iso()
        self.store.save_job(job)
        ev = {"event": "status", "status": "failed", "error": job["error"]}
        try:
            with open(self.store.job_dir(job["id"]) / "events.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError:
            pass

    async def stop(self) -> None:
        """Server shutdown: stop children; running jobs stay 'running' on disk and are
        marked failed by the next startup (restart recovery)."""
        self._closing = True
        for proc in list(self._procs.values()):
            self._signal(proc, signal.SIGTERM)
        deadline = self.settings.kill_timeout_s
        for proc in list(self._procs.values()):
            try:
                await asyncio.wait_for(proc.wait(), timeout=deadline)
            except asyncio.TimeoutError:
                self._signal(proc, signal.SIGKILL)
        for w in self._workers:
            w.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        for jid in list(self._subs):
            self._close_subscribers(jid)
        for fh in self._fh.values():
            try:
                fh.close()
            except OSError:
                pass
        self._fh.clear()

    # ------------------------------------------------------------------ public API
    async def submit(self, job: dict[str, Any]) -> None:
        self.store.save_job(job)
        self._events[job["id"]] = []
        self._publish(job["id"], {"event": "status", "status": "queued"})
        assert self._queue is not None
        self._queue.put_nowait(job["id"])

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued/running job; returns the (possibly updated) job."""
        job = self.store.jobs[job_id]
        if job["status"] == "queued":
            self._finish(job, "cancelled", error=None)
            return job
        if job["status"] != "running":
            return job
        self._cancel.add(job_id)
        ev = self._finished.get(job_id)
        proc = self._procs.get(job_id)
        if proc is not None:
            self._terminate(proc)
        if ev is not None:
            try:
                await asyncio.wait_for(ev.wait(), timeout=self.settings.kill_timeout_s + 5)
            except asyncio.TimeoutError:
                pass
        return job

    def snapshot(self, job_id: str) -> list[dict[str, Any]]:
        """Events so far (in-memory for active jobs, file for finished ones)."""
        if job_id in self._events:
            return list(self._events[job_id])
        out: list[dict[str, Any]] = []
        try:
            with open(self.store.job_dir(job_id) / "events.jsonl", "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except ValueError:
                            continue
        except OSError:
            pass
        return out

    def subscribe(self, job_id: str) -> Optional[asyncio.Queue[Optional[dict[str, Any]]]]:
        """Register a live subscriber; None if the job is already finished.
        Call synchronously together with snapshot() (no await in between)."""
        if self.store.jobs[job_id]["status"] in TERMINAL or job_id not in self._events:
            return None
        q: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()
        self._subs.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[Optional[dict[str, Any]]]) -> None:
        subs = self._subs.get(job_id)
        if subs:
            subs.discard(q)

    def delete(self, job_id: str) -> None:
        """Remove a finished job from disk and memory."""
        self._events.pop(job_id, None)
        self._subs.pop(job_id, None)
        self.store.delete_job(job_id)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _signal(proc: asyncio.subprocess.Process, sig: int) -> None:
        if proc.returncode is None:
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                pass

    def _terminate(self, proc: asyncio.subprocess.Process) -> None:
        """SIGTERM now, SIGKILL after the grace period."""
        self._signal(proc, signal.SIGTERM)

        async def _killer() -> None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.settings.kill_timeout_s)
            except asyncio.TimeoutError:
                log.warning("çözücü SIGTERM'e yanıt vermedi; SIGKILL gönderiliyor")
                self._signal(proc, signal.SIGKILL)

        t = asyncio.create_task(_killer())
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def _publish(self, job_id: str, ev: dict[str, Any]) -> None:
        """Persist an event, keep it for replay and push it to live subscribers."""
        self._events.setdefault(job_id, []).append(ev)
        fh = self._fh.get(job_id)
        if fh is None:
            try:
                fh = open(self.store.job_dir(job_id) / "events.jsonl", "a", encoding="utf-8")
                self._fh[job_id] = fh
            except OSError:
                fh = None
        if fh is not None:
            try:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
                fh.flush()
            except OSError:
                pass
        for q in list(self._subs.get(job_id, ())):
            q.put_nowait(ev)

    def _close_subscribers(self, job_id: str) -> None:
        for q in self._subs.pop(job_id, set()):
            q.put_nowait(None)

    def _finish(self, job: dict[str, Any], status: str, error: Optional[str]) -> None:
        """Terminal transition: persist, broadcast the final status, release resources."""
        jid = job["id"]
        job["status"] = status
        job["error"] = error
        job["finished_at"] = now_iso()
        if status == "completed":
            job["progress"]["fraction"] = 1.0
            job["progress"]["stage"] = "done"
        self.store.save_job(job)
        ev: dict[str, Any] = {"event": "status", "status": status}
        if error:
            ev["error"] = error
        self._publish(jid, ev)
        self._close_subscribers(jid)
        self._events.pop(jid, None)
        fh = self._fh.pop(jid, None)
        if fh:
            fh.close()
        self._cancel.discard(jid)
        self._procs.pop(jid, None)
        done = self._finished.get(jid)
        if done:
            done.set()

    def _apply_event(self, job: dict[str, Any], ev: dict[str, Any]) -> None:
        """Update the job's progress/info from a solver event."""
        prog = job["progress"]
        kind = ev.get("event")

        def set_fraction(stage: str, local: float) -> None:
            lo, hi = STAGE_RANGE.get(stage, (0.0, 1.0))
            f = lo + (hi - lo) * min(max(local, 0.0), 1.0)
            prog["fraction"] = max(prog.get("fraction") or 0.0, min(f, 0.999))

        if kind == "mesh":
            job["mesh_info"] = ev
            self.store.save_job(job)
        elif kind == "setup":
            job["setup_info"] = ev
            self.store.save_job(job)
        elif kind == "stage":
            prog["stage"] = ev.get("stage", prog["stage"])
            set_fraction(prog["stage"], 0.0)
        elif kind == "progress":
            prog["stage"] = ev.get("stage", prog["stage"])
            prog["stage_fraction"] = ev.get("fraction")
            set_fraction(prog["stage"], float(ev.get("fraction", 0.0)))
        elif kind == "iteration":
            prog.update(stage="solve", excitation=ev.get("excitation"), n_excitations=ev.get("n_excitations"),
                        iteration=ev.get("iteration"), residual=ev.get("residual"))
            n = ev.get("n_excitations") or 0
            if n:
                set_fraction("solve", ev.get("excitation", 0) / n)
        elif kind == "excitation_done":
            n = ev.get("n_excitations") or 0
            prog.update(stage="solve", excitation=ev.get("excitation"), n_excitations=n,
                        iteration=ev.get("iterations"), residual=ev.get("residual"))
            if n:
                set_fraction("solve", (ev.get("excitation", 0) + 1) / n)
        elif kind == "done":
            job["summary"] = {"seconds": ev.get("seconds"), "peak_memory_bytes": ev.get("peak_memory_bytes")}
        elif kind == "error":
            self._last_err[job["id"]] = ev.get("message")

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            jid = await self._queue.get()
            try:
                await self._run_job(jid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.exception("iş çalıştırılırken beklenmeyen hata")
                job = self.store.jobs.get(jid)
                if job and job["status"] not in TERMINAL:
                    self._finish(job, "failed", f"İç hata: {exc}")

    async def _drain_stderr(self, jid: str, stream: asyncio.StreamReader, log_path: Path) -> None:
        tail = self._stderr_tail.setdefault(jid, collections.deque(maxlen=20))
        with open(log_path, "ab") as fh:
            while True:
                chunk = await stream.readline()
                if not chunk:
                    break
                fh.write(chunk)
                fh.flush()
                tail.append(chunk.decode("utf-8", errors="replace").rstrip())

    async def _run_job(self, jid: str) -> None:
        job = self.store.jobs.get(jid)
        if self._closing or job is None or job["status"] != "queued":
            return  # shutting down (stays queued on disk), or cancelled/deleted while queued
        d = self.store.job_dir(jid)
        result = d / "result.h5"
        job["status"] = "running"
        job["started_at"] = now_iso()
        job["progress"] = initial_progress()
        job["progress"]["stage"] = "start"
        self.store.save_job(job)
        self._finished[jid] = asyncio.Event()
        if jid not in self._events:
            self._events[jid] = []
        self._publish(jid, {"event": "status", "status": "running"})

        cmd = self.settings.solver_command() + [
            "--config", str(d / "job.json"), "--output", str(result), "--threads", str(self.settings.solver_threads)]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024, start_new_session=True)
        except OSError as exc:
            self._finish(job, "failed", f"Çözücü başlatılamadı: {exc}")
            return
        self._procs[jid] = proc
        if jid in self._cancel:
            self._terminate(proc)
        assert proc.stdout is not None and proc.stderr is not None
        err_task = asyncio.create_task(self._drain_stderr(jid, proc.stderr, d / "solver.log"))
        overrun = False
        try:
            while True:
                try:
                    raw = await proc.stdout.readline()
                except (ValueError, asyncio.LimitOverrunError):
                    overrun = True
                    self._terminate(proc)
                    break
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    if not isinstance(ev, dict) or "event" not in ev:
                        raise ValueError
                except ValueError:
                    self._stderr_tail.setdefault(jid, collections.deque(maxlen=20)).append("stdout: " + line[:200])
                    continue
                self._apply_event(job, ev)
                self._publish(jid, ev)
            rc = await proc.wait()
            await err_task
        except asyncio.CancelledError:
            self._terminate(proc)
            raise
        if self._closing:
            return  # leave state as is; restart recovery handles it
        # --- decide the outcome
        last_err = self._last_err.pop(jid, None)
        tail = list(self._stderr_tail.pop(jid, []))
        if jid in self._cancel:
            self._finish(job, "cancelled", None)
            result.unlink(missing_ok=True)
            return
        if rc == 0 and result.is_file() and not overrun:
            ok, info = await asyncio.to_thread(self._inspect_result, result)
            if ok:
                if not job.get("summary"):
                    job["summary"] = {"seconds": info.get("total_seconds"),
                                      "peak_memory_bytes": info.get("peak_memory_bytes")}
                self._finish(job, "completed", None)
                return
            self._finish(job, "failed", f"Sonuç dosyası geçersiz: {info}")
            return
        if overrun:
            msg = "Çözücü çıktısı beklenmedik biçimde büyük bir satır içeriyor"
        elif rc == 0:
            msg = "Çözücü başarıyla çıktı ancak sonuç dosyası üretilmedi"
        else:
            how = f"{-rc} numaralı sinyal ile" if rc < 0 else f"{rc} koduyla"
            msg = f"Çözücü {how} sonlandı"
            if last_err:
                msg += f": {last_err}"
            elif tail:
                msg += ". Son çıktı: " + " | ".join(tail[-5:])
        self._finish(job, "failed", msg[:2000])

    @staticmethod
    def _inspect_result(path: Path) -> tuple[bool, Any]:
        try:
            from rka_py.io import ResultFile
            with ResultFile(path) as rf:
                return True, rf.meta
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
