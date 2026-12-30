"""Job queue, solver subprocess supervision and WebSocket event fan-out."""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional, TextIO

from .geometry_service import now_iso
from .results_checks import result_warnings
from .settings import Settings
from .storage import Store, read_json, write_json_atomic
from .targets import (SOLVER_LOG, SOLVER_OUT, Handle, JobSpec, JobState, Target, TargetError, TargetRegistry,
                      TargetUnreachable)

log = logging.getLogger("rka.jobs")

TERMINAL = ("completed", "failed", "cancelled")
# overall progress fraction range of each solver stage
STAGE_RANGE = {
    "fill": (0.0, 0.10), "precondition": (0.10, 0.15), "solve": (0.15, 0.95),
    "farfield": (0.95, 0.98), "write": (0.98, 1.0),
}
RESTART_MESSAGE = "İş yarıda kesildi: sunucu yeniden başlatıldı"
LEFT_MESSAGE = "Hedefe ulaşılamadı; iş orada hâlâ çalışıyor olabilir"
RUN_FILE = "run.json"                  # handle of the started job; with solver.out only there while the job runs
MAX_LINE = 16 * 1024 * 1024
RETRY_MAX_S = 60.0                     # longest pause between two tries to reach a target


def initial_progress() -> dict[str, Any]:
    return {"stage": "queued", "fraction": 0.0, "excitation": None, "n_excitations": None,
            "iteration": None, "residual": None}


class LineReader:
    """Complete lines of a growing file."""

    def __init__(self, path: Path):
        self.path, self.pos, self.buf = path, 0, b""
        self.overrun = False                   # a line longer than MAX_LINE: nothing is read any more

    def read(self, final: bool = False) -> list[bytes]:
        """The lines written since the last call; ``final``: also a last line without a newline."""
        out: list[bytes] = []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                while not self.overrun:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    self.pos += len(chunk)
                    *lines, self.buf = (self.buf + chunk).split(b"\n")
                    out += lines
                    self.overrun = len(self.buf) > MAX_LINE
        except OSError:
            pass
        if final and self.buf and not self.overrun:
            out.append(self.buf)
            self.buf = b""
        return out


def tail_lines(path: Path, n: int = 20) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 65536))
            return [x.decode("utf-8", errors="replace").rstrip() for x in fh.read().splitlines()[-n:]]
    except OSError:
        return []


class JobManager:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self.targets = TargetRegistry(settings)
        self.start_retry_s = 600.0     # a target that cannot be reached for this long: the job is not started
        self.abandon_s = 120.0         # ... a cancelled job there is given up
        self._queues: dict[str, asyncio.Queue[str]] = {}      # one per target: a slow target does not hold up others
        self._workers: list[asyncio.Task[None]] = []
        self._target: dict[str, Target] = {}           # active jobs
        self._specs: dict[str, JobSpec] = {}
        self._handles: dict[str, Handle] = {}          # started jobs
        self._cancel: set[str] = set()
        self._unsure: set[str] = set()                 # the target may have started it without telling us
        self._finished: dict[str, asyncio.Event] = {}
        self._subs: dict[str, set[asyncio.Queue[Optional[dict[str, Any]]]]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._fh: dict[str, TextIO] = {}
        self._bad_lines: dict[str, collections.deque[str]] = {}
        self._closing = False
        self._last_err: dict[str, Optional[str]] = {}
        self._bg: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.targets = TargetRegistry(self.settings)          # stop() closed the ones of an earlier start
        self._queues = {}
        self._closing = False
        pending: list[dict[str, Any]] = []
        for job in list(self.store.jobs.values()):
            if job["status"] == "running":
                try:
                    await self._recover(job)
                except Exception:  # noqa: BLE001 - one broken folder must not stop the server
                    log.exception("iş %s kurtarılamadı", job["id"])
                    self._mark_failed_on_restart(job)
            elif job["status"] == "queued":
                pending.append(job)
        for job in sorted(pending, key=lambda j: j["created_at"]):
            self._enqueue(job)

    def _enqueue(self, job: dict[str, Any]) -> None:
        target = self.targets.get(job.get("target"))
        if target is None:
            self._finish(job, "failed", f"Hedef tanımlı değil: {job.get('target')}")
            return
        q = self._queues.get(target.id)
        if q is None:
            q = self._queues[target.id] = asyncio.Queue()
            for i in range(target.max_jobs):
                self._workers.append(asyncio.create_task(self._worker(q), name=f"rka-job-worker-{target.id}-{i}"))
        q.put_nowait(job["id"])

    async def _recover(self, job: dict[str, Any]) -> None:
        """A job that was running when the server ended: follow it again if it can still be found, take over the
        result if it finished in the meantime, else mark it failed."""
        jid = job["id"]
        target = self.targets.get(job.get("target"))
        handle = read_json(self.store.job_dir(jid) / RUN_FILE)
        if target is not None and target.repeatable and handle is None:
            job["status"] = "queued"             # cut off while it was being sent; an already started job is found
            self.store.save_job(job)
            self._enqueue(job)
            return
        if target is None or not isinstance(handle, dict) or not target.attach(handle):
            self._mark_failed_on_restart(job)
            return
        handle["dir"] = str(self.store.job_dir(jid))
        self._target[jid], self._handles[jid], self._specs[jid] = target, handle, self._spec(jid, target)
        if handle.get("cancel"):
            self._cancel.add(jid)
        self._replay(job)
        if target is not self.targets.local or target.poll(handle).running:
            log.info("iş %s: izlemeye devam ediliyor (%s)", jid, target.id)
            self._enqueue(job)
        else:
            handle["ended_offline"] = True
            await self._follow(job, handle)

    def _replay(self, job: dict[str, Any]) -> None:
        """solver.out is read from its start again: keep only the status records of events.jsonl."""
        jid = job["id"]
        keep = [ev for ev in self.snapshot(jid) if ev.get("event") == "status"]
        path = self.store.job_dir(jid) / "events.jsonl"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(json.dumps(ev, ensure_ascii=False) + "\n" for ev in keep), encoding="utf-8")
        tmp.replace(path)
        self._events[jid] = keep
        job.pop("connection", None)
        self._finished[jid] = asyncio.Event()
        job["progress"] = initial_progress()
        job["progress"]["stage"] = "start"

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
        """Server shutdown: stop the solvers (unless the target keeps them); running jobs stay 'running' on disk
        and are followed again or marked failed by the next startup."""
        self._closing = True
        for t in self.targets.all() + list(self._target.values()):
            t.close()
        ours = [(self._target[jid], jid, h) for jid, h in self._handles.items() if not self._target[jid].detached]
        for target, jid, handle in ours:
            self._save_handle(jid, server_stop=True)
            await asyncio.to_thread(target.stop, handle)
        for target, _, handle in ours:
            t_end = time.monotonic() + self.settings.kill_timeout_s
            while (await asyncio.to_thread(target.poll, handle)).running:
                if time.monotonic() > t_end:
                    await asyncio.to_thread(target.stop, handle, True)
                    break
                await asyncio.sleep(0.05)
        for t in (*self._workers, *self._bg):
            t.cancel()
        await asyncio.gather(*self._workers, *self._bg, return_exceptions=True)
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
        self._enqueue(job)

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
        if job_id in self._specs:
            self._specs[job_id].cancel.set()
        if job_id in self._handles:
            self._save_handle(job_id, cancel=True)
            self._terminate(job_id)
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

    async def add_warnings(self, job: dict[str, Any]) -> dict[str, Any]:
        """Warnings of a completed job that has none yet (imported from a data set, or finished by an earlier
        version): derived from its result file once and kept."""
        if job["status"] == "completed" and "warnings" not in job:
            result = self.store.job_dir(job["id"]) / "result.h5"
            if result.is_file():
                job["warnings"] = await asyncio.to_thread(result_warnings, result)
                self.store.save_job(job)
        return job

    def delete(self, job_id: str) -> None:
        """Remove a finished job from disk and memory."""
        self._events.pop(job_id, None)
        self._subs.pop(job_id, None)
        self.store.delete_job(job_id)

    # ------------------------------------------------------------------ internals
    def _save_handle(self, job_id: str, **flags: Any) -> None:
        handle = self._handles[job_id]
        handle.update(flags)
        try:
            write_json_atomic(self.store.job_dir(job_id) / RUN_FILE, handle)
        except OSError as exc:
            log.warning("%s yazılamadı: %s", RUN_FILE, exc)

    def _terminate(self, job_id: str) -> None:
        """Ask the solver to end now, kill it after the grace period."""
        target, handle, done = self._target[job_id], self._handles[job_id], self._finished[job_id]

        async def _end() -> None:
            for force in (False, True):
                if force:
                    log.warning("çözücü SIGTERM'e yanıt vermedi; SIGKILL gönderiliyor")
                while not done.is_set():
                    try:
                        await asyncio.to_thread(target.stop, handle, force)
                        break
                    except TargetError as exc:             # no connection: _follow gives the job up in the end
                        log.warning("iş %s durdurulamadı: %s", job_id, exc)
                        await asyncio.sleep(target.poll_s)
                try:
                    await asyncio.wait_for(done.wait(), timeout=self.settings.kill_timeout_s + target.poll_s)
                    return
                except asyncio.TimeoutError:
                    pass

        t = asyncio.create_task(_end())
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def _reach(self, job: dict[str, Any], fn: Any, give_up_s: Optional[float] = None,
                     cancel_s: float = 0.0) -> Any:
        """``fn`` in a thread, repeated while the target cannot be reached: at most ``give_up_s`` long, a cancelled
        job at most ``cancel_s``. Meanwhile job["connection"] says so."""
        jid = job["id"]
        t0, pause = time.monotonic(), self._target[jid].poll_s
        while True:
            try:
                r = await asyncio.to_thread(fn)
                job.pop("connection", None)
                return r
            except TargetUnreachable as exc:
                if "connection" not in job and jid not in self._cancel:
                    log.warning("iş %s: %s", jid, exc)
                    job["connection"] = {"state": "lost", "since": now_iso(), "message": str(exc)}
                error = exc
            t_next = time.monotonic() + pause
            pause = min(pause * 1.5, RETRY_MAX_S)
            while True:
                now = time.monotonic()
                limit = cancel_s if jid in self._cancel else give_up_s
                if self._closing or limit is not None and now - t0 >= limit:
                    job.pop("connection", None)
                    raise error
                if now >= t_next:
                    break
                await asyncio.sleep(min(0.25, t_next - now))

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
        self._unsure.discard(jid)
        self._handles.pop(jid, None)
        self._target.pop(jid, None)
        self._specs.pop(jid, None)
        self._bad_lines.pop(jid, None)
        for name in (RUN_FILE, SOLVER_OUT, "result.h5.part"):
            try:
                (self.store.job_dir(jid) / name).unlink(missing_ok=True)
            except OSError:
                pass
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

    async def _worker(self, queue: asyncio.Queue[str]) -> None:
        while True:
            jid = await queue.get()
            try:
                await self._run_job(jid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.exception("iş çalıştırılırken beklenmeyen hata")
                job = self.store.jobs.get(jid)
                if job and job["status"] not in TERMINAL:
                    self._finish(job, "failed", f"İç hata: {exc}")

    def _spec(self, jid: str, target: Target) -> JobSpec:
        return JobSpec("solve", jid, self.store.job_dir(jid), threads=target.threads)

    def _submit(self, jid: str) -> None:
        try:
            self._handles[jid] = self._target[jid].submit(self._specs[jid])
        except TargetUnreachable as exc:
            if exc.maybe_started:
                self._unsure.add(jid)
            raise
        if self._closing and not self._target[jid].detached:     # started while the server stops: stop() did not see it
            self._target[jid].stop(self._handles[jid], True)
            self._save_handle(jid, server_stop=True)
            return
        self._save_handle(jid)

    async def _run_job(self, jid: str) -> None:
        job = self.store.jobs.get(jid)
        if self._closing or job is None:
            return
        if job["status"] == "running" and jid in self._handles:          # found again after a server restart
            if jid in self._cancel:
                self._terminate(jid)
            await self._follow(job, self._handles[jid])
            return
        if job["status"] != "queued":
            return  # shutting down (stays queued on disk), or cancelled/deleted while queued
        job["status"] = "running"
        job["started_at"] = now_iso()
        job["progress"] = initial_progress()
        job["progress"]["stage"] = "start"
        self.store.save_job(job)
        self._finished[jid] = asyncio.Event()
        if jid not in self._events:
            self._events[jid] = []
        self._publish(jid, {"event": "status", "status": "running"})
        target = self.targets.get(job.get("target"))
        if target is None:
            self._finish(job, "failed", f"Hedef tanımlı değil: {job.get('target')}")
            return
        self._target[jid] = target
        self._specs[jid] = self._spec(jid, target)
        try:
            await self._reach(job, lambda: self._submit(jid), self.start_retry_s)
        except (OSError, TargetError) as exc:
            if self._closing and isinstance(exc, TargetUnreachable):
                return  # stays 'running' without a handle: sent again by the next startup
            left = LEFT_MESSAGE if jid in self._unsure else None
            if jid in self._cancel:
                self._finish(job, "cancelled", left)
            else:
                self._finish(job, "failed", f"Çözücü başlatılamadı: {exc}" + (f". {left}" if left else ""))
            return
        if jid in self._cancel:
            self._terminate(jid)
        await self._follow(job, self._handles[jid])

    async def _follow(self, job: dict[str, Any], handle: Handle) -> None:
        """Publish the events of a started job until it ends, then decide its outcome."""
        jid = job["id"]
        target = self._target[jid]
        reader = LineReader(self.store.job_dir(jid) / SOLVER_OUT)
        seen_done = False

        def advance() -> tuple[JobState, list[bytes]]:
            try:
                st = target.poll(handle)               # before the read: nothing is written after the end
            except TargetUnreachable:
                raise
            except TargetError as exc:                 # an odd answer does not mean that the job ended
                raise TargetUnreachable(str(exc)) from exc
            return st, reader.read(final=not st.running)

        while True:
            try:
                state, lines = await self._reach(job, advance, cancel_s=self.abandon_s)
            except TargetUnreachable:
                if not self._closing:                  # cancelled, but the target does not come back
                    self._finish(job, "cancelled", LEFT_MESSAGE)
                return
            for raw in lines:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    if not isinstance(ev, dict) or "event" not in ev:
                        raise ValueError
                except ValueError:
                    self._bad_lines.setdefault(jid, collections.deque(maxlen=20)).append("stdout: " + line[:200])
                    continue
                self._apply_event(job, ev)
                self._publish(jid, ev)
                seen_done = seen_done or ev["event"] == "done"
            if not state.running:
                break
            if reader.overrun and not handle.get("overrun"):
                handle["overrun"] = True
                self._terminate(jid)
            await asyncio.sleep(target.poll_s)
        if self._closing:
            return  # leave state as is; the next startup handles it
        error = state.message
        if not error and state.exit_code in (0, None) and jid not in self._cancel:
            try:
                await self._reach(job, lambda: target.fetch(handle, self._specs[jid].cancel))
            except TargetUnreachable:                  # cancelled, or the server shuts down
                if self._closing:
                    return
            except (OSError, TargetError) as exc:
                error = f"Sonuç getirilemedi: {exc}"
        await self._decide(job, handle, state.exit_code, seen_done, reader.overrun, error)
        try:
            await asyncio.to_thread(target.cleanup, handle)
        except TargetError as exc:
            log.warning("iş %s: hedefteki klasör silinemedi: %s", jid, exc)

    async def _decide(self, job: dict[str, Any], handle: Handle, rc: Optional[int], seen_done: bool,
                      overrun: bool, error: Optional[str] = None) -> None:
        jid = job["id"]
        d = self.store.job_dir(jid)
        result = d / "result.h5"
        last_err = self._last_err.pop(jid, None)
        if jid in self._cancel:
            self._finish(job, "cancelled", None)
            result.unlink(missing_ok=True)
            return
        if error:
            self._finish(job, "failed", error)
            return
        if rc is None and seen_done:
            rc = 0                     # not our child (server restarted): the exit code is unknown, "done" comes last
        if rc == 0 and result.is_file() and not overrun:
            ok, info = await asyncio.to_thread(self._inspect_result, result)
            if ok:
                if not job.get("summary"):
                    job["summary"] = {"seconds": info.get("total_seconds"),
                                      "peak_memory_bytes": info.get("peak_memory_bytes")}
                job["warnings"] = await asyncio.to_thread(result_warnings, result)
                self._finish(job, "completed", None)
                return
            self._finish(job, "failed", f"Sonuç dosyası geçersiz: {info}")
            return
        tail = (tail_lines(d / SOLVER_LOG) + list(self._bad_lines.get(jid, ())))[-20:]
        if overrun:
            msg = "Çözücü çıktısı beklenmedik biçimde büyük bir satır içeriyor"
        elif rc == 0:
            msg = "Çözücü başarıyla çıktı ancak sonuç dosyası üretilmedi"
        elif rc is None and (handle.get("server_stop") or handle.get("ended_offline") and not last_err):
            msg = RESTART_MESSAGE
        else:
            if rc is None:
                msg = "Çözücü sonlandı"
            else:
                msg = f"Çözücü {-rc} numaralı sinyal ile sonlandı" if rc < 0 else f"Çözücü {rc} koduyla sonlandı"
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
