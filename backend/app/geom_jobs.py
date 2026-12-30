"""Background geometry processing: CAD import / re-mesh, mesh inspection, shape re-generation.

Every operation runs in a ``backend.app.geom_worker`` subprocess (isolates gmsh/OpenCASCADE global
state) whose stdout progress lines are streamed into the geometry's meta (``status``, ``progress``,
``error``).  Heavy operations (CAD, re-mesh, generated re-mesh) share ``Settings.geom_jobs`` slots
(default 1: a second CAD job waits, FIFO); light ones (plain mesh inspection) have their own slots so
small uploads never wait behind a long CAD import.  None of this touches the solver queue.

Files per geometry (``data/geometries/<id>/``): ``original.<ext>``, ``healed.brep`` + ``healed.json``
(healed CAD cache), ``mesh.msh``, ``mesh_cache.npz``, ``meta.json``.  Workers write ``*_new`` files that
replace the live ones only when the whole operation succeeded, so a failed re-mesh keeps the old mesh.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import geometry_service as gs
from .settings import Settings
from .storage import Store

log = logging.getLogger("rka.geom")

RESTART_MESSAGE = "İşlem yarıda kesildi: sunucu yeniden başlatıldı"
LIGHT_SLOTS = 4
SAVE_INTERVAL_S = 0.5


def _initial_progress(stage: str = "queued", message: str = "Sırada bekliyor") -> dict[str, Any]:
    return {"stage": stage, "message": message, "fraction": 0.0, "attempt": None, "n_attempts": None}


class GeometryManager:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self._heavy: Optional[asyncio.Semaphore] = None
        self._light: Optional[asyncio.Semaphore] = None
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._done: dict[str, asyncio.Event] = {}
        self._last_save: dict[str, float] = {}
        self._closing = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._heavy = asyncio.Semaphore(max(1, self.settings.geom_jobs))
        self._light = asyncio.Semaphore(LIGHT_SLOTS)
        self._closing = False
        # restart recovery: whatever was still processing cannot continue (its worker died with the
        # server).  It is marked failed; CAD / generated geometries can be retried with POST .../remesh.
        for meta in list(self.store.geometries.values()):
            if meta.get("status") == gs.PROCESSING:
                meta["status"] = gs.FAILED
                meta["error"] = RESTART_MESSAGE
                prog = dict(meta.get("progress") or _initial_progress())
                prog.update(stage="failed", message=RESTART_MESSAGE)
                meta["progress"] = prog
                self.store.save_geometry(meta)

    async def stop(self) -> None:
        """Server shutdown: stop workers; geometries stay "processing" on disk (failed at next start)."""
        self._closing = True
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()

    # ------------------------------------------------------------------ public API
    def submit(self, gid: str, request: dict[str, Any], *, heavy: bool,
               on_success: Callable[[dict[str, Any], dict[str, Any]], None], timeout: float,
               promote: tuple[tuple[str, str], ...] = (),
               on_failure: Optional[Callable[[], None]] = None) -> None:
        """Queue one worker run for geometry ``gid``.  The caller has already stored ``status: processing``.

        ``on_success(meta, result)`` merges the worker result into the meta; ``promote`` lists
        ``(new_file, live_file)`` names (relative to the geometry dir) renamed over the live files on success.
        ``on_failure()`` runs when the worker fails (not when the run is cancelled)."""
        meta = self.store.geometries[gid]
        meta["status"] = gs.PROCESSING
        meta["error"] = None
        meta["progress"] = _initial_progress()
        self.store.save_geometry(meta)
        self._done[gid] = asyncio.Event()
        self._tasks[gid] = asyncio.create_task(
            self._run(gid, request, heavy, on_success, timeout, promote, on_failure), name=f"rka-geom-{gid}")

    async def wait(self, gid: str, timeout: float) -> bool:
        """Wait up to ``timeout`` s for the geometry's current run to finish; True when it has."""
        ev = self._done.get(gid)
        if ev is None:
            return True
        try:
            await asyncio.wait_for(asyncio.shield(ev.wait()), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def cancel(self, gid: str) -> None:
        """Stop a queued / running operation (used before deleting a geometry)."""
        task = self._tasks.pop(gid, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._done.pop(gid, None)

    # ------------------------------------------------------------------ internals
    def _on_progress(self, gid: str, p: dict[str, Any]) -> None:
        meta = self.store.geometries.get(gid)
        if meta is None or meta.get("status") != gs.PROCESSING:
            return
        old = meta.get("progress") or {}
        new = {"stage": str(p.get("stage", old.get("stage", "queued"))),
               "message": str(p.get("message", "")),
               # monotone within one run (a re-heal fallback restarts the worker pipeline at 0)
               "fraction": float(min(1.0, max(float(old.get("fraction", 0.0) or 0.0),
                                              float(p.get("fraction", 0.0) or 0.0), 0.0))),
               "attempt": p.get("attempt"), "n_attempts": p.get("n_attempts")}
        meta["progress"] = new
        now = time.monotonic()
        if now - self._last_save.get(gid, 0.0) >= SAVE_INTERVAL_S or new["stage"] != old.get("stage"):
            self._last_save[gid] = now
            self.store.save_geometry(meta)

    async def _run(self, gid: str, request: dict[str, Any], heavy: bool,
                   on_success: Callable[[dict[str, Any], dict[str, Any]], None], timeout: float,
                   promote: tuple[tuple[str, str], ...], on_failure: Optional[Callable[[], None]] = None) -> None:
        sem = self._heavy if heavy else self._light
        assert sem is not None
        gdir = self.store.geometry_dir(gid)
        try:
            async with sem:
                self._on_progress(gid, {"stage": "import", "message": "İşlem başladı", "fraction": 0.0})
                res = await gs.run_worker_raw(
                    self.settings, request, timeout=timeout,
                    on_progress=lambda p: self._on_progress(gid, p),
                    on_start=lambda proc: self._procs.__setitem__(gid, proc))
            meta = self.store.geometries.get(gid)
            if meta is None:
                return
            for new_name, live_name in promote:
                if (gdir / new_name).exists():
                    os.replace(gdir / new_name, gdir / live_name)
            on_success(meta, res)
            meta["status"] = gs.READY
            meta["error"] = None
            meta["progress"] = {"stage": "done", "message": "Hazır", "fraction": 1.0,
                                "attempt": None, "n_attempts": None}
            self.store.save_geometry(meta)
        except asyncio.CancelledError:
            if not self._closing:
                self._fail(gid, "İşlem iptal edildi")
            raise
        except gs.WorkerError as exc:
            if on_failure:
                on_failure()                       # before the "failed" status: the files are settled once it shows
            self._fail(gid, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("geometri işlemi başarısız: %s", gid)
            if on_failure:
                on_failure()
            self._fail(gid, f"{type(exc).__name__}: {exc}")
        finally:
            self._procs.pop(gid, None)
            self._last_save.pop(gid, None)
            for new_name, _ in promote:
                with contextlib.suppress(OSError):
                    (gdir / new_name).unlink()
            ev = self._done.get(gid)
            if ev is not None:
                ev.set()

    def _fail(self, gid: str, message: str) -> None:
        meta = self.store.geometries.get(gid)
        if meta is None:
            return
        meta["status"] = gs.FAILED
        meta["error"] = message
        prog = dict(meta.get("progress") or _initial_progress())
        prog.update(stage="failed", message=message)
        meta["progress"] = prog
        self.store.save_geometry(meta)


def new_paths(gdir: Path) -> dict[str, str]:
    """Scratch output paths of one run (promoted over mesh.msh / mesh_cache.npz on success)."""
    return {"out_path": str(gdir / "mesh_new.msh"), "cache_path": str(gdir / "mesh_cache_new.npz")}
