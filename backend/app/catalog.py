"""Background catalogue of the dataset folders (e.g. the whole Google Drive mounted in Colab).

Walking a Drive FUSE mount and opening ~100 MB shard files is slow (directory listings and HDF5 header reads go over
the network), so the "Veri seti" page must not do it on every request. A Catalog walks its roots once in a background
thread, keeps

* every *.h5 file that is a dataset shard (``format = rka-surrogate`` with a ``designs`` group) together with the
  description of its designs (``datasets.Shards.describe``), and
* every trained surrogate run directory (config.json + *.ckpt) under the model roots,

and persists the descriptions in ``<data_dir>/dataset_catalog.json`` (or ``RKA_CATALOG_CACHE``; the Colab notebook
puts it on Drive) keyed by (path, size, mtime), so a restarted backend (a new Colab session) re-opens only new or
changed files. New files are opened in parallel worker processes (``RKA_SCAN_WORKERS``, default 8): on a Drive mount
every HDF5 header read is a network round trip, and h5py serialises all HDF5 calls of one process, so threads would
not overlap them. Other .h5 files (results of other tools) are
remembered as "not a shard" and hidden. ``refresh()`` starts a new scan; requests read the latest snapshot.
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

import h5py

from . import datasets as ds
from .storage import write_json_atomic

log = logging.getLogger("rka.catalog")

SKIP_DIRS = {"tb", "cache", "node_modules", "__pycache__", "work", "lightning_logs", "training_logs"}


def _key(st: os.stat_result) -> list[float]:
    return [int(st.st_size), round(float(st.st_mtime), 3)]


def _describe_file(path: str) -> Optional[dict[str, Any]]:
    """{designs: rows, pack: info | None} of a shard file, or None if it is not a dataset shard (opened once).

    pack: a one-file dataset (``datagen pack`` / ``datagen subset``): {sources, created, splits, subset: spec | None}."""
    with ds.Shards([path]) as sh:
        f = sh.files[0]
        if f.attrs.get("format") not in ("rka-surrogate", b"rka-surrogate") or "designs" not in f:
            return None
        pack = None
        if "pack_format_version" in f.attrs:
            def js(k, default):
                try:
                    return json.loads(ds._s(f.attrs.get(k, "")) or "null") or default
                except ValueError:
                    return default
            pack = {"sources": len(js("pack_sources", [])), "created": ds._s(f.attrs.get("pack_created", "")),
                    "splits": js("pack_splits", {}), "subset": js("subset_spec", None)}
        return {"designs": sh.describe(), "pack": pack}


class Catalog:
    def __init__(self, data_roots: Sequence[Path], model_roots: Sequence[Path], cache_file: Optional[Path],
                 max_depth: int = 4, model_depth: int = 5, workers: int = 1):
        self.data_roots = [Path(r) for r in data_roots]
        self.model_roots = [Path(r) for r in model_roots]
        self.cache_file = cache_file
        self.max_depth, self.model_depth = int(max_depth), int(model_depth)
        self.workers = max(1, int(workers))
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._again = False
        self.scanning = False
        self.scanned_at: Optional[float] = None
        self.scan_seconds: Optional[float] = None
        self.progress = {"dirs": 0, "files": 0, "opened": 0}
        self.files: list[dict[str, Any]] = []         # shard files (as datasets.list_shard_files rows + n_designs)
        self.designs: dict[str, list[dict[str, Any]]] = {}   # resolved path -> design rows
        self.models: list[dict[str, Any]] = []
        self.errors: list[dict[str, str]] = []
        self.n_other = 0
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    # ------------------------------------------------------------------------------------------------ persistence
    def _load_cache(self) -> dict[str, dict[str, Any]]:
        try:
            if self.cache_file and self.cache_file.is_file():
                d = json.loads(self.cache_file.read_text(encoding="utf-8"))
                return d.get("files", {}) if d.get("version") == 1 else {}
        except (OSError, ValueError):
            pass
        return {}

    def _save_cache(self) -> None:
        if not self.cache_file:
            return
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(self.cache_file, {"version": 1, "files": self._cache})
        except OSError as exc:  # a read-only data dir only costs a slower next start
            log.warning("katalog önbelleği yazılamadı: %s", exc)

    # ------------------------------------------------------------------------------------------------- scanning
    def refresh(self, wait: bool = False) -> None:
        """Start a scan (or queue one if a scan is running); ``wait`` blocks until it finished."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                self._again = True
                t = self._thread
            else:
                self.scanning = True
                t = self._thread = threading.Thread(target=self._run, name="dataset-catalog", daemon=True)
                t.start()
        if wait:
            t.join()
            while True:
                with self._lock:
                    t2 = self._thread
                if t2 is t or t2 is None or not t2.is_alive():
                    break
                t2.join()
                t = t2

    def ensure(self) -> None:
        """First use: scan once in the background."""
        if self.scanned_at is None and not self.scanning:
            self.refresh()

    def _run(self) -> None:
        while True:
            try:
                self._scan()
            except Exception as exc:  # noqa: BLE001 - never kill the backend for a bad folder
                log.exception("katalog taraması başarısız")
                self.errors = [{"path": "", "error": str(exc)}]
            with self._lock:
                if self._again:
                    self._again = False
                    continue
                self.scanning = False
                return

    def _walk(self, root: Path, depth: int):
        if not root.is_dir():
            return
        base = len(root.resolve().parts)
        for dirpath, dirnames, filenames in os.walk(root):
            self.progress["dirs"] += 1
            if len(Path(dirpath).resolve().parts) - base >= depth:
                dirnames[:] = []
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS)
            yield dirpath, dirnames, filenames

    def _pool(self) -> Optional[ProcessPoolExecutor]:
        """Worker processes for opening new shard files (None = open them in this thread)."""
        if self.workers <= 1:
            return None
        try:   # spawn: the backend runs threads, and a forked HDF5 library state is not safe to reuse
            return ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
        except (OSError, ValueError) as exc:
            log.warning("tarama işçileri başlatılamadı, sırayla okunacak: %s", exc)
            return None

    def _scan(self) -> None:
        t0 = time.time()
        self.progress = {"dirs": 0, "files": 0, "opened": 0}
        files, designs, errors, seen, n_other = [], {}, [], set(), 0
        pending: list[tuple[Future, str, Path, Path, os.stat_result, list[float]]] = []
        pool = self._pool()

        def publish() -> None:
            self.files, self.designs = sorted(files, key=lambda x: -x["modified"]), dict(designs)

        def add(rp: str, r: Path, p: Path, st: os.stat_result, c: dict[str, Any]) -> None:
            nonlocal n_other
            if not c["shard"]:
                n_other += 1
                return
            designs[rp] = c["designs"]
            files.append({"path": rp, "root": str(r), "name": str(p.relative_to(r)), "size_bytes": st.st_size,
                          "modified": st.st_mtime, "n_designs": len(c["designs"]), "pack": c.get("pack")})
            if len(files) % 10 == 0:          # publish progressively so the page fills while a large Drive is scanned
                publish()

        def opened(rp: str, r: Path, p: Path, st: os.stat_result, key: list[float], get) -> None:
            try:
                rows = get()
            except Exception as exc:  # noqa: BLE001 - unreadable / truncated / still uploading
                errors.append({"path": rp, "error": str(exc)[:300]})
                return
            c = self._cache[rp] = {"key": key, "shard": rows is not None, "designs": (rows or {}).get("designs", []),
                                   "pack": (rows or {}).get("pack")}
            add(rp, r, p, st, c)
            if self.progress["opened"] % 20 == 0:   # an interrupted Colab session keeps what it has read
                self._save_cache()

        def drain(block: bool) -> None:
            keep = []
            for item in pending:
                if block or item[0].done():
                    opened(*item[1:], item[0].result)
                else:
                    keep.append(item)
            pending[:] = keep

        try:
            for r in self.data_roots:
                for dirpath, _, filenames in self._walk(r, self.max_depth):
                    for fn in sorted(filenames):
                        if not fn.endswith(".h5") or fn.startswith("."):
                            continue
                        p = Path(dirpath) / fn
                        try:
                            rp = str(p.resolve())
                            if rp in seen:
                                continue
                            seen.add(rp)
                            st = p.stat()
                        except OSError:
                            continue
                        self.progress["files"] += 1
                        key = _key(st)
                        c = self._cache.get(rp)
                        if c and c.get("key") == key:
                            add(rp, r, p, st, c)
                            continue
                        self.progress["opened"] += 1
                        if pool is None:
                            opened(rp, r, p, st, key, lambda rp=rp: _describe_file(rp))
                        else:
                            pending.append((pool.submit(_describe_file, rp), rp, r, p, st, key))
                    if pending:
                        drain(False)
            drain(True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        publish()
        models, mseen = [], set()
        for r in self.model_roots:
            for dirpath, dirnames, filenames in self._walk(r, self.model_depth):
                if "config.json" in filenames and any(f.endswith(".ckpt") for f in filenames):
                    p = Path(dirpath)
                    rp = str(p.resolve())
                    if rp not in mseen:
                        mseen.add(rp)
                        models.append({"path": rp, "root": str(r), "name": str(p.relative_to(r)) or p.name})
                    dirnames[:] = [d for d in dirnames if d not in ("checkpoints",)]
        for rp in [k for k in self._cache if k not in seen]:      # forget deleted files
            self._cache.pop(rp, None)
        self.models = sorted(models, key=lambda x: x["name"])
        self.errors, self.n_other = errors, n_other
        self.scanned_at, self.scan_seconds = time.time(), time.time() - t0
        self._save_cache()
        log.info("katalog: %d shard, %d tasarım, %d model, %d başka .h5, %.1f s", len(files),
                 sum(len(v) for v in designs.values()), len(models), n_other, self.scan_seconds)

    # ------------------------------------------------------------------------------------------------ snapshots
    def status(self) -> dict[str, Any]:
        return {"scanning": self.scanning, "scanned_at": self.scanned_at, "scan_seconds": self.scan_seconds,
                "progress": dict(self.progress), "n_other_h5": self.n_other, "errors": self.errors[:20]}

    def rows_of(self, path: str) -> Optional[list[dict[str, Any]]]:
        c = self._cache.get(str(Path(path).resolve()))
        return list(c["designs"]) if c and c.get("shard") else None


_CATALOGS: dict[tuple, Catalog] = {}
_CLOCK = threading.Lock()


def get_catalog(settings) -> Catalog:
    key = (tuple(map(str, settings.dataset_dirs)), tuple(map(str, settings.model_dirs)), str(settings.data_dir))
    with _CLOCK:
        c = _CATALOGS.get(key)
        if c is None:
            cache = os.environ.get("RKA_CATALOG_CACHE") or str(Path(settings.data_dir) / "dataset_catalog.json")
            c = _CATALOGS[key] = Catalog(settings.dataset_dirs, settings.model_dirs, Path(cache),
                                         max_depth=int(os.environ.get("RKA_DATASET_SCAN_DEPTH", "4")),
                                         model_depth=int(os.environ.get("RKA_MODEL_SCAN_DEPTH", "5")),
                                         workers=int(os.environ.get("RKA_SCAN_WORKERS", "8")))
        return c
