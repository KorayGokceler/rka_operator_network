"""The targets of this server: "local" and the entries of the targets file.

The file is RKA_TARGETS_FILE, else <data dir>/targets.json; it is written by the person who runs the server and only
read here (again when it changes). There is no API that creates or edits a target.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .base import Target, TargetError, TargetUnreachable
from .local import LocalTarget
from .ssh import ID_RE, SshTarget

log = logging.getLogger("rka.targets")

TYPES = {"ssh": SshTarget}
MAX_TARGETS = 32
PROBE_TTL_S = 60.0


class TargetRegistry:
    def __init__(self, settings: Any):
        env = os.environ.get("RKA_TARGETS_FILE", "").strip()
        self.path = Path(env).expanduser() if env else Path(settings.data_dir) / "targets.json"
        self.local = LocalTarget(settings)
        self._lock = threading.Lock()
        self._sig: Any = None
        self._raw: dict[str, Any] = {}                    # id -> definition the object below was made from
        self._targets: dict[str, Target] = {}
        self.errors: list[dict[str, Any]] = []            # entries that cannot be used: {"id", "message"}
        self._probes: dict[Target, dict[str, Any]] = {}    # last state of each target
        self._probing: dict[Target, threading.Thread] = {}

    def _load(self) -> None:
        try:
            st = self.path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig == self._sig:
            return
        self._sig = sig
        items: Any = []
        self.errors = []
        if sig is not None:
            try:
                items = json.loads(self.path.read_text(encoding="utf-8"))["targets"]
                if not isinstance(items, list) or len(items) > MAX_TARGETS:
                    raise ValueError(f"'targets' en çok {MAX_TARGETS} öğeli bir liste olmalı")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.error("hedef dosyası okunamadı (%s): %s", self.path, exc)
                self.errors.append({"id": None, "message": "Hedef dosyası okunamadı"})
                items = []
        raw, targets = {}, {}
        for i, item in enumerate(items):
            tid = item.get("id") if isinstance(item, dict) else None
            tid = tid if isinstance(tid, str) and ID_RE.match(tid) else None
            try:
                if tid is None:
                    raise ValueError("'id' geçersiz")
                if tid == self.local.id or tid in targets:
                    raise ValueError("aynı id iki kez tanımlı")
                if item.get("type") not in TYPES:
                    raise ValueError("'type' ssh olmalı")
                # an unchanged entry keeps its object
                targets[tid] = self._targets[tid] if self._raw.get(tid) == item else TYPES[item["type"]](item)
                raw[tid] = item
            except ValueError as exc:
                log.error("hedef dosyası, %d. öğe (%s): %s", i + 1, tid, exc)
                self.errors.append({"id": tid, "message": f"Hedef tanımı geçersiz: {exc}"})
        self._raw, self._targets = raw, targets

    def all(self) -> list[Target]:
        with self._lock:
            self._load()
            return [self.local, *self._targets.values()]

    def get(self, target_id: Optional[str]) -> Optional[Target]:
        """The target with this id (None -> local), or None when there is no such target."""
        return next((t for t in self.all() if t.id == (target_id or self.local.id)), None)

    # ---------------------------------------------------------------------------------------------- state
    def _probe(self, target: Target) -> None:
        hw, state, message = None, "ready", None
        try:
            hw = target.probe()
            if hw.get("solver") is False:
                state, message = "error", "Çözücü hedefte bulunamadı"
        except TargetUnreachable as exc:
            state, message = "unreachable", str(exc)
        except TargetError as exc:
            state, message = "error", str(exc)
        except Exception:  # noqa: BLE001 - shown as a state, never as a failed page
            log.exception("hedef %s sorgulanamadı", target.id)
            state, message = "error", "Hedef sorgulanamadı"
        with self._lock:
            self._probes[target] = {"state": state, "message": message, "checked_at": time.time(),
                                    "hardware": {k: v for k, v in hw.items() if k not in ("hostname", "solver")}
                                    if hw else None}
            self._probing.pop(target, None)

    def status(self, wait_s: float = 1.0) -> list[dict[str, Any]]:
        """Every target with its last known state. Old states are renewed in the background; only targets without any
        state yet are waited for, all together at most ``wait_s``."""
        targets = self.all()
        now, new = time.time(), []
        with self._lock:
            self._probes = {t: p for t, p in self._probes.items() if t in targets}
            for t in targets:
                p = self._probes.get(t)
                if (p is None or now - p["checked_at"] > PROBE_TTL_S) and t not in self._probing:
                    self._probing[t] = threading.Thread(target=self._probe, args=(t,), name=f"probe-{t.id}", daemon=True)
                    self._probing[t].start()
                if p is None:
                    new.append(self._probing[t])
        t_end = time.monotonic() + wait_s
        for th in new:
            th.join(max(0.0, t_end - time.monotonic()))
        with self._lock:
            none = {"state": "checking", "message": None, "checked_at": None, "hardware": None}
            return [{"id": t.id, "kind": t.kind, "label": t.label, "kinds": list(t.kinds), "max_jobs": t.max_jobs,
                     **self._probes.get(t, none)} for t in targets]
