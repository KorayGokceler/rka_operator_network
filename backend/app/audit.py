"""A local record of what was done on the server: one JSON object per line in ``<data>/audit/audit.jsonl``.

Recorded: server start, refused access, the first use of the access key per address, uploads, changes, deletions,
exports, the start and stop of solver jobs and training runs, files sent to a remote compute target and loaded models.
Each line has the time (UTC), the event and, where they apply, the address, how the caller was let in (key, cookie,
link, local), the object and the HTTP status. The key and file contents are never written.

It is a plain file of this computer, not a tamper-proof log: whoever can write the data folder can change it. A key is
shared by its users, so a line names an address, not a person. A write error never stops the application.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from starlette.types import ASGIApp, Receive, Scope, Send

log = logging.getLogger("rka")
MAX_BYTES = 5_000_000            # per file; audit.jsonl.1 ... .KEEP are the earlier ones
KEEP = 5
REFUSED_PER_MINUTE = 20          # per address: a scanner must not push the other lines out of the files
MAX_ADDRESSES = 4096


class AuditLog:
    def __init__(self, folder: Path, max_bytes: int = MAX_BYTES, keep: int = KEEP, secret: str = "") -> None:
        self.path = Path(folder) / "audit.jsonl"
        self.max_bytes, self.keep, self.secret = max_bytes, keep, secret
        self._lock = threading.Lock()
        self._seen: set[str] = set()                              # addresses that have used the key
        self._refused: dict[str, tuple[float, int]] = {}          # address -> (start of the minute, count)
        self._failed = False

    def write(self, event: str, **fields: Any) -> None:
        try:
            now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            entry = {"time": now, "event": event}
            entry.update((k, v[:200] if isinstance(v, str) else v) for k, v in fields.items() if v not in (None, ""))
            line = json.dumps(entry, ensure_ascii=True, default=str)          # escapes line breaks and controls
            if self.secret:
                line = line.replace(self.secret, "***")
            data = (line + "\n").encode("ascii")
            with self._lock:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self._rotate(len(data))
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
        except Exception as exc:  # noqa: BLE001 - the record must not stop the application
            if not self._failed:
                self._failed = True
                log.warning("denetim kaydı yazılamadı (%s): %s", self.path, exc)

    def _rotate(self, add: int) -> None:
        try:
            if self.path.stat().st_size + add <= self.max_bytes:
                return
            for i in range(self.keep - 1, 0, -1):
                old = self.path.with_name(f"{self.path.name}.{i}")
                if old.exists():
                    os.replace(old, self.path.with_name(f"{self.path.name}.{i + 1}"))
            os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        except FileNotFoundError:
            pass

    def refused(self, addr: str, **fields: Any) -> None:
        now = time.monotonic()
        if len(self._refused) > MAX_ADDRESSES:
            self._refused.clear()
        since, n = self._refused.get(addr, (now, 0))
        if now - since > 60:
            since, n = now, 0
        self._refused[addr] = (since, n + 1)
        if n < REFUSED_PER_MINUTE:
            self.write("access_refused", addr=addr, **fields)
        elif n == REFUSED_PER_MINUTE:
            self.write("access_refused", addr=addr, note="further refusals of this minute are not recorded")

    def key_used(self, addr: str, auth: str) -> None:
        if addr in self._seen:
            return
        if len(self._seen) > MAX_ADDRESSES:
            self._seen.clear()
        self._seen.add(addr)
        self.write("key_first_use", addr=addr, auth=auth)


# --- events of lower layers: logging.getLogger("rka.audit").info(event, extra={"audit": {...}}) ----------------------
_current: Optional[AuditLog] = None


class _Forward(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if _current is not None:
            _current.write(record.getMessage(), **getattr(record, "audit", {}))


def open_audit(data_dir: Path, secret: str = "") -> AuditLog:
    global _current
    _current = AuditLog(Path(data_dir) / "audit", secret=secret)
    logger = logging.getLogger("rka.audit")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(isinstance(h, _Forward) for h in logger.handlers):
        logger.addHandler(_Forward())
    return _current


# --- requests -------------------------------------------------------------------------------------------------------
_ID = r"(?P<id>[^/]+)"
ROUTES: tuple[tuple[str, re.Pattern[str], str], ...] = tuple((m, re.compile(p + r"/?\Z"), e) for m, p, e in (
    ("POST", r"/api/geometries/upload", "upload"),
    ("POST", r"/api/geometries/generate", "geometry_create"),
    ("POST", rf"/api/geometries/{_ID}/remesh", "geometry_remesh"),
    ("DELETE", rf"/api/geometries/{_ID}", "delete_geometry"),
    ("POST", r"/api/jobs", "job_start"),
    ("DELETE", rf"/api/jobs/{_ID}", "job_stop_or_delete"),
    ("POST", r"/api/training/runs", "training_start"),
    ("POST", rf"/api/training/runs/{_ID}/resume", "training_start"),
    ("POST", r"/api/training/resume_interrupted", "training_start"),
    ("POST", rf"/api/training/runs/{_ID}/stop", "training_stop"),
    ("POST", r"/api/training/autotune", "autotune_start"),
    ("DELETE", rf"/api/training/autotune/{_ID}", "autotune_stop"),
    ("POST", r"/api/optimize/runs", "optimization_start"),
    ("POST", rf"/api/optimize/runs/{_ID}/stop", "optimization_stop"),
    ("POST", rf"/api/optimize/runs/{_ID}/verify", "job_start"),
    ("DELETE", rf"/api/optimize/runs/{_ID}", "delete_optimization"),
    ("POST", r"/api/demo/benchmark", "job_start"),
    ("POST", r"/api/demo/uav/compute", "job_start"),
    ("POST", rf"/api/demo/uav/jobs/{_ID}/cancel", "job_stop"),
    ("POST", r"/api/datasets/import", "dataset_import"),
    ("POST", r"/api/library/folders", "folder_add"),
    ("POST", r"/api/library/folders/remove", "folder_remove"),
    ("POST", r"/api/library/drive/client", "drive_client"),
    ("POST", r"/api/library/drive/connect", "drive_connect"),
    ("POST", r"/api/exports/png", "export"),
    ("GET", rf"/api/jobs/{_ID}/results/download", "export"),
    ("DELETE", r"/api/.+", "delete"),
))


class AuditActions:
    """Writes a line for the requests of ``ROUTES``, with the status of the answer and the object it names."""

    def __init__(self, app: ASGIApp, audit: AuditLog) -> None:
        self.app, self.audit = app, audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope.get("path", ""), scope.get("method", "GET")
        for m, pattern, event in ROUTES:
            found = pattern.match(path) if m == method else None
            if found:
                break
        else:
            return await self.app(scope, receive, send)
        status, body, is_json = 500, bytearray(), False

        async def look(msg: dict) -> None:
            nonlocal status, is_json
            if msg["type"] == "http.response.start":
                status = msg["status"]
                is_json = any(k.lower() == b"content-type" and v.startswith(b"application/json")
                              for k, v in msg.get("headers", []))
            elif msg["type"] == "http.response.body" and is_json and len(body) <= 1_000_000:
                body.extend(msg.get("body", b""))
            await send(msg)

        try:
            await self.app(scope, receive, look)
        finally:
            try:
                answer = json.loads(bytes(body)) if body else {}
            except ValueError:
                answer = {}
            answer = answer if isinstance(answer, dict) else {}
            if event == "job_stop_or_delete":
                event = "delete_job" if answer.get("deleted") else "job_stop"
            client = scope.get("client")
            self.audit.write(event, addr=client[0] if client else None, auth=scope.get("rka.auth"),
                             object=found.groupdict().get("id") or answer.get("id"), result=status,
                             name=answer.get("name") if event == "upload" else None,
                             target=answer.get("target") if event == "job_start" else None)
