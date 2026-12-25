"""Shared work queue of a data-generation run: many independent processes, one design at a time each.

Fixed slices (one shard = k designs per process) leave cores idle whenever the designs of a job do not take equally long.
Here every process takes the next free design of the manifest until none is left or its wall time is used up:

    <dir>/shard_<design>.h5      finished design (written under another name and renamed: it exists = it is complete)
    <dir>/claims/<design>/       the design is being worked on (atomic mkdir); ``info`` says where.  A thread touches the
                                 directory every minute, so a claim older than ``stale_s`` belongs to a dead process and is
                                 taken over (the finished solver runs in the work directory are reused).

Only needs a shared file system; processes may join and leave at any time and on any partition.
"""

from __future__ import annotations

import os
import shutil
import socket
import threading
import time
from pathlib import Path

__all__ = ["DesignQueue", "Claim"]


class Claim:
    def __init__(self, path: Path, beat_s: float):
        self.path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, args=(beat_s,), daemon=True)
        self._thread.start()

    def _beat(self, beat_s: float) -> None:
        while not self._stop.wait(beat_s):
            try:
                os.utime(self.path)
            except OSError:
                return

    def release(self) -> None:
        self._stop.set()
        shutil.rmtree(self.path, ignore_errors=True)


class DesignQueue:
    def __init__(self, root: str | Path, *, stale_s: float = 900.0, beat_s: float = 60.0):
        self.root = Path(root)
        self.claims = self.root / "claims"
        self.claims.mkdir(parents=True, exist_ok=True)
        self.stale_s, self.beat_s = float(stale_s), float(beat_s)

    def shard(self, design_id: str) -> Path:
        return self.root / f"shard_{design_id}.h5"

    def partial(self, design_id: str) -> Path:
        return self.root / f".part_{design_id}.h5"

    def done(self, design_id: str) -> bool:
        return self.shard(design_id).is_file()

    def _now(self) -> float:
        """Time of the file system (the clocks of the nodes may differ)."""
        probe = self.claims / f".clock_{socket.gethostname()}_{os.getpid()}"
        probe.touch()
        t = probe.stat().st_mtime
        probe.unlink(missing_ok=True)
        return t

    def claim(self, design_id: str) -> Claim | None:
        """The claim of a design, or None if it is finished or a live process works on it."""
        if self.done(design_id):
            return None
        p = self.claims / design_id
        try:
            p.mkdir()
        except FileExistsError:
            try:
                age = self._now() - p.stat().st_mtime
            except FileNotFoundError:
                return None                                         # released this instant: the next pass sees it
            if age < self.stale_s:
                return None
            grave = self.claims / f".stale_{design_id}_{socket.gethostname()}_{os.getpid()}"
            try:
                p.rename(grave)                                     # one taker wins
            except OSError:
                return None
            shutil.rmtree(grave, ignore_errors=True)
            try:
                p.mkdir()
            except FileExistsError:
                return None
        c = Claim(p, self.beat_s)
        if self.done(design_id):                                    # finished between the check and the mkdir
            c.release()
            return None
        (p / "info").write_text(f"{socket.gethostname()} job {os.environ.get('SLURM_JOB_ID', '-')} "
                                f"{os.environ.get('SLURM_JOB_PARTITION', '')} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        return c

    def commit(self, design_id: str) -> None:
        self.partial(design_id).replace(self.shard(design_id))
