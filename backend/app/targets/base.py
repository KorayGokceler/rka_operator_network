"""The interface between the job managers (jobs.py, training.py) and the machine a job runs on.

The unit is the job folder: docs/contracts/solver_cli.md for a solve (job.json -> events, solver.log, result.h5),
backend/app/training.py for a training run (config.json, ui_job.json -> status.json, metrics.jsonl, last.ckpt).
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SOLVER_OUT = "solver.out"        # stdout of the solver (JSON Lines) while the job runs
SOLVER_LOG = "solver.log"        # stderr

Handle = dict[str, Any]          # JSON-able description of a started job, enough to find it again


class TargetError(Exception):
    """The target refused or failed; trying again does not help. The text is shown to the user."""


class TargetUnreachable(TargetError):
    """No connection (yet): the same call can be repeated."""

    maybe_started = False        # submit: the job may be running although no answer came back


@dataclass
class JobSpec:
    kind: str                    # "solve" | "train": the only things a target can be asked to run
    id: str
    dir: Path                    # the job folder on this machine
    threads: int = 1
    device: str = "cpu"          # train: cpu | gpu
    resume: Optional[str] = None  # train: checkpoint to continue from
    cancel: threading.Event = field(default_factory=threading.Event)       # set: give up a long submit


@dataclass
class JobState:
    running: bool
    exit_code: Optional[int] = None    # None: still running, or unknown (not our child process)
    message: Optional[str] = None      # why the job ended without an exit code, for the user


class Target(ABC):
    """One machine. Every method may block (disk, network): call it from a worker thread, not from the event loop."""

    id: str = ""
    kind: str = ""
    label: str = ""
    poll_s: float = 1.0          # how often the state of a running job is read
    detached: bool = False       # its solver jobs go on when the server is shut down
    repeatable: bool = False     # submit finds an already started job instead of starting it twice
    kinds: tuple[str, ...] = ("solve",)
    max_jobs: int = 1            # solver jobs at the same time
    threads: int = 0             # per solver job; 0: all cores of the target

    @abstractmethod
    def probe(self) -> dict[str, Any]:
        """Hardware: hostname, os, cpu_count, memory_*_bytes, disk_free_bytes, gpus."""

    @abstractmethod
    def submit(self, spec: JobSpec) -> Handle:
        """Start the job of ``spec.dir``; it must survive the end of this process."""

    @abstractmethod
    def attach(self, handle: Handle) -> bool:
        """After a server restart: can the job of ``handle`` be followed again from here (running or not)?"""

    @abstractmethod
    def poll(self, handle: Handle) -> JobState:
        """State of the job. The progress files of the local job folder are up to date afterwards."""

    @abstractmethod
    def stop(self, handle: Handle, force: bool = False) -> None:
        """Ask the job to end (SIGTERM); ``force`` kills it and its children."""

    def fetch(self, handle: Handle, cancel: Optional[threading.Event] = None) -> None:
        """Bring the results of a finished job into the local job folder."""

    def cleanup(self, handle: Handle) -> None:
        """Remove what the job left on the target; its results were fetched or are not wanted."""

    def close(self) -> None:
        """The server shuts down: give up calls that wait for the target."""
