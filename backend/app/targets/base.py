"""The interface between the job managers (jobs.py, training.py) and the machine a job runs on.

The unit is the job folder: docs/contracts/solver_cli.md for a solve (job.json -> events, solver.log, result.h5),
backend/app/training.py for a training run (config.json, ui_job.json -> status.json, metrics.jsonl, last.ckpt).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SOLVER_OUT = "solver.out"        # stdout of the solver (JSON Lines) while the job runs
SOLVER_LOG = "solver.log"        # stderr

Handle = dict[str, Any]          # JSON-able description of a started job, enough to find it again


@dataclass
class JobSpec:
    kind: str                    # "solve" | "train": the only things a target can be asked to run
    id: str
    dir: Path                    # the job folder on this machine
    threads: int = 1
    device: str = "cpu"          # train: cpu | gpu
    resume: Optional[str] = None  # train: checkpoint to continue from


@dataclass
class JobState:
    running: bool
    exit_code: Optional[int] = None    # None: still running, or unknown (not our child process)


class Target(ABC):
    """One machine. Every method may block (disk, network): call it from a worker thread, not from the event loop."""

    id: str = ""
    kind: str = ""
    label: str = ""
    poll_s: float = 1.0          # how often the state of a running job is read
    detached: bool = False       # its solver jobs go on when the server is shut down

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

    def fetch(self, handle: Handle) -> None:
        """Bring the results of a finished job into the local job folder."""
