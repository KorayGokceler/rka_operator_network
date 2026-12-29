"""Compute targets: where a solve or a training run is executed (design note: docs/HESAP_HEDEFLERI.md)."""
from __future__ import annotations

from .base import SOLVER_LOG, SOLVER_OUT, Handle, JobSpec, JobState, Target
from .local import LocalTarget

__all__ = ["SOLVER_LOG", "SOLVER_OUT", "Handle", "JobSpec", "JobState", "LocalTarget", "Target"]
