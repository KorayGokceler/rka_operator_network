"""Compute targets: where a solve or a training run is executed (design note: docs/HESAP_HEDEFLERI.md)."""
from __future__ import annotations

from .base import Handle, JobSpec, JobState, Target
from .local import LocalTarget

__all__ = ["Handle", "JobSpec", "JobState", "LocalTarget", "Target"]
