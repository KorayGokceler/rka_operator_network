"""Angle-spec helpers shared by the backend, the mock solver and tests.

An angle spec (docs/contracts/solver_cli.md) is a number, a list of numbers or a
dict ``{start, stop, step}`` (inclusive stop, tolerant to floating point error).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

MAX_ANGLES = 1_000_000


def expand_angles(spec: Any) -> np.ndarray:
    """Expand an angle spec into a 1-D float64 array (degrees)."""
    if isinstance(spec, Mapping):
        start = float(spec["start"])
        stop = float(spec.get("stop", start))
        step = float(spec.get("step", 1.0))
        if step == 0.0:
            if start != stop:
                raise ValueError("step sıfır olamaz")
            return np.array([start], dtype=np.float64)
        if (stop - start) * step < 0 and start != stop:
            raise ValueError("step işareti start/stop yönüyle uyumsuz")
        n = int(math.floor((stop - start) / step + 1e-9)) + 1
        if n < 1:
            raise ValueError("açı aralığı boş")
        if n > MAX_ANGLES:
            raise ValueError("açı sayısı çok büyük")
        return start + step * np.arange(n, dtype=np.float64)
    if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
        return np.array([float(spec)], dtype=np.float64)
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        arr = np.asarray([float(x) for x in spec], dtype=np.float64)
        if arr.size == 0:
            raise ValueError("açı listesi boş")
        return arr
    raise ValueError(f"geçersiz açı tanımı: {spec!r}")


def incidence_grid(theta_spec: Any, phi_spec: Any) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian product theta x phi with theta varying fastest
    (``i_angle = i_phi * n_theta + i_theta``). Returns flattened (theta, phi)."""
    th = expand_angles(theta_spec)
    ph = expand_angles(phi_spec)
    theta = np.tile(th, ph.size)
    phi = np.repeat(ph, th.size)
    return theta, phi
