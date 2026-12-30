"""Feature Selective Validation (FSV) of two curves on one grid.

The formulation follows A. P. Duffy, A. J. M. Martin, A. Orlandi, G. Antonini, T. M. Benson and M. S. Woolfson,
"Feature selective validation (FSV) for validation of computational electromagnetics (CEM)", IEEE Trans. EMC 48 (2006).
It has **not yet been checked against the text of IEEE 1597.1**, nor against a reference implementation; do not quote
its ratings as conforming to that standard.

ADM compares the amplitude (the slow trend), FDM the features (lobes and nulls), GDM combines both. FSV is forgiving
towards a constant offset in dB, so never use it alone: the validation cases also limit the RMS and largest dB error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FsvResult", "fsv", "rating", "MIN_POINTS"]

MIN_POINTS = 32
# upper limits of the categories of the publication
_RATINGS = ((0.1, "excellent"), (0.2, "very good"), (0.4, "good"), (0.8, "fair"), (1.6, "poor"))


@dataclass
class FsvResult:
    adm: float
    fdm: float
    gdm: float
    adm_points: np.ndarray
    fdm_points: np.ndarray
    gdm_points: np.ndarray

    @property
    def rating(self) -> str:
        return rating(self.gdm)


def rating(value: float) -> str:
    return next((name for limit, name in _RATINGS if value <= limit), "very poor")


def fsv(a, b, x=None) -> FsvResult:
    """Compare the curves ``a`` and ``b`` sampled at the same abscissae ``x`` (resampled evenly if given)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("fsv needs two curves of equal length")
    n = a.size
    if n < MIN_POINTS:
        raise ValueError(f"fsv needs at least {MIN_POINTS} points, got {n}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("fsv: the curves must be finite")
    if x is not None:
        x = np.asarray(x, dtype=np.float64)
        if x.shape != a.shape or np.any(np.diff(x) <= 0):
            raise ValueError("fsv: x must increase and match the curves")
        even = np.linspace(x[0], x[-1], n)
        a, b = np.interp(even, x, a), np.interp(even, x, b)

    fa, fb = np.fft.rfft(a), np.fft.rfft(b)
    m = np.arange(fa.size)
    dc = (m <= 4).astype(float)

    def break_point(spectrum: np.ndarray) -> int:      # 40 % of the content above the DC region
        s = np.cumsum(np.abs(spectrum[5:]))
        return 5 + int(np.searchsorted(s, 0.4 * s[-1]))

    bp = min(break_point(fa), break_point(fb)) + 5
    low = np.clip((bp + 3 - m) / 6.0, 0, 1) * (1 - dc)        # linear transition of 7 points around the break point
    high = (1 - dc) - low

    def part(spectrum: np.ndarray, window: np.ndarray) -> np.ndarray:
        return np.fft.irfft(spectrum * window, n)

    dc1, dc2 = part(fa, dc), part(fb, dc)
    lo1, lo2 = part(fa, low), part(fb, low)
    hi1, hi2 = part(fa, high), part(fb, high)
    tiny = np.finfo(float).tiny
    amplitude = (np.abs(lo1) - np.abs(lo2)) / max(np.mean(np.abs(lo1) + np.abs(lo2)), tiny)
    offset = (np.abs(dc1) - np.abs(dc2)) / max(np.mean(np.abs(dc1) + np.abs(dc2)), tiny)
    adm = np.abs(amplitude) + np.abs(offset) * np.exp(np.abs(offset))

    def term(p: np.ndarray, q: np.ndarray, weight: float) -> np.ndarray:
        return (np.abs(p) - np.abs(q)) / max(weight * np.mean(np.abs(p) + np.abs(q)), tiny)

    d = np.gradient
    fdm = 2.0 * np.abs(term(d(lo1), d(lo2), 2.0) + term(d(hi1), d(hi2), 6.0) + term(d(d(hi1)), d(d(hi2)), 7.2))
    gdm = np.sqrt(adm ** 2 + fdm ** 2)
    return FsvResult(float(adm.mean()), float(fdm.mean()), float(gdm.mean()), adm, fdm, gdm)
