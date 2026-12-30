"""Where a surrogate may be asked: trained frequency band, parameter box, distance to the training designs.

Every model prediction states its ``domain``::

    {"status": "inside" | "edge" | "outside", "reasons": [{"code": ..., values}], "frequency_hz": [lo, hi],
     "distance": float | None, "ensemble_spread_db": None, "accuracy": {...} | None}

``outside`` (beyond the parameter box, or more than EDGE_BAND beyond the trained band) is refused unless the request
says ``allow_extrapolation``. ``edge`` (just beyond the band, or farther from every training design than those are
from each other) is computed and marked. Limits come from the model card of the run (MODEL_CARD.json,
``rka_surrogate.card``) when there is one, else from the data set of the family. ``accuracy`` is the measured test
error of the card; None means "not measured" and is shown as such. Being inside says nothing about the error.
No ensemble spread is computed yet (one checkpoint is run).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .storage import read_json

CARD_FILE = "MODEL_CARD.json"
EDGE_BAND = 0.05          # this share beyond the trained frequency band: "edge", farther: "outside"
FREQ_RTOL = 1e-3          # designs of a data set have slightly shifted frequencies of their own
FAR = 1.25                # distance to the nearest training design, in the designs' own spacing


def model_card(run: Optional[str]) -> Optional[dict[str, Any]]:
    """The card next to a run (or one folder up, where the card of several seeds of one configuration lies)."""
    if not run:
        return None
    for folder in (Path(run), Path(run).parent):
        card = read_json(folder / CARD_FILE)
        if isinstance(card, dict):
            return card
    return None


def accuracy(card: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The test errors of a card: {"split", "rms_db", "sector_db", "n_designs"}; None if none was measured."""
    test = ((card or {}).get("metrics") or {}).get("test")
    if not isinstance(test, Mapping) or not isinstance(test.get("rms_db"), (int, float)):
        return None
    return {"split": "test", **{k: test.get(k) for k in ("rms_db", "sector_db", "n_designs")}}


def _band(fam: Any, card: Optional[Mapping[str, Any]]) -> tuple[float, float]:
    f = ((card or {}).get("domain") or {}).get("frequency_hz")
    if isinstance(f, list) and f and all(isinstance(x, (int, float)) for x in f):
        return float(min(f)), float(max(f))
    return float(np.min(fam.meta.freqs)), float(np.max(fam.meta.freqs))


def _box(fam: Any, card: Optional[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    box = {n: (float(a), float(b)) for n, a, b in zip(fam.meta.param_names, fam.meta.lo, fam.meta.hi)}
    for n, v in (((card or {}).get("domain") or {}).get("parameters") or {}).items():
        if n in box and isinstance(v, list) and len(v) == 2:
            box[n] = (float(v[0]), float(v[1]))
    return box


def _distance(fam: Any, vec: np.ndarray) -> Optional[float]:
    from .optimize import Coverage                      # optimize imports this package's demo modules
    cov = getattr(fam, "_coverage", None)
    if cov is None:
        cov = fam._coverage = Coverage(fam)
    return cov(vec)


def domain(fam: Any, params: Mapping[str, float], freq_hz: float, run: Optional[str],
           vec: Optional[np.ndarray] = None) -> dict[str, Any]:
    """``params``: what was asked for (before any clamping); ``vec``: the full parameter vector that is computed."""
    card = model_card(run)
    reasons: list[dict[str, Any]] = []
    status = "inside"
    lo, hi = _band(fam, card)
    f = float(freq_hz)
    if f < lo * (1 - FREQ_RTOL) or f > hi * (1 + FREQ_RTOL):
        status = "outside" if f < lo * (1 - EDGE_BAND) or f > hi * (1 + EDGE_BAND) else "edge"
        reasons.append({"code": "frequency", "value": f, "lo": lo, "hi": hi})
    box = _box(fam, card)
    asked = dict(zip(fam.meta.param_names, np.asarray(vec, float))) if vec is not None else {}
    asked.update({k: float(v) for k, v in params.items() if k in box})
    for name, x in asked.items():
        a, b = box[name]
        tol = 1e-6 * max(abs(b - a), 1e-12)
        if x < a - tol or x > b + tol:
            status = "outside"
            reasons.append({"code": "parameter", "name": name, "value": float(x), "lo": a, "hi": b})
    dist = None if vec is None else _distance(fam, np.asarray(vec, float))
    if dist is not None and dist > FAR:
        status = "edge" if status == "inside" else status
        reasons.append({"code": "far_from_training", "distance": round(dist, 3), "limit": FAR})
    return {"status": status, "reasons": reasons, "frequency_hz": [lo, hi],
            "distance": None if dist is None else round(dist, 3), "ensemble_spread_db": None, "accuracy": accuracy(card)}


def refusal(dom: Mapping[str, Any]) -> str:
    """The message for an "outside" request that did not allow extrapolation."""
    parts = []
    for r in dom["reasons"]:
        if r["code"] == "frequency":
            parts.append(f"frekans {r['value'] / 1e9:g} GHz (eğitim {r['lo'] / 1e9:g}–{r['hi'] / 1e9:g} GHz)")
        elif r["code"] == "parameter":
            parts.append(f"{r['name']} = {r['value']:g} (eğitim {r['lo']:g} … {r['hi']:g})")
    return "Modelin eğitildiği aralığın dışında: " + "; ".join(parts)
