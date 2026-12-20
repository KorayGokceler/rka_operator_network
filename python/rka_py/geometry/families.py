"""Morph families: which fixed-topology morph (and parameter set) belongs to a base geometry.

``aircraft``  Austin PRIME / the stand-in aircraft: :class:`rka_py.geometry.morph.AircraftMorph` (5 parameters).
``ship``      the procedural generic frigate: :class:`rka_py.geometry.ship.ShipMorph` (5 parameters).

The family is found from the profile's ``base_geometry`` (datagen) or from a shard's parameter names (demo).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .morph import PARAM_NAMES, PARAMS, AircraftMorph, ParamSpec
from .ship import SHIP_BASE_GEOMETRY, SHIP_PARAM_NAMES, SHIP_PARAMS, ShipMorph

__all__ = ["kind_of", "kind_of_params", "params_of", "make_morph", "morph_for_params"]


def kind_of(base_geometry: str | None) -> str:
    """``ship`` for the generic frigate family, else ``aircraft``."""
    return "ship" if (base_geometry or "").startswith(SHIP_BASE_GEOMETRY.rsplit("-v", 1)[0]) else "aircraft"


def kind_of_params(names: Sequence[str]) -> str | None:
    names = list(names)
    if names == list(PARAM_NAMES):
        return "aircraft"
    if names == list(SHIP_PARAM_NAMES):
        return "ship"
    return None


def params_of(base_geometry: str | None) -> tuple[ParamSpec, ...]:
    return SHIP_PARAMS if kind_of(base_geometry) == "ship" else PARAMS


def _make(kind: str, vertices: np.ndarray, triangles: np.ndarray) -> Any:
    return ShipMorph(vertices, triangles) if kind == "ship" else AircraftMorph(vertices, triangles)


def make_morph(base_geometry: str | None, vertices: np.ndarray, triangles: np.ndarray) -> Any:
    """Morph object of the base geometry's family."""
    return _make(kind_of(base_geometry), vertices, triangles)


def morph_for_params(names: Sequence[str], vertices: np.ndarray, triangles: np.ndarray) -> Any:
    """Morph object for a shard with these parameter names (KeyError if no family has them)."""
    kind = kind_of_params(names)
    if kind is None:
        raise KeyError(f"no morph family with the parameters {list(names)}")
    return _make(kind, vertices, triangles)
