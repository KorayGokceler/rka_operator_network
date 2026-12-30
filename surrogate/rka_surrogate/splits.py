"""Which design of the data files is in which split, and the leak check between splits."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import h5py
import numpy as np

from .data import _str, design_split, expand_shards

__all__ = ["split_table", "find_leaks", "check_splits"]


def split_table(shards: Any, val_fraction: float = 0.0) -> list[dict[str, Any]]:
    """One row per solved design of the files: file, id, split, family and parameters (None if not stored)."""
    rows = []
    for path in expand_shards(shards):
        with h5py.File(path, "r") as f:
            family = _str(f.attrs.get("family", ""))
            for did, g in f.get("designs", {}).items():
                if _str(g.attrs.get("status", "ok")) != "ok" or "vertices" not in g:
                    continue
                rows.append({"file": path, "id": did, "family": family,
                             "split": design_split(did, _str(g.attrs.get("split", "train")), val_fraction),
                             "params": np.asarray(g.attrs["params"], dtype=np.float64) if "params" in g.attrs else None})
    return rows


def find_leaks(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Designs that sit in two splits: equal parameters within one family; for designs without stored parameters the
    same id within one family.  (Equal ids with different parameters are different designs: ids restart per plan.)"""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        p = r["params"]
        key = (r["family"], "id", r["id"]) if p is None or not p.size else (r["family"], "p", tuple(float(f"{x:.9g}") for x in p))
        groups[key].append(r)
    return [{"family": key[0], "designs": [{"file": r["file"], "id": r["id"], "split": r["split"]} for r in g]}
            for key, g in groups.items() if len({r["split"] for r in g}) > 1]


def check_splits(shards: Any, val_fraction: float = 0.0) -> list[dict[str, Any]]:
    """The split table; ValueError if a design is in two splits (test errors would then not mean anything)."""
    rows = split_table(shards, val_fraction)
    leaks = find_leaks(rows)
    if leaks:
        text = "; ".join(" = ".join(f"{d['id']} ({d['split']})" for d in x["designs"]) for x in leaks[:5])
        raise ValueError(f"the same design is in two splits ({len(leaks)} case(s)): {text}")
    return rows
