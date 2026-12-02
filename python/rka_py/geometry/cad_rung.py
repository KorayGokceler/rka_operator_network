"""Child-process entry point for one healing-ladder rung (see ``cad._run_wave``).

    python -m rka_py.geometry.cad_rung spec.json result.json

A separate interpreter (rather than ``multiprocessing``) is used so that the importing program's
``__main__`` is never re-executed and nothing needs to be picklable.  Gmsh / OpenCASCADE are not
fork-safe either.  The mesh arrays go to ``result.npz`` next to ``result.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _plain(o):  # numpy -> JSON
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(type(o).__name__)


def main(argv: list[str]) -> int:
    from rka_py.geometry import cad

    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    res = cad._run_rung(spec)
    out = Path(argv[2])
    arrays = {}
    if res.get("ok"):
        arrays = {"v": res.pop("v"), "t": res.pop("t")}
        res["rank"] = list(res["rank"])
    if arrays:
        np.savez(out.with_suffix(".npz"), **arrays)
    out.write_text(json.dumps(res, default=_plain), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
