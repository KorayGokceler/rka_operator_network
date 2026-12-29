"""Mesh worker of the UAV pages: a warm process that keeps Gmsh loaded and answers one request after the other.

Gmsh is not thread safe and wants the main thread of its process, so the backend never calls it itself.

stdin:   one JSON object per line
         {"op": "shape" | "check" | "mesh", "params": [...34], "base_geometry": .., "scale": .., "mesh_edge_m": .., "edge_m": ..}
stdout:  one JSON line {"ok": true, "nv": .., "nt": .., "seconds": ..} followed by f32 vertices (3 nv) and i32 triangles
         (3 nt), or {"ok": false, "error": "...", "kind": "problems" | "apart" | "mesh"}

shape    coarse mesh (edge_m) of the parts without their boolean union: fast, for looking at the shape only
check    do the parts form one body? (the union, on a coarse mesh; no arrays)
mesh     the real mesh of the data set: the same code and settings as the solver runs

Gmsh prints to C-level stdout, so the protocol uses a private duplicate of it while fd 1 points to stderr.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np


def answer(req: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    from rka_py.geometry.uav import UAV_WIDE_GEOMETRY, UavMesher, generic_uav
    op, scale = req["op"], float(req["scale"])
    mesher = UavMesher(float(req["mesh_edge_m"]), scale, clean=req["base_geometry"] == UAV_WIDE_GEOMETRY)
    params = np.asarray(req["params"], dtype=np.float64)
    spec = mesher.spec(params)
    if spec.problems():
        return {"ok": False, "kind": "problems", "error": "; ".join(spec.problems())}, b""
    try:
        if op == "mesh":
            v, t = mesher.mesh(params)
        else:
            v, t = generic_uav(float(req["edge_m"]) / scale, spec, union=op == "check")
            v = v * scale
    except Exception as exc:  # noqa: BLE001 - Gmsh raises plain Exception
        apart = "union gave" in str(exc)
        if op == "check" and not apart:             # only the union matters here: the coarse mesh itself is not used
            return {"ok": True, "nv": 0, "nt": 0}, b""
        return {"ok": False, "kind": "apart" if apart else "mesh", "error": str(exc)[:300]}, b""
    if op == "check":
        return {"ok": True, "nv": 0, "nt": 0}, b""
    v, t = np.ascontiguousarray(v, dtype="<f4"), np.ascontiguousarray(t, dtype="<i4")
    return {"ok": True, "nv": int(v.shape[0]), "nt": int(t.shape[0])}, v.tobytes() + t.tobytes()


def main() -> None:
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        import gmsh  # noqa: F401 - warm start
        import rka_py.geometry.cad  # noqa: F401
        import rka_py.geometry.uav  # noqa: F401
    except ImportError as exc:
        out.write(json.dumps({"ok": False, "kind": "import", "error": str(exc)}).encode() + b"\n")
        out.flush()
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        t0 = time.perf_counter()
        try:
            head, body = answer(json.loads(line))
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the worker
            head, body = {"ok": False, "kind": "mesh", "error": f"{type(exc).__name__}: {exc}"[:300]}, b""
        head["seconds"] = round(time.perf_counter() - t0, 3)
        out.write(json.dumps(head).encode() + b"\n" + body)
        out.flush()


if __name__ == "__main__":
    main()
