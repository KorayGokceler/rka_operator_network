"""Subprocess worker for mesh generation / inspection (isolates gmsh's global state).

Reads one JSON request from stdin, writes one JSON object to stdout.

  {"op":"generate","shape":..,"params":{..},"mesh":{..},"out_path":..,"cache_path":..}
  {"op":"inspect","path":..,"scale":1.0,"cache_path":..}
  {"op":"cad","path":..,"edge_length_m":..,"scale":1.0,"heal":true,"time_budget_s":..,"out_path":..,"cache_path":..}
      ("step" is an alias; STEP/IGES import with healing, result has "cad_report")
"""
from __future__ import annotations

import json
import sys
import traceback
from typing import Any

import numpy as np


from .storage import jsonable as _jsonable  # noqa: E402


def _finish(vertices: np.ndarray, triangles: np.ndarray, cache_path: str, extra: dict[str, Any]) -> dict[str, Any]:
    from rka_py.geometry import mesh_stats
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int32)
    if triangles.shape[0] == 0:
        raise ValueError("Ağda hiç üçgen yok")
    stats = mesh_stats(vertices, triangles)
    np.savez(cache_path, vertices=vertices, triangles=triangles)
    out = {"stats": _jsonable(stats)}
    out.update(extra)
    return out


def main() -> int:
    req = json.loads(sys.stdin.read())
    try:
        from rka_py import geometry as geo
        if req["op"] == "generate":
            mesh = req["mesh"]
            if mesh.get("edge_length_m"):
                edge = float(mesh["edge_length_m"])
            else:
                edge = float(geo.edge_length_for(float(mesh["frequency_hz"]),
                                                 float(mesh.get("elements_per_wavelength", 10.0))))
            geo.generate(req["shape"], req["params"], edge, req["out_path"])
            v, t = geo.load_mesh(req["out_path"])
            res = _finish(v, t, req["cache_path"], {"edge_length_m": edge})
        elif req["op"] in ("cad", "step"):  # "step" kept as an alias
            v, t, report = geo.import_cad(
                req["path"], float(req["edge_length_m"]), float(req.get("scale", 1.0)),
                heal=bool(req.get("heal", True)), time_budget_s=req.get("time_budget_s"))
            geo.write_msh(req["out_path"], v, t)
            res = _finish(v, t, req["cache_path"], {"cad_report": _jsonable(report)})
        elif req["op"] == "inspect":
            v, t = geo.load_mesh(req["path"], float(req.get("scale", 1.0)))
            res = _finish(v, t, req["cache_path"], {})
        else:
            raise ValueError(f"bilinmeyen işlem: {req['op']}")
        print(json.dumps(res))
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
