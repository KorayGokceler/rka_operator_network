"""Subprocess worker for mesh generation / inspection (isolates gmsh's global state).

Reads one JSON request from stdin, writes one JSON object to stdout.

  {"op":"generate","shape":..,"params":{..},"mesh":{..},"out_path":..,"cache_path":..}
  {"op":"inspect","path":..,"scale":1.0,"cache_path":..}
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
        elif req["op"] == "step":
            import gmsh

            gmsh.initialize([], readConfigFiles=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.option.setString("Geometry.OCCTargetUnit", "M")
                gmsh.model.occ.importShapes(req["path"], highestDimOnly=False)
                gmsh.model.occ.synchronize()
                faces = [tag for _, tag in gmsh.model.getEntities(2)]
                if not faces:
                    raise ValueError("STEP dosyasında ağ oluşturulabilecek yüzey yok")
                gmsh.model.addPhysicalGroup(2, faces)
                gmsh.option.setNumber("Mesh.MeshSizeMax", req["edge_length_m"])
                gmsh.model.mesh.generate(2)
                gmsh.write(req["out_path"])
            finally:
                gmsh.finalize()
            v, t = geo.load_mesh(req["out_path"])
            t = geo.orient_outward(v, t)
            geo.write_msh(req["out_path"], v, t)
            res = _finish(v, t, req["cache_path"], {})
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
