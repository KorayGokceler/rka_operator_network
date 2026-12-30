"""Subprocess worker for mesh generation / inspection (isolates gmsh's global state).

Reads one JSON request from stdin and streams JSON lines on stdout:

  {"progress": {"stage": "import"|"heal"|"mesh"|"repair"|"stats", "message": "...", "fraction": 0.3,
                "attempt": 2|null, "n_attempts": 6|null}}      (zero or more)
  {...result...} | {"error": "..."}                              (exactly one, last)

Requests:
  {"op":"generate","shape":..,"params":{..},"mesh":{..},"out_path":..,"cache_path":..}
  {"op":"inspect","path":..,"scale":1.0,"cache_path":..}
  {"op":"cad","path":..,"edge_length_m":..,"scale":1.0,"heal":true,"time_budget_s":..,"out_path":..,
   "cache_path":..,"healed_path":..?}
      ("step" is an alias; STEP/IGES import with healing, result has "cad_report"; with "healed_path" the
       healed shape is cached there (BREP + .json) for "cad_remesh")
  {"op":"cad_remesh","healed_path":..,"edge_length_m":..,"scale":1.0,"out_path":..,"cache_path":..,
   "expect_closed":bool,"fallback_path":..,"healed_new_path":..,"heal":true,"time_budget_s":..}
      (mesh the cached healed shape again: no import, no healing ladder.  If the result is not closed
       although the previous one was ("expect_closed"), the full "cad" pipeline runs on "fallback_path"
       and refreshes the cache at "healed_new_path")

Gmsh / OpenCASCADE write chatter to C-level stdout, so the protocol uses a private duplicate of the
original stdout while fd 1 itself is redirected to stderr.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Any, Optional

import numpy as np


from .storage import jsonable as _jsonable  # noqa: E402

_proto: Any = None


def _emit(obj: dict[str, Any]) -> None:
    out = _proto or sys.stdout
    out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out.flush()


def progress(stage: str, message: str, fraction: float, attempt: Optional[int] = None,
             n_attempts: Optional[int] = None) -> None:
    _emit({"progress": {"stage": stage, "message": message, "fraction": round(float(fraction), 4),
                        "attempt": attempt, "n_attempts": n_attempts}})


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


def _cad_result(geo: Any, v: np.ndarray, t: np.ndarray, report: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    geo.write_msh(req["out_path"], v, t)
    t_write = time.monotonic() - t0
    progress("stats", "Ağ istatistikleri ve önbellek", 0.97)
    t0 = time.monotonic()
    res = _finish(v, t, req["cache_path"], {})
    tm = report.setdefault("timings", {})
    tm["stats"] = round(time.monotonic() - t0, 2)
    tm["write"] = round(t_write, 2)
    tm["total"] = round(float(tm.get("total", 0.0)) + t_write + tm["stats"], 2)
    report["seconds"] = tm["total"]
    res["cad_report"] = _jsonable(report)
    return res


def remesh_with_fallback(geo: Any, req: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Re-mesh the cached healed shape; when that is not closed although the previous mesh was
    (``expect_closed``) the cached tolerance does not suit the new size: run the whole ladder again from
    the original file (``fallback_path``) and refresh the cache (``healed_new_path``)."""
    edge, scale = float(req["edge_length_m"]), float(req.get("scale", 1.0))
    v, t, report = geo.remesh_cad(req["healed_path"], edge, scale, progress=progress)
    if not report["closed"] and req.get("expect_closed") and req.get("fallback_path"):
        progress("heal", "Önbellekteki model bu boyutta kapalı değil; onarım yeniden çalıştırılıyor", 0.05)
        v, t, report = geo.import_cad(
            req["fallback_path"], edge, scale, heal=bool(req.get("heal", True)),
            time_budget_s=req.get("time_budget_s"), progress=progress, healed_path=req.get("healed_new_path"))
        report["warnings"].insert(
            0, "Önbellekteki onarım bu ağ boyutunda kapalı yüzey vermedi; onarım yeniden çalıştırıldı")
    return v, t, report


def limit_memory() -> Optional[int]:
    """Caps the address space of this worker (a damaged or very large file then ends in an error here, not in a machine
    out of memory). Default: 3/4 of the RAM, at least 4 GB; RKA_GEOM_MEM_GB sets it, 0 turns it off. Returns the limit
    in bytes, or None where there is none (Windows has no such limit for a process)."""
    try:
        import resource
        gb = os.environ.get("RKA_GEOM_MEM_GB", "").strip()
        if gb:
            limit = int(float(gb) * 2**30)
        else:
            limit = max(4 * 2**30, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") * 3 // 4)
        if limit <= 0:
            return None
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        return limit
    except (ImportError, AttributeError, OSError, ValueError):
        return None


def main() -> int:
    global _proto
    # keep the protocol channel clean: C libraries (OpenCASCADE, Gmsh) print to fd 1
    _proto = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    req = json.loads(sys.stdin.read())
    limit = limit_memory()
    try:
        from rka_py import geometry as geo
        if req["op"] == "generate":
            mesh = req["mesh"]
            if mesh.get("edge_length_m"):
                edge = float(mesh["edge_length_m"])
            else:
                edge = float(geo.edge_length_for(float(mesh["frequency_hz"]),
                                                 float(mesh.get("elements_per_wavelength", 10.0))))
            progress("mesh", "Şekil ağlanıyor", 0.1)
            geo.generate(req["shape"], req["params"], edge, req["out_path"])
            v, t = geo.load_mesh(req["out_path"])
            progress("stats", "Ağ istatistikleri", 0.9)
            res = _finish(v, t, req["cache_path"], {"edge_length_m": edge})
        elif req["op"] in ("cad", "step"):  # "step" kept as an alias
            v, t, report = geo.import_cad(
                req["path"], float(req["edge_length_m"]), float(req.get("scale", 1.0)),
                heal=bool(req.get("heal", True)), time_budget_s=req.get("time_budget_s"),
                progress=progress, healed_path=req.get("healed_path"))
            res = _cad_result(geo, v, t, report, req)
        elif req["op"] == "cad_remesh":
            v, t, report = remesh_with_fallback(geo, req)
            res = _cad_result(geo, v, t, report, req)
        elif req["op"] == "inspect":
            progress("import", "Ağ dosyası okunuyor", 0.1)
            v, t = geo.load_mesh(req["path"], float(req.get("scale", 1.0)))
            progress("stats", "Ağ istatistikleri", 0.8)
            res = _finish(v, t, req["cache_path"], {})
        else:
            raise ValueError(f"bilinmeyen işlem: {req['op']}")
        _emit(res)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        text = f"{type(exc).__name__}: {exc}"
        # under the limit, running out also shows as a library that cannot be loaded ("failed to map segment")
        if limit and (isinstance(exc, MemoryError) or any(w in text for w in ("bad_alloc", "allocate", "failed to map"))):
            text = (f"bellek sınırı aşıldı ({limit / 2**30:.1f} GB): daha büyük bir ağ boyutu seçin ya da "
                    f"RKA_GEOM_MEM_GB ile sınırı yükseltin ({type(exc).__name__})")
        _emit({"error": text})
        return 1


if __name__ == "__main__":
    sys.exit(main())
