"""The fixed base mesh of a family: Austin PRIME (closed duct) -> healed, meshed, hole-closed, edge-limited;
or the procedural generic frigate (:mod:`rka_py.geometry.ship`, profile ``base_geometry`` generic-frigate-*).

The IGES model is NOT stored in the repository (UT Austin CEM group, redistribution requires the copyright
notice): :func:`ensure_cad` downloads ``Closed-Duct_PRIME_s7 .igs Model.zip`` from the AustinCEMBenchmarks
repository.  Copyright: (c) The University of Texas at Austin, Computational Electromagnetics Group,
https://github.com/UTAustinCEMGroup/AustinCEMBenchmarks - see the licence there.
"""

from __future__ import annotations

import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..geometry import mesh_stats
from ..geometry.meshops import refine_long_edges
from .profiles import Profile

AUSTIN_BASE_URL = "https://raw.githubusercontent.com/UTAustinCEMGroup/AustinCEMBenchmarks/master/Austin-RCS-Benchmarks/"
PRIME_ZIP = "Problem IV-PRIME Aircrafts/Models/Closed-Duct_PRIME_s7 .igs Model.zip"
PRIME_IGS = "Closed-Duct_PRIME_model_s7.igs"
NOTICE = ("Closed-Duct PRIME model: (c) The University of Texas at Austin, Computational Electromagnetics Group\n"
          "https://github.com/UTAustinCEMGroup/AustinCEMBenchmarks\n"
          "Licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/): keep this notice; what is adapted\n"
          "from the model (meshes, data sets, images) is shared under the same licence.\n")

__all__ = ["BaseMesh", "ensure_cad", "build_base_mesh", "load_base_mesh", "default_cache_dir"]


def default_cache_dir() -> Path:
    return Path(os.environ.get("RKA_DATAGEN_CACHE", "datagen_cache")).resolve()


def ensure_cad(cache_dir: str | Path | None = None, cad_path: str | Path | None = None) -> Path:
    """Path of the PRIME IGES file: explicit path, ``$RKA_PRIME_IGS``, the cache, else download it."""
    for cand in (cad_path, os.environ.get("RKA_PRIME_IGS")):
        if cand and Path(cand).is_file():
            return Path(cand)
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / PRIME_IGS
    if dst.is_file():
        return dst
    url = AUSTIN_BASE_URL + urllib.parse.quote(PRIME_ZIP)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".igs", ".iges")))
        dst.write_bytes(z.read(name))
    (cache / "AUSTIN_LICENSE_NOTICE.txt").write_text(NOTICE, encoding="utf-8")
    return dst


@dataclass
class BaseMesh:
    vertices: np.ndarray
    triangles: np.ndarray
    info: dict[str, Any]


def _key(profile: Profile) -> str:
    from ..geometry.families import kind_of
    if kind_of(profile.base_geometry) == "ship":
        return f"{profile.base_geometry}_s{profile.scale:g}_e{profile.mesh_edge_m * 1e3:g}mm_l{1 / profile.max_edge_lambda:g}"
    return f"prime_s{profile.scale:g}_e{profile.mesh_edge_m * 1e3:g}mm_l{1 / profile.max_edge_lambda:g}"


def load_base_mesh(path: str | Path) -> BaseMesh:
    d = np.load(path, allow_pickle=False)
    info = json.loads(str(d["info"])) if "info" in d else {}
    return BaseMesh(d["v"], d["t"].astype(np.int32), info)


def build_base_mesh(profile: Profile, cache_dir: str | Path | None = None, cad_path: str | Path | None = None,
                    force: bool = False, log: Callable[[str], Any] = print) -> BaseMesh:
    """Base mesh of ``profile`` (cached as ``<cache>/<key>.npz``; the healed BREP is cached too)."""
    from ..geometry import import_cad, remesh_cad, repair_mesh
    from ..geometry.families import kind_of

    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (_key(profile) + ".npz")
    if out.is_file() and not force:
        return load_base_mesh(out)
    if kind_of(profile.base_geometry) == "ship":
        return _build_ship(profile, out, log)
    brep = cache / f"prime_s{profile.scale:g}_healed.brep"
    if brep.is_file() and brep.with_suffix(".json").is_file():
        log(f"remeshing healed BREP {brep.name} at {profile.mesh_edge_m * 1e3:g} mm")
        v, t, rep = remesh_cad(brep, profile.mesh_edge_m, profile.scale)
    else:
        cad = ensure_cad(cache, cad_path)
        log(f"importing {cad} (scale {profile.scale}, edge {profile.mesh_edge_m * 1e3:g} mm); healing takes ~25 s")
        v, t, rep = import_cad(str(cad), profile.mesh_edge_m, profile.scale, healed_path=str(brep))
    st = mesh_stats(v, t)
    holes = 0
    if not st["closed"]:
        # repair_mesh fills holes up to max(8 x edge, 5 % of the diagonal): the 4 duct holes (~16.6 mm) need
        # a larger limit when the mesh is finer than ~2 mm
        v, t, rinfo = repair_mesh(v, t, max(profile.mesh_edge_m, 0.004))
        holes = rinfo["n_filled_holes"]
        st = mesh_stats(v, t)
    if not st["closed"]:
        raise RuntimeError(f"base mesh is not closed ({st['n_boundary_edges']} boundary edges)")
    lam = 299792458.0 / max(profile.frequencies_hz)
    v, t, n_split = refine_long_edges(v, t, 0.98 * profile.max_edge_lambda * lam)
    st = mesh_stats(v, t)
    info = {"key": _key(profile), "n_unknowns": st["n_edges"], "n_triangles": st["n_triangles"],
            "n_vertices": st["n_vertices"], "max_edge_m": st["max_edge_m"], "bbox_min": st["bbox_min"],
            "bbox_max": st["bbox_max"], "holes_filled_extra": holes, "edge_splits": n_split,
            "cad_report_warnings": rep.get("warnings", []), "source": "Austin CEM PRIME closed duct (UT Austin)"}
    np.savez(out, v=v, t=t.astype(np.int32), info=json.dumps(info))
    return BaseMesh(v, t.astype(np.int32), info)


def _build_ship(profile: Profile, out: Path, log: Callable[[str], Any]) -> BaseMesh:
    """Generic frigate (procedural, Gmsh/OCC) at the profile's edge length, edge-limited at the top frequency."""
    from ..geometry.ship import ShipSpec, generic_ship

    spec = ShipSpec(scale=profile.scale)
    log(f"meshing the generic frigate (L = {spec.L:g} m) at {profile.mesh_edge_m * 1e3:g} mm")
    v, t = generic_ship(profile.mesh_edge_m, spec)
    st = mesh_stats(v, t)
    if not st["closed"]:
        raise RuntimeError(f"ship base mesh is not closed ({st['n_boundary_edges']} boundary edges)")
    lam = 299792458.0 / max(profile.frequencies_hz)
    v, t, n_split = refine_long_edges(v, t, 0.98 * profile.max_edge_lambda * lam)
    st = mesh_stats(v, t)
    info = {"key": _key(profile), "n_unknowns": st["n_edges"], "n_triangles": st["n_triangles"],
            "n_vertices": st["n_vertices"], "max_edge_m": st["max_edge_m"], "bbox_min": st["bbox_min"],
            "bbox_max": st["bbox_max"], "holes_filled_extra": 0, "edge_splits": n_split, "cad_report_warnings": [],
            "source": f"procedural generic frigate ({profile.base_geometry})", "ship_spec": spec.to_dict()}
    np.savez(out, v=v, t=t.astype(np.int32), info=json.dumps(info))
    return BaseMesh(v, t.astype(np.int32), info)
