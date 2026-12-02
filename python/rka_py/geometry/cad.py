"""CAD (STEP / IGES) import with healing and mesh-level hole repair.

``import_cad(path, edge_length_m)`` reads a STEP or IGES file with Gmsh/OpenCASCADE, repairs it
and returns a triangle surface mesh in metres plus a JSON-serialisable report.

Pipeline
--------
1. *Probe*: import the file ONCE (plain) to learn the model size ``D`` (bounding-box diagonal, in the
   OpenCASCADE import unit = millimetres), the number of solids / faces, and save that model as a raw
   BREP.  Re-reading the BREP takes a fraction of a second whereas the IGES translation of a large
   file takes several seconds, so every later step starts from the BREP.
2. *Tolerance ladder* (``heal=True``): first a plain rung without healing (healing can damage files
   that are fine, e.g. degenerate sphere poles), then for tol in {1e-7, 1e-6, 1e-5, 5e-5, 1e-4} * D
   (clamped to ``[1e-6 mm, 0.02 * edge_length]``) a rung in a **fresh** Gmsh session: load raw BREP ->
   ``occ.healShapes(tol, ...)`` (once; the old code healed twice, at import and again explicitly)
   -> if several solids: ``occ.fuse`` -> save the healed BREP -> pick the surfaces to mesh (outer
   boundary of the solids, or every face when there are no solids) -> mesh at the PROBE edge
   ``max(edge_length_m, D / PROBE_DIVISIONS)`` -> repair at mesh level (see ``repair_mesh``, using
   the *requested* edge for the hole-filling limit).  The ladder only needs the topology (gaps /
   free edges) and the cost of the final fine mesh is paid only once, for the winner.  Each rung is
   ranked by (closed, fewest boundary edges, fewest non-manifold edges, smallest total filled-hole
   perimeter, smaller tolerance); the ladder stops at the first rung that is closed and manifold
   *without needing any hole filling*, when the time budget is exhausted, or after the last rung (so a
   result that needs patching is compared with what larger tolerances achieve).  Rungs that raise are
   recorded and skipped.  On machines with spare cores the healing rungs run concurrently in child
   interpreters (``cad_rung``; ``RKA_CAD_WORKERS`` overrides, memory-capped), started while the plain
   rung runs in the parent; results are consumed in ladder order, so the selection is identical to
   the sequential one.  ``heal=False`` runs only the plain rung.
3. *Final mesh*: the coarse probe only pre-selects: the healed BREPs of the rungs whose coarse mesh has
   (almost) as few free edges as the best one (at most ``MAX_FINAL_TRIES``, typically 1-3) are meshed at
   ``edge_length_m`` (concurrently; Gmsh uses all usable cores: ``General.NumThreads`` /
   ``Mesh.MaxNumThreads{1,2,3}D`` = ``mesh_threads()``) and the full ranking decides on those meshes,
   i.e. the choice is that of the all-fine ladder.  Further rungs are meshed only if none closes.
4. *Mesh repair* (``repair_mesh``): weld coincident vertices (1e-6 * D_m), drop degenerate /
   duplicate triangles, make the orientation consistent, find boundary loops and fill SMALL
   holes, then orient outward.
5. ``healed_path``: the healed BREP (+ ``.json`` sidecar: chosen tolerance, notes, ladder attempts)
   can be kept; ``remesh_cad`` then meshes it at another size / scale without import or ladder.

Meshing algorithm: Frontal-Delaunay (6) is the default.  On the Austin PRIME models (healed, edge
~D/56, 3 threads) 6 / 5 (Delaunay) / 1 (MeshAdapt) took 0.67 / 0.58 / 1.9 s with mean minimum
triangle angle 43.7 / 42.3 / 40.9 deg and max edge 1.34 / 1.36 / 1.35 x requested: 5 and 6 are
equivalent in speed, 6 gives slightly better angles, 1 is ~3x slower; meshing is not the bottleneck
(healing is).

Hole-filling rule: a boundary loop is filled iff it is a simple closed loop (every vertex has
exactly one incoming and one outgoing boundary edge), its perimeter is at most
``max(8 * edge_length_m, 0.05 * D_m)`` and the fill patch area is at most 10 % of the area of the
mesh component it belongs to (so the boundary of an open sheet such as a plate is never "capped").
A loop with >= 4 vertices is closed with a fan around the perimeter-weighted loop centroid (one
new vertex); a 3-vertex loop becomes a single triangle.  New triangles are wound opposite to the
adjoining boundary half-edges, so orientation stays consistent.  Larger openings are reported
(``remaining_holes``) and never filled.

Units: OpenCASCADE (Gmsh) converts both STEP and IGES to millimetres when
``Geometry.OCCTargetUnit`` is unset (setting it is unreliable for IGES in a fresh process), so
vertices are multiplied by ``1e-3 * scale`` after meshing; the mesh size is set in model units as
``edge_length_m / (1e-3 * scale)``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .topology import mesh_stats, orient_consistent, orient_outward, triangle_areas

__all__ = ["CAD_EXTS", "STEP_EXTS", "IGES_EXTS", "import_cad", "remesh_cad", "repair_mesh", "mesh_threads"]

STEP_EXTS = (".step", ".stp")
IGES_EXTS = (".iges", ".igs")
CAD_EXTS = STEP_EXTS + IGES_EXTS

TOL_LADDER = (1e-7, 1e-6, 1e-5, 5e-5, 1e-4)  # relative to the model diagonal
MIN_TOL_MM = 1e-6
MAX_TOL_EDGE_FRACTION = 0.02  # tolerance never exceeds this fraction of the target edge length
WELD_REL = 1e-6  # vertex welding tolerance relative to the model diagonal
HOLE_EDGES = 8.0  # fill loops with perimeter <= max(HOLE_EDGES * edge, HOLE_DIAG_FRACTION * D)
HOLE_DIAG_FRACTION = 0.05
HOLE_AREA_FRACTION = 0.10  # fill-patch area <= this fraction of its component's area
MAX_REPORTED_HOLES = 10
DEFAULT_ALGORITHM = 6  # Gmsh 2D algorithm: 6 = Frontal-Delaunay (see docs / benchmark in the module docstring)
PROBE_DIVISIONS = 20.0  # the ladder is judged on a mesh with edge >= model diagonal / this
MAX_FINAL_TRIES = 4  # rungs meshed at full resolution per wave (see the final-mesh step of ``import_cad``)
CANDIDATE_SLACK_EDGES = 4  # a rung is a candidate if its coarse mesh has at most this many more free edges than the best
PARALLEL_MIN_BREP_BYTES = 1_000_000  # smaller models: rungs run inline (process start-up would dominate)
RUNG_MEMORY_BYTES = 1_500_000_000  # assumed peak memory of one concurrently evaluated rung
RUNG_TIMEOUT_S = 180.0  # a rung (isolated child process) that runs longer is killed and recorded as failed
# overall progress fraction ranges of the stages
F_IMPORT_END, F_HEAL_END, F_MESH_END, F_REPAIR_END = 0.08, 0.60, 0.90, 0.97

Progress = Callable[..., None]


# ---------------------------------------------------------------------------------------------
# mesh-level repair
# ---------------------------------------------------------------------------------------------

def _weld(v: np.ndarray, t: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than ``tol``; drop degenerate/duplicate triangles and unused vertices."""
    nv = v.shape[0]
    if nv:
        pairs = cKDTree(v).query_pairs(tol, output_type="ndarray")
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)
    if len(pairs):
        g = sparse.coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(nv, nv))
        _, labels = csgraph.connected_components(g, directed=False)
        _, first = np.unique(labels, return_index=True)
        v = v[first]
        t = labels[t]
    t = np.asarray(t, dtype=np.int64)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[ok]
    if t.shape[0]:
        _, keep = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
        t = t[np.sort(keep)]
    used = np.zeros(v.shape[0], dtype=bool)
    used[t.ravel()] = True
    remap = np.cumsum(used) - 1
    return v[used], remap[t].astype(np.int64)


def _boundary_loops(t: np.ndarray, nv: int) -> list[dict[str, Any]]:
    """Group boundary half-edges into connected components ("holes").

    Each entry: ``{"simple": bool, "vertices": [ordered loop vertices] | None, "n_edges": int,
    "edges": (a, b) arrays}``.  ``t`` must be consistently oriented so the half-edges of one loop
    follow a common direction.
    """
    tt = t.astype(np.int64)
    a = tt[:, [0, 1, 2]].ravel()
    b = tt[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bm = cnt[inv] == 1
    ba, bb = a[bm], b[bm]
    if ba.size == 0:
        return []
    g = sparse.coo_matrix((np.ones(ba.size, dtype=np.int8), (ba, bb)), shape=(nv, nv))
    _, labels = csgraph.connected_components(g, directed=False)
    comp = labels[ba]
    out: list[dict[str, Any]] = []
    for c in np.unique(comp):
        sel = comp == c
        ea, eb = ba[sel], bb[sel]
        n = int(ea.size)
        outdeg = np.bincount(ea, minlength=nv)
        indeg = np.bincount(eb, minlength=nv)
        if not np.array_equal(outdeg, indeg):  # open chain / orientation conflict: cannot be closed
            out.append({"simple": False, "vertices": None, "n_edges": n, "edges": (ea, eb)})
            continue
        # balanced graph: split into simple cycles (a pinched hole yields one cycle per lobe)
        succ: dict[int, list[int]] = {}
        for x, y in zip(ea.tolist(), eb.tolist()):
            succ.setdefault(x, []).append(y)
        while succ:
            start = next(iter(succ))
            path = [start]
            pos = {start: 0}
            while path:
                cur = path[-1]
                nxt_list = succ.get(cur)
                if not nxt_list:  # cannot happen for balanced graphs
                    break
                nxt = nxt_list.pop()
                if not nxt_list:
                    del succ[cur]
                if nxt in pos:
                    cyc = path[pos[nxt]:]
                    for q in path[pos[nxt] + 1:]:
                        del pos[q]
                    path = path[:pos[nxt] + 1]
                    arr = np.asarray(cyc, dtype=np.int64)
                    out.append({"simple": True, "vertices": cyc, "n_edges": len(cyc),
                                "edges": (arr, np.roll(arr, -1))})
                    if len(path) == 1 and path[0] not in succ:
                        break
                else:
                    pos[nxt] = len(path)
                    path.append(nxt)
    return out


def repair_mesh(vertices: np.ndarray, triangles: np.ndarray, edge_length_m: float,
                diag_m: float | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Weld vertices, fill small holes, orient outward.  See the module docstring for the rules.

    Returns ``(vertices, triangles, info)`` with ``info`` keys: ``n_filled_holes``,
    ``filled_holes`` ([{edges, perimeter_m}]), ``remaining_holes`` (largest first, at most 10),
    ``n_remaining_holes``, ``max_filled_perimeter_m`` (the rule's limit), ``stats`` (mesh_stats).
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        raise ValueError("Ağda hiç üçgen yok")
    if diag_m is None:
        diag_m = float(np.linalg.norm(v[np.unique(t)].max(axis=0) - v[np.unique(t)].min(axis=0)))
    v, t = _weld(v, t, WELD_REL * diag_m)
    t = orient_consistent(t).astype(np.int64)
    nv = v.shape[0]
    limit = max(HOLE_EDGES * edge_length_m, HOLE_DIAG_FRACTION * diag_m)

    filled: list[dict[str, float]] = []
    remaining: list[dict[str, float]] = []
    loops = _boundary_loops(t, nv)
    if loops:
        # triangle-component areas (components connected through shared vertices)
        g = sparse.coo_matrix((np.ones(t.shape[0] * 2, dtype=np.int8),
                               (np.concatenate([t[:, 0], t[:, 1]]), np.concatenate([t[:, 1], t[:, 2]]))),
                              shape=(nv, nv))
        _, vlab = csgraph.connected_components(g, directed=False)
        comp_area = np.bincount(vlab[t[:, 0]], weights=triangle_areas(v, t), minlength=int(vlab.max()) + 1)
        new_v: list[np.ndarray] = []
        new_t: list[tuple[int, int, int]] = []
        for lp in loops:
            ea, eb = lp["edges"]
            perim = float(np.linalg.norm(v[eb] - v[ea], axis=1).sum())
            desc = {"edges": int(lp["n_edges"]), "perimeter_m": perim}
            if not lp["simple"] or perim > limit:
                remaining.append(desc)
                continue
            lv = lp["vertices"]
            n = len(lv)
            p = v[lv]
            if n == 3:
                tris = [(lv[0], lv[2], lv[1])]
                patch = [tris[0]]
                cen_idx = None
            else:
                seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
                mid = 0.5 * (p + np.roll(p, -1, axis=0))
                w = seg.sum()
                cen = (mid * seg[:, None]).sum(axis=0) / w if w > 0 else p.mean(axis=0)
                cen_idx = nv + len(new_v)
                patch = [(lv[(i + 1) % n], lv[i], cen_idx) for i in range(n)]
            # guard: never "cap" a surface whose own area is comparable to the patch (open sheets)
            pv = np.vstack([v, np.asarray(new_v).reshape(-1, 3)] + ([cen[None]] if cen_idx is not None else []))
            patch_area = float(triangle_areas(pv, np.asarray(patch)).sum())
            if patch_area > HOLE_AREA_FRACTION * comp_area[vlab[lv[0]]]:
                remaining.append(desc)
                continue
            if cen_idx is not None:
                new_v.append(cen)
            new_t.extend(patch)
            filled.append(desc)
        if new_t:
            if new_v:
                v = np.vstack([v, np.asarray(new_v)])
            t = np.vstack([t, np.asarray(new_t, dtype=np.int64)])
    t = orient_outward(v, t).astype(np.int64)
    remaining.sort(key=lambda d: -d["perimeter_m"])
    info = {
        "n_filled_holes": len(filled),
        "filled_holes": filled[:MAX_REPORTED_HOLES * 10],
        "n_remaining_holes": len(remaining),
        "remaining_holes": remaining[:MAX_REPORTED_HOLES],
        "max_filled_perimeter_m": float(limit),
        "stats": mesh_stats(v, t),
    }
    return v, t.astype(np.int32), info


# ---------------------------------------------------------------------------------------------
# Gmsh / OpenCASCADE helpers
# ---------------------------------------------------------------------------------------------

def mesh_threads() -> int:
    """Threads used by Gmsh meshing: ``RKA_MESH_THREADS`` / ``RKA_THREADS`` if set, else all usable cores."""
    for key in ("RKA_MESH_THREADS", "RKA_THREADS"):
        try:
            n = int(os.environ.get(key, "0") or 0)
        except ValueError:
            n = 0
        if n > 0:
            return n
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # not available on every platform
        return max(1, os.cpu_count() or 1)


def _available_memory_bytes() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def ladder_workers(n_rungs: int, threads: int | None = None) -> int:
    """Processes used to evaluate healing rungs concurrently: one per rung, at most one per usable core
    (``RKA_CAD_WORKERS`` overrides) and at most one per ``RUNG_MEMORY_BYTES`` of available memory."""
    try:
        env = int(os.environ.get("RKA_CAD_WORKERS", "0") or 0)
    except ValueError:
        env = 0
    if env > 0:
        return max(1, min(env, n_rungs))
    w = min(n_rungs, threads or mesh_threads())
    mem = _available_memory_bytes()
    if mem is not None:
        w = min(w, max(1, int(mem // RUNG_MEMORY_BYTES)))
    return max(1, w)


def _begin(gmsh: Any, threads: int, tol_mm: float | None = None) -> None:
    gmsh.initialize([], readConfigFiles=False, run=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.AbortOnError", 0)
    n = max(1, int(threads))
    gmsh.option.setNumber("General.NumThreads", n)
    for d in (1, 2, 3):
        gmsh.option.setNumber(f"Mesh.MaxNumThreads{d}D", n)
    # NB: Geometry.OCCTargetUnit is deliberately NOT set (unreliable for IGES in a fresh process);
    # OpenCASCADE then yields millimetres for STEP and IGES.
    if tol_mm is not None:
        gmsh.option.setNumber("Geometry.Tolerance", tol_mm)
    gmsh.model.add("cad")


def _extract_triangles(gmsh: Any, faces: list[int]) -> tuple[np.ndarray, np.ndarray]:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    lookup = np.full(int(tags.max()) + 1 if tags.size else 1, -1, dtype=np.int64)
    lookup[tags] = np.arange(tags.size)
    tri = []
    for f in faces:
        types, _, ntags = gmsh.model.mesh.getElements(2, f)
        for ty, nt in zip(types, ntags):
            if ty == 2:
                tri.append(np.asarray(nt, dtype=np.int64).reshape(-1, 3))
    if not tri:
        raise ValueError("Yüzeyler için üçgen üretilemedi")
    t = lookup[np.concatenate(tri)]
    used = np.unique(t)
    remap = np.full(tags.size, -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return coords[used], remap[t]


def _probe(gmsh: Any, path: str, raw_brep: str, threads: int) -> dict[str, Any]:
    """Import the CAD file once (plain, no healing): model size, solid / face counts, and a raw BREP copy.

    The raw BREP (millimetres) is what every healing rung starts from: re-reading a BREP takes a
    fraction of a second whereas re-importing a large IGES file repeats the slow IGES translation."""
    _begin(gmsh, threads)
    try:
        gmsh.model.occ.importShapes(path, highestDimOnly=True)
        gmsh.model.occ.synchronize()
        n_vol = len(gmsh.model.getEntities(3))
        n_face = len(gmsh.model.getEntities(2))
        if n_face == 0:
            raise ValueError("CAD dosyasında ağ oluşturulabilecek yüzey/katı yok")
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))
        if not np.isfinite(diag) or diag <= 0:
            raise ValueError("CAD modelinin boyutu geçersiz")
        gmsh.write(raw_brep)
        return {"diag_mm": diag, "n_solids": n_vol, "n_faces": n_face}
    finally:
        gmsh.finalize()


def _select_faces(gmsh: Any, notes: dict[str, Any]) -> list[int]:
    """Surfaces to mesh: outer boundary of the solids, or every face when there are no solids."""
    vols = gmsh.model.getEntities(3)
    if vols:
        faces = [tag for _, tag in gmsh.model.getBoundary(vols, combined=True, oriented=False, recursive=False)]
        all_faces = {tag for _, tag in gmsh.model.getEntities(2)}
        of_solids = {tag for _, tag in gmsh.model.getBoundary(vols, combined=False, oriented=False, recursive=False)}
        notes["ignored_faces"] = len(all_faces - of_solids)
    else:
        faces = [tag for _, tag in gmsh.model.getEntities(2)]
    if not faces:
        raise ValueError("CAD dosyasında ağ oluşturulabilecek yüzey yok")
    return faces


def _prepare(gmsh: Any, src: str, tol_mm: float | None, has_solids: bool,
             out_brep: str | None) -> tuple[dict[str, Any], list[int]]:
    """In an initialised session: load ``src`` (raw BREP), heal once at ``tol_mm``, fuse solids,
    optionally save the result as a BREP, and select the surfaces to mesh."""
    notes: dict[str, Any] = {"fused_solids": 0, "ignored_faces": 0}
    occ = gmsh.model.occ
    occ.importShapes(src, highestDimOnly=True)
    occ.synchronize()
    if tol_mm is not None:
        # sewing / make-solids would turn existing solids into shells ("Could not make solid"), so they
        # are only enabled for files without solids (surface models, e.g. IGES)
        occ.healShapes(tolerance=tol_mm, fixDegenerated=True, fixSmallEdges=True, fixSmallFaces=True,
                       sewFaces=not has_solids, makeSolids=not has_solids)
        occ.synchronize()
    vols = gmsh.model.getEntities(3)
    if len(vols) > 1:
        try:
            occ.fuse([vols[0]], vols[1:], removeObject=True, removeTool=True)
            occ.synchronize()
            notes["fused_solids"] = len(vols)
        except Exception as exc:  # noqa: BLE001 - fall back to the combined boundary
            notes["fuse_error"] = f"{type(exc).__name__}: {exc}"
    faces = _select_faces(gmsh, notes)
    if out_brep:
        gmsh.write(out_brep)
    return notes, faces


def _mesh_faces(gmsh: Any, faces: list[int], edge_model: float, algorithm: int) -> tuple[np.ndarray, np.ndarray]:
    gmsh.option.setNumber("Mesh.MeshSizeMax", edge_model)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.option.setNumber("Mesh.Algorithm", algorithm)
    gmsh.model.mesh.generate(2)
    return _extract_triangles(gmsh, faces)


def _rank(info: dict[str, Any], tol_mm: float | None) -> tuple:
    """Lower is better: closed, boundary edges, non-manifold edges, total filled perimeter, tolerance."""
    st = info["stats"]
    filled = sum(h["perimeter_m"] for h in info["filled_holes"])
    return (0 if st["closed"] else 1, st["n_boundary_edges"], st["non_manifold_edges"], filled, tol_mm or 0.0)


def _run_rung(spec: dict[str, Any]) -> dict[str, Any]:
    """One ladder rung in a fresh Gmsh session: load the raw BREP, heal at ``spec['tol']`` (None: plain),
    fuse, save the healed BREP, mesh at the PROBE edge, repair at mesh level.  With ``spec['final']`` the
    (healed) BREP ``spec['src']`` is only meshed at ``spec['mesh_edge_model']`` and repaired.  Never raises
    (a failing tolerance must not abort the ladder); also runs in a child process (``cad_rung``)."""
    import gmsh  # noqa: PLC0415

    tol = spec["tol"]
    rec: dict[str, Any] = {"tol_mm": tol}
    t0 = time.monotonic()
    out: dict[str, Any] = {"ok": False, "rec": rec}
    try:
        if spec.get("final"):
            t1 = time.monotonic()
            v, t = _mesh_healed(spec["src"], tol, spec["mesh_edge_model"], spec["threads"], spec["algorithm"])
            notes: dict[str, Any] = {}
        else:
            _begin(gmsh, spec["threads"], tol)
            try:
                notes, faces = _prepare(gmsh, spec["src"], tol, spec["has_solids"], spec["out_brep"])
                t1 = time.monotonic()
                v, t = _mesh_faces(gmsh, faces, spec["mesh_edge_model"], spec["algorithm"])
            finally:
                gmsh.finalize()
        t2 = time.monotonic()
        vm = v * spec["unit"]
        v2, t2_, info = repair_mesh(vm, t, spec["edge_length_m"], spec["diag_m"])
        t3 = time.monotonic()
        st = info["stats"]
        raw = mesh_stats(vm, t)
        rec.update(ok=True, boundary_edges_raw=int(raw["n_boundary_edges"]),
                   boundary_edges=int(st["n_boundary_edges"]), filled_holes=int(info["n_filled_holes"]),
                   non_manifold_edges=int(st["non_manifold_edges"]), closed=bool(st["closed"]),
                   n_triangles=int(st["n_triangles"]), heal_seconds=round(t1 - t0, 2),
                   mesh_seconds=round(t2 - t1, 2), repair_seconds=round(t3 - t2, 2))
        out.update(ok=True, v=v2, t=t2_, info=info, notes=notes, brep=spec.get("out_brep"), rank=_rank(info, tol))
    except Exception as exc:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    rec["seconds"] = round(time.monotonic() - t0, 2)
    return out


def _launch_wave(specs: list[dict[str, Any]], tmp: Path) -> list[tuple[Any, Path]]:
    """Start one child interpreter per rung (``rka_py.geometry.cad_rung``) and return immediately.  Gmsh /
    OpenCASCADE are not fork-safe and the caller's ``__main__`` must not be re-imported, so neither
    ``fork`` nor ``multiprocessing`` is used.  A child that cannot be started is ``None`` (run inline later)."""
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    handles: list[tuple[Any, Path]] = []
    for spec in specs:
        sp, out = tmp / f"spec{spec['index']}.json", tmp / f"result{spec['index']}.json"
        sp.write_text(json.dumps(spec), encoding="utf-8")
        try:
            with open(tmp / f"rung{spec['index']}.log", "wb") as log:
                proc = subprocess.Popen([sys.executable, "-m", "rka_py.geometry.cad_rung", str(sp), str(out)],
                                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        except OSError:
            proc = None
        handles.append((proc, out))
    return handles


def rung_timeout() -> float:
    try:
        v = float(os.environ.get("RKA_CAD_RUNG_TIMEOUT", "") or RUNG_TIMEOUT_S)
    except ValueError:
        v = RUNG_TIMEOUT_S
    return v if v > 0 else RUNG_TIMEOUT_S


def _gather_wave(handles: list[tuple[Any, Path]], specs: list[dict[str, Any]], timeout: float | None = None,
                 stop: Callable[[dict[str, Any]], bool] | None = None) -> list[dict[str, Any]]:
    """Wait for the children of ``_launch_wave`` (at most ``timeout`` s since this call: Gmsh's 2D mesher can
    hang on some shapes, a child can be killed, the calling process could not be interrupted).  A rung whose
    child died is run inline instead; a rung that timed out is recorded as failed.  Results come in ladder
    order; once ``stop(result)`` is true the remaining children are killed and not reported."""
    deadline = None if timeout is None else time.monotonic() + timeout
    results: list[dict[str, Any]] = []
    for k, ((proc, out), spec) in enumerate(zip(handles, specs)):
        res = None
        if proc is not None:
            try:
                proc.wait(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                res = {"ok": False, "rec": {"tol_mm": spec["tol"], "ok": False, "seconds": round(float(timeout or 0), 2),
                                            "error": f"zaman aşımı: bu deneme {timeout:g} sn içinde bitmedi, iptal edildi"}}
            else:
                try:
                    res = json.loads(out.read_text(encoding="utf-8"))
                    if res.get("ok"):
                        with np.load(out.with_suffix(".npz")) as z:
                            res["v"], res["t"] = z["v"], z["t"]
                        res["rank"] = tuple(res["rank"])
                except (OSError, ValueError, KeyError):
                    res = None
        if res is None:
            res = _run_rung(spec)
        results.append(res)
        if stop is not None and stop(res):
            _kill_wave(handles[k + 1:])
            break
    return results


def _kill_wave(handles: list[tuple[Any, Path]]) -> None:
    for proc, _ in handles:
        if proc is not None and proc.poll() is None:
            proc.kill()
    for proc, _ in handles:
        if proc is not None:
            proc.wait()


def _mesh_healed(brep: str, tol_mm: float | None, edge_model: float, threads: int,
                 algorithm: int) -> tuple[np.ndarray, np.ndarray]:
    """Final mesh from a healed BREP (model units, no further healing)."""
    import gmsh  # noqa: PLC0415

    _begin(gmsh, threads, tol_mm)
    try:
        gmsh.model.occ.importShapes(brep, highestDimOnly=True)
        gmsh.model.occ.synchronize()
        faces = _select_faces(gmsh, {})
        return _mesh_faces(gmsh, faces, edge_model, algorithm)
    finally:
        gmsh.finalize()


def _final_mesh(brep: str, tol: float | None, edge_model: float, edge_length_m: float, unit: float, diag_m: float,
                threads: int, algorithm: int, tmp: Path, isolate: bool) -> dict[str, Any]:
    """Mesh a healed BREP at the requested size and repair it (in a child process with a timeout when
    ``isolate``).  Returns the ``_run_rung`` result dict; raises ValueError when it failed."""
    spec = {"index": 99, "final": True, "tol": tol, "src": brep, "mesh_edge_model": edge_model, "threads": threads,
            "algorithm": algorithm, "unit": unit, "edge_length_m": edge_length_m, "diag_m": diag_m}
    res = (_gather_wave(_launch_wave([spec], tmp), [spec], rung_timeout())[0] if isolate else _run_rung(spec))
    if not res["ok"]:
        raise ValueError(f"CAD ağı üretilemedi: {res['rec'].get('error')}")
    return res


def _noop(*_a: Any, **_k: Any) -> None:
    return None


def _sidecar(healed_path: str | os.PathLike[str]) -> Path:
    return Path(healed_path).with_suffix(".json")


def _build_report(*, fmt: str, scale: float, diag_m: float, n_solids: int, n_faces: int, heal: bool,
                  tol: float | None, attempts: list[dict[str, Any]], info: dict[str, Any],
                  notes: dict[str, Any], seconds: float, extra: dict[str, Any]) -> dict[str, Any]:
    st = info["stats"]
    closed = bool(st["closed"])
    warnings: list[str] = []
    if info["n_filled_holes"]:
        warnings.append(f"CAD onarıldı: {info['n_filled_holes']} küçük delik dolduruldu")
    if tol is not None:
        warnings.append(f"CAD onarımı {tol:.3g} mm toleransla uygulandı")
    if notes.get("fused_solids"):
        warnings.append(f"{notes['fused_solids']} katı birleştirildi, yalnızca dış yüzey ağlandı")
    if notes.get("fuse_error"):
        warnings.append("Katılar birleştirilemedi; iç yüzeyler kalmış olabilir")
    if notes.get("ignored_faces"):
        warnings.append(f"{notes['ignored_faces']} serbest yüzey katılara ait olmadığı için yok sayıldı")
    if st["non_manifold_edges"]:
        warnings.append(f"Manifold olmayan {st['non_manifold_edges']} kenar var")
    if not closed:
        warnings.append(f"Yüzey kapalı değil ({st['n_boundary_edges']} sınır kenarı): CFIE kullanılamaz, EFIE seçilecek")
    report = {
        "format": fmt,
        "units_note": "OpenCASCADE mm → m" + (f", ek ölçek ×{scale:g}" if scale != 1.0 else ""),
        "scale": float(scale),
        "model_diagonal_m": float(diag_m),
        "n_solids": int(n_solids),
        "n_faces": int(n_faces),
        "healed": bool(heal),
        "tolerance_mm": tol,
        "attempts": attempts,
        "n_filled_holes": int(info["n_filled_holes"]),
        "filled_holes": info["filled_holes"],
        "max_filled_perimeter_m": info["max_filled_perimeter_m"],
        "n_remaining_holes": int(info["n_remaining_holes"]),
        "remaining_holes": info["remaining_holes"],
        "remaining_boundary_edges": int(st["n_boundary_edges"]),
        "non_manifold_edges": int(st["non_manifold_edges"]),
        "closed": closed,
        "fused_solids": int(notes.get("fused_solids", 0)),
        "seconds": round(seconds, 2),
        "warnings": warnings,
    }
    report.update(extra)
    return report


def import_cad(path: str, edge_length_m: float, scale: float = 1.0, heal: bool = True,
               time_budget_s: float | None = None, *, progress: Progress | None = None,
               healed_path: str | os.PathLike[str] | None = None, algorithm: int = DEFAULT_ALGORITHM,
               probe_divisions: float = PROBE_DIVISIONS) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Import a STEP / IGES file as an outward-oriented triangle surface mesh in metres.

    ``edge_length_m``: target (maximum) edge length in metres of the final mesh.
    ``scale``: extra multiplier applied after the OpenCASCADE mm -> m conversion (default 1).
    ``heal``: run the healing tolerance ladder and mesh repair (see module docstring).
    ``time_budget_s``: no new ladder wave is started once this much time has elapsed.
    ``progress``: ``progress(stage, message, fraction, attempt=None, n_attempts=None)`` callback; stages
    ``import``, ``heal``, ``mesh``, ``repair``, ``stats``.
    ``healed_path``: if given, the healed shape is saved there as BREP (+ a ``.json`` sidecar with the
    chosen tolerance and import notes) so ``remesh_cad`` can mesh it again without repeating the ladder.
    ``algorithm``: Gmsh 2D meshing algorithm (default :data:`DEFAULT_ALGORITHM`).
    ``probe_divisions``: the tolerance ladder is evaluated on a COARSE mesh with edge
    ``max(edge, diagonal / probe_divisions)``; only the chosen tolerance is meshed at ``edge_length_m``.

    Returns ``(vertices (N, 3) float64, triangles (M, 3) int32, report)``.
    """
    import gmsh  # lazy: only needed for CAD import

    progress = progress or _noop
    t_start = time.monotonic()
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in CAD_EXTS:
        raise ValueError(f"desteklenmeyen CAD uzantısı '{ext}' (STEP/IGES: {', '.join(CAD_EXTS)})")
    if not (edge_length_m > 0 and np.isfinite(edge_length_m)):
        raise ValueError("edge_length_m pozitif olmalı")
    if not (scale > 0 and np.isfinite(scale)):
        raise ValueError("scale pozitif olmalı")
    unit = 1e-3 * float(scale)  # OpenCASCADE mm -> m (times user scale)
    edge_model = edge_length_m / unit
    fmt = "STEP" if ext in STEP_EXTS else "IGES"
    threads = mesh_threads()
    timings: dict[str, Any] = {"threads": threads}

    tmp = Path(tempfile.mkdtemp(prefix="rka_cad_"))
    try:
        progress("import", "CAD dosyası okunuyor", 0.0)
        t0 = time.monotonic()
        raw_brep = str(tmp / "raw.brep")
        probe = _probe(gmsh, str(p), raw_brep, threads)
        timings["import"] = round(time.monotonic() - t0, 2)
        diag_mm = probe["diag_mm"]
        diag_m = diag_mm * unit
        has_solids = probe["n_solids"] > 0
        progress("import", f"{probe['n_faces']} yüzey okundu", F_IMPORT_END)

        if heal:
            hi = max(MIN_TOL_MM, MAX_TOL_EDGE_FRACTION * edge_model)
            rungs: list[float | None] = [None]  # first rung: plain import, no healing
            for r in TOL_LADDER:
                tol = float(min(max(r * diag_mm, MIN_TOL_MM), hi))
                if len(rungs) == 1 or tol > rungs[-1] * 1.0000001:
                    rungs.append(tol)
        else:
            rungs = [None]
        n_rungs = len(rungs)
        # the ladder only needs the topology (free edges / gaps): evaluate it on a coarse mesh
        probe_edge_model = max(edge_model, diag_mm / max(float(probe_divisions), 1.0))
        coarse = probe_edge_model > edge_model * 1.0000001

        def spec(i: int, threads_each: int) -> dict[str, Any]:
            return {"index": i, "tol": rungs[i], "src": raw_brep, "has_solids": has_solids, "out_brep": str(tmp / f"rung{i}.brep"),
                    "mesh_edge_model": probe_edge_model, "algorithm": algorithm, "unit": unit,
                    "edge_length_m": edge_length_m, "diag_m": diag_m, "threads": threads_each}

        attempts: list[dict[str, Any]] = []
        oks: list[dict[str, Any]] = []   # successful rung results
        done = {"stop": False}

        def heal_progress(n_finished: int, first: int, last: int) -> None:
            tol_txt = f" (tolerans {rungs[first - 1]:.3g} mm)" if first == last and rungs[first - 1] is not None else ""
            span = f"{first}" if first == last else f"{first}–{last}"
            progress("heal", f"Onarım denemesi {span}/{n_rungs}{tol_txt}",
                     F_IMPORT_END + (F_HEAL_END - F_IMPORT_END) * n_finished / n_rungs,
                     attempt=first, n_attempts=n_rungs)

        def satisfied(res: dict[str, Any]) -> bool:
            """closed without any patching: nothing to improve, later (larger) tolerances are not needed"""
            return bool(res["ok"] and res["rec"]["closed"] and res["rec"]["filled_holes"] == 0)

        def take(res: dict[str, Any]) -> None:
            attempts.append(res["rec"])
            if res["ok"]:
                oks.append(res)
            if satisfied(res):
                done["stop"] = True

        t_ladder = time.monotonic()
        # Big models: every rung runs in its own child interpreter - concurrently when there are cores to
        # spare - which also keeps a hanging Gmsh meshing call (seen with repeated sessions in ONE process)
        # from blocking forever.  Small models: inline (process start-up would dominate).
        isolate = Path(raw_brep).stat().st_size >= PARALLEL_MIN_BREP_BYTES
        w = ladder_workers(n_rungs, threads) if isolate else 1

        def run_ladder() -> None:
            n_done = 0
            pos = 0
            while not done["stop"] and pos < n_rungs:
                if pos > 0 and time_budget_s is not None and time.monotonic() - t_start > time_budget_s:
                    for i in range(pos, n_rungs):
                        attempts.append({"tol_mm": rungs[i], "ok": False, "error": "zaman bütçesi doldu, atlandı"})
                    return
                wave = list(range(pos, min(n_rungs, pos + w)))
                pos += len(wave)
                heal_progress(n_done, wave[0] + 1, wave[-1] + 1)
                specs_w = [spec(i, max(1, threads // len(wave))) for i in wave]
                if isolate:
                    results = _gather_wave(_launch_wave(specs_w, tmp), specs_w, rung_timeout(), stop=satisfied)
                else:
                    results = []
                    for sp in specs_w:      # in ladder order: later rungs are not evaluated once satisfied
                        results.append(_run_rung(sp))
                        if satisfied(results[-1]):
                            break
                for res in results:
                    take(res)
                    n_done += 1
                heal_progress(n_done, min(n_done + 1, n_rungs), min(n_done + 1, n_rungs))

        run_ladder()
        if not oks:
            errs = "; ".join(str(a.get("error")) for a in attempts)
            if coarse and "zaman aşımı" not in errs:  # the coarse probe mesh failed everywhere: redo at the requested edge
                probe_edge_model = edge_model
                coarse = False
                done["stop"] = False
                attempts.append({"tol_mm": None, "ok": False, "error": "kaba ağ başarısız, ince ağla yeniden denenecek"})
                run_ladder()
            if not oks:
                raise ValueError(f"CAD dosyasından ağ üretilemedi: {errs}")
        timings["heal"] = round(time.monotonic() - t_ladder, 2)

        # ---- final fine mesh.  The coarse probe only pre-selects: every rung whose coarse mesh has (almost) as
        # few free edges as the best one is meshed at the requested size (concurrently, cheap compared with
        # healing) and the full ranking decides on those meshes, as the all-fine ladder would.  Further rungs
        # are tried only if none of them closes the surface.
        oks.sort(key=lambda r: r["rank"])
        final: tuple | None = None
        t_mesh = t_repair = 0.0
        if not coarse:                    # the ladder meshes were already at the requested size
            pool = list(oks)
            for cand in pool:
                rk = _rank(cand["info"], cand["rec"]["tol_mm"])
                if final is None or rk < final[0]:
                    final = (rk, cand["v"], cand["t"], cand["info"], cand["rec"]["tol_mm"], cand["notes"], cand["brep"])
        else:
            best_b = oks[0]["rec"]["boundary_edges"]
            wave_c = [r for r in oks if r["rec"]["boundary_edges"] <= best_b + CANDIDATE_SLACK_EDGES][:MAX_FINAL_TRIES]
            pool = [r for r in oks if r not in wave_c]
            while wave_c:
                progress("mesh", "Seçilen onarımla nihai ağ üretiliyor", F_HEAL_END)
                t0 = time.monotonic()
                specs_f = [{"index": 100 + k, "final": True, "tol": c["rec"]["tol_mm"], "src": c["brep"],
                            "mesh_edge_model": edge_model, "threads": max(1, threads // len(wave_c)),
                            "algorithm": algorithm, "unit": unit, "edge_length_m": edge_length_m, "diag_m": diag_m}
                           for k, c in enumerate(wave_c)]
                if isolate and len(specs_f) > 0:
                    fins = _gather_wave(_launch_wave(specs_f, tmp), specs_f, rung_timeout())
                else:
                    fins = [_run_rung(sp) for sp in specs_f]
                wall = time.monotonic() - t0
                t_rep = max((float(f["rec"].get("repair_seconds", 0.0)) for f in fins), default=0.0)
                t_repair += t_rep
                t_mesh += wall - t_rep
                for c, f in zip(wave_c, fins):
                    if not f["ok"]:
                        continue
                    rk = _rank(f["info"], c["rec"]["tol_mm"])
                    if final is None or rk < final[0]:
                        final = (rk, f["v"], f["t"], f["info"], c["rec"]["tol_mm"], c["notes"], c["brep"])
                if (final is not None and final[3]["stats"]["closed"]) or not pool:
                    break
                wave_c, pool = pool[:MAX_FINAL_TRIES], pool[MAX_FINAL_TRIES:]
            progress("repair", "Ağ onarıldı (kaynak, delik doldurma)", F_MESH_END)
        if final is None:
            raise ValueError("CAD ağı üretilemedi: nihai ağ hiçbir onarım denemesiyle oluşturulamadı")
        _, v, t, info, tol, notes, brep = final
        timings["mesh"] = round(t_mesh if coarse else sum(r["rec"].get("mesh_seconds", 0.0) for r in oks[:1]), 2)
        timings["repair"] = round(t_repair, 2)
        progress("stats", "Ağ istatistikleri", F_REPAIR_END)
        report = _build_report(
            fmt=fmt, scale=scale, diag_m=diag_m, n_solids=probe["n_solids"], n_faces=probe["n_faces"], heal=heal,
            tol=tol, attempts=attempts, info=info, notes=notes, seconds=time.monotonic() - t_start,
            extra={"probe_edge_m": float(probe_edge_model * unit), "algorithm": int(algorithm),
                   "from_cache": False, "timings": {**timings, "total": round(time.monotonic() - t_start, 2)}})
        if healed_path is not None:
            hp = Path(healed_path)
            hp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(brep, hp)
            side = {"version": 1, "format": fmt, "tolerance_mm": tol, "healed": bool(heal), "diag_mm": diag_mm,
                    "n_solids": int(probe["n_solids"]), "n_faces": int(probe["n_faces"]), "notes": notes,
                    "attempts": attempts, "ladder_seconds": timings["heal"], "import_seconds": timings["import"]}
            _sidecar(hp).write_text(json.dumps(side, default=float), encoding="utf-8")
        return v, t, report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def remesh_cad(healed_path: str | os.PathLike[str], edge_length_m: float, scale: float = 1.0, *,
               progress: Progress | None = None, algorithm: int = DEFAULT_ALGORITHM,
               ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mesh a healed shape cached by ``import_cad(..., healed_path=...)`` at a new edge length / scale.

    Skips the import and the healing ladder entirely: load BREP -> mesh -> mesh repair.  The report has
    the same layout as ``import_cad``'s (``attempts`` / ``tolerance_mm`` carried over from the original
    import, ``from_cache`` true)."""
    progress = progress or _noop
    t_start = time.monotonic()
    hp = Path(healed_path)
    side = json.loads(_sidecar(hp).read_text(encoding="utf-8"))
    if not hp.is_file():
        raise FileNotFoundError(str(hp))
    if not (edge_length_m > 0 and np.isfinite(edge_length_m)):
        raise ValueError("edge_length_m pozitif olmalı")
    if not (scale > 0 and np.isfinite(scale)):
        raise ValueError("scale pozitif olmalı")
    unit = 1e-3 * float(scale)
    edge_model = edge_length_m / unit
    diag_m = float(side["diag_mm"]) * unit
    tol = side.get("tolerance_mm")
    threads = mesh_threads()
    progress("mesh", "Onarılmış model ağlanıyor", 0.05)
    tmp = Path(tempfile.mkdtemp(prefix="rka_cad_"))
    try:
        t0 = time.monotonic()
        fin = _final_mesh(str(hp), tol, edge_model, edge_length_m, unit, diag_m, threads, algorithm, tmp,
                          hp.stat().st_size >= PARALLEL_MIN_BREP_BYTES)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    v2, t2, info = fin["v"], fin["t"], fin["info"]
    t_repair = float(fin["rec"].get("repair_seconds", 0.0))
    t_mesh = time.monotonic() - t0 - t_repair
    progress("stats", "Ağ istatistikleri", F_REPAIR_END)
    report = _build_report(
        fmt=side["format"], scale=scale, diag_m=diag_m, n_solids=side["n_solids"], n_faces=side["n_faces"],
        heal=bool(side.get("healed", True)), tol=tol, attempts=side.get("attempts", []), info=info,
        notes=side.get("notes", {}), seconds=time.monotonic() - t_start,
        extra={"probe_edge_m": None, "algorithm": int(algorithm), "from_cache": True,
               "timings": {"threads": threads, "import": 0.0, "heal": 0.0, "mesh": round(t_mesh, 2),
                           "repair": round(t_repair, 2), "total": round(time.monotonic() - t_start, 2)}})
    return v2, t2, report
