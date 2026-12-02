"""CAD (STEP / IGES) import with healing and mesh-level hole repair.

``import_cad(path, edge_length_m)`` reads a STEP or IGES file with Gmsh/OpenCASCADE, repairs it
and returns a triangle surface mesh in metres plus a JSON-serialisable report.

Pipeline
--------
1. *Probe*: import the file once to learn the model size ``D`` (bounding-box diagonal, in the
   OpenCASCADE import unit = millimetres) and the number of solids / faces.
2. *Tolerance ladder* (``heal=True``): first a plain import without healing (healing can damage
   files that are fine, e.g. degenerate sphere poles), then for tol in {1e-7, 1e-6, 1e-5, 5e-5, 1e-4} * D (clamped to
   ``[1e-6 mm, 0.02 * edge_length]``) run an attempt in a **fresh** Gmsh session:
   import (sew / make-solids / fix options on) -> ``occ.healShapes(tol, ...)`` -> if several
   solids: ``occ.fuse`` -> pick the surfaces to mesh (outer boundary of the solids, or every face
   when there are no solids) -> mesh at ``edge_length_m`` -> extract the triangles.
   Each attempt's mesh is then repaired at mesh level (see ``repair_mesh``) and ranked by
   (closed, fewest boundary edges, fewest non-manifold edges, smallest total filled-hole
   perimeter, smaller tolerance).  The ladder stops at the first attempt that is closed and
   manifold *without needing any hole filling*, when the time budget is exhausted, or after the
   last rung (so a result that needs patching is compared with what larger tolerances achieve).  Attempts that raise are recorded and skipped.
   ``heal=False`` runs only the plain import/mesh (no tolerance, no healing options).
3. *Mesh repair* (``repair_mesh``): weld coincident vertices (1e-6 * D_m), drop degenerate /
   duplicate triangles, make the orientation consistent, find boundary loops and fill SMALL
   holes, then orient outward.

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

import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .topology import mesh_stats, orient_consistent, orient_outward, triangle_areas

__all__ = ["CAD_EXTS", "STEP_EXTS", "IGES_EXTS", "import_cad", "repair_mesh"]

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
# Gmsh / OpenCASCADE attempt
# ---------------------------------------------------------------------------------------------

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


def _probe(gmsh: Any, path: str) -> dict[str, Any]:
    gmsh.initialize([], readConfigFiles=False, run=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("probe")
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
        return {"diag_mm": diag, "n_solids": n_vol, "n_faces": n_face}
    finally:
        gmsh.finalize()


def _attempt(gmsh: Any, path: str, edge_model: float, tol_mm: float | None,
             has_solids: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """One import + (heal) + (fuse) + mesh in a fresh Gmsh session.  Returns model-unit mesh."""
    heal = tol_mm is not None
    notes: dict[str, Any] = {"fused_solids": 0, "ignored_faces": 0}
    gmsh.initialize([], readConfigFiles=False, run=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.AbortOnError", 0)
        # NB: Geometry.OCCTargetUnit is deliberately NOT set (unreliable for IGES in a fresh process);
        # OpenCASCADE then yields millimetres for STEP and IGES.
        if heal:
            gmsh.option.setNumber("Geometry.Tolerance", tol_mm)
            # sewing / make-solids on import would turn existing solids into shells ("Could not make
            # solid"), so they are only enabled for files without solids (surface models, e.g. IGES)
            for opt in ("OCCFixDegenerated", "OCCFixSmallEdges", "OCCFixSmallFaces"):
                gmsh.option.setNumber(f"Geometry.{opt}", 1)
            for opt in ("OCCSewFaces", "OCCMakeSolids"):
                gmsh.option.setNumber(f"Geometry.{opt}", 0 if has_solids else 1)
        gmsh.model.add("cad")
        occ = gmsh.model.occ
        occ.importShapes(path, highestDimOnly=True)
        occ.synchronize()
        if heal:
            # for models that already have solids only the local fixes are applied (see above)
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
        gmsh.option.setNumber("Mesh.MeshSizeMax", edge_model)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        v, t = _extract_triangles(gmsh, faces)
        return v, t, notes
    finally:
        gmsh.finalize()


def _rank(info: dict[str, Any], tol_mm: float | None) -> tuple:
    """Lower is better: closed, boundary edges, non-manifold edges, total filled perimeter, tolerance."""
    st = info["stats"]
    filled = sum(h["perimeter_m"] for h in info["filled_holes"])
    return (0 if st["closed"] else 1, st["n_boundary_edges"], st["non_manifold_edges"], filled, tol_mm or 0.0)


def import_cad(path: str, edge_length_m: float, scale: float = 1.0, heal: bool = True,
               time_budget_s: float | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Import a STEP / IGES file as an outward-oriented triangle surface mesh in metres.

    ``edge_length_m``: target (maximum) edge length in metres of the final mesh.
    ``scale``: extra multiplier applied after the OpenCASCADE mm -> m conversion (default 1).
    ``heal``: run the healing tolerance ladder and mesh repair (see module docstring).
    ``time_budget_s``: no new ladder rung is started once this much time has elapsed.

    Returns ``(vertices (N, 3) float64, triangles (M, 3) int32, report)``.
    """
    import gmsh  # lazy: only needed for CAD import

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

    probe = _probe(gmsh, str(p))
    diag_mm = probe["diag_mm"]
    diag_m = diag_mm * unit

    if heal:
        hi = max(MIN_TOL_MM, MAX_TOL_EDGE_FRACTION * edge_model)
        rungs: list[float | None] = [None]  # first rung: plain import, no healing
        for r in TOL_LADDER:
            tol = float(min(max(r * diag_mm, MIN_TOL_MM), hi))
            if len(rungs) == 1 or tol > rungs[-1] * 1.0000001:
                rungs.append(tol)
    else:
        rungs = [None]

    attempts: list[dict[str, Any]] = []
    best: tuple | None = None  # (rank, v, t, info, tol, notes)
    for i, tol in enumerate(rungs):
        if i > 0 and time_budget_s is not None and time.monotonic() - t_start > time_budget_s:
            attempts.append({"tol_mm": tol, "ok": False, "error": "zaman bütçesi doldu, atlandı"})
            break
        t0 = time.monotonic()
        rec: dict[str, Any] = {"tol_mm": tol}
        try:
            v, t, notes = _attempt(gmsh, str(p), edge_model, tol, probe["n_solids"] > 0)
            vm = v * unit
            v2, t2, info = repair_mesh(vm, t, edge_length_m, diag_m)
            st = info["stats"]
            raw = mesh_stats(vm, t)
            rec.update(ok=True, boundary_edges_raw=int(raw["n_boundary_edges"]),
                       boundary_edges=int(st["n_boundary_edges"]), filled_holes=int(info["n_filled_holes"]),
                       non_manifold_edges=int(st["non_manifold_edges"]), closed=bool(st["closed"]),
                       n_triangles=int(st["n_triangles"]))
            rk = _rank(info, tol)
            if best is None or rk < best[0]:
                best = (rk, v2, t2, info, tol, notes)
        except Exception as exc:  # noqa: BLE001 - one failing tolerance must not abort the ladder
            rec.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        rec["seconds"] = round(time.monotonic() - t0, 2)
        attempts.append(rec)
        if rec.get("ok") and rec["closed"] and rec["filled_holes"] == 0:
            break  # closed without any patching: nothing to improve
    if best is None:
        errs = "; ".join(str(a.get("error")) for a in attempts)
        raise ValueError(f"CAD dosyasından ağ üretilemedi: {errs}")

    _, v, t, info, tol, notes = best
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
        "n_solids": int(probe["n_solids"]),
        "n_faces": int(probe["n_faces"]),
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
        "seconds": round(time.monotonic() - t_start, 2),
        "warnings": warnings,
    }
    return v, t, report
