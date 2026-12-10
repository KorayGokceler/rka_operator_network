"""A small synthetic fighter-like aircraft (ellipsoid fuselage, swept wings, two canted fins).

Used by tests and dry runs as a stand-in for the Austin PRIME model: same frame (x nose -> tail, y span,
z up), same region structure (wing, V fins, nose) at a size where a coarse mesh has only 1-3 thousand
unknowns.  Dimensions follow the 0.0155 scale model of PRIME (length ~0.233 m).
"""

from __future__ import annotations

import numpy as np

__all__ = ["standin_aircraft"]


def standin_aircraft(edge_length_m: float = 0.016, length_m: float = 0.233) -> tuple[np.ndarray, np.ndarray]:
    """Closed, outward-oriented triangle mesh ``(vertices (Nv,3) m, triangles (Nt,3) int32)``."""
    import gmsh

    from ..geometry.cad import _extract_triangles, repair_mesh

    s = length_m / 0.233
    gmsh.initialize([], readConfigFiles=False, run=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("standin")
        occ = gmsh.model.occ
        # fuselage: ellipsoid
        fus = occ.addSphere(0.115 * s, 0, 0, 1.0)
        occ.dilate([(3, fus)], 0.115 * s, 0, 0, 0.115 * s, 0.022 * s, 0.019 * s)  # semi-axes

        def poly_solid(pts_xy, z0, thick):
            pts = [occ.addPoint(x * s, y * s, z0 * s) for x, y in pts_xy]
            lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
            loop = occ.addCurveLoop(lines)
            surf = occ.addPlaneSurface([loop])
            out = occ.extrude([(2, surf)], 0, 0, thick * s)
            return [e for e in out if e[0] == 3][0]

        wing = poly_solid([(0.095, 0.0), (0.125, 0.11), (0.155, 0.11), (0.18, 0.0), (0.155, -0.11), (0.125, -0.11)],
                          -0.002, 0.004)
        fins = []
        for sg in (1.0, -1.0):
            p = [(0.190, 0.018 * sg, 0.004), (0.226, 0.018 * sg, 0.004), (0.232, 0.044 * sg, 0.028),
                 (0.205, 0.044 * sg, 0.028)]
            pts = [occ.addPoint(x * s, y * s, z * s) for x, y, z in p]
            lines = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
            surf = occ.addPlaneSurface([occ.addCurveLoop(lines)])
            # extrude along the plate normal (perpendicular to x and to the plate direction)
            d = np.array([0.0, 0.026 * sg, 0.024])
            nrm = np.array([0.0, -d[2], d[1]]) * sg
            nrm = nrm / np.linalg.norm(nrm) * 0.003 * s
            out = occ.extrude([(2, surf)], *nrm)
            fins.append([e for e in out if e[0] == 3][0])
        occ.fuse([(3, fus)], [wing] + fins)
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        faces = [tag for _, tag in gmsh.model.getBoundary(vols, combined=True, oriented=False, recursive=False)]
        gmsh.option.setNumber("Mesh.MeshSizeMax", edge_length_m)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.3 * edge_length_m)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        v, t = _extract_triangles(gmsh, faces)
    finally:
        gmsh.finalize()
    v, t, _ = repair_mesh(v, t, edge_length_m)
    return v, t
