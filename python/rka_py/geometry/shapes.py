"""Benchmark geometries (surface meshes): Gmsh OCC kernel for the primitives, an analytic
ring/zipper mesher for bodies of revolution (ogive, double ogive, almond, cone-sphere).

Coordinate systems
------------------
* sphere, cube: centred at the origin.
* plate: centred at the origin in the z = 0 plane (``length_x`` along x, ``length_y`` along y),
  normals +z.
* cylinder: axis along z, centred at the origin, closed with flat caps.
* ogive, double_ogive, almond, cone_sphere: bodies with their axis along **x**.  The sharp tip
  ("nose") points toward **+x**, so tip-on incidence is (theta, phi) = (90 deg, 0).  The almond
  is flat in z (its wide plane is the xy plane).

Reference dimensions
--------------------
The EMCC / Woo et al. (IEEE AP Magazine 35(1), 1993) benchmark bodies are only partly
reproduced from published figures; see the individual docstrings.  ``ogive`` follows the
published 5-12-13 geometry exactly (10 in long, 1 in radius, 22.62 deg tip half angle).
The ``almond`` is a *reconstruction* (length 9.936 in = 0.252374 m, 0.193333 height/width
ratio, 30 deg tip half angle); the exact piecewise formulas of Woo et al. should be
substituted if bit-exact EMCC data are required.
"""

from __future__ import annotations

import threading

import numpy as np

from .mesh_io import compact_mesh, write_msh
from .topology import orient_outward, triangle_normals

__all__ = ["SHAPES", "generate", "build_surface_mesh", "shape_defaults"]

INCH = 0.0254

# ---------------------------------------------------------------------------------------
# Shape catalogue (format of GET /api/geometries/shapes)
# ---------------------------------------------------------------------------------------
def _p(name: str, label: str, unit: str, default: float, minimum: float) -> dict:
    return {"name": name, "label": label, "unit": unit, "default": default, "min": minimum}


SHAPES: list[dict] = [
    {"shape": "sphere", "label": "Küre", "params": [_p("radius", "Yarıçap", "m", 1.0, 0)]},
    {
        "shape": "plate",
        "label": "Kare plaka",
        "params": [
            _p("length_x", "Uzunluk (x)", "m", 1.0, 0),
            _p("length_y", "Genişlik (y)", "m", 1.0, 0),
        ],
    },
    {"shape": "cube", "label": "Küp", "params": [_p("side", "Kenar uzunluğu", "m", 1.0, 0)]},
    {
        "shape": "cylinder",
        "label": "Silindir",
        "params": [_p("radius", "Yarıçap", "m", 0.5, 0), _p("height", "Yükseklik", "m", 1.0, 0)],
    },
    {
        "shape": "ogive",
        "label": "Ogive",
        "params": [
            _p("half_length", "Yarı uzunluk", "m", 5 * INCH, 0),
            _p("half_angle_deg", "Uç yarı açısı", "°", 22.62, 0),
        ],
    },
    {
        "shape": "double_ogive",
        "label": "Çift ogive",
        "params": [
            _p("front_length", "Ön ogive uzunluğu", "m", 3.5 * INCH, 0),
            _p("rear_length", "Arka ogive uzunluğu", "m", 6.5 * INCH, 0),
            _p("radius", "Azami yarıçap", "m", 1.0 * INCH, 0),
        ],
    },
    {"shape": "almond", "label": "NASA badem", "params": [_p("length", "Uzunluk", "m", 0.252374, 0)]},
    {
        "shape": "cone_sphere",
        "label": "Koni-küre",
        "params": [
            _p("sphere_radius", "Küre yarıçapı", "m", 0.058, 0),
            _p("cone_half_angle_deg", "Koni yarı açısı", "°", 7.0, 0),
        ],
    },
]

_MAX_PARAM = {"half_angle_deg": 89.0, "cone_half_angle_deg": 60.0}


def shape_defaults(shape: str) -> dict[str, float]:
    """Default parameter values of ``shape``."""
    for s in SHAPES:
        if s["shape"] == shape:
            return {p["name"]: float(p["default"]) for p in s["params"]}
    raise ValueError(f"unknown shape '{shape}'")


def _resolve_params(shape: str, params: dict | None) -> dict[str, float]:
    spec = next((s for s in SHAPES if s["shape"] == shape), None)
    if spec is None:
        names = ", ".join(s["shape"] for s in SHAPES)
        raise ValueError(f"unknown shape '{shape}' (valid: {names})")
    params = dict(params or {})
    valid = {p["name"]: p for p in spec["params"]}
    extra = set(params) - set(valid)
    if extra:
        raise ValueError(f"shape '{shape}': unknown parameter(s) {sorted(extra)}")
    out: dict[str, float] = {}
    for name, p in valid.items():
        val = float(params.get(name, p["default"]))
        if not np.isfinite(val) or val <= p["min"]:
            raise ValueError(f"parameter '{name}' must be > {p['min']} (got {val})")
        if name in _MAX_PARAM and val >= _MAX_PARAM[name]:
            raise ValueError(f"parameter '{name}' must be < {_MAX_PARAM[name]} (got {val})")
        out[name] = val
    return out


# ---------------------------------------------------------------------------------------
# Axisymmetric profile helpers (x along the axis, r = radius)
# ---------------------------------------------------------------------------------------
def _ogive_arc(x_max: float, x_tip: float, a: float, n: int = 60) -> np.ndarray:
    """Points (x, r) of a tangent-ogive arc from the max-radius point (x_max, a) to the tip."""
    length = abs(x_tip - x_max)
    big_r = (length**2 + a**2) / (2.0 * a)
    t = np.linspace(0.0, np.arcsin(length / big_r), n)
    sgn = 1.0 if x_tip > x_max else -1.0
    pts = np.column_stack([x_max + sgn * big_r * np.sin(t), a - big_r + big_r * np.cos(t)])
    pts[0] = (x_max, a)
    pts[-1] = (x_tip, 0.0)
    return pts


Segment = tuple  # ("spline", pts) | ("line", p0, p1)


def _cone_sphere_profile(r: float, alpha_deg: float, n: int = 60) -> list[Segment]:
    al = np.radians(alpha_deg)
    apex = r / np.sin(al)
    t0 = np.array([r * np.sin(al), r * np.cos(al)])  # tangent point sphere/cone
    # sphere arc from the rear pole (-r, 0) to the tangent point
    ang = np.linspace(np.pi, np.arccos(t0[0] / r), n)  # angle from +x axis
    arc = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    arc[0] = (-r, 0.0)
    arc[-1] = t0
    total = r + apex
    shift = -total / 2.0 + r  # centre bbox: rear pole at -total/2
    prof: list[Segment] = [("spline", arc), ("line", t0, np.array([apex, 0.0]))]
    return _shift_profile(prof, shift)


def _shift_profile(prof: list[Segment], dx: float) -> list[Segment]:
    out: list[Segment] = []
    for seg in prof:
        if seg[0] == "spline":
            out.append(("spline", seg[1] + np.array([dx, 0.0])))
        else:
            out.append(("line", seg[1] + np.array([dx, 0.0]), seg[2] + np.array([dx, 0.0])))
    return out


# Almond reconstruction parameters (fractions of the length / dimensionless)
ALMOND_HEIGHT_RATIO = 0.193333  # z-extent / y-extent of every cross section (ellipse)
ALMOND_TIP_HALF_ANGLE_DEG = 30.0
ALMOND_X_MAX_FRAC = 0.416568  # distance of the widest section from the tip / length
ALMOND_HALF_WIDTH_FRAC = 0.1  # max half-width / length


def almond_half_width(s: np.ndarray, length: float) -> np.ndarray:
    """Half width w(s) of the almond plan form; s = distance from the sharp tip (0..length)."""
    s = np.asarray(s, dtype=float)
    xm = ALMOND_X_MAX_FRAC * length
    wm = ALMOND_HALF_WIDTH_FRAC * length
    m = np.tan(np.radians(ALMOND_TIP_HALF_ANGLE_DEG))
    t = np.clip(s / xm, 0, 1)
    front = xm * (m * (t - 2 * t**2 + t**3)) + wm * (3 * t**2 - 2 * t**3)  # Hermite
    # rear: ellipse w = wm*sqrt(1-((s-xm)/(L-xm))^2)
    u = np.clip((s - xm) / (length - xm), 0, 1)
    rear = wm * np.sqrt(1.0 - u**2)
    return np.where(s <= xm, front, rear)


def _almond_profile(length: float, n: int = 50) -> list[Segment]:
    xm = ALMOND_X_MAX_FRAC * length
    wm = ALMOND_HALF_WIDTH_FRAC * length
    t = np.linspace(0.0, 1.0, n) ** 1.3  # cluster samples near the tip
    s1 = xm * t
    w1 = almond_half_width(s1, length)
    ang = np.linspace(0.0, np.pi / 2, n)
    s2 = xm + (length - xm) * np.sin(ang)
    w2 = wm * np.cos(ang)
    w1[0] = 0.0
    w2[-1] = 0.0
    # axis x: tip at +x -> x = length/2 - s
    p1 = np.column_stack([length / 2 - s1, w1])  # tip -> max
    p2 = np.column_stack([length / 2 - s2, w2])  # max -> rear end
    return [("spline", p1), ("spline", p2)]


# ---------------------------------------------------------------------------------------
# Own mesher for bodies of revolution (ring / zipper triangulation, near-uniform edges)
# ---------------------------------------------------------------------------------------
def _profile_polyline(prof: list[Segment]) -> np.ndarray:
    pts: list[np.ndarray] = []
    for seg in prof:
        if seg[0] == "spline":
            pts.append(seg[1] if not pts else seg[1][1:])
        else:
            pts.append(np.asarray([seg[1], seg[2]])[(0 if not pts else 1):])
    return np.vstack(pts)


def _revolved_mesh(
    poly: np.ndarray, h: float, z_ratio: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the surface obtained by revolving ``poly`` ((x, r) points, r = 0 at both ends)
    around the x axis; the cross sections are ellipses with semi-axes (r, z_ratio * r).

    Rings are spaced ~0.87 h along the meridian, each ring carries ~perimeter/h points, and
    consecutive rings are joined by a zipper triangulation (edges close to h everywhere).
    """
    poly = np.asarray(poly, dtype=float)
    seg = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n_rings = max(2, int(round(total / (0.866 * h))))
    s_ring = np.linspace(0.0, total, n_rings + 1)[1:-1]
    x_r = np.interp(s_ring, cum, poly[:, 0])
    r_r = np.interp(s_ring, cum, poly[:, 1])

    # perimeter parametrization of the unit ellipse (1, q): fraction u -> angle phi
    q = float(z_ratio)
    phi_tab = np.linspace(0.0, 2 * np.pi, 8001)
    ds = np.hypot(np.sin(phi_tab), q * np.cos(phi_tab))
    arc = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(phi_tab))])
    unit_perimeter = arc[-1]
    u_tab = arc / unit_perimeter

    verts = [np.array([[poly[0, 0], 0.0, 0.0]])]
    ring_u: list[np.ndarray] = []
    ring_start: list[int] = []
    count = 1
    for j, (xj, rj) in enumerate(zip(x_r, r_r)):
        n = max(3, int(round(rj * unit_perimeter / h)))
        u = (np.arange(n) + (0.5 if j % 2 else 0.0)) / n
        phi = np.interp(u, u_tab, phi_tab)
        verts.append(
            np.column_stack([np.full(n, xj), rj * np.cos(phi), rj * q * np.sin(phi)])
        )
        ring_u.append(u)
        ring_start.append(count)
        count += n
    verts.append(np.array([[poly[-1, 0], 0.0, 0.0]]))
    pole1 = count
    tris: list[np.ndarray] = []

    def fan(pole: int, start: int, n: int) -> np.ndarray:
        k = np.arange(n)
        return np.column_stack([np.full(n, pole), start + k, start + (k + 1) % n])

    tris.append(fan(0, ring_start[0], len(ring_u[0])))
    tris.append(fan(pole1, ring_start[-1], len(ring_u[-1])))
    for j in range(len(ring_u) - 1):
        ua, ub = ring_u[j], ring_u[j + 1]
        na, nb = ua.size, ub.size
        ev_u = np.concatenate([ua[1:], [ua[0] + 1.0], ub[1:], [ub[0] + 1.0]])
        ev_t = np.concatenate([np.zeros(na, int), np.ones(nb, int)])  # 0: advance A, 1: advance B
        order = np.argsort(ev_u, kind="stable")
        et = ev_t[order]
        ca = np.cumsum(et == 0) - (et == 0)  # a-events before this one
        cb = np.cumsum(et == 1) - (et == 1)
        a0, b0 = ring_start[j], ring_start[j + 1]
        isa = et == 0
        A_cur, A_next = a0 + ca % na, a0 + (ca + 1) % na
        B_cur, B_next = b0 + cb % nb, b0 + (cb + 1) % nb
        t_a = np.column_stack([A_cur, A_next, B_cur])[isa]
        t_b = np.column_stack([A_cur, B_next, B_cur])[~isa]
        tris += [t_a, t_b]
    return np.vstack(verts), np.vstack(tris).astype(np.int64)


ICOSA_EDGE = 1.16  # mean edge of a geodesic sphere ~ 1.16 * radius / n_div


def icosphere(radius: float, n_div: int) -> tuple[np.ndarray, np.ndarray]:
    """Geodesic sphere: icosahedron with every edge divided into ``n_div`` segments and projected
    onto the sphere.  20 n_div^2 triangles, mean edge length ~ 1.16 * radius / n_div, outward
    oriented."""
    n = int(n_div)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    base = np.array(
        [[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0], [0, -1, phi], [0, 1, phi],
         [0, -1, -phi], [0, 1, -phi], [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]],
        dtype=float,
    )
    base /= np.linalg.norm(base[0])
    faces = np.array(
        [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
         [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
         [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    )
    ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (ii + jj) <= n
    gi, gj = ii[keep], jj[keep]  # grid nodes (i, j), k = n - i - j
    idx = -np.ones((n + 1, n + 1), dtype=np.int64)
    idx[gi, gj] = np.arange(gi.size)
    up_i, up_j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = (up_i + up_j) <= n - 1
    ui, uj = up_i[m], up_j[m]
    tri_up = np.column_stack([idx[ui, uj], idx[ui + 1, uj], idx[ui, uj + 1]])
    dm = (up_i + up_j) <= n - 2
    di, dj = up_i[dm], up_j[dm]
    tri_dn = np.column_stack([idx[di + 1, dj], idx[di + 1, dj + 1], idx[di, dj + 1]])
    local_tri = np.vstack([tri_up, tri_dn])
    bary = np.column_stack([gi, gj, n - gi - gj]) / n
    pts_all, tri_all, off = [], [], 0
    for f in faces:
        p = bary @ base[f]
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        pts_all.append(p)
        tri_all.append(local_tri + off)
        off += p.shape[0]
    pts = np.vstack(pts_all)
    tri = np.vstack(tri_all)
    key = np.round(pts * 1e9).astype(np.int64)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    ks = key[order]
    new = np.ones(ks.shape[0], dtype=bool)
    new[1:] = np.any(ks[1:] != ks[:-1], axis=1)
    gid = np.cumsum(new) - 1
    inv = np.empty(pts.shape[0], dtype=np.int64)
    inv[order] = gid
    verts = pts[order][new] * float(radius)
    return verts, inv[tri]


def _revolved_shape_mesh(shape: str, p: dict[str, float], h: float) -> tuple[np.ndarray, np.ndarray]:
    ratio = 1.0
    if shape == "sphere":
        return icosphere(p["radius"], max(1, int(np.ceil(ICOSA_EDGE * p["radius"] / h))))
    elif shape == "ogive":
        a = p["half_length"] * np.tan(np.radians(p["half_angle_deg"]) / 2.0)
        prof = [
            ("spline", _ogive_arc(0.0, -p["half_length"], a, 2000)[::-1]),
            ("spline", _ogive_arc(0.0, +p["half_length"], a, 2000)),
        ]
    elif shape == "double_ogive":
        x_max = (p["rear_length"] - p["front_length"]) / 2.0
        prof = [
            ("spline", _ogive_arc(x_max, x_max - p["rear_length"], p["radius"], 2000)[::-1]),
            ("spline", _ogive_arc(x_max, x_max + p["front_length"], p["radius"], 2000)),
        ]
    elif shape == "almond":
        prof = _almond_profile(p["length"], 2000)
        ratio = ALMOND_HEIGHT_RATIO
    else:  # cone_sphere
        prof = _cone_sphere_profile(p["sphere_radius"], p["cone_half_angle_deg"], 2000)
    poly = _profile_polyline(prof)
    # the almond profile runs tip (+x) -> rear; ogive/cone profiles run rear -> tip: both are fine
    return _revolved_mesh(poly, h, ratio)


# ---------------------------------------------------------------------------------------
# gmsh drivers
# ---------------------------------------------------------------------------------------
MAX_EDGE_FACTOR = 1.25  # build_surface_mesh keeps max edge <= this * edge_length_m (best effort)
_GMSH_LOCK = threading.RLock()
_REVOLVED = {"sphere", "ogive", "double_ogive", "almond", "cone_sphere"}


def _build_cad(gmsh, shape: str, p: dict[str, float]) -> None:
    occ = gmsh.model.occ
    if shape == "sphere":
        occ.addSphere(0, 0, 0, p["radius"])
    elif shape == "plate":
        occ.addRectangle(-p["length_x"] / 2, -p["length_y"] / 2, 0.0, p["length_x"], p["length_y"])
    elif shape == "cube":
        s = p["side"]
        occ.addBox(-s / 2, -s / 2, -s / 2, s, s, s)
    elif shape == "cylinder":
        occ.addCylinder(0, 0, -p["height"] / 2, 0, 0, p["height"], p["radius"])
    else:  # pragma: no cover - guarded by _resolve_params
        raise ValueError(shape)
    occ.synchronize()


def _gmsh_surface_mesh(shape: str, p: dict[str, float], h: float) -> tuple[np.ndarray, np.ndarray]:
    import gmsh  # imported lazily: only needed for generation

    with _GMSH_LOCK:
        gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.AbortOnError", 0)
            gmsh.model.add(shape)
            _build_cad(gmsh, shape, p)
            for dim_tag in gmsh.model.getEntities(0):
                gmsh.model.mesh.setSize([dim_tag], h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.Algorithm", 6)  # frontal-Delaunay
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
            etypes, _, enodes = gmsh.model.mesh.getElements(2)
            tri_tags = [
                np.asarray(n, dtype=np.int64).reshape(-1, 3)
                for et, n in zip(etypes, enodes)
                if et == 2
            ]
            if not tri_tags:
                raise RuntimeError("gmsh produced no surface triangles")
            tri_tags = np.concatenate(tri_tags)
            lut = np.full(int(np.max(tags)) + 1, -1, dtype=np.int64)
            lut[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
            tri = lut[tri_tags]
        finally:
            gmsh.finalize()
    return compact_mesh(coords, tri)


def build_surface_mesh(
    shape: str, params: dict | None, edge_length_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generate and orient a surface mesh; returns (vertices (Nv,3) float64, triangles (Nt,3) int32).

    Closed surfaces are oriented with outward normals; the plate gets +z normals.  The mesh is
    refined iteratively (best effort) so that the longest edge does not exceed
    ``MAX_EDGE_FACTOR * edge_length_m`` (1.25); this is impossible when the requested edge is
    larger than the geometry itself.
    """
    h = float(edge_length_m)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("edge_length_m must be positive")
    p = _resolve_params(shape, params)
    # The mesh generators only aim at the requested edge length on average.  Re-mesh with a
    # corrected target until the longest edge is within MAX_EDGE_FACTOR * edge_length_m.
    best = None
    h_try = h
    for _ in range(6):
        if shape in _REVOLVED:
            v, t = _revolved_shape_mesh(shape, p, h_try)
        else:
            v, t = _gmsh_surface_mesh(shape, p, h_try)
        d = v[t[:, [0, 1, 2]]] - v[t[:, [1, 2, 0]]]
        max_edge = float(np.sqrt(np.einsum("ijk,ijk->ij", d, d)).max())
        if best is None or max_edge < best[0]:
            best = (max_edge, v, t)
        if max_edge <= MAX_EDGE_FACTOR * h:
            break
        h_try *= max(0.5, 0.95 * MAX_EDGE_FACTOR * h / max_edge)
    _, v, t = best
    t = orient_outward(v, t).astype(np.int32)
    if shape == "plate":
        nz = triangle_normals(v, t)[:, 2]
        if np.mean(nz) < 0:
            t = t[:, [0, 2, 1]].copy()
    return v, t


def generate(shape: str, params: dict, edge_length_m: float, out_path: str) -> None:
    """Build ``shape`` with target mesh edge length ``edge_length_m`` and write a Gmsh MSH v4.1
    ASCII file containing only the surface triangles.

    Thread-safe (serialized by a lock; gmsh is initialized and finalized on every call, without
    signal handlers so it also works outside the main thread).  Raises ``ValueError`` for an
    unknown shape or invalid parameters.
    """
    v, t = build_surface_mesh(shape, params, edge_length_m)
    write_msh(out_path, v, t, name=shape)
