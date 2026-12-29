"""A small fixed-wing pusher UAV (2 m span, conventional tail on a boom), built parametrically with Gmsh/OCC.

Baseline: the proportions of the "Euclid" UAV of Kapoulas et al., Drones 2023, 7(1), 39 (RCS at 8.7-9.65 GHz) and Appl. Sci.
2022, 12(18), 9328.  Stated there: span 2 m, wing area 0.35 m^2, overall length 1.15 m, straight trailing edge, geometric twist,
winglets, pusher motor on the wing.  Everything else was read off the published 3-view (about +-5 mm), so this is a look-alike
for simulation, not the authors' CAD.  Our assumptions: NACA 4-digit sections, twist angle, propeller blade shape, blunt trailing
edges (``te_thickness``).  ``camera_d`` is an optional extra that the published UAV does not have.

Frame: x aft (nose tip at x = 0), y starboard, z up (z = 0 at the nose tip).  Metres.  Every design is a new CAD body and mesh
(the triangle count and connectivity differ between designs).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from .morph import ParamSpec
from .slivers import remove_slivers

BOOM_Z = -0.039        # boom axis height, m
CAMERA_MIN = 0.035     # smaller camera_d means "no camera"

__all__ = ["UavSpec", "UAV_PARAMS", "UAV_WIDE_PARAMS", "UAV_REGION_NAMES", "UavMesher", "uav_mesher", "generic_uav", "uav_regions", "spec_from_params"]


@dataclass(frozen=True)
class UavSpec:
    # wing
    span: float = 2.0                  # tip to tip, without the outward lean of the winglets
    root_chord: float = 0.21           # constant up to the taper break
    tip_chord: float = 0.085
    break_frac: float = 0.476          # taper break / half-span
    te_sweep_deg: float = 0.0          # sweep of the straight trailing edge (positive: aft)
    twist_deg: float = -2.0            # tip relative to root (negative: washout)
    dihedral_deg: float = 0.0          # whole wing
    dihedral_outer_deg: float = 0.0    # additional, outboard of the break
    camber: float = 0.045
    thickness: float = 0.10
    winglet_h: float = 0.08
    winglet_cant_deg: float = 20.0     # lean from the vertical, outward
    winglet_taper: float = 0.6
    wing_z: float = 0.062
    wing_te_offset: float = -0.033     # wing trailing edge relative to the aft end of the fuselage
    # fuselage
    fuse_length: float = 0.533
    fuse_height: float = 0.169
    fuse_width: float = 0.090
    nose_fullness: float = 1.0         # > 1: blunter nose, < 1: more pointed
    fuse_box: float = 4.0              # superellipse exponent of the centre section (2: ellipse)
    # boom and tail
    length: float = 1.15               # nose tip to fin trailing edge
    boom_d: float = 0.019
    htail_span: float = 0.49
    htail_chord: float = 0.126
    htail_taper: float = 0.5
    htail_inc_deg: float = 0.0         # incidence (all-moving tail; positive: leading edge up)
    vtail_h: float = 0.165
    vtail_chord: float = 0.18
    vtail_taper: float = 0.5
    # propulsion
    pylon_h: float = 0.066
    prop_d: float = 0.196
    prop_pitch_deg: float = 0.0        # added to the pitch of every blade section
    prop_angle_deg: float = 90.0       # azimuth of the two-blade propeller (90: blades vertical)
    # optional payload: no camera below CAMERA_MIN
    camera_d: float = 0.0
    camera_x: float = 0.33             # position / fuselage length
    te_thickness: float = 0.0012

    @property
    def wing_te_x(self) -> float:
        return self.fuse_length + self.wing_te_offset

    @property
    def motor_z(self) -> float:
        return self.wing_z + self.pylon_h - 0.029

    def problems(self) -> list[str]:
        """Reasons why this design is not buildable (empty: fine)."""
        out = []
        if self.motor_z - 0.5 * self.prop_d < BOOM_Z + 0.5 * self.boom_d + 0.004:
            out.append("propeller hits the boom")
        if self.length - self.vtail_chord - self.fuse_length < 0.10:
            out.append("tail too close to the fuselage")
        if self.break_frac * self.span < self.fuse_width + 0.05:
            out.append("taper break inside the fuselage")
        if self.wing_z > 0.47 * self.fuse_height:
            out.append("wing above the fuselage")
        if 0.5 * self.prop_d * np.tan(np.radians(self.te_sweep_deg)) > 0.045:
            out.append("propeller hits the wing")
        if self.camera_d >= CAMERA_MIN:                       # the ball must reach clearly into the fuselage
            bottom = _fuselage_lines(np.array([self.camera_x]), self.nose_fullness, self.fuse_box)[0, 2]
            if 0.28 * self.camera_d - 0.40 * self.fuse_height < bottom * self.fuse_height + 0.004:
                out.append("camera does not touch the fuselage")
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def wing_area(self) -> float:
        b = 0.5 * self.span
        return 2 * b * (self.break_frac * self.root_chord
                        + (1 - self.break_frac) * 0.5 * (self.root_chord + self.tip_chord))


# design space (absolute values); invalid combinations are rejected by UavSpec.problems()
UAV_PARAMS: tuple[ParamSpec, ...] = (
    # wing (14)
    ParamSpec("span", 1.7, 2.3, "m", "wing span"),
    ParamSpec("root_chord", 0.18, 0.24, "m", "inner wing chord"),
    ParamSpec("tip_chord", 0.065, 0.12, "m", "tip chord"),
    ParamSpec("break_frac", 0.35, 0.60, "-", "start of the taper / half-span"),
    ParamSpec("te_sweep_deg", -6.0, 8.0, "deg", "trailing edge sweep"),
    ParamSpec("twist_deg", -4.0, 0.0, "deg", "tip twist (washout)"),
    ParamSpec("dihedral_deg", 0.0, 4.0, "deg", "wing dihedral"),
    ParamSpec("dihedral_outer_deg", 0.0, 6.0, "deg", "extra dihedral of the outer panel"),
    ParamSpec("camber", 0.02, 0.06, "-", "airfoil camber / chord"),
    ParamSpec("thickness", 0.09, 0.13, "-", "airfoil thickness / chord"),
    ParamSpec("winglet_h", 0.05, 0.12, "m", "winglet height"),
    ParamSpec("winglet_cant_deg", 5.0, 40.0, "deg", "winglet lean from the vertical"),
    ParamSpec("winglet_taper", 0.45, 0.80, "-", "winglet tip chord / wing tip chord"),
    ParamSpec("wing_z", 0.050, 0.070, "m", "wing height on the fuselage"),
    # fuselage (5)
    ParamSpec("fuse_length", 0.47, 0.60, "m", "fuselage length (the wing and the motor move with its aft end)"),
    ParamSpec("fuse_width", 0.075, 0.105, "m", "fuselage width"),
    ParamSpec("fuse_height", 0.155, 0.195, "m", "fuselage height"),
    ParamSpec("nose_fullness", 0.75, 1.30, "-", "nose bluntness"),
    ParamSpec("fuse_box", 2.4, 5.0, "-", "cross-section: 2 ellipse ... 5 rounded box"),
    # boom and tail (9)
    ParamSpec("length", 1.0, 1.3, "m", "overall length (boom)"),
    ParamSpec("boom_d", 0.014, 0.025, "m", "boom diameter"),
    ParamSpec("htail_span", 0.40, 0.58, "m", "horizontal tail span"),
    ParamSpec("htail_chord", 0.10, 0.15, "m", "horizontal tail root chord"),
    ParamSpec("htail_taper", 0.40, 0.80, "-", "horizontal tail tip / root chord"),
    ParamSpec("htail_inc_deg", -6.0, 6.0, "deg", "horizontal tail incidence"),
    ParamSpec("vtail_h", 0.13, 0.20, "m", "fin height"),
    ParamSpec("vtail_chord", 0.14, 0.21, "m", "fin root chord"),
    ParamSpec("vtail_taper", 0.40, 0.80, "-", "fin tip / root chord"),
    # propulsion (4)
    ParamSpec("pylon_h", 0.060, 0.085, "m", "motor pylon height"),
    ParamSpec("prop_d", 0.16, 0.22, "m", "propeller diameter"),
    ParamSpec("prop_pitch_deg", -6.0, 10.0, "deg", "propeller pitch change"),
    ParamSpec("prop_angle_deg", 0.0, 180.0, "deg", "propeller azimuth"),
    # payload (2)
    ParamSpec("camera_d", 0.0, 0.08, "m", "camera ball diameter (below 0.035: none)"),
    ParamSpec("camera_x", 0.25, 0.55, "-", "camera position / fuselage length"),
)
# generic-uav-v2: the same 34 parameters over a 1.8 - 5 times wider box (the family is built larger by the profile's ``scale``)
_WIDE = {
    "span": (1.4, 2.6), "root_chord": (0.15, 0.30), "tip_chord": (0.04, 0.16), "break_frac": (0.25, 0.75), "te_sweep_deg": (-15.0, 20.0),
    "twist_deg": (-8.0, 3.0), "dihedral_deg": (-3.0, 8.0), "dihedral_outer_deg": (-4.0, 12.0), "camber": (0.0, 0.08),
    "thickness": (0.07, 0.18), "winglet_h": (0.03, 0.22), "winglet_cant_deg": (0.0, 70.0), "winglet_taper": (0.30, 0.95),
    "wing_z": (0.040, 0.080), "fuse_length": (0.40, 0.75), "fuse_width": (0.06, 0.14), "fuse_height": (0.12, 0.25),
    "nose_fullness": (0.50, 1.80), "fuse_box": (2.0, 6.0), "length": (0.90, 1.60), "boom_d": (0.012, 0.035),
    "htail_span": (0.30, 0.80), "htail_chord": (0.07, 0.20), "htail_taper": (0.30, 1.0), "htail_inc_deg": (-10.0, 10.0),
    "vtail_h": (0.08, 0.30), "vtail_chord": (0.10, 0.28), "vtail_taper": (0.30, 1.0), "pylon_h": (0.050, 0.110),
    "prop_d": (0.12, 0.28), "prop_pitch_deg": (-12.0, 20.0), "prop_angle_deg": (0.0, 180.0), "camera_d": (0.0, 0.12),
    "camera_x": (0.20, 0.70),
}
UAV_WIDE_PARAMS: tuple[ParamSpec, ...] = tuple(ParamSpec(p.name, *_WIDE[p.name], *(getattr(p, f.name) for f in fields(p)[3:]))
                                               for p in UAV_PARAMS)
UAV_REGION_NAMES = ("fuselage", "wing", "winglets", "propulsion", "boom", "tail")

def _fuselage_lines(xi: np.ndarray, fullness: float = 1.0, box: float = 4.0) -> np.ndarray:
    """Rows (xi, top z / H, bottom z / H, half-width / (W / 2), superellipse exponent) at x / L = ``xi``.

    Smooth fits (within ~3 mm) of the outline measured on the published side and top views; the parts hidden by the wing
    and the pylon are faired.  Exponent 2 is an ellipse (nose), 4 a rounded box (centre section)."""
    fwd = 1.0 - np.clip(1.0 - xi / 0.68, 0.0, 1.0) ** (2.1 * fullness)
    aft = np.clip((xi - 0.68) / 0.32, 0.0, 1.0) ** 2
    tip = 0.012 * np.clip(1.0 - xi / 0.05, 0.0, 1.0)
    top, bot = 0.5 * fwd - 0.19 * aft + tip, -(0.495 * fwd - 0.165 * aft + tip)
    hw = 1.0 - np.clip(1.0 - xi / 0.26, 0.0, 1.0) ** (2.0 * fullness) - 0.17 * np.clip((xi - 0.6) / 0.4, 0.0, 1.0) ** 2 + 3 * tip
    return np.c_[xi, top, bot, hw, 2.0 + (box - 2.0) * np.clip(xi / 0.5, 0.0, 1.0)]


_FUSE_STATIONS = np.array([0.0, 0.03, 0.08, 0.15, 0.24, 0.35, 0.48, 0.62, 0.76, 0.89, 1.0])


def _airfoil(camber: float, thick: float, te: float, n: int = 26) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower (x, z) of a unit-chord NACA 4-digit section (camber at 0.4), LE -> TE, TE thickness ``te``."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * thick * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4) + 0.5 * te * x
    p = 0.4
    zc = np.where(x < p, camber / p**2 * (2 * p * x - x**2), camber / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    return np.c_[x, zc + yt], np.c_[x, zc - yt]


def generic_uav(edge_length_m: float = 3.1e-3, spec: UavSpec | None = None,
                small_factor: float = 0.6, *, union: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Closed, outward-oriented surface mesh ``(vertices (Nv,3) m, triangles (Nt,3) int32)`` of the UAV.

    ``edge_length_m``: target edge (lambda / 10 at 9.65 GHz = 3.1 mm); ``small_factor``: smallest edge relative to it.
    ``union=False``: the parts are meshed one by one without the (slow) boolean union.  They overlap inside the body, so this
    mesh is for looking at the shape only, and it does not notice parts that do not touch."""
    import gmsh

    from .cad import _extract_triangles, repair_mesh
    from .meshops import refine_long_edges

    sp = spec or UavSpec()
    if sp.problems():
        raise ValueError("; ".join(sp.problems()))
    gmsh.initialize([], readConfigFiles=False, run=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("uav")
        occ = gmsh.model.occ

        def section(cam: float, th: float, chord: float, origin, ex, ez) -> int:
            """Airfoil wire: LE at ``origin``, chord along ``ex``, thickness along ``ez``."""
            o, ex, ez = (np.asarray(q, dtype=float) for q in (origin, ex, ez))
            up, lo = _airfoil(cam, th, sp.te_thickness / chord)
            P = [occ.addPoint(*(o + chord * (a * ex + b * ez))) for a, b in up]
            Q = [P[0]] + [occ.addPoint(*(o + chord * (a * ex + b * ez))) for a, b in lo[1:]]
            return occ.addWire([occ.addSpline(P), occ.addLine(P[-1], Q[-1]), occ.addSpline(Q[::-1])], checkClosed=True)

        def loft(wires: list[int], ruled: bool = True) -> tuple[int, int]:
            return [e for e in occ.addThruSections(wires, makeSolid=True, makeRuled=ruled) if e[0] == 3][0]

        # wing with winglets: one loft from winglet tip to winglet tip
        half, cant, yb = 0.5 * sp.span, np.radians(sp.winglet_cant_deg), 0.5 * sp.break_frac * sp.span
        d1 = np.radians(sp.dihedral_deg)
        d2 = d1 + np.radians(sp.dihedral_outer_deg)
        zb1 = sp.wing_z + yb * np.tan(d1)
        c, tw, z = sp.tip_chord, np.radians(sp.twist_deg), zb1 + (half - yb) * np.tan(d2)
        sec = [(yb, zb1, sp.root_chord, 0.0, 0.0), (half, z, c, tw, 0.5 * (0.5 * np.pi - cant)),
               (half + sp.winglet_h * np.sin(cant), z + sp.winglet_h * np.cos(cant), sp.winglet_taper * c, tw,
                0.5 * np.pi - cant)]

        def wing_wire(s: int, y: float, z: float, c: float, tw: float, roll: float) -> int:
            # the trailing edge is a straight line in the plan view; ``roll`` turns the section plane into the winglet
            ex = np.array([np.cos(tw), 0.0, -np.sin(tw)])
            ez0 = np.array([np.sin(tw), 0.0, np.cos(tw)])
            ez = np.cos(roll) * ez0 + np.array([0.0, -s * np.sin(roll), 0.0])
            return section(sp.camber, sp.thickness, c, np.array([sp.wing_te_x + y * np.tan(np.radians(sp.te_sweep_deg)), s * y, z]) - c * ex, ex, ez)

        wing = loft([wing_wire(-1, *q) for q in sec[::-1]] + [wing_wire(1, 0.0, sp.wing_z, sp.root_chord, 0.0, 0.0)]
                    + [wing_wire(1, *q) for q in sec])

        # fuselage: smooth loft of superellipses
        w = []
        for xi, top, bot, hw, ne in _fuselage_lines(_FUSE_STATIONS, sp.nose_fullness, sp.fuse_box):
            a, b = 0.5 * sp.fuse_width * hw, 0.5 * sp.fuse_height * (top - bot)
            zc, x = 0.5 * sp.fuse_height * (top + bot), xi * sp.fuse_length
            t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            cs, sn = np.cos(t), np.sin(t)
            yy, zz = np.sign(cs) * np.abs(cs) ** (2 / ne), np.sign(sn) * np.abs(sn) ** (2 / ne)
            P = [occ.addPoint(x, a * p, zc + b * q) for p, q in zip(yy, zz)]
            w.append(occ.addWire([occ.addBSpline(P + [P[0]])], checkClosed=True))
        fuse = loft(w, ruled=False)

        # motor pylon on the wing, motor, shaft, hub, two-blade propeller
        zt, zm, xe = sp.wing_z + sp.pylon_h, sp.motor_z, sp.wing_te_x + 0.006
        prof = [(xe - 0.135, sp.wing_z), (xe - 0.05, zt), (xe, zt), (xe, sp.wing_z - 0.012), (xe - 0.10, sp.wing_z - 0.012)]
        P = [occ.addPoint(x, -0.013, z) for x, z in prof]
        face = occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(P[i], P[(i + 1) % 5]) for i in range(5)])])
        pylon = [e for e in occ.extrude([(2, face)], 0, 0.026, 0) if e[0] == 3][0]
        xp = xe + 0.054
        motor = (3, occ.addCylinder(xe - 0.004, 0, zm, 0.040, 0, 0, 0.014))
        shaft = (3, occ.addCylinder(xe + 0.030, 0, zm, xp - xe - 0.022, 0, 0, 0.004))
        hub = (3, occ.addCylinder(xp - 0.006, 0, zm, 0.012, 0, 0, 0.009))
        blades, R = [], 0.5 * sp.prop_d
        for s in (0, 1):
            q = np.radians(sp.prop_angle_deg) + s * np.pi
            er, et = np.array([0, np.cos(q), np.sin(q)]), np.array([0, -np.sin(q), np.cos(q)])
            ww = []
            for r, ch, pitch in ((0.003, 0.014, 40.0), (0.35 * R, 0.022, 34.0), (0.75 * R, 0.018, 20.0), (R, 0.009, 14.0)):
                b = np.radians(pitch + sp.prop_pitch_deg)
                ex = np.cos(b) * et + np.sin(b) * np.array([1.0, 0, 0])
                ez = -np.sin(b) * et + np.cos(b) * np.array([1.0, 0, 0])
                ww.append(section(0.0, 0.14, ch, np.array([xp, 0, zm]) + r * er - 0.5 * ch * ex, ex, ez))
            blades.append(loft(ww))

        # boom, fin, horizontal tail
        zb, L = BOOM_Z, sp.length
        boom = (3, occ.addCylinder(sp.fuse_length - 0.05, 0, zb, L - 0.03 - sp.fuse_length + 0.05, 0, 0, 0.5 * sp.boom_d))
        ex, ey, ez = np.eye(3)
        fin = loft([section(0.0, 0.08, c, (L - c, 0, z), ex, ey)
                    for z, c in ((zb, sp.vtail_chord), (zb + 0.012 + sp.vtail_h, sp.vtail_taper * sp.vtail_chord))])
        hte, hs, a = L - 0.042, 0.5 * sp.htail_span, np.radians(sp.htail_inc_deg)
        hx, hz = np.array([np.cos(a), 0.0, -np.sin(a)]), np.array([np.sin(a), 0.0, np.cos(a)])
        piv = np.array([hte - 0.5 * sp.htail_chord, 0.0, zb + 0.009])          # turned about its mid-chord line
        tail = loft([section(0.0, 0.08, c, piv + (0.5 * sp.htail_chord - c) * hx + yy * ey, hx, hz)
                     for yy, c in ((-hs, sp.htail_taper * sp.htail_chord), (0.0, sp.htail_chord),
                                   (hs, sp.htail_taper * sp.htail_chord))])

        parts = [wing, pylon, motor, shaft, hub, *blades, boom, fin, tail]
        if sp.camera_d >= CAMERA_MIN:
            parts.append((3, occ.addSphere(sp.camera_x * sp.fuse_length, 0, -0.40 * sp.fuse_height - 0.22 * sp.camera_d,
                                           0.5 * sp.camera_d)))
        if union:
            occ.fuse([fuse], parts)
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if union and len(vols) != 1:
            raise RuntimeError(f"UAV union gave {len(vols)} volumes")
        faces = [tag for _, tag in gmsh.model.getBoundary(vols, combined=union, oriented=False, recursive=False)]
        for k, val in (("MeshSizeMax", edge_length_m), ("MeshSizeMin", small_factor * edge_length_m),
                       ("MeshSizeFromCurvature", 0), ("MeshSizeExtendFromBoundary", 0), ("Algorithm", 6)):
            gmsh.option.setNumber("Mesh." + k, val)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), edge_length_m)
        gmsh.model.mesh.generate(2)
        v, t = _extract_triangles(gmsh, faces)
    finally:
        gmsh.finalize()
    if not union:
        return v, t.astype(np.int32)
    v, t, _ = repair_mesh(v, t, edge_length_m)
    v, t, _ = refine_long_edges(v, t, 1.5 * edge_length_m)
    return v, t.astype(np.int32)


def uav_regions(v: np.ndarray, spec: UavSpec | None = None) -> np.ndarray:
    """Region index (order of ``UAV_REGION_NAMES``) of points, e.g. triangle centroids (for colouring / statistics)."""
    sp = spec or UavSpec()
    x, y, z = np.asarray(v, dtype=float).T
    ay, half, yb = np.abs(y), 0.5 * sp.span, 0.5 * sp.break_frac * sp.span
    d1, d2 = np.radians(sp.dihedral_deg), np.radians(sp.dihedral_deg + sp.dihedral_outer_deg)
    wz = sp.wing_z + np.minimum(ay, yb) * np.tan(d1) + np.maximum(ay - yb, 0.0) * np.tan(d2)
    xi = 1.0 + (x - sp.wing_te_x - ay * np.tan(np.radians(sp.te_sweep_deg))) / sp.root_chord
    up, lo = _airfoil(sp.camber, sp.thickness, sp.te_thickness / sp.root_chord, 80)
    zu = wz + sp.root_chord * np.interp(xi, up[:, 0], up[:, 1])
    on_wing = (xi > -0.003) & (xi < 1.003)
    out = np.zeros(len(x), dtype=int)
    out[on_wing & ((np.abs(z - zu) < 3e-4) | (ay > 0.505 * sp.fuse_width))] = 1
    out[on_wing & (ay > half - 5e-4) & (z > wz + 0.004)] = 2
    xe = sp.wing_te_x + 0.006
    out[(ay < 0.0135) & (x > xe - 0.136) & (x < xe + 1.5e-4) & (z > zu + 3e-4)] = 3
    out[(x > xe - 0.005) & (x < xe + 0.08) & (np.hypot(y, z - sp.motor_z) < 0.51 * sp.prop_d)
        & ((x > sp.fuse_length + 1e-4) | (z > sp.wing_z + 0.02))] = 3
    boom = np.hypot(y, z - BOOM_Z) < 0.52 * sp.boom_d
    out[(x > sp.fuse_length + 1e-4) & boom] = 4
    x5 = sp.length - max(1.01 * sp.vtail_chord, 0.045 + sp.htail_chord)
    out[(x > x5) & ~boom] = 5
    return out


def spec_from_params(params: dict[str, float], base: UavSpec | None = None) -> UavSpec:
    """A spec with some values replaced (unknown names raise)."""
    d = (base or UavSpec()).to_dict()
    unknown = set(params) - {f.name for f in fields(UavSpec)}
    if unknown:
        raise KeyError(f"unknown UAV parameters: {sorted(unknown)}")
    return UavSpec(**{**d, **{k: float(x) for k, x in params.items()}})


UAV_BASE_GEOMETRY = "generic-uav-v1"
UAV_WIDE_GEOMETRY = "generic-uav-v2"
UAV_PARAM_NAMES = tuple(p.name for p in UAV_PARAMS)


class UavMesher:
    """Design parameters -> a NEW mesh.  Unlike the morph families every design has its own triangles and its own
    number of unknowns.  ``scale``: the finished model is this much larger than the parameters say; ``edge_length_m`` is
    the edge of the finished model.  ``clean``: remove thin triangles (``slivers.py``; not for
    uav1, whose finished runs keep their meshes).  If Gmsh fails or leaves a gap, the design is meshed again with a slightly different edge."""

    remesh = True
    edge_factors = (1.0, 0.97, 1.03, 0.94)

    def __init__(self, edge_length_m: float, scale: float = 1.0, clean: bool = False):
        self.edge = float(edge_length_m)
        self.scale = float(scale)
        self.clean = bool(clean)

    def param_vector(self, params: dict[str, float] | np.ndarray) -> np.ndarray:
        if isinstance(params, dict):
            base = UavSpec().to_dict()
            unknown = set(params) - set(UAV_PARAM_NAMES)
            if unknown:
                raise KeyError(f"unknown UAV parameters: {sorted(unknown)}")
            return np.array([float(params.get(n, base[n])) for n in UAV_PARAM_NAMES])
        a = np.asarray(params, dtype=float).ravel()
        if a.size != len(UAV_PARAMS):
            raise ValueError(f"expected {len(UAV_PARAMS)} parameters, got {a.size}")
        return a

    def spec(self, params: dict[str, float] | np.ndarray) -> UavSpec:
        return spec_from_params(dict(zip(UAV_PARAM_NAMES, self.param_vector(params))))

    def mesh(self, params: dict[str, float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spec, err = self.spec(params), None
        if spec.problems():
            raise ValueError("; ".join(spec.problems()))
        for k in self.edge_factors:
            try:
                v, t = generic_uav(k * self.edge / self.scale, spec)
            except Exception as e:  # noqa: BLE001 - Gmsh raises plain Exception
                err = e
                if "union gave" in str(e):                           # loose parts: another edge does not help
                    break
                continue
            e2 = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
            if np.all(np.unique(e2, axis=0, return_counts=True)[1] == 2):
                # single precision, as the mesh files store it: a mesh made during the run equals the one made beforehand
                v = v * self.scale
                return remove_slivers(v.astype(np.float32).astype(np.float64), t) if self.clean else (v, t)
            err = RuntimeError("the surface mesh is not closed")
        raise RuntimeError(f"no valid mesh: {err}")


def uav_mesher(profile: Any) -> UavMesher:
    """The mesher of a datagen profile."""
    return UavMesher(profile.mesh_edge_m, profile.scale, clean=profile.base_geometry == UAV_WIDE_GEOMETRY)
