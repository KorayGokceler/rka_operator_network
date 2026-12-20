"""A generic, procedurally built surface combatant (frigate-like ship) and its fixed-topology morphing.

The geometry is the above-water part of a ship in free space: the hull is closed by a flat plate on the waterline
(z = 0), so the mesh is a closed surface (CFIE-friendly).  There is no sea surface: the RCS is the free-space RCS
of the above-water body.  Observed from slightly above the horizon (theta < 90 deg), the waterline plate stays in
the shadow.

Frame: x = longitudinal axis (bow at x = 0, stern / transom at x = L), y = lateral (port / starboard symmetric),
z = up, waterline z = 0.  Metres, full scale by default (L = 100 m); ``length_m`` scales everything.

Components (fused into one closed body with Gmsh/OCC)
-----------------------------------------------------
* **hull**            smooth loft of 16 trapezoidal sections: waterline half-beam ``bw(x)``, deck half-beam
                      ``bd(x)``, deck height ``H(x)`` (sheer forward, flat deck aft of 0.3 L); the sides are flared
                      outward (``(bd - bw) / H`` = tan 8 deg amidships), the stern is a flat transom.
* **superstructure**  a deckhouse with inclined walls (10 deg, all four sides) amidships.
* **mast**            an integrated pyramidal (frustum) mast on the deckhouse roof.
* **funnel**          a small frustum on the aft part of the roof.
* **gun**             a faceted gun-house on the foredeck.

Morph parameters (name, range, meaning)
---------------------------------------
=================== ================== =========================================================
``flare_deg``        [-8, +8] deg       change of the hull side flare amidships (baseline 8 deg outward); the
                                        flare offset bd - bw of every station is scaled by tan(8 + d) / tan 8, so
                                        the waterline stays and the fine bow never folds over; the deck and
                                        everything on it stretch laterally with the deck edge
``super_tilt_deg``   [-6, +6] deg       change of the deckhouse wall inclination (baseline 10 deg; positive:
                                        more inclined, smaller roof); the mast and funnel follow the roof
``beam_scale``       [-0.10, +0.10]     relative lateral scale of the whole ship
``freeboard_scale``  [-0.12, +0.12]     relative hull height above the waterline (the superstructure rides on
                                        the deck)
``mast_height_scale`` [-0.25, +0.25]    relative mast height above the roof
=================== ================== =========================================================

Every parameter is a smooth displacement field of the base vertices (same triangles, same RWG numbering for every
design); the fields are added and zero parameters give exactly the identity, as for :class:`AircraftMorph`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .morph import ParamSpec, smoothstep

__all__ = ["ShipSpec", "SHIP_PARAMS", "SHIP_PARAM_NAMES", "SHIP_REGION_NAMES", "generic_ship", "ShipMorph",
           "SHIP_BASE_GEOMETRY"]

SHIP_BASE_GEOMETRY = "generic-frigate-v1"

SHIP_PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("flare_deg", -8.0, 8.0, "deg", "hull side flare change (baseline 8 deg outward; + more outward)"),
    ParamSpec("super_tilt_deg", -6.0, 6.0, "deg", "deckhouse wall inclination change (baseline 10 deg; + more inclined)"),
    ParamSpec("beam_scale", -0.10, 0.10, "-", "relative beam (lateral scale of the whole ship)"),
    ParamSpec("freeboard_scale", -0.12, 0.12, "-", "relative hull height above the waterline"),
    ParamSpec("mast_height_scale", -0.25, 0.25, "-", "relative mast height above the deckhouse roof"),
)
SHIP_PARAM_NAMES = tuple(p.name for p in SHIP_PARAMS)
SHIP_REGION_NAMES = ("hull", "superstructure", "mast", "funnel", "gun")


@dataclass(frozen=True)
class ShipSpec:
    """Dimensions of the generic frigate at L = 100 m (metres, degrees); ``scale`` multiplies every length."""
    length: float = 100.0
    bw_max: float = 6.0            # waterline half-beam amidships
    flare_deg: float = 8.0         # side flare amidships: deck half-beam = bw + H tan(flare)
    h_deck: float = 6.0            # deck height (freeboard) aft of 0.3 L
    h_bow: float = 8.5             # deck height at the stem (sheer)
    bow_half: float = 0.18         # half-width of the (tiny) stem face
    transom_taper: float = 0.12    # waterline half-beam reduction towards the transom
    # deckhouse (frustum; half extents at deck level, walls inclined by house_tilt_deg)
    house_x0: float = 38.0
    house_x1: float = 74.0
    house_half_width: float = 4.6
    house_height: float = 6.0
    house_tilt_deg: float = 10.0
    # mast and funnel on the roof: (x centre, base half-length, base half-width, top half-length, top half-width, height)
    mast: tuple[float, float, float, float, float, float] = (47.0, 2.6, 2.2, 0.8, 0.7, 13.0)
    funnel: tuple[float, float, float, float, float, float] = (64.0, 2.6, 2.0, 2.0, 1.5, 4.0)
    # gun-house on the foredeck: (x centre, base half-length, base half-width, top half-length, top half-width,
    # height above its base, base z)
    gun: tuple[float, float, float, float, float, float, float] = (22.0, 2.2, 1.9, 1.4, 1.2, 3.0, 5.6)
    sink: float = 0.4              # how far each add-on reaches into the body below it (for the boolean union)
    scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # -- hull lines (all in scaled metres) -----------------------------------------------------------
    @property
    def L(self) -> float:
        return self.length * self.scale

    @property
    def bd_max(self) -> float:
        return self.bw_max + self.h_deck * np.tan(np.radians(self.flare_deg))

    def deck_height(self, x: np.ndarray | float) -> np.ndarray:
        xi = np.asarray(x, dtype=float) / self.L
        return self.scale * (self.h_deck + (self.h_bow - self.h_deck) * (1.0 - smoothstep(xi / 0.3)))

    def waterline_half_beam(self, x: np.ndarray | float) -> np.ndarray:
        xi = np.clip(np.asarray(x, dtype=float) / self.L, 0.0, 1.0)
        f0 = self.bow_half / self.bw_max
        entry = f0 + (1.0 - f0) * np.sin(0.5 * np.pi * np.clip(xi / 0.4, 0.0, 1.0)) ** 0.7
        aft = 1.0 - self.transom_taper * smoothstep((xi - 0.75) / 0.25)
        return self.scale * self.bw_max * entry * aft

    def deck_half_beam(self, x: np.ndarray | float) -> np.ndarray:
        """The deck plan is fuller than the waterline forward (flared bow); amidships bw + H tan(flare)."""
        xi = np.clip(np.asarray(x, dtype=float) / self.L, 0.0, 1.0)
        f0 = (self.bow_half + 0.02) / self.bd_max
        entry = f0 + (1.0 - f0) * np.sin(0.5 * np.pi * np.clip(xi / 0.3, 0.0, 1.0)) ** 0.6
        aft = 1.0 - self.transom_taper * smoothstep((xi - 0.75) / 0.25)
        return self.scale * self.bd_max * entry * aft

    def side_half_beam(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        """Half-beam of the hull side at (x, z), 0 <= z <= H(x) (linear between waterline and deck edge)."""
        x = np.asarray(x, dtype=float)
        H = self.deck_height(x)
        t = np.clip(np.asarray(z, dtype=float) / H, 0.0, 1.0)
        return (1.0 - t) * self.waterline_half_beam(x) + t * self.deck_half_beam(x)

    @property
    def house_deck_z(self) -> float:
        return float(self.deck_height(self.house_x0 * self.scale))

    @property
    def roof_z(self) -> float:
        return self.house_deck_z + self.house_height * self.scale


STATIONS = (0.0, 0.01, 0.025, 0.05, 0.08, 0.12, 0.17, 0.23, 0.30, 0.38, 0.50, 0.62, 0.75, 0.85, 0.93, 1.0)


def generic_ship(edge_length_m: float = 1.0, spec: ShipSpec | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Closed, outward-oriented triangle mesh ``(vertices (Nv,3) m, triangles (Nt,3) int32)`` of the generic
    frigate, meshed with Gmsh at a target edge length ``edge_length_m``."""
    import gmsh

    from .cad import _extract_triangles, repair_mesh

    sp = spec or ShipSpec()
    s = sp.scale
    gmsh.initialize([], readConfigFiles=False, run=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("generic_ship")
        occ = gmsh.model.occ

        def wire(pts: list[tuple[float, float, float]]) -> int:
            p = [occ.addPoint(*q) for q in pts]
            lines = [occ.addLine(p[i], p[(i + 1) % len(p)]) for i in range(len(p))]
            return occ.addWire(lines, checkClosed=True)

        # hull: smooth loft of trapezoidal sections (waterline, deck edge), bow -> transom
        wires = []
        for xi in STATIONS:
            x = xi * sp.L
            bw, bd, H = float(sp.waterline_half_beam(x)), float(sp.deck_half_beam(x)), float(sp.deck_height(x))
            wires.append(wire([(x, -bw, 0.0), (x, bw, 0.0), (x, bd, H), (x, -bd, H)]))
        hull = [e for e in occ.addThruSections(wires, makeSolid=True, makeRuled=False) if e[0] == 3]

        def frustum(xc: float, z0: float, lx0: float, wy0: float, z1: float, lx1: float, wy1: float) -> int:
            w0 = wire([(xc - lx0, -wy0, z0), (xc + lx0, -wy0, z0), (xc + lx0, wy0, z0), (xc - lx0, wy0, z0)])
            w1 = wire([(xc - lx1, -wy1, z1), (xc + lx1, -wy1, z1), (xc + lx1, wy1, z1), (xc - lx1, wy1, z1)])
            out = occ.addThruSections([w0, w1], makeSolid=True, makeRuled=True)
            return [e for e in out if e[0] == 3][0][1]

        ta = np.tan(np.radians(sp.house_tilt_deg))
        zd, h, k = sp.house_deck_z, sp.house_height * s, sp.sink * s
        xc, lx, wy = 0.5 * (sp.house_x0 + sp.house_x1) * s, 0.5 * (sp.house_x1 - sp.house_x0) * s, sp.house_half_width * s
        house = frustum(xc, zd - k, lx + k * ta, wy + k * ta, zd + h, lx - h * ta, wy - h * ta)
        zr = zd + h
        parts = [(3, house)]
        for spec_ in (sp.mast, sp.funnel):
            mx, lx0, wy0, lx1, wy1, hh = (q * s for q in spec_)
            # the base is extended downwards along the wall slope so the visible footprint is the stated one
            gx, gy = (lx0 - lx1) / hh, (wy0 - wy1) / hh
            parts.append((3, frustum(mx, zr - k, lx0 + k * gx, wy0 + k * gy, zr + hh, lx1, wy1)))
        gx_, lx0, wy0, lx1, wy1, hh, z0 = (q * s for q in sp.gun)
        parts.append((3, frustum(gx_, z0, lx0, wy0, z0 + hh, lx1, wy1)))
        occ.fuse(hull, parts)
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        if len(vols) != 1:
            raise RuntimeError(f"ship union gave {len(vols)} volumes")
        faces = [tag for _, tag in gmsh.model.getBoundary(vols, combined=True, oriented=False, recursive=False)]
        gmsh.option.setNumber("Mesh.MeshSizeMax", edge_length_m)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.3 * edge_length_m)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        v, t = _extract_triangles(gmsh, faces)
    finally:
        gmsh.finalize()
    v, t, _ = repair_mesh(v, t, edge_length_m)
    return v, t.astype(np.int32)


class ShipMorph:
    """Fixed-topology morphing of the generic frigate mesh (same interface as :class:`AircraftMorph`).

    >>> m = ShipMorph(v0, tri)
    >>> v = m.deform({"flare_deg": -5, "mast_height_scale": 0.2})
    """

    params = SHIP_PARAMS
    param_names = SHIP_PARAM_NAMES
    region_names = SHIP_REGION_NAMES

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, spec: ShipSpec | None = None):
        self.v0 = np.asarray(vertices, dtype=np.float64).reshape(-1, 3).copy()
        self.triangles = np.asarray(triangles).reshape(-1, 3).copy()
        self.spec = spec or ShipSpec()
        self._prep()

    def param_vector(self, params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        if params is None:
            return np.zeros(len(SHIP_PARAMS))
        if isinstance(params, dict):
            unknown = set(params) - set(SHIP_PARAM_NAMES)
            if unknown:
                raise KeyError(f"unknown ship morph parameters: {sorted(unknown)}")
            return np.array([float(params.get(n, 0.0)) for n in SHIP_PARAM_NAMES])
        a = np.asarray(params, dtype=float).ravel()
        if a.size != len(SHIP_PARAMS):
            raise ValueError(f"expected {len(SHIP_PARAMS)} parameters, got {a.size}")
        return a

    def _prep(self) -> None:
        sp, v = self.spec, self.v0
        s = sp.scale
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        tol = 0.02 * sp.house_height * s
        H = sp.deck_height(x)
        self.H = H
        self.zc = np.minimum(z, H)                       # height clipped at the deck: add-ons ride on the deck
        self.B = sp.side_half_beam(x, self.zc)           # hull side half-beam at the clipped height
        # lateral offset of the side at the clipped height relative to the waterline (the flare offset)
        self.flare_off = (sp.deck_half_beam(x) - sp.waterline_half_beam(x)) * self.zc / H
        above = z > H + tol
        # deckhouse x window (with the wall slope below the deck) and the roof-level add-ons
        ta = np.tan(np.radians(sp.house_tilt_deg))
        self.zd, self.h, self.zr = sp.house_deck_z, sp.house_height * s, sp.roof_z
        self.xh = 0.5 * (sp.house_x0 + sp.house_x1) * s
        self.lh0 = 0.5 * (sp.house_x1 - sp.house_x0) * s
        self.wh0 = sp.house_half_width * s
        self.ta = ta
        m = 0.5 * sp.house_height * s
        in_house_x = (x > sp.house_x0 * s - m) & (x < sp.house_x1 * s + m)
        self.house = above & in_house_x                  # deckhouse walls / roof, mast, funnel
        self.zeta = np.clip(z - self.zd, 0.0, self.h)    # height above the deck inside the deckhouse
        mx, mlx = sp.mast[0] * s, sp.mast[1] * s
        fx, flx = sp.funnel[0] * s, sp.funnel[1] * s
        on_roof = self.house & (z > self.zr + tol)
        self.mast = on_roof & (np.abs(x - mx) < mlx + m)
        self.funnel = on_roof & (np.abs(x - fx) < flx + m) & ~self.mast
        self.gun = above & ~in_house_x
        self.hull = ~above

    # -- regions --------------------------------------------------------------
    def region_weights(self) -> dict[str, np.ndarray]:
        sup = self.house & ~self.mast & ~self.funnel
        return {"hull": self.hull.astype(float), "superstructure": sup.astype(float),
                "mast": self.mast.astype(float), "funnel": self.funnel.astype(float), "gun": self.gun.astype(float)}

    def labels(self) -> np.ndarray:
        w = self.region_weights()
        return np.argmax(np.stack([w[n] for n in SHIP_REGION_NAMES], axis=1), axis=1)

    # -- deformation ----------------------------------------------------------
    def displacement(self, params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        p = dict(zip(SHIP_PARAM_NAMES, self.param_vector(params)))
        v = self.v0
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        u = np.zeros_like(v)
        # flare: the flare offset of the side (bd - bw) z / H is scaled by c; the cross-section is scaled laterally so
        # the deck and whatever stands on it stretch with the deck edge (no seam, no shear)
        if p["flare_deg"]:
            f0 = np.radians(self.spec.flare_deg)
            c = np.tan(f0 + np.radians(p["flare_deg"])) / np.tan(f0) - 1.0
            u[:, 1] += y * c * self.flare_off / np.maximum(self.B, 1e-6)
        # deckhouse wall inclination: lateral / longitudinal scaling growing with the height above the deck
        if p["super_tilt_deg"]:
            d = np.tan(np.radians(p["super_tilt_deg"]))
            ky = d * self.zeta / (self.wh0 - self.zeta * self.ta)
            kx = d * self.zeta / (self.lh0 - self.zeta * self.ta)
            hm = self.house.astype(float)
            u[:, 1] -= hm * ky * y
            u[:, 0] -= hm * kx * (x - self.xh)
        if p["beam_scale"]:
            u[:, 1] += p["beam_scale"] * y
        if p["freeboard_scale"]:
            u[:, 2] += p["freeboard_scale"] * self.zc
        if p["mast_height_scale"]:
            u[:, 2] += self.mast * p["mast_height_scale"] * (z - self.zr)
        return u

    def deform(self, params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        return self.v0 + self.displacement(params)

    def extreme_designs(self) -> list[tuple[str, dict[str, float]]]:
        out: list[tuple[str, dict[str, float]]] = [("baseline", {})]
        for sp in SHIP_PARAMS:
            out.append((f"{sp.name}_lo", {sp.name: sp.lo}))
            out.append((f"{sp.name}_hi", {sp.name: sp.hi}))
        return out
