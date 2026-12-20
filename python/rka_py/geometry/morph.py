"""Parametric morphing of an aircraft surface mesh (Austin PRIME family) with fixed topology.

The deformation moves vertex positions only, so the triangle connectivity (and with it the RWG
unknown numbering of the solver) is identical for every design of the family.

Frame: x = longitudinal axis (nose at the smallest x, tail at the largest x), y = lateral, z = up.
This is the frame of the Austin PRIME IGES model.  The model is symmetric about y = 0 and every
deformation is applied symmetrically (left/right wing and tail are mirrored through ``sign(y)``).

Regions (found automatically from coordinates, see :func:`find_landmarks`)
---------------------------------------------------------------------------
* **wing**     |y| > y_root, x inside the wing's chord window (smooth window, so the tail and the inlet
  duct are excluded); planform leading / trailing edges LE(|y|), TE(|y|) are least-squares lines.
* **tail**     the canted (V) vertical fins: coordinate ``s`` along the fin plate measured from its root
  line; the plate plane is the PCA/least-squares line of the top outboard vertices in the (|y|, z)
  plane, the root point is where that line meets the fuselage half-width.
* **nose**     x < x_c, the station where the lateral extent jumps (inlet duct face; fallback 0.38 L).
* **fuselage** everything else (1 - max of the other weights).

Every parameter is a smooth displacement FIELD that is proportional to the distance from the
junction of the region with the rest of the body (``ramp`` is C^1, rotations are about the root
line, the nose stretch is proportional to ``x - x_c``): there is no seam and nothing needs to be
cut.  The five fields are added (order independent); zero parameters give exactly the identity.

Parameters (name, range, reason)
--------------------------------
=================== ================== =========================================================
``sweep_deg``        [-8, +8] deg       change of the wing leading-edge sweep (the trailing edge
                                        follows with ``TE_FOLLOW`` = 0.35 of the LE shift so that the
                                        tip chord stays positive); baseline LE sweep of PRIME is ~10
                                        deg, so the family spans ~2..18 deg
``span_scale``       [-0.12, +0.12]     relative change of the semi-span beyond the wing root
``tail_cant_deg``    [-10, +10] deg     rotation of the V fins about their root line (positive:
                                        more outward cant); baseline ~49 deg from the vertical
``nose_scale``       [-0.15, +0.15]     relative nose length change (nose = x < x_c, the part ahead
                                        of the inlet duct), the rest of the body is not shifted
``fuse_width_scale`` [-0.10, +0.10]     relative lateral scale of the fuselage; the wings and fins
                                        follow rigidly (the field saturates beyond the fuselage)
=================== ================== =========================================================

The ranges are set by the validity checks (:mod:`rka_py.geometry.meshcheck`): no self-intersection,
triangle quality within a factor of the base mesh, longest edge below lambda/6 at the top frequency,
and by the RCS-relevant effects (a change of the planform / cant of a few degrees moves the
specular and edge-diffraction lobes by several degrees in azimuth).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

__all__ = ["PARAMS", "PARAM_NAMES", "ParamSpec", "Landmarks", "find_landmarks", "AircraftMorph",
           "param_vector", "param_dict", "REGION_NAMES"]

TE_FOLLOW = 0.35
REGION_NAMES = ("fuselage", "nose", "wing_left", "wing_right", "tail_left", "tail_right")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo: float
    hi: float
    unit: str
    description: str


PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("sweep_deg", -8.0, 8.0, "deg", "wing leading-edge sweep change (TE follows 35 %)"),
    ParamSpec("span_scale", -0.12, 0.12, "-", "relative wing semi-span change"),
    ParamSpec("tail_cant_deg", -10.0, 10.0, "deg", "V-fin cant change about the root line (+ outward)"),
    ParamSpec("nose_scale", -0.15, 0.15, "-", "relative nose length change"),
    ParamSpec("fuse_width_scale", -0.10, 0.10, "-", "relative fuselage width change"),
)
PARAM_NAMES = tuple(p.name for p in PARAMS)


def param_vector(params: dict[str, float] | np.ndarray | None) -> np.ndarray:
    """Dict (missing keys = 0) or array -> float array in ``PARAM_NAMES`` order."""
    if params is None:
        return np.zeros(len(PARAMS))
    if isinstance(params, dict):
        unknown = set(params) - set(PARAM_NAMES)
        if unknown:
            raise KeyError(f"unknown morph parameters: {sorted(unknown)}")
        return np.array([float(params.get(n, 0.0)) for n in PARAM_NAMES])
    a = np.asarray(params, dtype=float).ravel()
    if a.size != len(PARAMS):
        raise ValueError(f"expected {len(PARAMS)} parameters, got {a.size}")
    return a


def param_dict(vec: np.ndarray) -> dict[str, float]:
    return {n: float(x) for n, x in zip(PARAM_NAMES, np.asarray(vec, dtype=float))}


# ---------------------------------------------------------------------------------------------
# smooth building blocks
# ---------------------------------------------------------------------------------------------
def smoothstep(t: np.ndarray) -> np.ndarray:
    """C^1 step 0 -> 1 on [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ramp(u: np.ndarray, a: float) -> np.ndarray:
    """C^1 version of max(u, 0): 0 for u <= 0, u^2 / (2a) up to u = a, then u - a/2."""
    u = np.asarray(u, dtype=float)
    return np.where(u <= 0, 0.0, np.where(u < a, u * u / (2.0 * a), u - 0.5 * a))


def plateau(x: np.ndarray, a0: float, a1: float, a2: float, a3: float) -> np.ndarray:
    """0 below a0, smooth up to 1 at a1, 1 on [a1, a2], smooth down to 0 at a3."""
    up = smoothstep((x - a0) / max(a1 - a0, 1e-12))
    dn = 1.0 - smoothstep((x - a2) / max(a3 - a2, 1e-12))
    return up * dn


# ---------------------------------------------------------------------------------------------
# automatic region detection
# ---------------------------------------------------------------------------------------------
@dataclass
class Landmarks:
    """Geometry landmarks of the base aircraft (metres); JSON serialisable."""
    x_nose: float
    x_tail: float
    y_max: float
    z_wing: float
    slab: float
    y_root: float                 # wing root half-width (fuselage half-width at the wing stations)
    le: tuple[float, float]       # LE(|y|) = le[0] + le[1] * |y|
    te: tuple[float, float]
    wing_x: tuple[float, float]   # chord window of the wing at the root (LE(y_root), TE(y_root))
    tail_alpha_deg: float         # fin plate angle from the horizontal, in the (|y|, z) plane
    tail_root: tuple[float, float]  # (|y|, z) of the fin root point
    tail_s_tip: float             # fin length along the plate
    tail_x0: float                # smallest x of the fin plate
    x_c: float                    # nose / fuselage station
    margin: float                 # blend length of the windows
    notes: list[str] = field(default_factory=list)

    @property
    def length(self) -> float:
        return self.x_tail - self.x_nose

    @property
    def le_sweep_deg(self) -> float:
        return float(np.degrees(np.arctan(self.le[1])))

    @property
    def tail_cant_from_vertical_deg(self) -> float:
        return 90.0 - self.tail_alpha_deg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_landmarks(v: np.ndarray, **override: Any) -> Landmarks:
    """Detect the wing, fin and nose landmarks of an aircraft mesh from coordinates alone."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    x, ay, z = v[:, 0], np.abs(v[:, 1]), v[:, 2]
    x0, x1 = float(x.min()), float(x.max())
    L = x1 - x0
    ymax = float(ay.max())
    notes: list[str] = []
    # wing plane: the outermost 40 % of the half-span is wing only
    out = ay > 0.6 * ymax
    zw = float(np.median(z[out]))
    tw = float(np.percentile(np.abs(z[out] - zw), 95))
    slab = max(3.0 * tw, 0.012 * L)
    # planform from the thin slab around the wing plane, outboard part (fuselage excluded)
    sl = np.abs(z - zw) < slab
    edges = np.linspace(0.40 * ymax, ymax, 9)
    yc, le_v, te_v = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = sl & (ay >= a) & (ay < b)
        if m.sum() >= 3:
            yc.append(0.5 * (a + b)); le_v.append(x[m].min()); te_v.append(x[m].max())
    if len(yc) < 3:
        raise ValueError("wing planform not found (is the mesh in the x-nose, y-span, z-up frame?)")
    le = np.polyfit(yc, le_v, 1)[::-1]   # (intercept, slope)
    te = np.polyfit(yc, te_v, 1)[::-1]
    # wing root half-width: widest off-plane (fuselage) extent inside the wing's chord window
    ye = 0.4 * ymax
    xa = le[0] + le[1] * ye - 0.04 * L
    xb = te[0] + te[1] * ye + 0.02 * L
    off = (np.abs(z - zw) > slab) & (x > xa) & (x < xb)
    y_root = float(np.percentile(ay[off], 99.5)) if off.any() else 0.1 * ymax
    y_root = min(y_root, 0.5 * ymax)
    wing_x = (float(le[0] + le[1] * y_root), float(te[0] + te[1] * y_root))
    # fins: top outboard vertices (well above the wing plane, laterally outside the fuselage, aft of the wing)
    zmax = float(z.max())
    aft = x > wing_x[1] + 0.02 * L
    cand = (z - zw > 0.5 * (zmax - zw)) & (ay > y_root) & aft
    if cand.sum() < 5:
        raise ValueError("fin (vertical tail) vertices not found")
    p = np.polyfit(ay[cand], z[cand], 1)
    alpha = float(np.arctan(p[0]))
    d = np.array([np.cos(alpha), np.sin(alpha)])
    nvec = np.array([-np.sin(alpha), np.cos(alpha)])

    def plane_dist(yv, zv):
        return (yv - 0.0) * nvec[0] + (zv - p[1]) * nvec[1]
    s_all = ay * d[0] + (z - p[1]) * d[1]            # arbitrary origin: the line passes through (0, p1)
    near = (np.abs(plane_dist(ay, z)) < 0.010 * L) & aft & (ay > 0.9 * y_root)
    s_root = float(s_all[near].min())
    s_tip = float(s_all[cand].max())
    root_pt = (float(ay[near][np.argmin(s_all[near])]), float(z[near][np.argmin(s_all[near])]))
    # re-project the root point onto the plate line
    t0 = s_root
    root_y = float(t0 * d[0]); root_z = float(p[1] + t0 * d[1])
    sl_tip = s_tip - s_root
    far = near & (s_all - s_root > 0.3 * sl_tip)
    tail_x0 = float(x[far].min()) if far.any() else float(x[cand].min())
    # nose / fuselage station: first jump of the lateral extent aft of 0.2 L
    nb = 40
    bx = np.linspace(x0, x1, nb + 1)
    ext = np.array([ay[(x >= a) & (x < b)].max() if ((x >= a) & (x < b)).any() else 0.0
                    for a, b in zip(bx[:-1], bx[1:])])
    x_c = x0 + 0.38 * L
    for k in range(int(0.2 * nb), int(0.45 * nb)):
        if ext[k] > 1.25 * max(ext[k - 1], 1e-9):
            x_c = float(bx[k])
            break
    x_c = float(min(x_c, x0 + 0.38 * L))
    lm = Landmarks(x_nose=x0, x_tail=x1, y_max=ymax, z_wing=zw, slab=slab, y_root=y_root,
                   le=(float(le[0]), float(le[1])), te=(float(te[0]), float(te[1])), wing_x=wing_x,
                   tail_alpha_deg=float(np.degrees(alpha)), tail_root=(root_y, root_z), tail_s_tip=sl_tip,
                   tail_x0=tail_x0, x_c=x_c, margin=0.04 * L, notes=notes)
    # keep the plate-line origin so s can be recomputed exactly
    lm.notes.append(f"plate line z = {p[0]:.4f} |y| + {p[1]:.6g}")
    for k, val in override.items():
        if not hasattr(lm, k):
            raise KeyError(k)
        setattr(lm, k, val)
    return lm


# ---------------------------------------------------------------------------------------------
# morphing model
# ---------------------------------------------------------------------------------------------
class AircraftMorph:
    """Fixed-topology morphing of a base aircraft mesh.

    >>> m = AircraftMorph(v0, tri)
    >>> v = m.deform({"sweep_deg": 5, "span_scale": 0.1})   # new vertex array, same triangles
    """

    params = PARAMS
    param_names = PARAM_NAMES
    region_names = REGION_NAMES

    @staticmethod
    def param_vector(params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        return param_vector(params)

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, landmarks: Landmarks | None = None):
        self.v0 = np.asarray(vertices, dtype=np.float64).reshape(-1, 3).copy()
        self.triangles = np.asarray(triangles).reshape(-1, 3).copy()
        self.lm = landmarks or find_landmarks(self.v0)
        self._prep()

    # -- precomputed base-geometry fields ------------------------------------
    def _prep(self) -> None:
        lm, v = self.lm, self.v0
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        ay = np.abs(y)
        self.sign = np.where(y >= 0, 1.0, -1.0)
        m = lm.margin
        # wing
        self.a_w = 0.2 * (lm.y_max - lm.y_root)
        self.ry = ramp(ay - lm.y_root, self.a_w)
        self.win_w = plateau(x, lm.wing_x[0] - 2 * m, lm.wing_x[0] - m, lm.wing_x[1] + m, lm.wing_x[1] + 2 * m)
        le = lm.le[0] + lm.le[1] * ay
        te = lm.te[0] + lm.te[1] * ay
        self.xi = np.clip((x - le) / np.maximum(te - le, 1e-9), 0.0, 1.0)
        # fin plate coordinates
        al = np.radians(lm.tail_alpha_deg)
        self.d_t = np.array([np.cos(al), np.sin(al)])
        ry_, rz_ = lm.tail_root
        self.s_fin = (ay - ry_) * self.d_t[0] + (z - rz_) * self.d_t[1]
        self.w_tail = (smoothstep(self.s_fin / (0.35 * lm.tail_s_tip))
                       * plateau(x, lm.tail_x0 - 2 * m, lm.tail_x0 - m, lm.x_tail + 4 * m, lm.x_tail + 5 * m)
                       * (ay > 0.5 * lm.y_root))
        # nose
        self.x_b = lm.x_nose + 0.5 * (lm.x_c - lm.x_nose)
        h = 1.0 - smoothstep((x - self.x_b) / (lm.x_c - self.x_b))
        self.h_nose = np.where(x < lm.x_c, h, 0.0)
        # fuselage width: lateral scaling saturating beyond the fuselage flank
        c, a = 1.05 * lm.y_root, 0.5 * lm.y_root
        self.m_fuse = ay - ramp(ay - c, a)

    # -- regions --------------------------------------------------------------
    def region_weights(self) -> dict[str, np.ndarray]:
        """Smooth region weights in [0, 1] (fuselage = remainder) for every vertex."""
        lm = self.lm
        ay = np.abs(self.v0[:, 1])
        w_wing = smoothstep((ay - lm.y_root) / self.a_w) * self.win_w
        w_nose = self.h_nose
        w_tail = self.w_tail
        other = np.maximum.reduce([w_wing, w_nose, w_tail])
        left, right = self.v0[:, 1] < 0, self.v0[:, 1] >= 0
        return {
            "fuselage": 1.0 - other,
            "nose": w_nose,
            "wing_left": np.where(left, w_wing, 0.0),
            "wing_right": np.where(right, w_wing, 0.0),
            "tail_left": np.where(left, w_tail, 0.0),
            "tail_right": np.where(right, w_tail, 0.0),
        }

    def labels(self) -> np.ndarray:
        """Hard region index per vertex (argmax of the weights, order of ``REGION_NAMES``)."""
        w = self.region_weights()
        return np.argmax(np.stack([w[n] for n in REGION_NAMES], axis=1), axis=1)

    # -- deformation ----------------------------------------------------------
    def displacement(self, params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        p = dict(zip(PARAM_NAMES, param_vector(params)))
        lm, v = self.lm, self.v0
        u = np.zeros_like(v)
        sg = self.sign
        # wing sweep: LE moves by tan(d) * ramp, the TE follows by TE_FOLLOW
        if p["sweep_deg"]:
            g = 1.0 - (1.0 - TE_FOLLOW) * self.xi
            u[:, 0] += np.tan(np.radians(p["sweep_deg"])) * self.ry * g * self.win_w
        # wing span
        if p["span_scale"]:
            u[:, 1] += sg * p["span_scale"] * self.ry * self.win_w
        # fin cant: rotation about the root line (parallel to x) by an angle growing with the plate weight
        if p["tail_cant_deg"]:
            beta = np.radians(p["tail_cant_deg"]) * self.w_tail
            ay = np.abs(v[:, 1])
            a, b = ay - lm.tail_root[0], v[:, 2] - lm.tail_root[1]
            cb, sb = np.cos(beta), np.sin(beta)
            da = a * cb + b * sb - a
            db = -a * sb + b * cb - b
            u[:, 1] += sg * da
            u[:, 2] += db
        # nose length
        if p["nose_scale"]:
            u[:, 0] += p["nose_scale"] * (v[:, 0] - lm.x_c) * self.h_nose
        # fuselage width (wings / fins follow rigidly)
        if p["fuse_width_scale"]:
            u[:, 1] += sg * p["fuse_width_scale"] * self.m_fuse
        return u

    def deform(self, params: dict[str, float] | np.ndarray | None) -> np.ndarray:
        """Morphed vertices (same shape and order as the base vertices)."""
        return self.v0 + self.displacement(params)

    def extreme_designs(self) -> list[tuple[str, dict[str, float]]]:
        """Baseline plus every parameter at its low and high bound (11 designs)."""
        out: list[tuple[str, dict[str, float]]] = [("baseline", {})]
        for sp in PARAMS:
            out.append((f"{sp.name}_lo", {sp.name: sp.lo}))
            out.append((f"{sp.name}_hi", {sp.name: sp.hi}))
        return out
