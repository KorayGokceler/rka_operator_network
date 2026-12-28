"""Data-generation profiles: band, mesh, solver settings and resource hints of a dataset family.

A profile is stored whole inside the manifest (and the shard attrs), so a shard set stays interpretable
without the code that made it.  Built-in profiles
------------------------------------------------
``pilot``   PRIME scale model (x0.0155), 2.5-5 GHz (5 frequencies), ONE mesh at lambda/10 of 5 GHz
            (edge 6 mm, N ~ 17.8k), dense MoM + direct LU: one factorisation per frequency serves all
            excitations.  Method development, the Austin comparison, GP / POD baselines.
``large``   same geometry family, 9 frequencies 10.0-15.0 GHz step 0.625 (scale model; 155-232 MHz for the
            full-size aircraft), ONE mesh at lambda/10 of 15 GHz (edge 2.0 mm; N ~ 66k with the Gmsh/OCC
            mesher of this CAD model - use ``--mesh-edge-mm 1.25`` for N ~ 155k), MLFMA + GMRES(50) tol 1e-3,
            SAI preconditioner; phi 0-180 step 1 deg x 2 polarizations = 362 excitations per frequency
            (each its own GMRES solve).  The regime the surrogate is meant to replace (MLFMA).
``ship1``   procedural generic frigate (L = 100 m, full scale, free space, waterline closed), 9 frequencies
            56-84 MHz step 3.5 (VHF; L / lambda = 18.7-28), ONE mesh at lambda/10 of 84 MHz (edge 0.357 m, no
            edge above lambda/9 so the widest designs stay below lambda/6; N ~ 133k), MLFMA as ``large``;
            theta 85 deg (5 deg above the horizon), phi 0-180 step 1 deg x 2 polarizations = 362 excitations
            per frequency; currents of every 20th excitation stored, rotated per design (all angles covered
            over the dataset), train / val frequencies jittered.
``uav1``    parametric small UAV (span 2 m, 34 parameters), X band 8.7-9.65 GHz (3 frequencies, jittered for train / val),
            every design meshed from scratch at 3.1 mm (N ~ 340-460k, different for every design), theta 85 deg, phi grid
            0-180 step 0.5 deg of which the manifest picks ~20 random angles per design and frequency (both
            polarizations, `plan --angles`); every solved current is stored; block GMRES (8 excitations together).
``uav2``    the same UAV over much wider parameter ranges and 1.5 times larger (span 2.1-3.9 m), 9.65 GHz (X band, real size),
            N ~ 1 million; phi grid 0-180 step 0.2 deg; 20 random angles per design, 8 test designs with the full sweep.
            The meshes are made and checked beforehand (`meshes`) and read from RKA_MESH_DIR.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

C0 = 299792458.0

__all__ = ["Profile", "PROFILES", "get_profile", "C0"]


@dataclass
class Profile:
    name: str
    family: str = "prime-morph5"
    base_geometry: str = "austin-prime-closed-duct"
    scale: float = 0.0155                       # IGES (full size) -> scale model
    frequencies_hz: list[float] = field(default_factory=list)
    mesh_edge_m: float = 0.006
    max_edge_lambda: float = 1 / 8              # base-mesh edges longer than lambda_top * this are split
    method: str = "mom"
    solver: dict[str, Any] = field(default_factory=lambda: {"type": "direct"})
    mlfma: dict[str, Any] = field(default_factory=dict)
    formulation: dict[str, Any] = field(default_factory=lambda: {"type": "auto"})
    theta_deg: float = 90.0
    phi_start: float = 0.0
    phi_stop: float = 180.0
    phi_step: float = 1.0
    polarizations: list[str] = field(default_factory=lambda: ["theta", "phi"])
    coeff_every: int = 10         # RWG coefficients stored for ~ n_exc / coeff_every excitations (see coeff_excitations)
    coeff_offset: int = 0         # rotation 0..coeff_every-1 of that set (see coeff_excitations); per design (manifest)
    # sampling policy of `plan` (written per design into the manifest, see sampling.plan_designs):
    coeff_rotate: bool = False    # every design gets its own coeff_offset (balanced over 0..coeff_every-1): across the
                                  # dataset the stored currents cover every angle / polarization, not the same few
    freq_jitter: float = 0.0      # > 0: designs of the splits not in freq_grid_splits get their own frequencies
                                  # f_j + freq_jitter * step * (u - 1/2), u stratified over the designs (Latin hypercube)
    freq_grid_splits: list[str] = field(default_factory=lambda: ["test", "ood"])   # these keep the nominal grid
    save_rwg: bool = True
    # resources / budgets (hints for run_design and for the sbatch templates)
    threads: int = 4
    solve_timeout_s: float = 6 * 3600           # one solver run (one frequency, one excitation group)
    design_timeout_s: float = 24 * 3600
    retries: int = 1
    cpus: int = 8                               # SLURM cpus-per-task for the task
    mem_gb: int = 32
    time_limit: str = "0-12:00:00"
    designs_per_task: int = 8
    description: str = ""

    # -- derived ------------------------------------------------------------
    @property
    def phi_deg(self) -> np.ndarray:
        n = int(round((self.phi_stop - self.phi_start) / self.phi_step)) + 1
        return self.phi_start + self.phi_step * np.arange(n)

    @property
    def n_phi(self) -> int:
        return int(self.phi_deg.size)

    @property
    def n_pol(self) -> int:
        return len(self.polarizations)

    @property
    def n_freq(self) -> int:
        return len(self.frequencies_hz)

    @property
    def n_exc(self) -> int:
        """Excitations per frequency: n_phi (angles, theta fixed) x n_pol."""
        return self.n_phi * self.n_pol

    @property
    def lambda_min_m(self) -> float:
        return C0 / max(self.frequencies_hz)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Profile":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def coeff_excitations(self) -> np.ndarray:
        """Global excitation indices whose RWG coefficients are stored: :func:`strided_excitations` with
        ``coeff_every`` / ``coeff_offset`` (``coeff_every`` 1: every excitation)."""
        return strided_excitations(self.n_exc, self.n_pol, int(self.coeff_every), int(self.coeff_offset))

    def excitation_angles(self) -> tuple[np.ndarray, np.ndarray]:
        """(theta_deg, phi_deg) of the Na angles (the contract's /theta_deg, /phi_deg attrs)."""
        phi = self.phi_deg
        return np.full(phi.size, self.theta_deg), phi


def strided_excitations(n_exc: int, n_pol: int, k: int, offset: int = 0) -> np.ndarray:
    """Every k-th excitation (index e = angle * n_pol + polarization), as sorted global indices.

    With a plain stride and an even k every chosen excitation would have the same polarization, so for k divisible
    by n_pol the polarization alternates (e_j = k*j + j % n_pol): phi stays on a regular grid (step k / n_pol angles),
    both polarizations occur.  ``offset`` 0..k-1 rotates the set in (angle, polarization): the angles move by
    offset % (k / n_pol) steps and the polarizations cycle by offset // (k / n_pol), so the k offsets together
    cover every excitation exactly once per period.  k <= 1: every excitation."""
    k = int(k)
    if k <= 1:
        return np.arange(n_exc, dtype=np.int32)
    n_phi = n_exc // max(1, n_pol)
    out, j = [], 0
    while True:
        e = k * j + (j % n_pol if k % n_pol == 0 else 0)
        if e >= n_exc:
            break
        out.append(e)
        j += 1
    off = int(offset) % k
    if off:
        if k % n_pol == 0:
            a = k // n_pol
            s, flip = off % a, off // a
            out = sorted({((a * j + s) % n_phi) * n_pol + (j + flip) % n_pol for j in range(len(out))})
        else:
            out = sorted({(e + off) % n_exc for e in out})
    return np.asarray(out, dtype=np.int32)


_GHZ = 1e9

PROFILES: dict[str, Profile] = {
    "pilot": Profile(
        name="pilot",
        frequencies_hz=[2.5 * _GHZ, 3.125 * _GHZ, 3.75 * _GHZ, 4.375 * _GHZ, 5.0 * _GHZ],
        mesh_edge_m=0.006, method="mom", solver={"type": "direct"},
        phi_step=1.0, threads=8, cpus=8, mem_gb=16, time_limit="0-04:00:00", designs_per_task=6,
        solve_timeout_s=3 * 3600, design_timeout_s=8 * 3600,
        description="PRIME scale model 2.5-5 GHz, N~17.8k, dense MoM + direct LU",
    ),
    "large": Profile(
        name="large", family="prime-morph5-large",
        frequencies_hz=[(10.0 + 0.625 * i) * _GHZ for i in range(9)],
        mesh_edge_m=0.002, method="mlfma",
        solver={"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto"},
        mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
        phi_step=1.0, coeff_every=20, threads=20, cpus=20, mem_gb=24, time_limit="1-00:00:00",
        designs_per_task=4, solve_timeout_s=20 * 3600, design_timeout_s=23 * 3600,
        description="PRIME scale model 10-15 GHz (9 freq), N~66k (2 mm mesh), MLFMA + GMRES(50) + SAI, 362 exc/freq",
    ),
}
PROFILES["ship1"] = Profile(
    name="ship1", family="ship-frigate5", base_geometry="generic-frigate-v1", scale=1.0,
    frequencies_hz=[(56.0 + 3.5 * i) * 1e6 for i in range(9)],
    mesh_edge_m=0.357, max_edge_lambda=1 / 9, method="mlfma",
    solver={"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto"},
    mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
    theta_deg=85.0, phi_step=1.0, coeff_every=20, coeff_rotate=True, freq_jitter=1.0,
    threads=20, cpus=20, mem_gb=48, time_limit="1-00:00:00", designs_per_task=2,
    solve_timeout_s=20 * 3600, design_timeout_s=23 * 3600,
    description="generic frigate 56-84 MHz (9 freq), N~133k, theta 85, MLFMA + GMRES(50), 362 exc/freq, "
                "every 20th current stored (rotated)",
)

# large2: the large solver setup, but the RWG coefficients of EVERY excitation are stored (9 x 362 x N per design,
# ~1.7 GB; smaller training files are cut from it with `datagen subset`) and train / val designs are solved at their
# own jittered frequencies (test / ood keep the 9-point grid).  Same solver cost per design as large.
PROFILES["large2"] = replace(
    PROFILES["large"], name="large2", coeff_every=1, freq_jitter=1.0,
    description="large + every current stored + per-design jittered frequencies (train/val); 1.7 GB / design")

# uav1: every design has its own mesh.  8 excitations are solved together (solver.block_size, needs an rka_solve with block
# GMRES); restart = largest number of block steps kept (64 bytes x N each).
PROFILES["uav1"] = Profile(
    name="uav1", family="uav-34", base_geometry="generic-uav-v1", scale=1.0,
    frequencies_hz=[8.7e9, 9.175e9, 9.65e9], mesh_edge_m=0.0031, max_edge_lambda=1 / 6, method="mlfma",
    solver={"type": "gmres", "restart": 80, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto", "block_size": 8},
    mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
    theta_deg=85.0, phi_step=0.5, coeff_every=1, freq_jitter=1.0,
    threads=7, cpus=56, mem_gb=96, time_limit="0-12:00:00", designs_per_task=1,
    solve_timeout_s=11 * 3600, design_timeout_s=23 * 3600,
    description="parametric small UAV 8.7-9.65 GHz (3 freq), own mesh per design (N 340-460k), theta 85, random angles, "
                "block GMRES(8), every solved current stored")

# uav2: wide ranges, real size at X band, about 1 million unknowns.  A full sweep needs steps below lambda / (4 a) = 0.208 deg
# for the widest aircraft (a: half of 4.28 m, winglet tips included).
PROFILES["uav2"] = replace(
    PROFILES["uav1"], name="uav2", family="uav-34-wide", base_geometry="generic-uav-v2", scale=1.5, frequencies_hz=[9.65e9],
    phi_step=0.2, freq_jitter=0.0, threads=14, mem_gb=96, time_limit="1-00:00:00", solve_timeout_s=22 * 3600, design_timeout_s=23 * 3600,
    description="parametric UAV, wide ranges, span 2.1-3.9 m, 9.65 GHz, own mesh per design (N ~ 1M), theta 85, 20 random angles, "
                "8 full sweeps of 0.2 deg, block GMRES(8), every solved current stored")


def get_profile(spec: str | dict | Profile, **overrides: Any) -> Profile:
    """Profile by name, JSON file path, dict or instance; keyword overrides replace fields."""
    if isinstance(spec, Profile):
        p = spec
    elif isinstance(spec, dict):
        p = Profile.from_dict(spec)
    elif spec in PROFILES:
        p = PROFILES[spec]
    else:
        with open(spec, "r", encoding="utf-8") as fh:
            p = Profile.from_dict(json.load(fh))
    return replace(p, **overrides) if overrides else p
