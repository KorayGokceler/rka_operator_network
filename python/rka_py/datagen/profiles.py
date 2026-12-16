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
        """Global excitation indices whose RWG coefficients are stored (j-th: ``k*j (+ j % n_pol)``).

        "Every k-th excitation".  With a plain stride and an even k every stored excitation would have the same
        polarization (e = k*j is even, polarization = e % 2), so for k divisible by the number of polarizations
        the polarization alternates (e_j = k*j + j % n_pol): phi stays on a regular grid, both polarizations occur.
        """
        k, npol = int(self.coeff_every), self.n_pol
        out, j = [], 0
        while True:
            e = k * j + (j % npol if k % npol == 0 else 0)
            if e >= self.n_exc:
                break
            out.append(e)
            j += 1
        off = int(self.coeff_offset) % k if k > 0 else 0
        if off:
            if k % npol == 0:   # rotate in (angle, polarization): angle step a = k / npol; offset o shifts the angles
                a = k // npol   # by o % a and cycles the polarizations by o // a -> offsets 0..k-1 cover every exc.
                s, flip = off % a, off // a
                out = sorted({((a * j + s) % self.n_phi) * npol + (j + flip) % npol for j in range(len(out))})
            else:               # odd stride: the polarization already cycles; a plain shift covers everything
                out = sorted({(e + off) % self.n_exc for e in out})
        return np.asarray(out, dtype=np.int32)

    def excitation_angles(self) -> tuple[np.ndarray, np.ndarray]:
        """(theta_deg, phi_deg) of the Na angles (the contract's /theta_deg, /phi_deg attrs)."""
        phi = self.phi_deg
        return np.full(phi.size, self.theta_deg), phi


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
# large2: the large solver setup, but every design stores its currents at its own (rotated) angles and train / val
# designs are solved at their own jittered frequencies (test / ood keep the 9-point grid) -- same cost per design.
PROFILES["large2"] = replace(
    PROFILES["large"], name="large2", coeff_rotate=True, freq_jitter=1.0,
    description="large + per-design rotated current angles + per-design jittered frequencies (train/val)")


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
