"""Data-generation profiles: band, mesh, solver settings and resource hints of a dataset family.

A profile is stored whole inside the manifest (and the shard attrs), so a shard set stays interpretable
without the code that made it.  Built-in profiles
------------------------------------------------
``pilot``   PRIME scale model (x0.0155), 2.5-5 GHz (5 frequencies), ONE mesh at lambda/10 of 5 GHz
            (edge 6 mm, N ~ 17.8k), dense MoM + direct LU: one factorisation per frequency serves all
            excitations.  Method development, the Austin comparison, GP / POD baselines.
``large``   same geometry family, 15-30 GHz (scale model; = 0.29-0.58 GHz for the full-size aircraft),
            ONE mesh at lambda/10 of 30 GHz (edge 1.0 mm, N ~ 207k), MLFMA + GMRES(50) tol 1e-3, SAI
            preconditioner; phi 0-180 step 2 deg (91 x 2 pol = 182 excitations, each its own GMRES solve).
            This is the regime the surrogate is meant to replace (N = 1e5 ... 1e6).
``xlarge``  as ``large`` with the top frequency 40 GHz (edge 0.75 mm, N ~ 360k).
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
    coeff_every: int = 9          # RWG coefficients stored for global excitations e with e % coeff_every == 0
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
        return np.arange(0, self.n_exc, self.coeff_every, dtype=np.int32)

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
        frequencies_hz=[15.0 * _GHZ, 18.75 * _GHZ, 22.5 * _GHZ, 26.25 * _GHZ, 30.0 * _GHZ],
        mesh_edge_m=0.001, method="mlfma",
        solver={"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto"},
        mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
        phi_step=2.0, threads=16, cpus=16, mem_gb=48, time_limit="2-00:00:00", designs_per_task=1,
        solve_timeout_s=36 * 3600, design_timeout_s=46 * 3600,
        description="PRIME scale model 15-30 GHz, N~207k, MLFMA + GMRES(50) + SAI",
    ),
    "xlarge": Profile(
        name="xlarge", family="prime-morph5-xlarge",
        frequencies_hz=[20.0 * _GHZ, 25.0 * _GHZ, 30.0 * _GHZ, 35.0 * _GHZ, 40.0 * _GHZ],
        mesh_edge_m=0.00075, method="mlfma",
        solver={"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto"},
        mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
        phi_step=2.0, threads=16, cpus=16, mem_gb=96, time_limit="2-00:00:00", designs_per_task=1,
        solve_timeout_s=40 * 3600, design_timeout_s=47 * 3600,
        description="PRIME scale model 20-40 GHz, N~360k, MLFMA + GMRES(50) + SAI",
    ),
}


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
