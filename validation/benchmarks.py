#!/usr/bin/env python3
"""Standard validation cases for the RKA solver.

Each :class:`Case` describes a geometry, a frequency, the excitation sweep and the reference
solution it should be compared against.  :func:`build_case` writes the Gmsh mesh and a
``job.json`` (docs/contracts/solver_cli.md) that can be fed to ``rka_solve``.

Usage::

    python validation/benchmarks.py list
    python validation/benchmarks.py build sphere_ka1 plate_po --out /tmp/rka_bench
    python validation/benchmarks.py build --all --out /tmp/rka_bench --epw 10

Reference data
--------------
* ``mie``  - exact Mie series (``rka_py.analytic``), radius in ``reference_params``.
* ``po``   - physical optics for a flat plate (``rka_py.analytic.po_plate_*``).
* ``emcc`` - EMCC / Woo et al. (1993) benchmark targets.  No measurement or reference data
  are bundled; put digitized/measured data (CSV: angle_deg, sigma_dbsm) in
  ``validation/reference/<case>.csv`` and pass it to ``compare.py --reference-csv``.
  Frequencies below are the commonly used reference frequencies; verify them against your
  copy of the benchmark specification.  The ogive follows the published geometry, the almond
  / double ogive / cone-sphere dimensions are reconstructions (see ``rka_py.geometry.shapes``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

C0 = 299792458.0

try:  # allow running the script without an installed package
    import rka_py  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from rka_py.geometry import build_surface_mesh, edge_length_for, estimate, mesh_stats, write_msh  # noqa: E402

INCH = 0.0254


@dataclass
class Case:
    name: str
    description: str
    shape: str
    shape_params: dict
    frequency_hz: float
    excitation: dict
    observation: dict | None = None
    reference: str = "none"  # mie | po | emcc | none
    reference_params: dict = field(default_factory=dict)
    formulation: str = "auto"
    tolerance_db: float = 0.5  # target rms dB error vs the reference (where one exists)
    tags: list[str] = field(default_factory=list)

    @property
    def wavelength_m(self) -> float:
        return C0 / self.frequency_hz


def _ka_freq(ka: float, radius: float = 1.0) -> float:
    return ka * C0 / (2.0 * 3.141592653589793 * radius)


def _sphere_case(ka: float) -> Case:
    f = _ka_freq(ka)
    return Case(
        name=f"sphere_ka{ka:g}",
        description=f"PEC sphere a=1 m, ka={ka:g}: bistatic pattern (incidence theta=0) vs Mie",
        shape="sphere",
        shape_params={"radius": 1.0},
        frequency_hz=f,
        excitation={
            "mode": "bistatic",
            "theta_deg": 0.0,
            "phi_deg": 0.0,
            "polarizations": ["theta", "phi"],
        },
        observation={"theta_deg": {"start": 0, "stop": 180, "step": 1}, "phi_deg": [0.0, 90.0]},
        reference="mie",
        reference_params={"radius_m": 1.0},
        tags=["sphere", "mie", "bistatic"],
    )


def _emcc_case(name: str, shape: str, params: dict, f_ghz: float, descr: str, tags: list[str]) -> Case:
    return Case(
        name=name,
        description=descr,
        shape=shape,
        shape_params=params,
        frequency_hz=f_ghz * 1e9,
        excitation={
            "mode": "monostatic",
            "theta_deg": 90.0,
            "phi_deg": {"start": 0, "stop": 180, "step": 1},
            "polarizations": ["theta", "phi"],
        },
        reference="emcc",
        tags=["emcc", *tags],
    )


def _build_cases() -> dict[str, Case]:
    cases: list[Case] = []
    for ka in (1.0, 3.0, 10.0):
        cases.append(_sphere_case(ka))
    cases.append(
        Case(
            name="sphere_ka3_mono",
            description="PEC sphere a=1 m, ka=3: monostatic sweep vs Mie (angle independent)",
            shape="sphere",
            shape_params={"radius": 1.0},
            frequency_hz=_ka_freq(3.0),
            excitation={
                "mode": "monostatic",
                "theta_deg": {"start": 0, "stop": 180, "step": 30},
                "phi_deg": 0.0,
                "polarizations": ["theta", "phi"],
            },
            reference="mie",
            reference_params={"radius_m": 1.0},
            tags=["sphere", "mie", "monostatic"],
        )
    )
    cases.append(
        Case(
            name="plate_po",
            description="0.5 m x 0.5 m flat plate at 3 GHz (5 lambda), monostatic theta 0..60 deg, phi=0 vs PO",
            shape="plate",
            shape_params={"length_x": 0.5, "length_y": 0.5},
            frequency_hz=3.0e9,
            excitation={
                "mode": "monostatic",
                "theta_deg": {"start": 0, "stop": 60, "step": 1},
                "phi_deg": 0.0,
                "polarizations": ["theta", "phi"],
            },
            reference="po",
            reference_params={"length_x": 0.5, "length_y": 0.5},
            formulation="EFIE",
            tolerance_db=1.5,  # PO is only approximate away from broadside
            tags=["plate", "po", "open"],
        )
    )
    og = {"half_length": 5 * INCH, "half_angle_deg": 22.62}
    for f in (1.18, 9.0):
        cases.append(_emcc_case(f"ogive_{f:g}ghz", "ogive", og, f,
                                f"EMCC ogive (10 in, 22.62 deg) at {f:g} GHz, in-plane sweep phi 0..180 (theta=90)",
                                ["ogive"]))
    for f in (1.19, 7.0, 9.92):
        cases.append(_emcc_case(f"almond_{f:g}ghz", "almond", {"length": 9.936 * INCH}, f,
                                f"NASA almond (9.936 in) at {f:g} GHz, in-plane sweep phi 0..180 (theta=90)",
                                ["almond"]))
    cases.append(_emcc_case("double_ogive_9ghz", "double_ogive", {}, 9.0,
                            "EMCC-style double ogive at 9 GHz, in-plane sweep", ["double_ogive"]))
    cases.append(_emcc_case("cone_sphere_9ghz", "cone_sphere", {}, 9.0,
                            "EMCC-style cone-sphere (7 deg) at 9 GHz, in-plane sweep (large: MLFMA)",
                            ["cone_sphere", "heavy"]))
    return {c.name: c for c in cases}


CASES: dict[str, Case] = _build_cases()


def job_config(case: Case, mesh_file: str, scale: float = 1.0) -> dict:
    """job.json content (docs/contracts/solver_cli.md) for ``case``."""
    cfg: dict = {
        "mesh": {"file": os.path.abspath(mesh_file), "scale": scale},
        "frequency_hz": case.frequency_hz,
        "formulation": {"type": case.formulation, "alpha": 0.5},
        "method": "auto",
        "mlfma": {"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
        "solver": {"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 1000,
                   "preconditioner": "auto"},
        "excitation": case.excitation,
        "outputs": {"save_currents": "first", "save_coefficients": False},
    }
    if case.observation is not None:
        cfg["observation"] = case.observation
    return cfg


def build_case(case: Case | str, out_dir: str, elements_per_wavelength: float = 10.0) -> dict:
    """Write ``<out_dir>/<name>/mesh.msh`` and ``job.json``; returns a summary dict."""
    if isinstance(case, str):
        case = CASES[case]
    d = Path(out_dir) / case.name
    d.mkdir(parents=True, exist_ok=True)
    h = edge_length_for(case.frequency_hz, elements_per_wavelength)
    v, t = build_surface_mesh(case.shape, case.shape_params, h)
    mesh_path = d / "mesh.msh"
    write_msh(str(mesh_path), v, t, name=case.shape)
    cfg = job_config(case, str(mesh_path))
    job_path = d / "job.json"
    job_path.write_text(json.dumps(cfg, indent=2))
    meta = {"case": asdict(case), "edge_length_m": h, "mesh_stats": mesh_stats(v, t),
            "estimate": estimate(v, t, case.frequency_hz)}
    (d / "case.json").write_text(json.dumps(meta, indent=2))
    return {"name": case.name, "dir": str(d), "job": str(job_path), "mesh": str(mesh_path),
            "n_unknowns": meta["estimate"]["n_unknowns"],
            "method": meta["estimate"]["recommended_method"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the benchmark cases")
    b = sub.add_parser("build", help="generate meshes and job.json files")
    b.add_argument("names", nargs="*")
    b.add_argument("--all", action="store_true", help="build every case except those tagged 'heavy'")
    b.add_argument("--out", default="validation_out")
    b.add_argument("--epw", type=float, default=10.0, help="mesh edges per wavelength")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for c in CASES.values():
            print(f"{c.name:22s} {c.frequency_hz / 1e9:9.4f} GHz  ref={c.reference:5s} {c.description}")
        return 0
    names = args.names or [n for n, c in CASES.items() if "heavy" not in c.tags]
    if not args.names and not args.all:
        ap.error("give case names or --all")
    for n in names:
        if n not in CASES:
            ap.error(f"unknown case '{n}'")
        info = build_case(n, args.out, args.epw)
        print(f"{n:22s} N={info['n_unknowns']:>8d} ({info['method']})  {info['job']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
