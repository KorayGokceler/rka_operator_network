"""Fixtures for the rka_solve integration tests (real C++ solver binary, no backend)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

C0 = 299_792_458.0
SOLVER_CANDIDATES = ("build/*/apps/rka_solve/rka_solve", "build/apps/rka_solve/rka_solve")


def find_solver() -> Optional[Path]:
    """Same discovery rule as backend/app/settings.py (RKA_SOLVER_PATH, else build/*/apps/rka_solve)."""
    env = os.environ.get("RKA_SOLVER_PATH")
    if env:
        p = Path(env)
        return p if p.is_file() and os.access(p, os.X_OK) else None
    for pattern in SOLVER_CANDIDATES:
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file() and os.access(p, os.X_OK):
                return p
    return None


@pytest.fixture(scope="session")
def solver_bin() -> Path:
    p = find_solver()
    if p is None:
        pytest.skip("rka_solve binary not built (cmake --build build/cli)")
    return p


@pytest.fixture(scope="session")
def meshes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Small benchmark meshes (Gmsh .msh) generated once per session."""
    pytest.importorskip("gmsh")
    from rka_py.geometry import generate
    from rka_py.geometry.mesh_io import write_msh
    from rka_py.geometry.shapes import build_surface_mesh

    d = tmp_path_factory.mktemp("meshes")
    lam = C0 / 1e9
    out: dict[str, Path] = {}
    # sphere r = 0.15 m @ 1 GHz: ka = 3.14, lambda/10 -> N ~ 1080
    generate("sphere", {"radius": 0.15}, lam / 10, str(d / "sphere_ka3.msh"))
    out["sphere_ka3"] = d / "sphere_ka3.msh"
    # sphere ka ~ 1.05, lambda/20 -> N ~ 270..1000
    generate("sphere", {"radius": 0.05}, lam / 20, str(d / "sphere_ka1.msh"))
    out["sphere_ka1"] = d / "sphere_ka1.msh"
    # sphere r = 0.15 m @ 2 GHz (ka = 6.3, lambda/10, N ~ 4300): large enough for MLFMA vs dense comparisons
    generate("sphere", {"radius": 0.15}, lam / 20, str(d / "sphere_ka6.msh"))
    out["sphere_ka6"] = d / "sphere_ka6.msh"
    # 3 lambda square plate (0.9 m) @ 1 GHz, lambda/10
    generate("plate", {"length_x": 0.9, "length_y": 0.9}, lam / 10, str(d / "plate.msh"))
    out["plate"] = d / "plate.msh"
    # 1 lambda square plate (0.3 m) @ 1 GHz, lambda/25: the fine mesh makes the EFIE hard for an iterative solver
    generate("plate", {"length_x": 0.3, "length_y": 0.3}, lam / 25, str(d / "plate_fine.msh"))
    out["plate_fine"] = d / "plate_fine.msh"
    # two 1 lambda plates, lambda/50 apart and not aligned
    v, t = build_surface_mesh("plate", {"length_x": 0.3, "length_y": 0.3}, lam / 10)
    write_msh(str(d / "two_plates.msh"), np.concatenate([v, v + [0.015, 0.01, lam / 50]]), np.concatenate([t, t + len(v)]), name="two_plates")
    out["two_plates"] = d / "two_plates.msh"
    return out


class SolverRun:
    def __init__(self, rc: int, events: list[dict[str, Any]], stdout: str, stderr: str, output: Path):
        self.rc, self.events, self.stdout, self.stderr, self.output = rc, events, stdout, stderr, output

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("event") == kind]

    @property
    def done(self) -> dict[str, Any]:
        d = self.of("done")
        assert len(d) == 1, f"no done event; rc={self.rc} events tail={self.events[-3:]} stderr={self.stderr[-500:]}"
        return d[0]


@pytest.fixture
def run_solver(solver_bin: Path, tmp_path: Path):
    """run_solver(config_dict, name='result', threads=2) -> SolverRun (stdout must be pure JSON lines)."""
    counter = {"n": 0}

    def _run(cfg: dict[str, Any], threads: int = 2, timeout: float = 600.0, raw: Optional[str] = None) -> SolverRun:
        counter["n"] += 1
        cfgp = tmp_path / f"job{counter['n']}.json"
        out = tmp_path / f"result{counter['n']}.h5"
        cfgp.write_text(raw if raw is not None else json.dumps(cfg), encoding="utf-8")
        p = subprocess.run([str(solver_bin), "--config", str(cfgp), "--output", str(out), "--threads", str(threads)],
                           capture_output=True, text=True, timeout=timeout)
        events = []
        for line in p.stdout.splitlines():
            events.append(json.loads(line))  # every stdout line must be a JSON object
            assert isinstance(events[-1], dict) and "event" in events[-1]
        return SolverRun(p.returncode, events, p.stdout, p.stderr, out)

    return _run
