"""Shared fixtures: the rka_solve binary (skip if not built), solved icospheres / plate."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "surrogate", ROOT / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rka_surrogate.tools.meshgen import icosphere, plate, write_obj  # noqa: E402


def find_solver():
    env = os.environ.get("RKA_SOLVER_PATH")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    cands = [p for p in ROOT.glob("build/*/apps/rka_solve/rka_solve") if p.is_file() and os.access(p, os.X_OK)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


@pytest.fixture(scope="session")
def solver_bin() -> Path:
    p = find_solver()
    if p is None:
        pytest.skip("rka_solve binary not built")
    return p


@pytest.fixture(scope="session")
def solve(solver_bin, tmp_path_factory):
    """solve(vertices, triangles, cfg_updates, name) -> result.h5 path (writes an OBJ mesh, runs rka_solve)."""
    work = tmp_path_factory.mktemp("solves")
    counter = {"n": 0}

    def _solve(vertices, triangles, cfg, threads=2):
        counter["n"] += 1
        n = counter["n"]
        mesh = write_obj(work / f"mesh{n}.obj", vertices, triangles)
        job = {"mesh": {"file": str(mesh)}, **cfg}
        jp, out = work / f"job{n}.json", work / f"res{n}.h5"
        jp.write_text(json.dumps(job))
        r = subprocess.run([str(solver_bin), "--config", str(jp), "--output", str(out), "--threads", str(threads)],
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-800:] + r.stdout[-400:]
        return out

    return _solve


@pytest.fixture(scope="session")
def sphere_result(solve):
    """Icosphere r = 0.1 m at 1.5 GHz (ka = 3.1, N = 1920), 7 incidence angles x 2 pols, all coefficients + RWG saved."""
    v, t = icosphere(0.1, 3)
    cfg = {"frequency_hz": 1.5e9,
           "excitation": {"mode": "monostatic", "theta_deg": [0, 30, 60, 90, 120, 150, 180], "phi_deg": [0, 40],
                          "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True}}
    return solve(v, t, cfg), v, t


@pytest.fixture(scope="session")
def plate_result(solve):
    """3 lambda square plate at 1 GHz, EFIE, broadside + oblique, coefficients + RWG saved."""
    lam = 299792458.0 / 1e9
    v, t = plate(3 * lam, 3 * lam, 30, 30)
    cfg = {"frequency_hz": 1e9,
           "excitation": {"mode": "monostatic", "theta_deg": [0, 20, 40], "phi_deg": 0, "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True}}
    return solve(v, t, cfg), v, t


@pytest.fixture(scope="session")
def tiny_shard(solver_bin, tmp_path_factory):
    """Synthetic shard: 5 small icospheres / ellipsoids (N = 480), 2 frequencies, phi sweep 0..180 step 20, 2 pols."""
    from rka_surrogate.tools.synthetic import make_synthetic_shard
    d = tmp_path_factory.mktemp("shard")
    path = d / "tiny.h5"
    make_synthetic_shard(path, solver_bin, d / "work", n_designs=5, freqs_hz=(0.9e9, 1.3e9), coeff_every=5,
                         splits=["train", "train", "train", "val", "test"])
    return path
