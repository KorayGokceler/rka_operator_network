"""Provenance and per-excitation convergence in the result file (docs/contracts/result_hdf5.md)."""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from pathlib import Path

import h5py
import numpy as np
import pytest

MESH = Path(__file__).resolve().parents[2] / "core" / "geometry" / "tests" / "data" / "sphere_v22.msh"
JOB = {"mesh": {"file": str(MESH)}, "frequency_hz": 1.5e8, "method": "mom", "excitation": {"theta_deg": [0, 60]}}


def test_provenance_fields(run_solver):
    before = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    r = run_solver({**JOB, "solver": {"type": "direct", "tol": 1e-5}}, threads=2)
    assert r.done
    with h5py.File(r.output, "r") as f:
        m = dict(f["meta"].attrs)
        converged = f["convergence/converged"][()]
    assert m["git_commit"] == "unknown" or re.fullmatch(r"[0-9a-f]{40}", m["git_commit"])
    assert m["git_dirty"] in (-1, 0, 1)
    assert m["compiler"] != "unknown" and m["compiler"]
    assert m["build_flags"] and "/" not in m["build_flags"]
    created = dt.datetime.strptime(m["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    assert before <= created <= dt.datetime.now(dt.timezone.utc)
    assert m["mesh_sha256"] == hashlib.sha256(MESH.read_bytes()).hexdigest()
    assert m["threads"] == 2
    assert m["tolerance"] == 1e-5
    assert converged.dtype == np.int32 and converged.tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize("solver,expected", [
    ({"type": "gmres", "max_iter": 1, "tol": 1e-10, "preconditioner": "none"}, [0, 0, 0, 0]),
    ({"type": "gmres", "max_iter": 500, "tol": 1e-3}, [1, 1, 1, 1]),
])
def test_converged_flags(run_solver, solver, expected):
    r = run_solver({**JOB, "solver": solver})
    assert r.done
    with h5py.File(r.output, "r") as f:
        assert f["convergence/converged"][()].tolist() == expected
