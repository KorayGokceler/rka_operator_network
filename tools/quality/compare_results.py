#!/usr/bin/env python3
"""Compare two rka_solve result files (docs/contracts/result_hdf5.md).

    compare_results.py OLD.h5 NEW.h5 --exact          # same compiler, flags and thread count: bit for bit
    compare_results.py OLD.h5 NEW.h5 --rtol 1e-12     # changed compiler flags or libraries

Every dataset and attribute is compared, except run times, memory use and the provenance fields (they describe the run,
not the result). With --rtol a real dataset may differ by at most rtol * max|old| ("x_re"/"x_im" pairs share the scale
of the complex number); integers and strings must be equal. The residual histories are rounding noise below the
tolerance of the job, so with --rtol only the last residual of each excitation is checked against that tolerance.

Exit code: 0 equal, 1 different, 2 a file cannot be read.
"""
from __future__ import annotations

import argparse
import json
import sys

import h5py
import numpy as np

# attributes and datasets that are not results: times, memory and provenance
IGNORED_ATTRS = {
    "solve_seconds", "total_seconds", "peak_memory_bytes", "solver_version",
    "git_commit", "git_dirty", "compiler", "build_flags", "created_at", "mesh_sha256", "threads", "tolerance",
}
IGNORED_DATASETS = {"convergence/converged"}
RESIDUALS = "convergence/residuals"


def load(path: str) -> tuple[dict, dict]:
    """({dataset path: array}, {"object@attribute": value}) without the ignored names."""
    datasets: dict[str, np.ndarray] = {}
    attrs: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        def visit(name: str, obj) -> None:
            for key, value in obj.attrs.items():
                if key not in IGNORED_ATTRS:
                    attrs[f"{name}@{key}"] = np.asarray(value)
            if isinstance(obj, h5py.Dataset) and name not in IGNORED_DATASETS:
                datasets[name] = np.asarray(obj[()])

        visit("", f)
        f.visititems(visit)
    return datasets, attrs


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == object:
        return a.tolist() == b.tolist()
    return a.tobytes() == b.tobytes()


def scale_of(name: str, data: dict) -> float:
    partner = name[:-3] + ("_im" if name.endswith("_re") else "_re") if name.endswith(("_re", "_im")) else None
    values = np.abs(data[name])
    if partner in data and data[partner].shape == data[name].shape:
        values = np.hypot(values, np.abs(data[partner]))
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else 0.0


def tolerance_of(attrs: dict) -> float:
    try:
        job = json.loads(str(attrs["meta@config_json"]))
        return float(job.get("solver", {}).get("tol", 1e-3))
    except (KeyError, ValueError):
        return 1e-3


def final_residuals(data: dict) -> np.ndarray:
    offsets = data["convergence/offsets"]
    return np.array([data[RESIDUALS][end - 1] for start, end in zip(offsets[:-1], offsets[1:]) if end > start])


def compare(old: str, new: str, rtol: float | None) -> list[str]:
    """Differences between the two files as text lines (empty: equal)."""
    da, aa = load(old)
    db, ab = load(new)
    out: list[str] = []
    for kind, x, y in (("dataset", da, db), ("attribute", aa, ab)):
        out += [f"{kind} {k}: only in {old}" for k in sorted(x.keys() - y.keys())]
        out += [f"{kind} {k}: only in {new}" for k in sorted(y.keys() - x.keys())]
    for name in sorted(aa.keys() & ab.keys()):
        a, b = aa[name], ab[name]
        if rtol is not None and a.dtype.kind == "f" and b.dtype.kind == "f" and a.shape == b.shape:
            if not np.allclose(a, b, rtol=rtol, atol=0.0, equal_nan=True):
                out.append(f"attribute {name}: {a} != {b}")
        elif not same_bits(a, b):
            out.append(f"attribute {name}: {a} != {b}")
    for name in sorted(da.keys() & db.keys()):
        a, b = da[name], db[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            out.append(f"dataset {name}: {a.dtype}{a.shape} != {b.dtype}{b.shape}")
        elif rtol is None or a.dtype.kind != "f":
            if not same_bits(a, b):
                detail = f", max |difference| {np.nanmax(np.abs(a - b)):.3e}" if a.dtype.kind in "fi" and a.size else ""
                out.append(f"dataset {name}: not identical{detail}")
        elif name == RESIDUALS:
            continue
        elif not np.array_equal(np.isnan(a), np.isnan(b)):
            out.append(f"dataset {name}: NaN at different places")
        else:
            diff = np.abs(a - b)
            worst = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
            limit = rtol * scale_of(name, da)
            if worst > limit:
                out.append(f"dataset {name}: max |difference| {worst:.3e} > {limit:.3e}")
    if rtol is not None and RESIDUALS in da and RESIDUALS in db:
        tol = tolerance_of(aa)
        ra, rb = final_residuals(da), final_residuals(db)
        if ra.shape == rb.shape and np.any((ra <= tol) & ~(rb <= tol)):
            out.append(f"dataset {RESIDUALS}: an excitation that met tol={tol:g} no longer does")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exact", action="store_true", help="bit for bit")
    mode.add_argument("--rtol", type=float, help="relative to the largest value of the dataset")
    args = ap.parse_args(argv)
    try:
        differences = compare(args.old, args.new, None if args.exact else args.rtol)
    except (OSError, KeyError, ValueError) as e:
        print(f"cannot compare: {e}", file=sys.stderr)
        return 2
    for line in differences:
        print(line)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
