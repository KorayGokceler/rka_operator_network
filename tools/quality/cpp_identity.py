#!/usr/bin/env python3
"""Run the small jobs of tests/integration/data/identity with two rka_solve binaries and compare the results.

    cpp_identity.py OLD_BINARY NEW_BINARY WORK_DIR [--rtol 1e-12] [--threads 1 2]

Without --rtol the results must be bit-identical (compare_results.py --exact). The two binaries must be built with the
same compiler and flags on the same machine. Exit code 0 only if every job ran and agreed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_results import compare  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JOBS = sorted((ROOT / "tests" / "integration" / "data" / "identity").glob("*.json"))


def solve(binary: Path, job: Path, out: Path, threads: int) -> None:
    # cwd = repository root: the mesh paths of the jobs are relative to it
    p = subprocess.run([str(binary), "--config", str(job), "--output", str(out), "--threads", str(threads)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"{binary} {job.name}: exit code {p.returncode}\n{p.stdout[-1000:]}\n{p.stderr[-1000:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--rtol", type=float, default=None)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()
    if not JOBS:
        print("no jobs found", file=sys.stderr)
        return 2
    args.work.mkdir(parents=True, exist_ok=True)
    failed = 0
    for job in JOBS:
        for n in args.threads:
            a, b = (args.work.resolve() / f"{job.stem}-t{n}-{side}.h5" for side in ("old", "new"))
            try:
                solve(args.old.resolve(), job, a, n)
                solve(args.new.resolve(), job, b, n)
                differences = compare(str(a), str(b), args.rtol)
            except (RuntimeError, OSError) as e:
                differences = [str(e)]
            mode = "exact" if args.rtol is None else f"rtol {args.rtol:g}"
            print(f"{job.stem} threads={n} ({mode}): {'equal' if not differences else 'DIFFERENT'}")
            for line in differences:
                print("   ", line)
            failed += bool(differences)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
