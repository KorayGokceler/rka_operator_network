#!/usr/bin/env python3
"""Run clang-tidy (.clang-tidy) over the C++ product sources and compare the finding counts with the baseline.

    cmake --preset tidy
    cpp_ratchet.py build/tidy              # exit 1 if a count rises or a new file or check has findings
    cpp_ratchet.py build/tidy --update     # write the baseline (after removing findings; say why if one is added)

Counts are kept per file and check in cpp_baseline.json: they may fall, never rise. Exit code 2: the analysis itself
failed (a file does not parse: clang-tidy would still print numbers, but they would mean nothing). Needs clang-tidy 18
(CLANG_TIDY overrides the program) and the OpenMP header of clang (libomp-18-dev).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).resolve().parent / "cpp_baseline.json"
LINE = re.compile(r"^(?P<file>[^:\n]+):(?P<line>\d+):(?P<col>\d+): (?P<level>warning|error): .*\[(?P<check>[^\]]+)\]$")


def sources() -> list[Path]:
    return sorted(ROOT.glob("core/*/src/*.cpp")) + sorted(ROOT.glob("apps/rka_solve/*.cpp"))


def analyse(build: Path, source: Path) -> tuple[Path, int, str]:
    tool = os.environ.get("CLANG_TIDY", "clang-tidy-18")
    p = subprocess.run([tool, "-p", str(build), "--quiet", str(source)], capture_output=True, text=True, check=False)
    return source, p.returncode, p.stdout + p.stderr


def findings(build: Path, jobs: int) -> tuple[dict[str, dict[str, int]], list[str]]:
    """({file: {check: count}}, errors).  A finding in a header counts once, however many files include it."""
    seen: set[tuple[str, int, int, str]] = set()
    errors: list[str] = []
    with ThreadPoolExecutor(jobs) as pool:
        for source, code, text in pool.map(lambda s: analyse(build, s), sources()):
            bad = [ln for ln in text.splitlines() if "clang-diagnostic-error" in ln or ln.startswith("error:")
                   or ": error: " in ln and "-warnings-as-errors" not in ln]
            if bad or code != 0:
                errors.append(f"{source.relative_to(ROOT)}: " + (bad[0] if bad else f"clang-tidy exit code {code}"))
            for ln in text.splitlines():
                m = LINE.match(ln)
                if not m:
                    continue
                path = Path(os.path.normpath(m["file"]))
                if not path.is_relative_to(ROOT) or path.relative_to(ROOT).parts[0] not in ("core", "apps"):
                    continue
                seen.add((path.relative_to(ROOT).as_posix(), int(m["line"]), int(m["col"]), m["check"]))
    counts = Counter((f, c) for f, _, _, c in seen)
    result: dict[str, dict[str, int]] = {}
    for (f, c), n in sorted(counts.items()):
        result.setdefault(f, {})[c] = n
    return result, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", type=Path, help="build folder with compile_commands.json (cmake --preset tidy)")
    ap.add_argument("--update", action="store_true", help="write the baseline")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    build = args.build.resolve()
    # solve_job.cpp includes a header that the build generates
    subprocess.run(["cmake", "--build", str(build), "--target", "rka_build_info"], check=True, stdout=subprocess.DEVNULL)
    now, errors = findings(build, args.jobs)
    if errors:
        print("clang-tidy could not analyse:", *errors, sep="\n  ", file=sys.stderr)
        return 2
    total = sum(sum(v.values()) for v in now.values())
    if args.update:
        BASELINE.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline written: {total} findings in {len(now)} files")
        return 0
    old = json.loads(BASELINE.read_text(encoding="utf-8"))
    risen, fallen = [], 0
    for f in sorted(now.keys() | old.keys()):
        a, b = old.get(f, {}), now.get(f, {})
        for c in sorted(a.keys() | b.keys()):
            if b.get(c, 0) > a.get(c, 0):
                risen.append(f"{f}: {c}: {a.get(c, 0)} -> {b.get(c, 0)}")
            fallen += max(0, a.get(c, 0) - b.get(c, 0))
    print(f"clang-tidy: {total} findings, baseline {sum(sum(v.values()) for v in old.values())}")
    if risen:
        print("more findings than the baseline:", *risen, sep="\n  ")
        return 1
    if fallen:
        print(f"{fallen} findings fewer than the baseline: run with --update and commit cpp_baseline.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
