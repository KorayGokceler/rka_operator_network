#!/usr/bin/env python3
"""Runs the test folders one by one and keeps the results.

    python tools/run_tests.py                         # every suite except the C++ unit tests
    python tools/run_tests.py backend python          # only these
    python tools/run_tests.py --cpp-build build/ci    # also the C++ unit tests of that build folder (ctest)
    python tools/run_tests.py backend -- -x -k upload # arguments after "--" go to pytest

The folders are separate runs on purpose: some hold test files with the same names and have their own pytest settings.
Each suite writes ``test-results/<suite>.xml`` (JUnit) and ``<suite>.json`` (commit, machine, date, counts);
``test-results/summary.md`` lists the counts and every skipped test with its reason. ``tools/release/make_str.py``
builds the test report from these files.

Exit code: 0 every requested suite ran without failure, 1 a test failed, 2 a requested suite could not be run.
Skipped tests do not change the exit code; read the summary. Uses only the standard library.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]

#: suite -> (folder, extra pytest arguments)
PYTEST_SUITES: dict[str, tuple[str, tuple[str, ...]]] = {
    "backend": ("backend/tests", ()),
    "backend-real": ("backend/tests", ("-m", "real_solver")),     # needs the compiled solver
    "python": ("python/tests", ()),
    "surrogate": ("surrogate/tests", ()),
    "rka": ("tools/rka/tests", ()),
    "desktop": ("desktop/tests", ()),
    "release": ("tools/release/tests", ()),
    "integration": ("tests/integration", ()),                      # needs the compiled solver
}
ALL = [*PYTEST_SUITES, "frontend", "cpp"]


def git(*args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def first_line(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = (r.stdout or r.stderr).strip().splitlines()
    return lines[0] if r.returncode == 0 and lines else ""


def solver_version() -> str:
    path = os.environ.get("RKA_SOLVER_PATH")
    if not path:
        found = sorted(ROOT.glob("build/*/apps/rka_solve/rka_solve")) or sorted(ROOT.glob("build/apps/rka_solve/rka_solve"))
        path = str(found[0]) if found else ""
    return first_line([path, "--version"]) if path else ""


def machine() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "torch", "gmsh", "fastapi", "pytest"):
        try:
            from importlib.metadata import version
            packages[name] = version(name)
        except Exception:  # noqa: BLE001 - not installed
            packages[name] = None
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "cpus": os.cpu_count(), "python": platform.python_version(), "packages": packages,
            "solver": solver_version() or None}


def meta() -> dict[str, Any]:
    vf = ROOT / "VERSION"
    return {"version": vf.read_text(encoding="utf-8").strip() if vf.is_file() else None,
            "commit": git("rev-parse", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "environment": machine()}


def read_junit(path: Path) -> dict[str, Any]:
    """Counts and skipped / failed cases of a JUnit XML file (pytest, vitest and ctest write it)."""
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    skipped: list[tuple[str, str]] = []
    failed: list[str] = []
    for case in ET.parse(path).getroot().iter("testcase"):
        name = " :: ".join(x for x in (case.get("classname"), case.get("name")) if x)
        skip = case.find("skipped")
        if case.find("failure") is not None or case.find("error") is not None or case.get("status") == "fail":
            counts["failed"] += 1
            failed.append(name)
        elif skip is not None or case.get("status") in ("notrun", "disabled"):
            counts["skipped"] += 1
            reason = (skip.get("message") or skip.text or "") if skip is not None else ""
            skipped.append((name, " ".join(reason.split()) or "no reason given"))
        else:
            counts["passed"] += 1
    return {**counts, "skipped_cases": skipped, "failed_cases": failed}


def command(suite: str, xml: Path, a: argparse.Namespace) -> tuple[Optional[list[str]], Path, str]:
    """(command, working folder, why it cannot run)."""
    if suite == "frontend":
        npx = shutil.which("npx")
        if not npx or not (ROOT / "frontend" / "node_modules" / "vitest").is_dir():
            return None, ROOT, "Node.js or frontend/node_modules is missing (cd frontend && npm ci)"
        return [npx, "--no-install", "vitest", "run", "--reporter=default", "--reporter=junit",
                f"--outputFile.junit={xml}"], ROOT / "frontend", ""
    if suite == "cpp":
        if not a.cpp_build:
            return None, ROOT, "no build folder given (--cpp-build)"
        ctest = shutil.which("ctest")
        build = Path(a.cpp_build).resolve()
        if not ctest or not (build / "CTestTestfile.cmake").is_file():
            return None, ROOT, f"ctest or a configured build with tests is missing in {build}"
        return [ctest, "--test-dir", str(build), "--output-on-failure", "--output-junit", str(xml)], ROOT, ""
    folder, extra = PYTEST_SUITES[suite]
    if not (ROOT / folder).is_dir():
        return None, ROOT, f"{folder} does not exist"
    if importlib.util.find_spec("pytest") is None:
        return None, ROOT, "pytest is not installed"
    return [sys.executable, "-m", "pytest", folder, "-q", "-p", "no:cacheprovider", "-rs", "--durations=10",
            f"--junitxml={xml}", *extra, *a.pytest_args], ROOT, ""


def run_suite(suite: str, out: Path, a: argparse.Namespace) -> dict[str, Any]:
    xml, info = out / f"{suite}.xml", out / f"{suite}.json"
    xml.unlink(missing_ok=True)                       # never report an earlier run
    cmd, cwd, why = command(suite, xml, a)
    result: dict[str, Any] = {"suite": suite, **meta()}
    if cmd is None:
        result.update(status="not run", reason=why)
    else:
        env = dict(os.environ)
        paths = [str(ROOT), str(ROOT / "python"), str(ROOT / "surrogate")]
        env["PYTHONPATH"] = os.pathsep.join(paths + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        print(f"\n== {suite}: {' '.join(cmd)}", flush=True)
        code = subprocess.run(cmd, cwd=cwd, env=env).returncode
        result["exit_code"] = code
        if xml.is_file():
            data = read_junit(xml)
            result.update({k: data[k] for k in ("passed", "failed", "skipped")})
            result["skipped_cases"], result["failed_cases"] = data["skipped_cases"], data["failed_cases"]
            ran = data["passed"] + data["failed"] + data["skipped"]
            result["status"] = "passed" if code == 0 and not data["failed"] and ran else "failed"
        else:
            result.update(status="failed", reason=f"no result file (exit code {code})")
    info.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def summary(results: list[dict[str, Any]]) -> str:
    lines = ["# Test run", ""]
    if results:
        m = results[0]
        env = m["environment"]
        lines += [f"Commit {m['commit']}{' (with uncommitted changes)' if m['dirty'] else ''}, {m['date_utc']} UTC, "
                  f"{env['system']} {env['machine']}, {env['cpus']} CPUs, Python {env['python']}, "
                  f"solver: {env['solver'] or 'none'}.", ""]
    lines += ["| Suite | Result | Passed | Failed | Skipped |", "|---|---|---:|---:|---:|"]
    for r in results:
        note = f" ({r['reason']})" if r.get("reason") else ""
        lines.append(f"| {r['suite']} | {r['status']}{note} | {r.get('passed', '-')} | {r.get('failed', '-')} | {r.get('skipped', '-')} |")
    for title, key in (("Failed tests", "failed_cases"), ("Skipped tests", "skipped_cases")):
        rows = [(r["suite"], x) for r in results for x in r.get(key, [])]
        if rows:
            lines += ["", f"## {title}", ""]
            lines += [f"- {s}: {x}" if isinstance(x, str) else f"- {s}: {x[0]}: {x[1]}" for s, x in rows]
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*", metavar="suite", help=f"of: {', '.join(ALL)}")
    ap.add_argument("--cpp-build", metavar="DIR", help="CMake build folder whose tests ctest runs (suite cpp)")
    ap.add_argument("--out", default=str(ROOT / "test-results"), help="result folder (default: test-results/)")
    a = ap.parse_args(argv)
    a.pytest_args = rest
    unknown = [s for s in a.suites if s not in ALL]
    if unknown:
        ap.error(f"unknown suite: {', '.join(unknown)}")
    suites = a.suites or [s for s in ALL if s != "cpp" or a.cpp_build]
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = [run_suite(s, out, a) for s in suites]
    if not a.suites and not a.cpp_build:
        results.append({"suite": "cpp", "status": "not run", "reason": "no build folder given (--cpp-build)", **meta()})
    text = summary(results)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    if any(r["status"] == "failed" for r in results):
        return 1
    return 2 if any(r["status"] == "not run" and r["suite"] in suites for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
