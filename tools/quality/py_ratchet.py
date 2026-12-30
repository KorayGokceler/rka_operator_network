#!/usr/bin/env python3
"""Lint ratchet: ``python tools/quality/py_ratchet.py [--update]``.

Runs ``ruff check`` with the root ``ruff.toml`` and compares the number of findings per file and rule with
``py_ruff_baseline.json``.  Exit 1 if any count grew (a new finding), 0 otherwise.  ``--update`` rewrites the baseline
(after findings were fixed).
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("py_ruff_baseline.json")


def findings() -> dict[str, int]:
    r = subprocess.run(["ruff", "check", "--no-cache", "--output-format", "json"], cwd=ROOT, capture_output=True, text=True,
                       check=False)
    if r.returncode not in (0, 1):
        raise SystemExit(f"ruff failed: {r.stderr.strip()}")
    count = collections.Counter(f"{Path(f['filename']).relative_to(ROOT).as_posix()} {f['code']}" for f in json.loads(r.stdout))
    return dict(sorted(count.items()))


def main(argv: list[str]) -> int:
    now = findings()
    if "--update" in argv:
        BASELINE.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")
        print(f"{BASELINE.name}: {sum(now.values())} findings")
        return 0
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    grown = {k: (base.get(k, 0), n) for k, n in now.items() if n > base.get(k, 0)}
    for key, (before, after) in grown.items():
        print(f"{key}: {before} -> {after}")
    print(f"{sum(now.values())} findings, baseline {sum(base.values())}")
    return 1 if grown else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
