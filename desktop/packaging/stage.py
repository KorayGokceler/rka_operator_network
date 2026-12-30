"""Put the files of the installed application into one folder.

    python desktop/packaging/stage.py OUT --solver rka_solve.exe --linux-solver rka_solve [--dist frontend/dist]

OUT gets backend/, python/, surrogate/, frontend/dist, desktop/crest_desktop, bin/ (solver of this system) and linux/
(solver sent to a GPU server). The Python runtime is added by the build workflow."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKIP = shutil.ignore_patterns("run.sh", ".gitignore", "__pycache__", "tests", "data", "*.egg-info", "*.pyc", ".pytest_cache", "bench*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--solver", type=Path, required=True)
    ap.add_argument("--linux-solver", type=Path, required=True)
    ap.add_argument("--dist", type=Path, default=REPO / "frontend" / "dist")
    a = ap.parse_args()
    if not (a.dist / "index.html").is_file():
        raise SystemExit(f"{a.dist}: build the interface first (npm run build)")
    a.out.mkdir(parents=True, exist_ok=True)
    for d in ("backend", "python", "surrogate"):
        shutil.copytree(REPO / d, a.out / d, ignore=SKIP, dirs_exist_ok=True)
    shutil.copytree(a.dist, a.out / "frontend" / "dist", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.gz", "*.map"))
    shutil.copytree(REPO / "desktop" / "crest_desktop", a.out / "desktop" / "crest_desktop", ignore=SKIP, dirs_exist_ok=True)
    shutil.copy2(REPO / "THIRD_PARTY_NOTICES.md", a.out / "THIRD_PARTY_NOTICES.md")
    for src, dst in ((a.solver, a.out / "bin" / a.solver.name), (a.linux_solver, a.out / "linux" / "rka_solve")):
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(src, dst)
        dst.chmod(0o755)
    print("staged", a.out)


if __name__ == "__main__":
    main()
