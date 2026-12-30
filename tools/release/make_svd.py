#!/usr/bin/env python3
"""Version description (SVD): what exactly a delivery is made of.

    python tools/release/make_svd.py --out release/ [--solver /path/rka_solve] [--pip-freeze]

Writes SVD.md and svd.json: product version, commit, uncommitted changes, the tracked files and one hash over them,
data format numbers, dependency files with SHA-256, solver and compiler version, known problems of CHANGELOG.md.
No time stamp: two runs on the same tree and machine give the same files. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
DEPENDENCY_FILES = ("backend/requirements.txt", "python/pyproject.toml", "surrogate/pyproject.toml",
                    "tools/rka/pyproject.toml", "frontend/package.json", "frontend/package-lock.json", "Dockerfile",
                    "desktop/packaging/components.txt", "CMakeLists.txt")
# data format numbers: (name, file, pattern of the line that fixes it)
FORMATS = (("sonuç dosyası (rka-result)", "python/rka_py/io/results.py", r"^FORMAT_VERSION = (\d+)"),
           ("veri seti (rka-surrogate)", "python/rka_py/datagen/shard.py", r"^FORMAT_VERSION = (\d+)"),
           ("tek dosyalık veri seti", "python/rka_py/datagen/dataset.py", r"^PACK_FORMAT_VERSION = (\d+)"))


def run(cmd: list[str]) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=ROOT)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def first_line(cmd: list[str]) -> Optional[str]:
    out = run(cmd)
    return out.splitlines()[0] if out else None


def known_problems(version: str) -> list[dict[str, str]]:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## \[{re.escape(version)}\].*?(?=^## \[|\Z)", text, re.M | re.S)
    rows = re.findall(r"^\| (BS-\d+) \| (.*?) \| (.*?) \|\s*$", m.group(0), re.M) if m else []
    return [{"id": i, "problem": p.strip(), "note": n.strip()} for i, p, n in rows]


def collect(solver: Optional[str], pip_freeze: bool) -> dict[str, Any]:
    commit = run(["git", "rev-parse", "HEAD"])
    index = run(["git", "ls-files", "-s"])
    if commit is None or index is None:
        raise SystemExit("make_svd: this is not a git checkout; the version description needs the commit")
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    status = (run(["git", "status", "--porcelain"]) or "").splitlines()
    formats = {}
    for name, f, pattern in FORMATS:
        m = re.search(pattern, (ROOT / f).read_text(encoding="utf-8"), re.M) if (ROOT / f).is_file() else None
        formats[name] = int(m.group(1)) if m else None
    data: dict[str, Any] = {
        "product": "Crest Studio", "version": version, "commit": commit,
        "dirty": any(not s.startswith("??") for s in status), "untracked_files": sum(s.startswith("??") for s in status),
        "tracked_files": len(index.splitlines()), "tree_sha256": hashlib.sha256(index.encode()).hexdigest(),
        "formats": formats,
        "dependency_files": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                             for f in DEPENDENCY_FILES if (ROOT / f).is_file()},
        "solver_version": first_line([solver, "--version"]) if solver else None,
        "build_machine": {"system": platform.system(), "machine": platform.machine(),
                          "python": platform.python_version(), "cxx": first_line([os.environ.get("CXX", "c++"), "--version"]),
                          "cmake": first_line(["cmake", "--version"])},
        "known_problems": known_problems(version),
    }
    if pip_freeze:
        frozen = run([sys.executable, "-m", "pip", "freeze"])
        data["pip_freeze"] = sorted(frozen.splitlines()) if frozen is not None else None
    return data


def markdown(d: dict[str, Any]) -> str:
    none = "kaydedilmedi"
    machine = d["build_machine"]
    out = ["# Sürüm tanımı (SVD)", "",
           "| Doküman kodu | SVD |", "|---|---|", f"| Ürün | {d['product']} |", f"| Ürün sürümü | {d['version']} |",
           "| Durum | Taslak, onaylanmadı |", "| Hazırlayan | `tools/release/make_svd.py` |", "| Onaylayan | |", "",
           "## Kaynak", "", "| Konu | Değer |", "|---|---|", f"| Commit | `{d['commit']}` |",
           f"| Kaydedilmemiş değişiklik | {'**VAR: bu bir sürüm değildir**' if d['dirty'] else 'yok'} |",
           f"| Depoda olmayan dosya | {d['untracked_files']} |", f"| İzlenen dosya sayısı | {d['tracked_files']} |",
           f"| Dosya listesinin SHA-256 özeti (`git ls-files -s`) | `{d['tree_sha256']}` |",
           "", "## Veri biçimi numaraları", "", "| Biçim | Numara |", "|---|---|"]
    out += [f"| {k} | {v if v is not None else none} |" for k, v in d["formats"].items()]
    out += ["", "## Bağımlılık dosyaları", "", "| Dosya | SHA-256 |", "|---|---|"]
    out += [f"| `{k}` | `{v}` |" for k, v in d["dependency_files"].items()]
    out += ["", "## Derleme ortamı (bu belgenin üretildiği makine)", "", "| Konu | Değer |", "|---|---|",
            f"| Sistem | {machine['system']} {machine['machine']} |", f"| Python | {machine['python']} |",
            f"| C++ derleyicisi | {machine['cxx'] or none} |", f"| CMake | {machine['cmake'] or none} |",
            f"| Çözücü sürümü | {d['solver_version'] or none} |"]
    if "pip_freeze" in d:
        out += ["", "## Python paketleri (`pip freeze`)", "", "```", *(d["pip_freeze"] or [none]), "```"]
    out += ["", "## Bilinen sorunlar", "", "| Kimlik | Sorun | Not |", "|---|---|---|"]
    out += [f"| {p['id']} | {p['problem']} | {p['note']} |" for p in d["known_problems"]] or ["| - | kayıtlı sorun yok | |"]
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("release"), help="folder for SVD.md and svd.json")
    ap.add_argument("--solver", default=os.environ.get("RKA_SOLVER_PATH"), help="rka_solve of the delivery")
    ap.add_argument("--pip-freeze", action="store_true", help="also list the installed Python packages")
    a = ap.parse_args(argv)
    data = collect(a.solver, a.pip_freeze)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "svd.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (a.out / "SVD.md").write_text(markdown(data), encoding="utf-8")
    print(f"make_svd: {data['version']} {data['commit'][:12]}{' (dirty)' if data['dirty'] else ''} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
