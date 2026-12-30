#!/usr/bin/env python3
"""Requirements (docs/muhendislik/requirements.csv) against the code and the tests, and the traceability matrix.

    python tools/release/check_trace.py            # check and write docs/muhendislik/RTM.md
    python tools/release/check_trace.py --check    # check only, also that RTM.md is up to date

Columns: id;text;source;priority;method;code;test;status. ``code`` and ``test`` hold references separated by ``|``:

    path                         a file or folder (in ``test``: a test file, or a document used as evidence)
    path/test_x.py::test_name    one pytest function
    path/x.test.tsx::title       one vitest case
    gtest:Suite.Name, gtest:Suite.*
    ci:workflow.yml#Step name    a step of .github/workflows

Exit code 1 on: a repeated or malformed id, an unknown status or method, a path, test, gtest or CI step that does not
exist, or "karşılandı" without a test or an evidence file. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "docs" / "muhendislik" / "requirements.csv"
RTM = ROOT / "docs" / "muhendislik" / "RTM.md"
COLUMNS = ["id", "text", "source", "priority", "method", "code", "test", "status"]
STATUS = ("karşılandı", "kısmen", "doğrulanmadı")
METHODS = {"T": "test", "A": "analiz", "D": "gösterim", "I": "inceleme"}
PRIORITIES = ("Y", "O", "D")
PYTEST_DIRS = ("backend/tests", "python/tests", "surrogate/tests", "tests/integration", "tools/rka/tests",
               "desktop/tests", "tools/release/tests")
GTEST = re.compile(r"^\s*TEST(?:_F|_P)?\(\s*(\w+)\s*,\s*(\w+)\s*\)", re.M)


def refs(cell: str) -> list[str]:
    return [r.strip() for r in cell.split("|") if r.strip()]


def load(path: Path = CSV) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=";")
        header = next(reader)
        if header != COLUMNS:
            raise ValueError(f"{path}: columns must be {';'.join(COLUMNS)}")
        rows = []
        for n, row in enumerate(reader, 2):
            if len(row) != len(COLUMNS):
                raise ValueError(f"{path}:{n}: {len(row)} columns instead of {len(COLUMNS)}")
            rows.append(dict(zip(COLUMNS, (c.strip() for c in row))))
    return rows


def gtests(root: Path = ROOT) -> set[str]:
    out: set[str] = set()
    for top in ("core", "apps"):
        for f in sorted((root / top).glob("**/*.cpp")):
            out.update(f"{s}.{n}" for s, n in GTEST.findall(f.read_text(encoding="utf-8", errors="replace")))
    return out


def test_files(root: Path = ROOT) -> list[str]:
    """Every pytest and vitest file of the project, relative to the root."""
    files = [p for d in PYTEST_DIRS for p in (root / d).glob("test_*.py")]
    files += (root / "frontend" / "src").glob("**/*.test.ts*")
    return sorted(p.relative_to(root).as_posix() for p in files)


def functions(path: Path) -> list[str]:
    return re.findall(r"^\s*(?:async\s+)?def (test_\w+)\s*\(", path.read_text(encoding="utf-8"), re.M)


def check_ref(ref: str, known_gtests: set[str], root: Path = ROOT) -> Optional[str]:
    """None if the reference exists, else what is wrong."""
    if ref.startswith("gtest:"):
        name = ref[6:]
        if name.endswith(".*"):
            return None if any(t.startswith(name[:-1]) for t in known_gtests) else f"no gtest suite {name[:-2]}"
        return None if name in known_gtests else f"no gtest {name}"
    if ref.startswith("ci:"):
        workflow, _, step = ref[3:].partition("#")
        f = root / ".github" / "workflows" / workflow
        if not f.is_file():
            return f"no workflow {workflow}"
        names = re.findall(r"^\s*-?\s*name:\s*(.+?)\s*$", f.read_text(encoding="utf-8"), re.M)
        return None if step in (n.strip("\"'") for n in names) else f"no step '{step}' in {workflow}"
    path, sep, name = ref.partition("::")
    f = root / path
    if path.startswith("/") or ".." in Path(path).parts or not f.exists():
        return f"no file {path}"
    if not sep:
        return None
    if path.endswith(".py"):
        return None if name in functions(f) else f"no test {name} in {path}"
    text = f.read_text(encoding="utf-8")
    return None if any(f"{q}{name}{q}" in text for q in "'\"`") else f"no test titled '{name}' in {path}"


def check(rows: list[dict[str, str]], root: Path = ROOT) -> list[str]:
    known = gtests(root)
    errors: list[str] = []
    seen: set[str] = set()
    for r in rows:
        rid = r["id"]
        if not re.fullmatch(r"[A-Z]{2,4}-\d{2}", rid):
            errors.append(f"{rid!r}: not an id like SOL-01")
        if rid in seen:
            errors.append(f"{rid}: used twice")
        seen.add(rid)
        if not r["text"]:
            errors.append(f"{rid}: no text")
        if r["status"] not in STATUS:
            errors.append(f"{rid}: status {r['status']!r} is not one of {', '.join(STATUS)}")
        if r["method"] not in METHODS:
            errors.append(f"{rid}: method {r['method']!r} is not one of {', '.join(METHODS)}")
        if r["priority"] not in PRIORITIES:
            errors.append(f"{rid}: priority {r['priority']!r} is not one of {', '.join(PRIORITIES)}")
        if "/" in r["source"] and not (root / r["source"]).exists():
            errors.append(f"{rid}: source {r['source']} does not exist")
        if not refs(r["code"]):
            errors.append(f"{rid}: no code reference")
        for ref in refs(r["code"]) + refs(r["test"]):
            why = check_ref(ref, known, root)
            if why:
                errors.append(f"{rid}: {why}")
        if r["status"] == "karşılandı" and not refs(r["test"]):
            errors.append(f"{rid}: 'karşılandı' needs a test or an evidence file")
    return errors


def _cell(refs_: list[str]) -> str:
    return "<br>".join(f"`{r}`" for r in refs_) or "-"


def matrix(rows: list[dict[str, str]], root: Path = ROOT) -> str:
    """The text of RTM.md; depends only on the requirements, the test sources and VERSION."""
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    count = {s: sum(r["status"] == s for r in rows) for s in STATUS}
    out = ["# İzlenebilirlik matrisi (RTM)", "",
           "| Doküman kodu | RTM |", "|---|---|", "| Revizyon | A |", f"| Ürün sürümü | {version} |",
           "| Durum | Taslak, onaylanmadı |", "| Hazırlayan | `tools/release/check_trace.py` (kendiliğinden üretilir) |",
           "| Onaylayan | |", "",
           "Elle düzenlemeyin: kaynak [requirements.csv](requirements.csv). Tarih için git geçmişine bakın. Tablodaki",
           "durum, testin varlığını ve değerlendirmeyi gösterir; bir koşunun sonucunu değil (o, test raporundadır).", "",
           f"Gereksinim sayısı {len(rows)}: " + ", ".join(f"{count[s]} {s}" for s in STATUS) + ".", "",
           "## Gereksinimden koda ve teste", "",
           "| Kimlik | Gereksinim | Yöntem | Kod | Test ya da kanıt | Durum |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['id']} | {r['text'].replace('|', '/')} | {r['method']} | {_cell(refs(r['code']))} | "
                   f"{_cell(refs(r['test']))} | {r['status']} |")

    by_test: dict[str, list[str]] = {}
    for r in rows:
        for ref in refs(r["test"]):
            by_test.setdefault(ref, []).append(r["id"])
    out += ["", "## Testten gereksinime", "", "| Test ya da kanıt | Gereksinimler |", "|---|---|"]
    out += [f"| `{ref}` | {', '.join(ids)} |" for ref, ids in sorted(by_test.items())]

    out += ["", "## Gereksinime bağlı olmayan testler", "",
            "Bu testler koşulur, ama henüz bir gereksinime bağlanmamıştır.", "",
            "| Test dosyası ya da gtest grubu | Bağlı olmayan test sayısı |", "|---|---|"]
    whole = {ref for ref in by_test if "::" not in ref and not ref.startswith(("gtest:", "ci:"))}
    for f in test_files(root):
        if f in whole:
            continue
        named = {ref.partition("::")[2] for ref in by_test if ref.startswith(f + "::")}
        if f.endswith(".py"):
            left = len([n for n in functions(root / f) if n not in named])
        else:
            text = (root / f).read_text(encoding="utf-8")
            left = max(len(re.findall(r"^\s*(?:it|test)(?:\.each\(.*?\))?\(", text, re.M)) - len(named), 0)
        if left:
            out.append(f"| `{f}` | {left} |")
    known = gtests(root)
    for suite in sorted({t.split(".")[0] for t in known}):
        if f"gtest:{suite}.*" in by_test:
            continue
        left = [t for t in known if t.startswith(suite + ".") and f"gtest:{t}" not in by_test]
        out.append(f"| `gtest:{suite}.*` | {len(left)} |")
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="do not write RTM.md; fail if it is out of date")
    a = ap.parse_args(argv)
    try:
        rows = load()
    except (OSError, ValueError, StopIteration) as exc:
        print(f"check_trace: {exc}")
        return 1
    errors = check(rows)
    if not errors:
        text = matrix(rows)
        if a.check:
            if not RTM.is_file() or RTM.read_text(encoding="utf-8") != text:
                errors.append("docs/muhendislik/RTM.md is out of date: run python tools/release/check_trace.py")
        else:
            RTM.write_text(text, encoding="utf-8")
    for e in errors:
        print(e)
    print(f"check_trace: {len(rows)} requirements, {len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
