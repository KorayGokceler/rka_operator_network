#!/usr/bin/env python3
"""The bold names of the user manual are names the application really shows.

    python tools/release/check_manual.py

In ``docs/KULLANIM_KILAVUZU.md`` **bold** is used only for names of the interface. Each must be a Turkish string of the
interface (frontend/src/i18n/tr.ts), of the desktop window (desktop/crest_desktop/connect.html), a preset name of the
training page (backend/app/train_config.py) or a shape name (python/rka_py/geometry/shapes.py). Exit code 1 lists the
ones that are not. Standard library only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "docs" / "KULLANIM_KILAVUZU.md"
SOURCES = ("frontend/src/i18n/tr.ts", "desktop/crest_desktop/connect.html", "backend/app/train_config.py",
           "python/rka_py/geometry/shapes.py")
LITERAL = re.compile(r"'((?:[^'\\\n]|\\.)*)'|`((?:[^`\\]|\\.)*)`|\"((?:[^\"\\\n]|\\.)*)\"")


def names() -> tuple[set[str], list[re.Pattern[str]]]:
    """(fixed strings, patterns of strings with ``${...}`` parts)."""
    fixed: set[str] = set()
    patterns = []
    for f in SOURCES:
        text = (ROOT / f).read_text(encoding="utf-8")
        for m in LITERAL.finditer(text):
            s = next(g for g in m.groups() if g is not None).replace("\\'", "'")
            if "${" not in s:
                fixed.add(s)
                continue
            parts = re.split(r"\$\{[^}]*\}", s)
            if sum(len(p.strip()) for p in parts) >= 4:          # enough fixed text to mean something
                patterns.append(re.compile(".+".join(map(re.escape, parts))))
    return fixed, patterns


def unknown(manual: str) -> list[str]:
    fixed, patterns = names()
    bold = {" ".join(x.split()) for x in re.findall(r"\*\*(.+?)\*\*", manual, re.S)}
    return sorted(b for b in bold if b not in fixed and not any(p.fullmatch(b) for p in patterns))


def main() -> int:
    missing = unknown(MANUAL.read_text(encoding="utf-8"))
    for b in missing:
        print(f"{MANUAL.relative_to(ROOT)}: not an interface name: {b}")
    print(f"check_manual: {len(missing)} unknown name(s)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
