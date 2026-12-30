#!/usr/bin/env python3
"""Relative links and repository paths named in the documents exist.

    python tools/release/check_docs.py

Checked in every tracked (or newly added) *.md: the targets of ``[text](relative/path)``; and, in the delivered
documents (README, CHANGELOG, CONTRIBUTING, docs/KURULUM, the two guides, docs/muhendislik), every `back-ticked`
path that starts with a top-level folder of the repository. Exit code 1 lists what is missing. Standard library only.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIVERED = ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "docs/KURULUM.md", "docs/KULLANIM_KILAVUZU.md",
             "docs/VERI_SETI_HAZIRLAMA.md")
TOP = ("apps", "backend", "cluster", "core", "desktop", "docs", "frontend", "notebooks", "python", "surrogate", "tests",
       "tools", "validation", ".github")
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)|!\[[^\]]*\]\(([^)\s]+)\)")
CODE = re.compile(r"`([^`\s]+)`")
FENCE = re.compile(r"^```.*?^```", re.M | re.S)


def documents() -> list[str]:
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
                       capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return sorted(f for f in r.stdout.splitlines() if (ROOT / f).is_file())
    skip = {"node_modules", ".git", "build", "test-results"}
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.md") if not skip & set(p.parts))


def missing(name: str) -> list[str]:
    path = ROOT / name
    text = FENCE.sub("", path.read_text(encoding="utf-8"))
    out = []
    for m in LINK.finditer(text):
        target = (m.group(1) or m.group(2)).split("#")[0]
        if target and not re.match(r"[a-z][a-z0-9+.-]*:", target) and not (path.parent / target).exists():
            out.append(f"{name}: link to {target}")
    if name in DELIVERED or name.startswith("docs/muhendislik/"):
        for ref in CODE.findall(text):
            p = ref.split("::")[0].split("#")[0]
            # a path, not a pattern, placeholder or generated folder
            if p.split("/")[0] in TOP and "/" in p and not re.search(r"[*<>{}$]|\.\.\.", p) and not (ROOT / p).exists():
                out.append(f"{name}: no file {ref}")
    return out


def main() -> int:
    docs = documents()
    errors = [e for d in docs for e in missing(d)]
    for e in errors:
        print(e)
    print(f"check_docs: {len(docs)} documents, {len(errors)} missing")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
