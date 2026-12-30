"""The security documents name only settings and files that exist."""
from __future__ import annotations

import re

from backend.tests.conftest import ROOT

DOCS = ("SECURITY.md", "docs/GUVENLIK.md")
CODE = ("backend/app", "backend/__main__.py", "tools/rka/rka_cli", "desktop/crest_desktop")


def test_named_variables_exist_in_the_code():
    code = ""
    for entry in CODE:
        p = ROOT / entry
        for f in [p] if p.is_file() else sorted(p.rglob("*.py")):
            code += f.read_text(encoding="utf-8")
    for doc in DOCS:
        named = set(re.findall(r"RKA_[A-Z0-9_]+", (ROOT / doc).read_text(encoding="utf-8")))
        missing = {n for n in named if not re.search(rf"\b{n}\b", code)}
        assert not missing, f"{doc}: {missing}"


def test_linked_files_exist():
    for doc in DOCS:
        base = (ROOT / doc).parent
        for link in re.findall(r"\]\(([^)#]+)\)", (ROOT / doc).read_text(encoding="utf-8")):
            if "://" not in link and "THIRD_PARTY" not in link:
                assert (base / link).exists(), f"{doc}: {link}"
