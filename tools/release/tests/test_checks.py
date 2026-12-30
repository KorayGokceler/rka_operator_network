"""The document checks of CI pass on this tree."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_docs  # noqa: E402
import check_manual  # noqa: E402
import check_trace  # noqa: E402


def test_traceability():
    assert check_trace.main(["--check"]) == 0


def test_document_links_and_paths():
    assert check_docs.main() == 0


def test_manual_uses_interface_names():
    assert check_manual.main() == 0
