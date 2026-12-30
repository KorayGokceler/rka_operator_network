"""docs/contracts/openapi.json is the interface the server really has; WebSockets are in rest_api.md."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_openapi  # noqa: E402

pytest.importorskip("fastapi")
pytest.importorskip("multipart")


def test_openapi_file_matches_the_application():
    assert make_openapi.main(["--check"]) == 0


def test_websockets_are_in_the_contract():
    contract = (make_openapi.ROOT / "docs" / "contracts" / "rest_api.md").read_text(encoding="utf-8")
    sockets = []
    for f in sorted((make_openapi.ROOT / "backend" / "app").rglob("*.py")):
        sockets += re.findall(r"""\.websocket\(\s*["']([^"']+)["']""", f.read_text(encoding="utf-8"))
    assert sockets
    for path in sockets:
        tail = re.sub(r"\{\w+\}", "{id}", path)
        assert tail in re.sub(r"\{\w+\}", "{id}", contract), f"WebSocket {path} is not in rest_api.md"
