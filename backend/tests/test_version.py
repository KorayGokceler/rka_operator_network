"""One product version: every place that states a version number must state the one in ``VERSION``.

Data-format numbers (``format_version``, ``PACK_FORMAT_VERSION``, ``GENERATOR_VERSION``) are separate on purpose."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
V = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

#: (file, pattern with one group = the version number)
PLACES = [
    ("CMakeLists.txt", r"^project\(rka_operator_network VERSION ([\d.]+)"),
    ("apps/rka_solve/CMakeLists.txt", r'RKA_SOLVER_VERSION="([\d.]+)"'),
    ("core/io/include/rka/io/result_writer.hpp", r'solver_version = "([\d.]+)";'),
    ("backend/app/__init__.py", r'^__version__ = "([^"]+)"'),
    ("backend/app/settings.py", r'^    version: str = "([^"]+)"'),
    ("backend/mock_solver.py", r'^VERSION = "([^"]+)"'),
    ("python/pyproject.toml", r'^version = "([^"]+)"'),
    ("python/rka_py/__init__.py", r'^__version__ = "([^"]+)"'),
    ("python/rka_py/io/results.py", r'solver_version: str = "([^"]+)"'),
    ("surrogate/pyproject.toml", r'^version = "([^"]+)"'),
    ("surrogate/rka_surrogate/__init__.py", r'^__version__ = "([^"]+)"'),
    ("tools/rka/pyproject.toml", r'^version = "([^"]+)"'),
    ("tools/rka/rka_cli/__init__.py", r'^__version__ = "([^"]+)"'),
    ("frontend/src/api/mock/server.ts", r"version: '([\d.]+)', solver"),
    ("frontend/src/api/mock/jobs.ts", r"event: 'start', version: '([\d.]+)'"),
    ("desktop/packaging/installer.iss", r"/DAppVersion=([\d.]+)"),
    ("docs/contracts/rest_api.md", r'"status":"ok","version":"([\d.]+)"'),
    ("docs/contracts/solver_cli.md", r'"event":"start","version":"([\d.]+)"'),
]


def test_version_file_is_a_release_number():
    assert re.fullmatch(r"\d+\.\d+\.\d+", V), V


@pytest.mark.parametrize("path,pattern", PLACES, ids=[p for p, _ in PLACES])
def test_place_states_the_product_version(path, pattern):
    found = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
    assert found, f"{path}: no version found with {pattern!r}"
    assert set(found) == {V}, f"{path}: {found}, VERSION: {V}"


def test_frontend_package_files():
    pkg = json.loads((ROOT / "frontend/package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text(encoding="utf-8"))
    assert [pkg["version"], lock["version"], lock["packages"][""]["version"]] == [V, V, V]



def test_changelog_has_an_entry_for_this_version():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(V)}\]", text, re.M), f"CHANGELOG.md has no section [{V}]"
