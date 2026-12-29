"""The declared packages cover what the code imports, and every install path gives the same gmsh."""
from __future__ import annotations

import ast
import json
import re
import sys

import pytest

from backend.tests.conftest import ROOT

tomllib = pytest.importorskip("tomllib")                  # Python 3.11+
IMPORT_NAME = {"python-multipart": "multipart", "pyyaml": "yaml", "nvidia-ml-py": "pynvml",
               "pytorch-lightning": "pytorch_lightning"}
OWN = {"backend", "rka_py", "rka_surrogate"}


def names(reqs: list[str]) -> set[str]:
    dist = [re.match(r"[A-Za-z0-9_-]+", r).group(0).lower() for r in reqs]
    return {IMPORT_NAME.get(d, d) for d in dist}


def backend_reqs() -> list[str]:
    lines = (ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def project(name: str) -> dict:
    return tomllib.loads((ROOT / name / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def imports(folder: str) -> dict[str, str]:
    out = {}
    for p in sorted((ROOT / folder).rglob("*.py")):
        if "tests" in p.parts:
            continue
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = ([a.name for a in n.names] if isinstance(n, ast.Import)
                    else [n.module] if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module else [])
            out.update({m.split(".")[0]: str(p.relative_to(ROOT)) for m in mods})
    return {m: p for m, p in out.items() if m not in sys.stdlib_module_names and m not in OWN}


def test_every_import_is_declared():
    backend, py, sur = names(backend_reqs()), project("python"), project("surrogate")
    extras = {k: names(v) for k, v in py["optional-dependencies"].items()}
    surrogate = names(sur["dependencies"])
    assert not {m: p for m, p in imports("backend").items() if m not in backend | surrogate}
    assert not {m: p for m, p in imports("python").items()
                if m not in names(py["dependencies"]) | extras["geometry"] | extras["plots"]}
    assert not {m: p for m, p in imports("surrogate").items()
                if m not in surrogate | names(sur["optional-dependencies"]["plots"])}
    # torch and what comes with it only through the surrogate extra
    assert backend.isdisjoint({"torch", "pytorch_lightning", "tensorboard"})
    assert names(py["dependencies"]) | extras["geometry"] <= backend


def test_gmsh_is_pinned_the_same_everywhere():
    pin = "gmsh==4.15.2"
    assert pin in backend_reqs() and project("python")["optional-dependencies"]["geometry"] == [pin]
    # the container recipe and the UI notebooks install from those files; every other notebook names the pin
    text = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "cluster" / "truba").glob("*.def")}
    for p in (ROOT / "notebooks").iterdir():
        if p.suffix == ".ipynb":
            text[p.name] = "\n".join("".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"])
        elif p.suffix == ".py":
            text[p.name] = p.read_text(encoding="utf-8")
    for name, t in text.items():
        for line in t.splitlines():
            if re.search(r"pip\W+install", line):
                assert "gmsh" not in line or pin in line, f"{name}: {line}"
    assert "backend/requirements.txt" in text["rka_sunum.ipynb"] and "backend/requirements.txt" in text["rka_colab.ipynb"]
    assert "/python[geometry,plots,test]" in text["rka.def"]
