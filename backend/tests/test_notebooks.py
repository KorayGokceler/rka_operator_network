"""The generated notebooks are what their generators produce, and a public link never opens without a key."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys

import pytest

from backend.tests.conftest import ROOT

NB = ROOT / "notebooks"


def cells(path) -> list[tuple[str, str]]:
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]]


def test_sunum_notebook_matches_its_generator():
    spec = importlib.util.spec_from_file_location("make_sunum_notebook", NB / "make_sunum_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    want = json.dumps(mod.notebook(), ensure_ascii=False, indent=1) + "\n"
    assert (NB / "rka_sunum.ipynb").read_text(encoding="utf-8") == want, "run notebooks/make_sunum_notebook.py"


@pytest.mark.parametrize("script,name", [("make_notebook.py", "rka_colab.ipynb"),
                                         ("make_surrogate_notebook.py", "surrogate_train_colab.ipynb")])
def test_other_notebooks_match_their_generators(tmp_path, script, name):
    pytest.importorskip("nbformat")                          # cell ids are random: compare the texts
    shutil.copy(NB / script, tmp_path / script)
    subprocess.run([sys.executable, str(tmp_path / script), str(tmp_path / name)], check=True, capture_output=True,
                   cwd=tmp_path)
    assert cells(NB / name) == cells(tmp_path / name)


@pytest.mark.parametrize("name", ["rka_sunum.ipynb", "rka_colab.ipynb"])
def test_public_link_has_a_key(name):
    code = [s for kind, s in cells(NB / name) if kind == "code"]
    for s in code:
        compile(s, name, "exec")
    text = "\n".join(code)
    assert "cloudflared" in text and "?token={TUNNEL_TOKEN}" in text
    assert "RKA_TUNNEL_TOKEN" in text and "RKA_TRUST_LOCAL_PROXY" in text
    assert '"--host", "127.0.0.1"' in text and "0.0.0.0" not in text
