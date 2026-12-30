"""The version description: the same tree gives the same files; it names version, commit and known problems."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_svd  # noqa: E402

pytestmark = pytest.mark.skipif(not (make_svd.ROOT / ".git").exists(), reason="needs a git checkout")


def test_two_runs_are_identical(tmp_path):
    for name in ("a", "b"):
        assert make_svd.main(["--out", str(tmp_path / name)]) == 0
    for f in ("svd.json", "SVD.md"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    d = json.loads((tmp_path / "a" / "svd.json").read_text(encoding="utf-8"))
    assert d["version"] == (make_svd.ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert len(d["commit"]) == 40 and d["tracked_files"] > 100 and d["dependency_files"]
    assert all(v is not None for v in d["formats"].values())
    assert d["known_problems"] and d["known_problems"][0]["id"] == "BS-01"


def test_dirty_tree_is_said(tmp_path, monkeypatch):
    real = make_svd.run
    monkeypatch.setattr(make_svd, "run", lambda cmd: " M file\n?? new" if cmd[:2] == ["git", "status"] else real(cmd))
    d = make_svd.collect(None, False)
    assert d["dirty"] is True and d["untracked_files"] == 1
    assert "bu bir sürüm değildir" in make_svd.markdown(d)
