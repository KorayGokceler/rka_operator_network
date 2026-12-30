"""tools/licences/make_notices.py on a small fixture: allow list, exceptions, determinism."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("make_notices", ROOT / "tools" / "licences" / "make_notices.py")
notices = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notices)


def _fixture(tmp_path: Path, packages: dict) -> tuple[Path, Path]:
    (tmp_path / "frontend").mkdir(exist_ok=True)
    (tmp_path / "frontend" / "package-lock.json").write_text(json.dumps({"packages": {"": {}, **packages}}))
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "policy.json").write_text(json.dumps({"allow": ["MIT"], "exceptions": {"gpl-thing": {"owner": "o", "reason": "r"}}}))
    return tmp_path, cfg


def test_a_licence_outside_the_list_is_a_finding(tmp_path):
    ok = {"node_modules/a": {"version": "1", "license": "MIT"}, "node_modules/dev": {"version": "1", "license": "AGPL-3.0", "dev": True},
          "node_modules/gpl-thing": {"version": "2", "license": "GPL-2.0-or-later"}}
    data = notices.collect(*_fixture(tmp_path, ok), roots=[])
    assert data["findings"] == [] and [e["name"] for e in data["exceptions"]] == ["gpl-thing"]
    assert notices.render(data) == notices.render(notices.collect(*_fixture(tmp_path, ok), roots=[]))
    bad = dict(ok, **{"node_modules/fake-agpl": {"version": "1", "license": "AGPL-3.0"}, "node_modules/blank": {"version": "1"}})
    data = notices.collect(*_fixture(tmp_path, bad), roots=[("surely-not-installed-package", set())])
    assert {(f["name"], f["problem"]) for f in data["findings"]} == {
        ("fake-agpl", "not on the allow list"), ("blank", "no licence information"),
        ("surely-not-installed-package", "not installed: licence not read")}


def test_expressions_and_addresses():
    assert notices.allowed("MIT AND Zlib", ["MIT", "Zlib"]) and notices.allowed("GPL-3.0 OR MIT", ["MIT"])
    assert not notices.allowed("MIT AND GPL-3.0", ["MIT"]) and not notices.allowed(None, ["MIT"])
    assert notices._clean("Copyright 2001 A. Person <a.person@example.org>") == "Copyright 2001 A. Person"
