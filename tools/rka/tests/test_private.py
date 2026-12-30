import sys

import pytest

from fakes import FakeDocker, FakeHost
from rka_cli import cli, doctor, run, server


@pytest.mark.skipif(sys.platform == "win32", reason="mode bits")
def test_new_data_folder_is_private_and_doctor_warns_about_an_open_one(tmp_path, monkeypatch):
    data = tmp_path / "d"
    monkeypatch.setattr(run, "_check_port", lambda o: None)
    monkeypatch.setattr(server, "health", lambda *a, **k: ({"status": "ok", "solver": "real"}, ""))
    h = FakeHost(programs={"docker": FakeDocker(images=("rka:cpu",))}, env={"RKA_STATE_DIR": str(tmp_path / "s")})
    assert cli.main(["up", "--data", str(data)], h) == 0
    for p in (data, data / "models", data / server.KEY_FILE):
        assert p.stat().st_mode & 0o077 == 0, p
    checks = {c.id: c for c in doctor.examine(h, data=data, port=1).checks}
    assert "data_mode" not in checks
    data.chmod(0o755)
    checks = {c.id: c for c in doctor.examine(h, data=data, port=1).checks}
    assert checks["data_mode"].status == doctor.WARN
