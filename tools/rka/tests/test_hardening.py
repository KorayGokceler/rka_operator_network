from pathlib import Path

from fakes import FakeDocker, FakeHost
from rka_cli import cli, run, server
from rka_cli.host import Docker

FLAGS = ["--cap-drop ALL", "--security-opt no-new-privileges", "--pids-limit 4096", "--read-only", "--tmpfs /tmp"]


def text(**kw) -> str:
    o = run.Options(data=Path("/d"), **kw)
    return " ".join(run.docker_command(FakeHost(), o, Docker(state="ok"), False, "5:6"))


def test_the_container_is_restricted_unless_switched_off():
    assert all(f in text() for f in FLAGS)
    assert not any(f in text(hardening=False) for f in FLAGS)


def test_the_switch_of_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "_check_port", lambda o: None)
    monkeypatch.setattr(server, "health", lambda *a, **k: ({"status": "ok", "solver": "real"}, ""))
    for extra, expected in (([], True), (["--no-hardening"], False)):
        h = FakeHost(programs={"docker": FakeDocker(images=("rka:cpu",))}, env={"RKA_STATE_DIR": str(tmp_path / "s")})
        assert cli.main(["up", "--data", str(tmp_path / "d"), "--dry-run", *extra], h) == 0
        assert ("--cap-drop ALL" in capsys.readouterr().out) == expected


def test_compose_restricts_the_same_way():
    compose = (Path(__file__).resolve().parents[3] / "compose.yaml").read_text(encoding="utf-8")
    for line in ("cap_drop: [ALL]", "no-new-privileges:true", "pids_limit: 4096", "read_only: true", "tmpfs: [/tmp]"):
        assert line in compose
