"""The start command of the image."""
import os
import sys

import pytest

from rka_cli import entry, server

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="runs only inside the Linux image")


@pytest.fixture()
def serve(tmp_path, monkeypatch):
    started = {}

    def fake_exec(exe, cmd, env):
        started.update(cmd=cmd, env=env)
    monkeypatch.setattr(os, "execve", fake_exec)
    monkeypatch.setattr(entry, "gpu_device", lambda env: ("cpu", "işlemci"))
    monkeypatch.setattr(entry.solver, "find", lambda h, repo: None)
    monkeypatch.chdir(tmp_path)
    for k in ("RKA_TUNNEL_TOKEN", "RKA_HOST", "RKA_PORT", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RKA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RKA_WORK_DIR", str(tmp_path / "work"))

    def go(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return entry.main(["serve"]), started
    return go


def test_key_is_made_and_printed_once(serve, tmp_path, capsys):
    code, s = serve(RKA_PUBLIC_PORT="8010")
    key = (tmp_path / "data" / server.KEY_FILE).read_text().strip()
    assert code == 0 and s["env"]["RKA_TUNNEL_TOKEN"] == key and s["env"]["RKA_HOST"] == "0.0.0.0"
    assert f"http://127.0.0.1:8010/?token={key}" in capsys.readouterr().out
    assert s["cmd"][1:3] == ["-m", "backend"] and s["env"]["RKA_REQUIRE_TOKEN"] == "1"
    serve()
    assert key not in capsys.readouterr().out and s["env"]["RKA_TUNNEL_TOKEN"] == key


def test_given_key_is_used_and_not_printed(serve, tmp_path, capsys):
    _, s = serve(RKA_TUNNEL_TOKEN="my-own-key")
    out = capsys.readouterr().out
    assert s["env"]["RKA_TUNNEL_TOKEN"] == "my-own-key" and "my-own-key" not in out and "UYARI" in out
    assert not (tmp_path / "data" / server.KEY_FILE).exists()


def test_apptainer_listens_only_here(serve):
    assert serve(APPTAINER_CONTAINER="/x/rka.sif")[1]["env"]["RKA_HOST"] == "127.0.0.1"


def test_home_of_an_unknown_user(serve, tmp_path):
    assert serve(HOME="/")[1]["env"]["HOME"] == str(tmp_path / "work")


def test_folder_that_cannot_be_written(serve, capsys, monkeypatch):
    monkeypatch.setattr(entry, "_writable", lambda d: False)
    code, s = serve()
    assert code == 3 and not s and "--user" in capsys.readouterr().err


def test_health(serve, web, monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    key, _ = server.load_or_create_key(tmp_path / "data")
    monkeypatch.setenv("RKA_PORT", str(web(key=key)))
    assert entry.main(["health"]) == 0
    monkeypatch.setenv("RKA_TUNNEL_TOKEN", "wrong")
    assert entry.main(["health"]) == 1


def test_unknown_command(capsys):
    assert entry.main(["rka-no-such-command"]) == 127
