import json
import os
import socket
import sys
from pathlib import Path

import pytest

from fakes import SMI, FakeDocker, FakeHost
from rka_cli import cli, doctor, solver
from rka_cli.host import GB, Host, Result

GPU = {"nvidia-smi": Result(0, SMI)}


@pytest.fixture(autouse=True)
def alone(monkeypatch, tmp_path):
    """No checkout and no solver of this machine; the port check does not depend on what runs here."""
    monkeypatch.setattr(doctor, "find_repo", lambda h: None)
    monkeypatch.setattr(doctor, "port_state", lambda port, key="": "free")
    monkeypatch.chdir(tmp_path)


def examine(h, tmp_path):
    rep = doctor.examine(h, data=tmp_path, port=8000)
    json.loads(rep.as_json())
    assert doctor.text(rep)
    return rep, {c.id: c for c in rep.checks}


def test_docker_with_gpu(tmp_path):
    h = FakeHost(programs={"docker": FakeDocker({"Runtimes": {"nvidia": {}}}), **GPU})
    rep, c = examine(h, tmp_path)
    assert (rep.exit_code, rep.runtime, rep.gpu) == (0, "docker", True)
    assert "RTX 4090 24 GB" in c["gpu"].detail and "ekran kartıyla" in doctor.text(rep)


def test_gpu_that_docker_cannot_pass_on(tmp_path):
    rep, c = examine(FakeHost(programs={"docker": FakeDocker(), **GPU}), tmp_path)
    assert rep.ok and not rep.gpu and "nvidia-container-toolkit" in c["docker_gpu"].hint


@pytest.mark.parametrize("line,word", [
    ("0, Tesla T4, 15360, 15000, 550.54, 7.5\n", "sürücüsü eski"),
    ("0, Tesla P100-PCIE-16GB, 16384, 16000, 580.10, 6.0\n", "Turing")])
def test_cards_the_cuda_image_cannot_use(tmp_path, line, word):
    h = FakeHost(programs={"docker": FakeDocker({"Runtimes": {"nvidia": {}}}), "nvidia-smi": Result(0, line)})
    rep, c = examine(h, tmp_path)
    assert rep.ok and not rep.gpu and c["gpu"].status == "warn" and word in c["gpu"].hint


def test_nothing_installed(tmp_path):
    rep, c = examine(FakeHost(), tmp_path)
    assert rep.exit_code == 1 and rep.runtime is None and "hazır değil" in doctor.text(rep)


def test_windows_with_docker_desktop(tmp_path):
    h = FakeHost("Windows", "AMD64", programs={
        "docker": FakeDocker({"OperatingSystem": "Docker Desktop", "MemTotal": 4 * GB}), **GPU,
        "powershell": Result(0, "NVIDIA GeForce RTX 4090\n")})
    rep, c = examine(h, tmp_path)
    assert (rep.exit_code, rep.runtime, rep.gpu) == (0, "docker", True)
    assert c["docker_vm"].status == "warn" and ".wslconfig" in c["docker_vm"].hint
    assert "solver" not in c and "python" not in c


def test_mac_and_amd_say_not_supported(tmp_path):
    rep, c = examine(FakeHost("Darwin", "arm64", programs={"docker": FakeDocker({"OperatingSystem": "Docker Desktop"})}), tmp_path)
    assert rep.ok and "henüz desteklenmiyor" in c["gpu_apple"].detail and c["cpu"].status == "warn"
    _, c = examine(FakeHost(files={"/sys/class/drm/card1/device/vendor": "0x1002"}), tmp_path)
    assert "henüz desteklenmiyor" in c["gpu_amd"].detail


def test_wsl1_and_old_processor_fail(tmp_path):
    d = {"docker": FakeDocker()}
    rep, c = examine(FakeHost(files={"/proc/version": "4.4.0-Microsoft"}, programs=d), tmp_path)
    assert c["os"].status == "fail" and rep.exit_code == 1
    rep, c = examine(FakeHost(files={"/proc/cpuinfo": "flags : sse2 avx\n"}, programs=d), tmp_path)
    assert c["cpu"].status == "fail" and rep.exit_code == 1


def test_apptainer_needs_the_image(tmp_path):
    h = FakeHost(programs={"apptainer": Result(0, "apptainer version 1.4.0\n"), **GPU})
    assert examine(h, tmp_path)[0].runtime is None
    (tmp_path / "rka.sif").touch()
    rep, _ = examine(h, tmp_path)
    assert (rep.runtime, rep.gpu, rep.exit_code) == ("apptainer", True, 0)


def test_busy_port(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "port_state", lambda port, key="": "busy")
    rep, c = examine(FakeHost(programs={"docker": FakeDocker()}), tmp_path)
    assert c["port"].status == "fail" and rep.exit_code == 1


def test_solver_of_another_processor(tmp_path):
    f = tmp_path / "rka_solve"
    f.touch()
    h = FakeHost(programs={"docker": FakeDocker(), str(f): Result(-4)}, env={"RKA_SOLVER_PATH": str(f)})
    rep, c = examine(h, tmp_path)
    assert c["solver"].status == "warn" and "başka bir işlemci" in c["solver"].detail
    assert rep.ok                                                   # the container brings its own solver


def test_inside_the_image(tmp_path):
    f = tmp_path / "rka_solve"
    f.touch()

    def solve(cmd):
        if "--output" in cmd:
            Path(cmd[cmd.index("--output") + 1]).touch()
        return Result(0, "rka_solve 0.2.0\n")
    env = {"RKA_SOLVER_PATH": str(f), "RKA_IN_IMAGE": "1", "RKA_TORCH_VARIANT": "cu132"}
    rep, c = examine(FakeHost(programs={str(f): solve, **GPU}, env=env), tmp_path)
    assert (rep.exit_code, rep.runtime, rep.gpu) == (0, "image", True) and "docker" not in c
    assert examine(FakeHost(programs={str(f): Result(-4)}, env=env), tmp_path)[0].exit_code == 1


def test_sphere_is_closed():
    rows = [r.split() for r in solver.sphere_obj(0.1).splitlines()]
    faces = [tuple(int(x) for x in r[1:]) for r in rows if r[0] == "f"]
    edges = [e for a, b, c in faces for e in ((a, b), (b, c), (c, a))]
    assert len(faces) == 80 and len(set(edges)) == 240 and all((b, a) in set(edges) for a, b in edges)


@pytest.mark.skipif(not os.environ.get("RKA_SOLVER_PATH"), reason="RKA_SOLVER_PATH not set")
def test_real_solver():
    assert solver.check(Host(), Path(os.environ["RKA_SOLVER_PATH"]))["ok"]


def test_this_computer(monkeypatch, capsys, tmp_path):
    """The real probes on whatever runs the tests (CI: Linux, Windows, macOS)."""
    monkeypatch.undo()
    code = cli.main(["doctor", "--json", "--data", str(tmp_path)])
    d = json.loads(capsys.readouterr().out)
    assert code == d["exit_code"] and code in (0, 1)
    f = d["facts"]
    assert f["cores"]["usable"] >= 1 and f["memory"]["total"] > GB and f["memory"]["usable"] > 0 and f["disk"]["free"] > 0
    assert f["os"]["system"] == {"linux": "Linux", "win32": "Windows", "darwin": "Darwin"}[sys.platform]
    if sys.platform == "win32":
        assert f["cpu"]["features"]["avx2"] is not None
    assert cli.main(["doctor", "--data", str(tmp_path)]) == code


def test_port_state(monkeypatch, web):
    monkeypatch.undo()
    assert doctor.port_state(web()) == "ours"
    assert doctor.port_state(web(key="k")) == "ours"                # asks for a key: ours, only not known
    assert doctor.port_state(web(health={"other": 1})) == "busy"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert doctor.port_state(port) == "free"
