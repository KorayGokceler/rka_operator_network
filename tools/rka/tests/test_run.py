import json
import os
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from fakes import SMI, FakeDocker, FakeHost
from rka_cli import cli, doctor, run, server
from rka_cli.host import Docker, Result

GPU = {"nvidia-smi": Result(0, SMI)}
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture()
def data(tmp_path):
    return tmp_path / "veri klasörü"


def fake(system="Linux", docker=None, tmp=None, **kw):
    programs = {"docker": docker} if docker else {}
    programs.update(kw.pop("programs", {}))
    env = {"RKA_STATE_DIR": str(tmp), **kw.pop("env", {})} if tmp else kw.pop("env", {})
    return FakeHost(system, programs=programs, env=env, **kw)


def dry(h, capsys, *args):
    assert cli.main(["up", "--dry-run", *args], h) == 0, capsys.readouterr()
    return capsys.readouterr().out


def test_dry_run_changes_nothing(data, capsys):
    d = FakeDocker()
    out = dry(fake(docker=d), capsys, "--data", str(data), "--port", "8010")
    assert "docker build -t rka:cpu" in out and "-p 127.0.0.1:8010:8000" in out and "--gpus" not in out
    assert not data.exists() and d.started == [] and "token" not in out


def test_gpu_flags(data, capsys):
    d = FakeDocker({"Runtimes": {"nvidia": {}}}, images=("rka:cuda",))
    out = dry(fake(docker=d, programs=GPU), capsys, "--data", str(data))
    assert "--gpus all" in out and out.rstrip().endswith("rka:cuda") and "docker build" not in out
    out = dry(fake(docker=FakeDocker({"DiscoveredDevices": [{"ID": "nvidia.com/gpu=all"}]}), programs=GPU), capsys)
    assert "--device nvidia.com/gpu=all" in out and "TORCH_VARIANT=cu132" in out
    assert "--gpus" not in dry(fake(docker=d, programs=GPU), capsys, "--gpu", "off")
    assert "nvidia-container-toolkit" in dry(fake(docker=FakeDocker(), programs=GPU), capsys)      # says why the CPU
    assert cli.main(["up", "--dry-run", "--gpu", "on"], fake(docker=d)) == 1


def test_paths_with_special_characters(tmp_path):
    p = PurePosixPath("/a, b/c:d")
    cmd = run.docker_command(FakeHost(), run.Options(data=p, datasets=[PurePosixPath("/x/set"), PurePosixPath("/y/set")]), Docker(state="ok"),
                             False, "5:6")
    text = " ".join(cmd)
    assert '"source=/a, b/c:d"' in text and "--user 5:6" in text
    assert "target=/datasets/set,readonly" in text and "target=/datasets/set_2,readonly" in text
    assert "RKA_DATASET_DIRS=/data/datasets,/datasets/set,/datasets/set_2" in cmd
    assert shlex.split(run.show(FakeHost(), cmd)) == cmd
    with pytest.raises(run.Stop):
        run.apptainer_command(FakeHost(), run.Options(data=p), "apptainer", "rka.sif", False)


def test_windows_command(capsys):
    d = FakeDocker({"OperatingSystem": "Docker Desktop"}, images=("rka:cpu",))
    h = FakeHost("Windows", "AMD64", programs={"docker": d})
    cmd = run.docker_command(h, run.Options(data=PureWindowsPath("C:/Users/a b/rka")), Docker(state="ok"), False,
                             run.docker_user(h, Docker(), Path("x")))
    assert "--user" not in cmd and "type=volume,source=rka-work,target=/work" in cmd
    assert "'type=bind,source=C:\\Users\\a b\\rka,target=/data'" in run.show(h, cmd)       # PowerShell quoting
    assert run.show(h, ["a'b", "ok"]) == "'a''b' ok"


def test_windows_has_no_local_way(capsys):
    assert cli.main(["up", "--dry-run", "--runtime", "local"], FakeHost("Windows", "AMD64")) == 1
    assert "WSL2" in capsys.readouterr().err
    assert cli.main(["up", "--dry-run"], FakeHost("Windows", "AMD64")) == 1
    assert "kurulu değil" in capsys.readouterr().err


def test_arm_runs_the_x86_image(capsys):
    d = FakeDocker({"OperatingSystem": "Docker Desktop"})
    assert dry(FakeHost("Darwin", "arm64", programs={"docker": d}), capsys).count("--platform linux/amd64") == 2


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="Unix user ids")
def test_owner_of_the_files(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getuid", lambda: 1234)
    monkeypatch.setattr(os, "getgid", lambda: 99)
    assert run.docker_user(FakeHost(), Docker(), tmp_path) == "1234:99"
    assert run.docker_user(FakeHost(), Docker(rootless=True), tmp_path) == "0:0"
    assert run.docker_user(FakeHost("Darwin"), Docker(), tmp_path) is None
    monkeypatch.setattr(os, "getuid", lambda: 0)
    st = tmp_path.stat()
    assert run.docker_user(FakeHost(), Docker(), tmp_path) == f"{st.st_uid}:{st.st_gid}"
    assert run.docker_user(FakeHost(), Docker(), tmp_path / "new") is None


@pytest.mark.skipif(sys.platform == "win32", reason="Apptainer: Linux")
def test_apptainer(tmp_path, capsys):
    sif = tmp_path / "x.sif"
    sif.touch()
    h = fake(programs={"apptainer": Result(0, "apptainer version 1.4"), **GPU},
             env={"CUDA_VISIBLE_DEVICES": "0,1", "SLURM_JOB_ID": "5", "RKA_SIF": str(sif)})
    out = dry(h, capsys, "--data", str(tmp_path / "d"), "--port", "9001")
    assert "APPTAINERENV_CUDA_VISIBLE_DEVICES=0,1" in out and "APPTAINERENV_RKA_PORT=9001" in out
    assert "run --cleanenv --nv" in out and f":/work {sif}" in out


def test_docker_up_status_down(tmp_path, data, capsys, web, monkeypatch):
    data.mkdir()
    key, created = server.load_or_create_key(data)
    assert created and server.load_or_create_key(data) == (key, False) and len(key) >= 32
    port = web(key=key, jobs=[{"name": "küre", "status": "running"}, {"name": "eski", "status": "completed"}])
    monkeypatch.setattr(run, "_check_port", lambda o: None)                 # the stand-in server holds the port
    d = FakeDocker(images=("rka:cpu",))
    h = fake(docker=d, tmp=tmp_path / "state", env={"SSH_CONNECTION": "1.2.3.4 5 10.0.0.9 22"})
    assert cli.main(["status"], h) == 1
    assert cli.main(["up", "--data", str(data), "--port", str(port)], h) == 0
    out = capsys.readouterr().out
    assert f"http://127.0.0.1:{port}/?token={key}" in out and f"ssh -N -L {port}:127.0.0.1:{port}" in out
    assert key not in " ".join(d.started[0])                                # not in the process list
    assert (data / "models").is_dir()
    assert cli.main(["up", "--data", str(data), "--port", str(port)], h) == 0 and len(d.started) == 1
    assert cli.main(["status"], h) == 0 and "küre" in capsys.readouterr().out
    assert cli.main(["down"], h) == 1 and "küre" in capsys.readouterr().err and d.container == "running"
    assert cli.main(["down", "--force"], h) == 0 and d.container is None
    assert cli.main(["down"], h) == 0 and (data / server.KEY_FILE).is_file()


def test_container_that_stops_at_once(tmp_path, data, capsys, monkeypatch):
    class Dies(FakeDocker):
        def __call__(self, cmd):
            if cmd[1] == "logs":
                return Result(0, "HATA: /data")
            r = super().__call__(cmd)
            if cmd[1] == "run":
                self.container = "exited"
            return r
    monkeypatch.setattr(run, "_check_port", lambda o: None)
    monkeypatch.setattr(server, "health", lambda *a, **k: (None, "refused"))
    assert cli.main(["up", "--data", str(data)], fake(docker=Dies(images=("rka:cpu",)), tmp=tmp_path / "s")) == 1
    assert "HATA: /data" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="local start: Linux and macOS")
def test_local_start_and_stop(tmp_path, capsys, monkeypatch):
    """Real process, with a stand-in for the backend package."""
    repo = tmp_path / "repo"
    (repo / "backend" / "app").mkdir(parents=True)
    (repo / "frontend" / "dist").mkdir(parents=True)
    (repo / "frontend" / "dist" / "index.html").touch()
    (repo / "Dockerfile").touch()
    (repo / "backend" / "app" / "main.py").touch()
    (repo / "backend" / "__init__.py").touch()
    (repo / "backend" / "__main__.py").write_text(
        "import json, os, http.server\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        ok = self.headers.get('Authorization') == 'Bearer ' + os.environ['RKA_TUNNEL_TOKEN']\n"
        "        self.send_response(200 if ok else 401); self.end_headers()\n"
        "        self.wfile.write(json.dumps({'status': 'ok', 'solver': 'real'}).encode())\n"
        "assert os.environ['RKA_REQUIRE_TOKEN'] == '1'\n"
        "http.server.HTTPServer((os.environ['RKA_HOST'], int(os.environ['RKA_PORT'])), H).serve_forever()\n")
    solver = tmp_path / "rka_solve"
    solver.touch()
    monkeypatch.setattr(doctor, "python_ready", lambda h, p: {"python": p, "version": "3", "missing": ["torch"]})
    from rka_cli.host import Host
    h = Host()
    h.env.update(RKA_REPO=str(repo), RKA_STATE_DIR=str(tmp_path / "state"), RKA_SOLVER_PATH=str(solver))
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = ["up", "--runtime", "local", "--gpu", "off", "--data", str(tmp_path / "d"), "--port", str(port),
            "--python", sys.executable, "--timeout", "60"]
    assert cli.main(args, h) == 0, capsys.readouterr()
    try:
        capsys.readouterr()
        assert cli.main(["status", "--json"], h) == 0
        assert json.loads(capsys.readouterr().out)["runtime"] == "local"
        assert cli.main(args, h) == 1 and "zaten" not in capsys.readouterr().out        # the port is taken: says so
    finally:
        assert cli.main(["down"], h) == 0
    assert cli.main(["status"], h) == 1


@pytest.mark.parametrize("ps,ours", [("Ss python -m backend --no-access-log\n", True), ("Z [apptainer] <defunct>\n", False),
                                     ("S /usr/bin/vim notes.txt\n", False)])
def test_process_check(ps, ours):
    assert run.is_ours(fake(programs={"ps": Result(0, ps)}), 5) is ours


def test_a_reused_process_number_is_left_alone(tmp_path):
    h = fake(tmp=tmp_path, programs={"ps": Result(0, "S /usr/bin/vim notes.txt")})
    run.save_state(h, {"runtime": "local", "pid": 1, "port": 1, "data": str(tmp_path)})
    assert cli.main(["down"], h) == 0


def test_server_settings(tmp_path):
    kw = dict(data=tmp_path, work=tmp_path / "w", host="127.0.0.1", port=1, key="k", code=tmp_path)
    env = server.server_env({"RKA_MODEL_DIRS": "/m", "RKA_TUNNEL_TOKEN": "old"}, cpus=3, cpus_total=8, **kw)
    assert env["RKA_MODEL_DIRS"] == "/m" and env["RKA_TUNNEL_TOKEN"] == "k" and env["RKA_REQUIRE_TOKEN"] == "1"
    assert env["RKA_THREADS"] == "3" and env["RKA_TRAIN_THREADS"] == "2"
    assert "RKA_THREADS" not in server.server_env({}, cpus=8, cpus_total=8, **kw)


@pytest.mark.skipif(sys.platform == "win32", reason="mode bits")
def test_key_is_private(tmp_path):
    server.load_or_create_key(tmp_path)
    assert (tmp_path / server.KEY_FILE).stat().st_mode & 0o777 == 0o600


def test_runs_without_installation():
    """python tools/rka ... also from a console whose encoding has no Turkish letters."""
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    r = subprocess.run([sys.executable, str(REPO / "tools" / "rka"), "up", "--help"], capture_output=True, env=env,
                       timeout=60)
    assert r.returncode == 0 and b"--datasets" in r.stdout


def test_wrong_port(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["up", "--port", "99999"])
    assert e.value.code == 2
