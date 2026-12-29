"""SshTarget with a stand-in ssh program (fake_ssh.py): the logic, cut connections, restarts and hostile names. It is
not a test against a real sshd."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.targets import TargetError, TargetRegistry, TargetUnreachable, ssh
from backend.tests.conftest import MONO_CFG, ROOT, make_settings, wait_for
from backend.tests.test_api import collect_events

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in needs a POSIX shell")
ODD_ROOT = "~/rka \"jobs\" 'x' $(touch pwned) `touch pwned`; touch pwned #"


class Remote:
    """The other machine: a folder."""

    def __init__(self, base: Path):
        self.base, self.home = base, base / "home"
        self.home.mkdir(parents=True)
        bin_ = self.home / "my bin"
        bin_.mkdir()
        (bin_ / "solver").write_text(f'#!/bin/sh\necho x >> "$HOME/runs"\nexec "{sys.executable}" '
                                     f'"{ROOT}/backend/mock_solver.py" "$@"\n')
        (bin_ / "solver").chmod(0o755)

    def cut(self, *cuts: dict[str, Any]) -> None:
        (self.base / "cuts.json").write_text(json.dumps(cuts))

    def down(self, on: bool = True) -> None:
        (self.base / "down").touch() if on else (self.base / "down").unlink()

    @property
    def calls(self) -> list[dict[str, Any]]:
        return [json.loads(x) for x in (self.base / "calls").read_text().splitlines()]

    @property
    def runs(self) -> int:
        return len((self.home / "runs").read_text().split()) if (self.home / "runs").exists() else 0

    def jobs(self, root: str = ODD_ROOT) -> list[Path]:
        return sorted((self.home / root[2:] / "jobs").iterdir())

    def check_clean(self) -> None:
        assert not list(self.base.parent.rglob("pwned*"))


@pytest.fixture
def remote(tmp_path, monkeypatch) -> Remote:
    r = Remote(tmp_path / "remote")
    monkeypatch.setenv("RKA_SSH", str(ROOT / "backend" / "tests" / "fake_ssh.py"))
    monkeypatch.setenv("FAKE_SSH", str(r.base))
    return r


def define(tmp_path: Path, **kw: Any) -> None:
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    t = {"id": "lab", "type": "ssh", "label": "Lab", "host": "lab-gpu", "root": ODD_ROOT, "solver": "~/my bin/solver",
         "poll_s": 0.1, "threads": 1, **kw}
    (d / "targets.json").write_text(json.dumps({"targets": [t]}))


def make_target(tmp_path: Path, **kw: Any) -> ssh.SshTarget:
    define(tmp_path, **kw)
    t = TargetRegistry(make_settings(tmp_path)).get("lab")
    assert isinstance(t, ssh.SshTarget)
    return t


@pytest.fixture
def app(tmp_path, remote):
    define(tmp_path)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        yield c


def start(c: TestClient, make_sphere: Any, **kw: Any) -> str:
    g = c.get("/api/geometries").json() or [make_sphere(c)]
    r = c.post("/api/jobs", json={"geometry_id": g[0]["id"], "config": MONO_CFG, "target": "lab", **kw})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def check_events(c: TestClient, jid: str) -> None:
    evs = collect_events(c, jid)
    assert [e["excitation"] for e in evs if e["event"] == "excitation_done"] == list(range(6))
    kinds = [e["event"] for e in evs]
    assert kinds.count("start") == kinds.count("done") == 1


def wait_until(fn: Any, timeout: float = 30.0) -> None:
    t0 = time.time()
    while not fn():
        assert time.time() - t0 < timeout
        time.sleep(0.05)


# ------------------------------------------------------------------------------------------------ solve
def test_solve_over_ssh(app, make_sphere, remote, tmp_path):
    jid = start(app, make_sphere, name="'; touch pwned; \"$(touch pwned)")
    job = wait_for(app, jid)
    assert job["status"] == "completed", job["error"]
    assert job["target"] == "lab" and job["summary"]["seconds"] > 0 and "connection" not in job
    assert app.get(f"/api/jobs/{jid}/results/rcs").status_code == 200
    check_events(app, jid)
    assert {p.name for p in (tmp_path / "data" / "jobs" / jid).iterdir()} == {
        "job.json", "meta.json", "events.jsonl", "solver.log", "result.h5"}
    wait_until(lambda: not remote.jobs())                    # the folder there is removed, the mesh stays cached
    cached = list((remote.home / ODD_ROOT[2:] / "cache").iterdir())
    assert len(cached) == 1 and hashlib.sha256(cached[0].read_bytes()).hexdigest() == cached[0].stem
    n = len(remote.calls)
    assert wait_for(app, start(app, make_sphere))["status"] == "completed"
    assert not [c for c in remote.calls[n:] if ".part" in c["command"] and c["stdin"]]      # not sent again
    assert remote.runs == 2 and {c["host"] for c in remote.calls} == {"lab-gpu"}
    remote.check_clean()


def test_solver_error_reaches_the_user(app, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_FAIL", "solve")
    job = wait_for(app, start(app, make_sphere))
    assert job["status"] == "failed" and "yakınsamadı" in job["error"]


def test_every_step_survives_a_cut(app, make_sphere, remote, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "1")
    remote.cut({"match": 'cat >> "$2.part"', "stdin": 1000}, {"match": 'cat >> "$2.part"', "stdin": 500},
               {"match": 'cat > "job.json.$$"', "stdin": 10}, {"match": 'cat > "job.json.$$"', "stdout": 5},
               {"match": "solver.out | head", "stdout": 40}, {"match": "solver.out | head", "stdout": 300},
               {"match": "sha result.h5", "stdout": 0}, {"match": "result.h5 | head", "stdout": 5000},
               {"match": "result.h5 | head", "stdout": 3000}, {"match": "result.h5 | head", "stdout": 3})
    jid = start(app, make_sphere)
    job = wait_for(app, jid)
    assert job["status"] == "completed", job["error"]
    assert json.loads((remote.base / "cuts.json").read_text()) == []         # all of them happened
    check_events(app, jid)
    assert remote.runs == 1                                                  # started once although the answer was lost
    sent = [c["stdin"] for c in remote.calls if 'cat >> "$2.part"' in c["command"]]
    mesh = next((remote.home / ODD_ROOT[2:] / "cache").iterdir()).stat().st_size
    assert sent[:2] == [1000, 500] and sum(sent) == mesh                      # continued, not repeated
    assert app.get(f"/api/jobs/{jid}/results/rcs").status_code == 200


def test_outage_while_the_job_runs(app, make_sphere, remote, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "1")
    jid = start(app, make_sphere)
    wait_until(lambda: app.get(f"/api/jobs/{jid}").json()["mesh_info"])
    remote.down()
    wait_until(lambda: "connection" in app.get(f"/api/jobs/{jid}").json())
    job = app.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "running" and job["connection"]["state"] == "lost"
    assert "secret.example" not in job["connection"]["message"]
    time.sleep(1.0)
    remote.down(False)
    assert wait_for(app, jid)["status"] == "completed"
    check_events(app, jid)
    assert remote.runs == 1


def test_a_target_that_is_down_does_not_hold_up_local_jobs(app, make_sphere, remote):
    remote.down()
    jid = start(app, make_sphere)
    assert wait_for(app, start(app, make_sphere, target="local"))["status"] == "completed"
    assert app.get(f"/api/jobs/{jid}").json()["status"] == "running"
    t0 = time.time()
    assert app.delete(f"/api/jobs/{jid}").json()["cancelled"] is True         # nothing was started there: at once
    assert time.time() - t0 < 3 and app.get(f"/api/jobs/{jid}").json()["error"] is None


# ------------------------------------------------------------------------------------------------ stop
def solver_pid(remote: Remote) -> int:
    root = remote.home / ODD_ROOT[2:] / "jobs"
    wait_until(lambda: any(f.read_text().strip() for f in root.glob("*/child")))
    return int(next(root.glob("*/child")).read_text())


def gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


@pytest.mark.parametrize("stubborn", [False, True])
def test_cancel(tmp_path, remote, make_sphere, monkeypatch, stubborn):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    define(tmp_path, **({"solver": ["sh", "-c", "trap '' TERM; while :; do sleep 0.2; done"]} if stubborn else {}))
    with TestClient(create_app(make_settings(tmp_path))) as c:
        jid = start(c, make_sphere)
        wait_until(lambda: (tmp_path / "data" / "jobs" / jid / "run.json").exists())
        pid = solver_pid(remote)
        assert not gone(pid)
        assert c.delete(f"/api/jobs/{jid}").json()["cancelled"] is True
        assert gone(pid) and c.get(f"/api/jobs/{jid}").json()["error"] is None
        wait_until(lambda: not remote.jobs())


def test_cancel_on_a_dead_host_gives_up(app, make_sphere, remote, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    app.app.state.rka.manager.abandon_s = 1.0
    jid = start(app, make_sphere)
    wait_until(lambda: app.get(f"/api/jobs/{jid}").json()["mesh_info"])
    pid = solver_pid(remote)
    remote.down()
    app.delete(f"/api/jobs/{jid}")
    job = wait_for(app, jid)
    assert job["status"] == "cancelled" and "çalışıyor olabilir" in job["error"]
    os.kill(pid, signal.SIGKILL)


def test_job_killed_on_the_target(app, make_sphere, remote, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    jid = start(app, make_sphere)
    solver_pid(remote)
    runner = int((remote.jobs()[0] / "pid").read_text().split()[0])
    os.killpg(runner, signal.SIGKILL)                        # like a reboot: no exit code is written
    job = wait_for(app, jid)
    assert job["status"] == "failed" and "yarıda kesildi" in job["error"]


# ------------------------------------------------------------------------------------------------ server restart
@pytest.mark.parametrize("finished_meanwhile", [False, True])
def test_server_restart(tmp_path, remote, make_sphere, monkeypatch, finished_meanwhile):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.6")
    define(tmp_path)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        jid = start(c, make_sphere)
        wait_until(lambda: c.get(f"/api/jobs/{jid}").json()["mesh_info"])
        pid = solver_pid(remote)
    assert not gone(pid)                                     # the shutdown leaves the job there alone
    if finished_meanwhile:
        wait_until(lambda: gone(pid))
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert wait_for(c, jid)["status"] == "completed"
        check_events(c, jid)
    assert remote.runs == 1


def test_server_restart_while_the_job_is_being_sent(tmp_path, remote, make_sphere):
    define(tmp_path)
    remote.cut({"match": 'cat > "job.json.$$"', "stdout": 0})                 # started, but we do not hear of it
    with TestClient(create_app(make_settings(tmp_path))) as c:
        g = make_sphere(c)
        real = ssh.SshTarget.submit

        def submit(self, spec):
            try:
                return real(self, spec)
            except TargetUnreachable:
                remote.down()
                raise
        ssh.SshTarget.submit = submit
        try:
            jid = c.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG, "target": "lab"}).json()["id"]
            wait_until(lambda: (remote.base / "down").exists())
        finally:
            ssh.SshTarget.submit = real
    remote.down(False)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert wait_for(c, jid)["status"] == "completed"
    assert remote.runs == 1


def test_target_removed_from_the_file(tmp_path, remote, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.05")
    define(tmp_path)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        a, b = start(c, make_sphere), start(c, make_sphere)
        pid = solver_pid(remote)
    (tmp_path / "data" / "targets.json").unlink()
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert wait_for(c, a)["status"] == wait_for(c, b)["status"] == "failed"
    os.kill(pid, signal.SIGKILL)


# ------------------------------------------------------------------------------------------------ names and files
HOSTILE = ["-rf", "a b.msh", "it's \"q\".msh", "$(touch pwned).msh", "`touch pwned`.msh", "x; touch pwned;.msh",
           "x\ntouch pwned\n.msh", "x.msh;touch pwned", "ü ğ.msh"]


def test_hostile_file_names(tmp_path, remote):
    t = make_target(tmp_path, paths=[{"local": str(tmp_path / "shared 'dir"), "target": "~/shared \"dir"}])
    (tmp_path / "up").mkdir()
    (tmp_path / "shared 'dir").mkdir()
    (remote.home / 'shared "dir').mkdir()
    for i, name in enumerate(HOSTILE):
        f = tmp_path / "up" / name
        f.write_bytes(b"data %d" % i)
        got = Path(t.place(str(f)))
        assert got.read_bytes() == f.read_bytes()
        assert got.suffix in ("", ".msh") and got.stem == hashlib.sha256(f.read_bytes()).hexdigest()
        # a folder both machines have: the file is used where it is
        here, there = tmp_path / "shared 'dir" / name, remote.home / 'shared "dir' / name
        here.write_bytes(b"same %d" % i)
        there.write_bytes(b"same %d" % i)
        if "\n" in name:                                      # not asked for there: copied like any other file
            assert Path(t.place(str(here))).parent.name == "cache"
            continue
        assert t.place(str(here)) == str(there)
        assert t.place(f"target:{there}") == str(there)
    remote.check_clean()


def test_big_files_are_not_copied(tmp_path, remote):
    t = make_target(tmp_path, max_upload_mb=0.001)
    big = tmp_path / "big.h5"
    big.write_bytes(b"x" * 5000)
    with pytest.raises(TargetError, match="çok büyük"):
        t.place(str(big))
    with pytest.raises(TargetError, match="bulunamadı"):
        t.place("target:/no/such/file")


def test_corrupt_part_is_sent_again(tmp_path, remote):
    t = make_target(tmp_path)
    f = tmp_path / "m.msh"
    f.write_bytes(os.urandom(5000))
    cache = remote.home / ODD_ROOT[2:] / "cache"
    cache.mkdir(parents=True)
    (cache / (hashlib.sha256(f.read_bytes()).hexdigest() + ".msh.part")).write_bytes(b"garbage")
    assert Path(t.place(str(f))).read_bytes() == f.read_bytes()


def test_folder_outside_the_job_root_is_never_touched(tmp_path, remote):
    t = make_target(tmp_path)
    victim = remote.home / "victim"
    (victim / "started").mkdir(parents=True)
    for h in ({"remote": str(victim), "name": "j"}, {"remote": "jobs/j", "name": "j"}, {}):
        assert not t.attach(h)
        t.cleanup(h)
    assert victim.is_dir()


def test_stop_does_not_touch_a_later_process_with_the_same_pid(tmp_path, remote):
    t = make_target(tmp_path)
    d = remote.home / "r" / "jobs" / "j"
    d.mkdir(parents=True)
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (d / "pid").write_text(f"{p.pid} other-boot.123\n")
        h = {"remote": str(d), "name": "j", "dir": str(tmp_path)}
        assert not t.poll(h).running
        t.stop(h, force=True)
        time.sleep(0.2)
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()


def test_close_ends_a_waiting_call(tmp_path, monkeypatch):
    prog = tmp_path / "hang"
    prog.write_text("#!/bin/sh\nexec sleep 60\n")
    prog.chmod(0o755)
    monkeypatch.setenv("RKA_SSH", str(prog))
    t = make_target(tmp_path)
    calls: list[subprocess.Popen] = []

    def close() -> None:
        calls.extend(t._calls)
        t.close()
    threading.Timer(0.3, close).start()
    t0 = time.time()
    with pytest.raises(TargetUnreachable):
        t.probe()
    assert time.time() - t0 < 5 and calls[0].returncode is not None


# ------------------------------------------------------------------------------------------------ definitions
@pytest.mark.parametrize("bad", [
    {"host": "-oProxyCommand=touch pwned"}, {"host": "a b"}, {"host": ""}, {"user": "-x"}, {"port": "22; x"},
    {"port": 70000}, {"id": "../x"}, {"id": "local"}, {"type": "local"}, {"root": "relative/dir"}, {"root": "/a\nb"}, {"solver": []},
    {"password": "x"}, {"identity_file": "~/.ssh/id"}, {"paths": [{"local": "rel", "target": "/x"}]}, {"max_jobs": 0}])
def test_invalid_definitions(tmp_path, bad):
    define(tmp_path, **bad)
    reg = TargetRegistry(make_settings(tmp_path))
    assert [t.id for t in reg.all()] == ["local"] and len(reg.errors) == 1


def test_file_is_read_again_and_unknown_target_is_refused(app, make_sphere, tmp_path):
    g = make_sphere(app)
    for target in ("nope", "../x", "-oProxyCommand=x"):
        r = app.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG, "target": target})
        assert r.status_code == 422
    assert app.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG,
                                       "target": {"host": "x", "solver": "sh"}}).status_code == 422
    define(tmp_path, id="other")
    assert [t.id for t in app.app.state.rka.manager.targets.all()] == ["local", "other"]
    (tmp_path / "data" / "targets.json").write_text("{broken")
    assert [t.id for t in app.app.state.rka.manager.targets.all()] == ["local"]


def test_command_line(tmp_path, monkeypatch):
    monkeypatch.delenv("RKA_SSH", raising=False)
    cmd = make_target(tmp_path, user="me", port=2222).command("echo $1", "a'b")
    i = cmd.index("--")
    assert cmd[0] == "ssh" and cmd[i + 1] == "lab-gpu" and len(cmd) == i + 3
    assert cmd[cmd.index("-p") + 1] == "2222" and cmd[cmd.index("-l") + 1] == "me"
    assert "BatchMode=yes" in cmd and "StrictHostKeyChecking=yes" in cmd


def test_probe(tmp_path, remote):
    hw = make_target(tmp_path).probe()
    assert hw["cpu_count"] >= 1 and hw["memory_total_bytes"] > 0 and hw["disk_free_bytes"] > 0 and hw["solver"]
    assert make_target(tmp_path, solver="no-such-solver").probe()["solver"] is False


# ------------------------------------------------------------------------------------------------ API
def test_list_targets(app, make_sphere, remote, monkeypatch):
    r = app.get("/api/targets").json()
    assert r["default"] == "local" and [t["id"] for t in r["targets"]] == ["local", "lab"] and r["errors"] == []
    wait_until(lambda: all(t["state"] == "ready" for t in app.get("/api/targets").json()["targets"]))
    for t in app.get("/api/targets").json()["targets"]:
        assert t["hardware"]["cpu_count"] >= 1 and t["hardware"]["memory_total_bytes"] > 0
    assert t["kinds"] == ["solve"] and t["jobs"] == {"running": 0, "queued": 0}
    text = app.get("/api/targets").text
    assert "lab-gpu" not in text and "my bin" not in text                     # no host names or paths
    # an old state is shown at once while a new one is fetched
    monkeypatch.setattr("backend.app.targets.registry.PROBE_TTL_S", 0.0)
    remote.down()
    assert app.get("/api/targets").status_code == 200
    wait_until(lambda: app.get("/api/targets").json()["targets"][1]["state"] == "unreachable")


def test_a_hanging_host_does_not_block_the_list(tmp_path, monkeypatch):
    prog = tmp_path / "hang"
    prog.write_text("#!/bin/sh\nexec sleep 60\n")
    prog.chmod(0o755)
    monkeypatch.setenv("RKA_SSH", str(prog))
    define(tmp_path)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        for limit in (2.5, 2.5):
            t0 = time.time()
            r = c.get("/api/targets").json()
            assert time.time() - t0 < limit
        assert {t["id"]: t["state"] for t in r["targets"]} == {"local": "ready", "lab": "checking"}


def test_definitions_cannot_be_changed_over_the_api(app, tmp_path):
    before = (tmp_path / "data" / "targets.json").read_bytes()
    for method in ("post", "put", "patch", "delete"):
        assert getattr(app, method)("/api/targets").status_code == 405
        assert getattr(app, method)("/api/targets/lab").status_code in (404, 405)
    assert (tmp_path / "data" / "targets.json").read_bytes() == before


def test_training_target(app):
    body = {"shards": ["/x"], "preset": "hizli", "device": "cpu"}
    r = app.post("/api/training/runs", json={**body, "target": "nope"})
    assert r.status_code == 422 and "tanımlı değil" in r.json()["detail"]
    r = app.post("/api/training/runs", json={**body, "target": "lab"})
    assert r.status_code == 422 and "eğitim" in r.json()["detail"]
    assert app.post("/api/training/runs", json={**body, "target": "local"}).status_code == 403     # as without the field
    assert app.post("/api/training/runs", json=body).status_code == 403
