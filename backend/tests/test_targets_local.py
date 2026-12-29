"""LocalTarget: solver jobs across a server restart, and the Windows branch of the process handling."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.targets import JobSpec, LocalTarget, procs
from backend.tests.conftest import MONO_CFG, ROOT, make_settings, wait_for
from backend.tests.test_api import collect_events

# a server that starts one solve and is then killed (no shutdown code runs)
CRASH = textwrap.dedent("""
    import os, signal, sys, time
    from pathlib import Path
    from fastapi.testclient import TestClient
    from backend.app.main import create_app
    from backend.app.settings import Settings
    s = Settings(data_dir=Path(sys.argv[1]), solver_path=None, threads=1)
    with TestClient(create_app(s)) as c:
        g = c.post("/api/geometries/generate", json={"shape": "sphere", "params": {"radius": 0.5},
                                                     "mesh": {"edge_length_m": 0.1}}).json()
        jid = c.post("/api/jobs", json={"geometry_id": g["id"], "config": %r}).json()["id"]
        while not c.get(f"/api/jobs/{jid}").json()["mesh_info"]:
            time.sleep(0.02)
        print(jid, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
""" % (MONO_CFG,))


def crash(tmp_path: Path, speed: str) -> tuple[str, dict]:
    env = dict(os.environ, RKA_MOCK_SPEED=speed, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python")]))
    p = subprocess.run([sys.executable, "-c", CRASH, str(tmp_path / "data")], env=env, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == -signal.SIGKILL, p.stderr
    jid = p.stdout.split()[-1]
    return jid, json.loads((tmp_path / "data" / "jobs" / jid / "run.json").read_text())


def wait_dead(handle: dict) -> None:
    t0 = time.time()
    while procs.pid_alive(handle["pid"], handle["pid_start"]):
        assert time.time() - t0 < 60
        time.sleep(0.05)


def test_running_job_is_found_again_after_a_crash(tmp_path):
    jid, handle = crash(tmp_path, "0.6")
    assert procs.pid_alive(handle["pid"], handle["pid_start"])
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get(f"/api/jobs/{jid}").json()["status"] == "running"
        evs = collect_events(c, jid)
        job = wait_for(c, jid)
        assert job["status"] == "completed", job["error"]
        assert job["mesh_info"] and job["summary"]["seconds"] > 0
        assert c.get(f"/api/jobs/{jid}/results/rcs").status_code == 200
        for all_events in (evs, collect_events(c, jid)):              # live and replayed: complete, nothing twice
            kinds = [e["event"] for e in all_events]
            assert kinds.count("start") == kinds.count("mesh") == kinds.count("done") == 1
            assert [e["excitation"] for e in all_events if e["event"] == "excitation_done"] == list(range(6))
            assert [e["status"] for e in all_events if e["event"] == "status"] == ["queued", "running", "completed"]
    names = {p.name for p in (tmp_path / "data" / "jobs" / jid).iterdir()}
    assert names == {"job.json", "meta.json", "events.jsonl", "solver.log", "result.h5"}


def test_result_of_a_job_that_finished_while_the_server_was_away(tmp_path):
    jid, handle = crash(tmp_path, "5")
    wait_dead(handle)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get(f"/api/jobs/{jid}").json()["status"] == "completed"


def test_job_that_died_with_the_server_is_failed(tmp_path):
    jid, handle = crash(tmp_path, "0.05")
    os.kill(handle["pid"], signal.SIGKILL)
    wait_dead(handle)
    with TestClient(create_app(make_settings(tmp_path))) as c:
        job = c.get(f"/api/jobs/{jid}").json()
        assert job["status"] == "failed" and "sunucu yeniden başlatıldı" in job["error"]


def test_reused_pid_or_other_host_is_not_followed(tmp_path):
    jid, handle = crash(tmp_path, "0.05")
    f = tmp_path / "data" / "jobs" / jid / "run.json"
    try:
        f.write_text(json.dumps(dict(handle, host="another-machine")))
        with TestClient(create_app(make_settings(tmp_path))) as c:
            assert c.get(f"/api/jobs/{jid}").json()["status"] == "failed"
        t = LocalTarget(make_settings(tmp_path))
        other = dict(handle, pid_start=handle["pid_start"] - 1000)
        assert not t.poll(other).running
        t.stop(other, force=True)
        assert t.poll(handle).running                        # an unrelated process is never touched
    finally:
        os.kill(handle["pid"], signal.SIGKILL)


def test_cancel_a_job_that_was_found_again(tmp_path):
    jid, handle = crash(tmp_path, "0.05")
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.delete(f"/api/jobs/{jid}").json()["cancelled"] is True
        assert not procs.pid_alive(handle["pid"], handle["pid_start"])


def test_keep_jobs_over_a_normal_shutdown(tmp_path, make_sphere, monkeypatch):
    monkeypatch.setenv("RKA_KEEP_JOBS", "1")
    monkeypatch.setenv("RKA_MOCK_SPEED", "0.6")
    with TestClient(create_app(make_settings(tmp_path))) as c:
        g = make_sphere(c)
        jid = c.post("/api/jobs", json={"geometry_id": g["id"], "config": MONO_CFG}).json()["id"]
        wait_for(c, jid, ("running",))
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert wait_for(c, jid)["status"] == "completed"


# ------------------------------------------------------------------------------------------------ Windows
@pytest.fixture
def windows(monkeypatch):
    """The Windows branch on this machine: the POSIX-only names are gone, taskkill / tasklist / creationflags are
    stand-ins. This checks which calls are made, not a real Windows."""
    calls = []
    kill, sigkill, popen, run = os.kill, signal.SIGKILL, subprocess.Popen, subprocess.run

    def fake_popen(cmd, **kw):
        if "creationflags" in kw:
            calls.append(("spawn", kw.pop("creationflags")))
            assert "start_new_session" not in kw
        return popen(cmd, **kw)

    def fake_run(cmd, **kw):
        if cmd[0] == "taskkill":
            calls.append(tuple(cmd))
            kill(int(cmd[2]), sigkill)
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if cmd[0] == "tasklist":
            pid = cmd[2].split()[-1]
            try:
                kill(int(pid), 0)
                out = f'"python.exe","{pid}","Console","1","10,000 K"\r\n'
            except OSError:
                out = "INFO: No tasks are running which match the specified criteria.\r\n"
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")
        return run(cmd, **kw)

    def no_kill(pid, sig):
        raise AssertionError("os.kill on Windows")
    monkeypatch.setattr(procs, "WINDOWS", True)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(os, "kill", no_kill)
    for mod, name in ((signal, "SIGKILL"), (os, "killpg"), (os, "setsid"), (os, "getpgid")):
        monkeypatch.delattr(mod, name)
    return calls


@pytest.mark.parametrize("psutil_there", [True, False])
def test_windows_start_poll_stop(tmp_path, windows, monkeypatch, psutil_there):
    if not psutil_there:
        monkeypatch.setitem(sys.modules, "psutil", None)
    s = make_settings(tmp_path)
    monkeypatch.setattr(type(s), "solver_command", lambda self: [sys.executable, "-c", "import time; time.sleep(60)"])
    t = LocalTarget(s)
    h = t.submit(JobSpec("solve", "j_1", tmp_path))
    assert windows[0][0] == "spawn" and windows[0][1] & 0x200
    assert t.poll(h).running and LocalTarget(s).poll(h).running
    t.stop(h)
    t0 = time.time()
    while t.poll(h).running:
        assert time.time() - t0 < 10
        time.sleep(0.02)
    assert windows[-1] == ("taskkill", "/PID", str(h["pid"]), "/T", "/F")
    assert not LocalTarget(s).poll(h).running


def test_modules_import_and_mock_solver_runs_without_posix_names(tmp_path):
    code = textwrap.dedent("""
        import os, signal, sys
        import asyncio, subprocess                      # the standard library itself needs the names on this machine
        import uvicorn, fastapi.testclient              # noqa
        del signal.SIGKILL, os.killpg, os.setsid
        sys.modules["resource"] = None
        import backend.app.jobs, backend.app.training, backend.app.targets
        from backend import mock_solver
        assert mock_solver.peak_memory() >= 0
        import json
        open("m.obj", "w").write("v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nv 0 0 1\\nf 1 3 2\\nf 1 2 4\\nf 2 3 4\\nf 3 1 4\\n")
        json.dump({"mesh": {"file": "m.obj", "scale": 0.1}, "frequency_hz": 3e8,
                   "excitation": {"mode": "monostatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]}},
                  open("job.json", "w"))
        assert mock_solver.main(["--config", "job.json", "--output", "r.h5"]) == 0
    """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python")]))
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (tmp_path / "r.h5").is_file()
