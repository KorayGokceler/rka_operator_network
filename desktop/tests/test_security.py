"""The window's bridge is for the application's own page; the server script hands the key out only for its own server."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crest_desktop import app as ui  # noqa: E402
from crest_desktop import remote as rm  # noqa: E402


class Window:
    url = "file:///opt/crest/connect.html#start"

    def get_current_url(self):
        return self.url

    def load_url(self, url):
        self.url = url


def test_a_server_page_cannot_start_connections_or_pick_files(tmp_path, monkeypatch):
    monkeypatch.setenv("RKA_DATA_DIR", str(tmp_path))
    api, ran = ui.Api(), []
    api._window = Window()
    monkeypatch.setattr(api, "_run", ran.append)
    api.use_local()
    api.connect("root@h", None, "")
    assert len(ran) == 2
    api._show("http://127.0.0.1:5001/?token=k")
    api._window.url = "http://127.0.0.1:5001/#/veri"
    api.use_local()
    api.connect("root@elsewhere", None, "")
    assert len(ran) == 2 and api.choose_key() == ""
    assert "target" in api.state()                                 # the page may still ask where it runs
    api._window.url = "file:///opt/crest/connect.html"             # back on the application's page
    api.connect("root@h", None, "")
    assert len(ran) == 3


@pytest.mark.parametrize("answer", ["", "a b", "x" * 10, "k&next=http://evil", "k#frag" + "x" * 30, "x\ny" * 20])
def test_an_unexpected_key_is_not_used(tmp_path, monkeypatch, answer):
    r = rm.Remote("root@h", root=tmp_path)
    monkeypatch.setattr(rm, "bundle", lambda root: ("abc", b""))
    monkeypatch.setattr(r, "step", lambda name, *a, **k: {"app": "ready", "env": "ready", "free_gb": "?", "key": answer})
    monkeypatch.setattr(r, "_open_tunnel", lambda: pytest.fail("the key was used"))
    with pytest.raises(rm.RemoteError, match="anahtarı"):
        r.connect(lambda text: None)


def test_no_forwarding_of_the_agent(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ssh")
    cmd = " ".join(rm.Remote("root@h")._ssh())
    assert "ForwardAgent=no" in cmd and "ForwardX11=no" in cmd and cmd.endswith("-- root@h")


@pytest.mark.skipif(not (os.path.exists("/proc/net/tcp") and shutil.which("bash")), reason="Linux server script")
@pytest.mark.skipif(os.path.isdir("/workspace") and os.access("/workspace", os.W_OK), reason="would write to /workspace")
def test_no_key_while_another_program_holds_the_port(tmp_path):
    base = tmp_path / "crest-studio"
    (base / "venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, base / "venv" / "bin" / "python")
    app = base / "app" / "abc"
    (app / "backend").mkdir(parents=True)
    (app / "backend" / "__init__.py").write_text("")
    (app / "backend" / "__main__.py").write_text(
        "import http.server, sys\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "http.server.HTTPServer(('127.0.0.1', port), http.server.BaseHTTPRequestHandler).serve_forever()\n")

    def script(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(rm.SCRIPT), *args], env={**os.environ, "HOME": str(tmp_path)},
                              capture_output=True, text=True, timeout=60)
    with socket.socket() as squatter:
        squatter.bind(("127.0.0.1", 0))
        squatter.listen()
        r = script("start", "abc", str(squatter.getsockname()[1]), "1")
        assert r.returncode == 1 and "key=" not in r.stdout and "error=" in r.stdout, r.stdout + r.stderr
    port = rm.free_port()
    try:
        r = script("start", "abc", str(port), "1")
        assert r.returncode == 0 and "state=started" in r.stdout and "key=" in r.stdout, r.stdout + r.stderr
        assert "state=running" in script("start", "abc", str(port), "1").stdout
    finally:
        script("stop")
