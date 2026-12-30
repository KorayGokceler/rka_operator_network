"""The application on another computer: archive, pasted addresses, messages, and a whole connection over a real sshd."""
from __future__ import annotations

import getpass
import io
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crest_desktop import remote as rm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def small_app(root: Path) -> Path:
    """An installation with the files the server part needs, and a stand-in for the backend."""
    for f, text in {
        "backend/requirements.txt": "", "backend/__init__.py": "", "python/pyproject.toml": 'dependencies = []\n',
        "surrogate/pyproject.toml": 'dependencies = []\n', "frontend/dist/index.html": "<nav>", "linux/rka_solve": "#!/bin/sh\n",
        "backend/__main__.py": """
import http.server, os, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.headers.get("Authorization") == "Bearer " + os.environ["RKA_TUNNEL_TOKEN"]
        self.send_response(200 if ok else 401); self.end_headers(); self.wfile.write(os.environ["RKA_DATA_DIR"].encode())
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
""",
    }.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(text)
    return root


def test_archive_has_the_application_only_and_a_stable_id(tmp_path):
    root = small_app(tmp_path)
    (root / "backend" / "__pycache__").mkdir()
    (root / "backend" / "__pycache__" / "x.pyc").write_text("x")
    (root / "backend" / "data").mkdir()
    (root / "backend" / "data" / "job.json").write_text("private")
    a, data = rm.bundle(root)
    names = tarfile.open(fileobj=io.BytesIO(data)).getnames()
    assert "backend/__main__.py" in names and "linux/rka_solve" in names
    assert not [n for n in names if "pycache" in n or "data/" in n]
    assert rm.bundle(root)[0] == a
    (root / "backend" / "__init__.py").write_text("1")
    assert rm.bundle(root)[0] != a
    (root / "linux" / "rka_solve").unlink()
    with pytest.raises(rm.RemoteError, match="yeniden kurun"):
        rm.bundle(root)


def test_addresses(tmp_path):
    key = tmp_path / "id"
    key.write_text("k")
    r = rm.Remote(f"ssh root@203.0.113.7 -p 22022 -i {key}")
    assert (r.target, r.port, r.identity) == ("root@203.0.113.7", 22022, str(key))
    for bad in ("-oProxyCommand=x", "a b", "root@", "x;y", ""):
        with pytest.raises(rm.RemoteError):
            rm.Remote(bad)
    with pytest.raises(rm.RemoteError, match="bulunamadı"):
        rm.Remote("root@h", None, str(tmp_path / "none"))


@pytest.mark.skipif(not (shutil.which("ssh") and os.path.exists("/usr/sbin/sshd")), reason="needs an SSH server program")
def test_whole_connection(tmp_path, monkeypatch):
    root = small_app(tmp_path / "app")
    host, user, port = tmp_path / "host", tmp_path / "user", rm.free_port()
    for k in (host, user):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(k)], check=True)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    auth = tmp_path / "authorized"
    auth.write_text(f'environment="HOME={home}" ' + user.with_suffix(".pub").read_text())
    auth.chmod(0o600)
    (tmp_path / "sshd").write_text(f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host}\nPidFile none\nUsePAM no\nStrictModes no\n"
                                   f"AuthorizedKeysFile {auth}\nPermitRootLogin yes\nPermitUserEnvironment yes\nPasswordAuthentication no\n")
    if os.getuid() == 0:
        Path("/run/sshd").mkdir(exist_ok=True)
    sshd = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", str(tmp_path / "sshd")], stderr=open(tmp_path / "sshd.log", "w"))
    for _ in range(100):
        with socket.socket() as c:
            if c.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    known = tmp_path / "known"
    real = rm.Remote._ssh
    monkeypatch.setattr(rm.Remote, "_ssh", lambda self, *o: real(self, "-o", f"UserKnownHostsFile={known}", *o))
    monkeypatch.setattr(rm, "PORT", rm.free_port())
    monkeypatch.setattr(rm, "DRIVE_PORT", rm.free_port())
    monkeypatch.setattr(rm, "NEED_GB", 0)
    said: list[str] = []
    r = rm.Remote(f"{getpass.getuser()}@127.0.0.1", port, str(user), root)
    try:
        base = Path(r.step("probe", "x")["base"])
        if base.parent != home:                            # an sshd without PermitUserEnvironment, or a /workspace folder
            pytest.skip(f"the server part would write to {base}")
        url = r.connect(said.append)
        assert any("gönderiliyor" in x for x in said) and any("hazırlanıyor" in x for x in said)
        port_, key = url.split(":")[2].split("/?token=")
        assert rm.KEY.fullmatch(key)
        req = urllib.request.Request(f"http://127.0.0.1:{port_}/api/health", headers={"Authorization": f"Bearer {key}"})
        assert urllib.request.urlopen(req, timeout=5).read().decode() == str(base / "data")
        assert (base / "access-key").stat().st_mode & 0o077 == 0
        # the second time nothing is copied and the server is the same one
        pid, n = (base / "server.pid").read_text(), len(said)
        r.close()
        assert not r.alive()
        r.connect(said.append)
        assert not any("gönderiliyor" in x or "hazırlanıyor" in x for x in said[n:])
        assert (base / "server.pid").read_text() == pid
        with pytest.raises(rm.RemoteError, match="anahtarı kabul etmedi"):
            rm.Remote(f"{getpass.getuser()}@127.0.0.1", port, str(host), root).step("probe", "x")
    finally:
        try:
            r.step("stop")
        except rm.RemoteError:
            pass
        r.close()
        sshd.terminate()
        sshd.wait(10)
