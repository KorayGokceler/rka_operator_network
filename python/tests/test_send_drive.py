"""cluster/truba/send_drive.sh against a small stand-in for the Drive resumable-upload protocol."""
import hashlib
import json
import os
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "cluster" / "truba" / "send_drive.sh"


class Drive:
    """Keeps multiples of 256 KiB of a part, like Drive; `faults` = answers given instead of the normal one."""

    def __init__(self, faults=()):
        self.data, self.faults, self.requests, self.md5 = b"", list(faults), 0, None
        me = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def answer(self, code, body=b"", **head):
                self.send_response(code)
                for k, v in head.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_PUT(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                me.requests += 1
                m = re.fullmatch(r"bytes (?:(\d+)-(\d+)|\*)/(\d+)", self.headers["Content-Range"])
                total = int(m[3])
                fault = me.faults.pop(0) if me.faults else None
                if isinstance(fault, tuple):
                    return self.answer(*fault)
                if m[1] is not None:
                    assert int(m[1]) == len(me.data) and int(m[2]) - int(m[1]) + 1 == len(body)
                    if fault == "half":                              # the connection breaks: only a piece is kept
                        me.data += body[: len(body) // 2 // 262144 * 262144]
                        return self.answer(503)
                    me.data += body
                if len(me.data) == total:
                    md5 = me.md5 or hashlib.md5(me.data).hexdigest()
                    return self.answer(200, json.dumps({"id": "x", "md5Checksum": md5}, indent=1).encode())
                self.answer(308, **({"Range": f"bytes=0-{len(me.data) - 1}"} if me.data else {}))

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/upload?upload_id=SECRET"


def _env(tmp, d, **kw):
    e = dict(os.environ, RKA_DRIVE=d.url, PART_MB="1", RETRY_S="0", TMPDIR=str(tmp), **kw)
    for k in ("http_proxy", "HTTP_PROXY"):
        e.pop(k, None)
    return e


def _send(tmp, src, d):
    return subprocess.run(["bash", str(SCRIPT), "--worker"], env=_env(tmp, d, SF_FILE=str(src)), capture_output=True,
                          text=True, timeout=40)


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "in" / "uav2_x.h5"
    p.parent.mkdir()
    p.write_bytes(os.urandom(5 * 2**20 + 12345))
    return p


def test_complete_with_faults_and_resume(tmp_path, src):
    d = Drive([None, None, "half", None, (500,), (429,)])
    r = _send(tmp_path, src, d)
    assert r.returncode == 0 and "checksum equal" in r.stdout, r.stdout + r.stderr
    assert d.data == src.read_bytes() and "SECRET" not in r.stdout
    n = d.requests
    r = _send(tmp_path, src, d)                                      # the same command again: only the question
    assert r.returncode == 0 and d.requests == n + 1
    d2 = Drive()
    d2.data = src.read_bytes()[: 2 * 2**20]                          # stopped earlier: goes on from there
    r = _send(tmp_path, src, d2)
    assert r.returncode == 0 and d2.data == src.read_bytes() and d2.requests == 5


def test_stops(tmp_path, src):
    r = _send(tmp_path, src, Drive([None, (403, b'{"reason": "storageQuotaExceeded"}')]))
    assert r.returncode == 1 and "no space left" in r.stdout
    r = _send(tmp_path, src, Drive([(410,)]))
    assert r.returncode == 1 and "new command" in r.stdout
    r = _send(tmp_path, src, Drive([(503,)] * 20))
    assert r.returncode == 1 and "no progress" in r.stdout
    d = Drive()
    d.md5 = "0" * 32
    r = _send(tmp_path, src, d)
    assert r.returncode == 1 and "checksum differs" in r.stdout


def test_waits_when_google_asks_to(tmp_path, src):
    limit = (403, b'{"error": {"message": "Quota exceeded for x", "reason": "rateLimitExceeded"}}')
    d = Drive([None] * 6 + [limit] * 15)                             # refused at the last part, longer than other faults
    r = _send(tmp_path, src, d)
    assert r.returncode == 0 and d.data == src.read_bytes() and "Quota exceeded for x" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(["bash", str(SCRIPT), "--worker"], capture_output=True, text=True, timeout=30,
                       env=_env(tmp_path, d := Drive([limit] * 9), SF_FILE=str(src), LIMIT_TRIES="4"))
    assert r.returncode == 1 and "STOPPED: Google still refuses" in r.stdout and d.requests == 4


def test_background_start(tmp_path, src):
    d = Drive()
    r = subprocess.run(["bash", str(SCRIPT), src.name], capture_output=True, text=True, timeout=30,
                       env=_env(tmp_path, d, HOME=str(tmp_path), USER="x", DATASET_DIR=str(src.parent)))
    assert "DONE" in r.stdout and d.data == src.read_bytes(), r.stdout + r.stderr


def test_goes_on_without_the_address(tmp_path, src):
    def start(d, **kw):
        e = _env(tmp_path, d, HOME=str(tmp_path), USER="x", DATASET_DIR=str(src.parent), **kw)
        if not kw:
            e.pop("RKA_DRIVE")
        return subprocess.run(["bash", str(SCRIPT), src.name], capture_output=True, text=True, timeout=30, env=e)

    d, old = Drive(), Drive()
    r = start(d)
    assert r.returncode == 2 and "is missing" in r.stderr and d.requests == 0
    (tmp_path / ".bash_history").write_text("ls\n")                 # a history without it: still says what is missing
    assert "is missing" in start(d).stderr
    line = "cd ~/rka && RKA_DRIVE='{}' bash cluster/truba/send_drive.sh {}\n"
    (tmp_path / ".bash_history").write_text(line.format(old.url, src.name) + line.format(d.url, src.name) + "ls\n"
                                            + line.format(old.url, "other.h5"))
    d.data = src.read_bytes()[: 5 * 2**20]                           # only the last piece is missing
    r = start(d)
    assert "DONE" in r.stdout and d.data == src.read_bytes() and old.requests == 0, r.stdout + r.stderr
    kept = tmp_path / f".rka_drive_{src.name}.url"
    assert kept.read_text().strip() == d.url and kept.stat().st_mode & 0o77 == 0 and "SECRET" not in r.stdout
    (tmp_path / ".bash_history").unlink()
    r = start(d)
    assert "DONE" in r.stdout and "kept from the last run" in r.stdout
