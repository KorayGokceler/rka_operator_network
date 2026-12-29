"""cluster/truba/send_colab.sh -> colab_receive.py over localhost: complete copy, resume, wrong key."""
import hashlib
import importlib.util
import os
import subprocess
import time
from pathlib import Path

import pytest

TRUBA = Path(__file__).resolve().parents[2] / "cluster" / "truba"
spec = importlib.util.spec_from_file_location("colab_receive", TRUBA / "colab_receive.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


def _send(tmp, src, url, key, **env):
    e = dict(os.environ, RKA_COLAB=f"{url}#{key}", SC_FILE=str(src), PART_MB="1", STREAMS="4", RETRY_S="0", TMPDIR=str(tmp))
    e.update(env)
    for k in ("http_proxy", "HTTP_PROXY"):
        e.pop(k, None)
    return subprocess.run(["bash", str(TRUBA / "send_colab.sh"), "--worker"], env=e, capture_output=True, text=True, timeout=60)


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "in" / "uav2_x.h5"
    p.parent.mkdir()
    p.write_bytes(os.urandom(5 * 2**20 + 12345))
    return p


def test_complete_copy_and_resume(tmp_path, src):
    out = tmp_path / "out"
    rx = cr.Receiver(str(out))
    st = src.stat()
    srv = cr.make_server(rx)
    assert rx.init(src.name, st.st_size, int(st.st_mtime), 2**20) == list(range(6))
    data = src.read_bytes()
    for i in (0, 5):
        rx.write(src.name, i, data[i * 2**20:(i + 1) * 2**20], hashlib.md5(data[i * 2**20:(i + 1) * 2**20]).hexdigest())
    with pytest.raises(ValueError):                                  # damaged part
        rx.write(src.name, 1, data[2**20:2 * 2**20], "0" * 32)
    srv.shutdown()
    assert not (out / src.name).exists()
    # new receiver (cell run again): only the missing parts are asked for
    rx2 = cr.Receiver(str(out))
    srv = cr.make_server(rx2)
    r = _send(tmp_path, src, f"http://127.0.0.1:{srv.server_address[1]}", rx2.key)
    assert r.returncode == 0 and "4 parts to send" in r.stdout and "DONE" in r.stdout, r.stdout + r.stderr
    assert _md5(out / src.name) == _md5(src) and rx2.files[src.name]["complete"]
    assert sorted(p.name for p in out.iterdir()) == [src.name, src.name + ".ok"]
    r = _send(tmp_path, src, f"http://127.0.0.1:{srv.server_address[1]}", rx2.key)   # nothing left to do
    assert r.returncode == 0 and "to send" not in r.stdout
    src.write_bytes(os.urandom(2**20 + 1))                           # a new file of the same name replaces it
    r = _send(tmp_path, src, f"http://127.0.0.1:{srv.server_address[1]}", rx2.key)
    assert r.returncode == 0 and _md5(out / src.name) == _md5(src)
    srv.shutdown()


def test_refused(tmp_path, src):
    rx = cr.Receiver(str(tmp_path / "out"))
    srv = cr.make_server(rx)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    r = _send(tmp_path, src, url, "wrong")
    assert r.returncode == 1 and "403" in r.stdout and rx.key not in r.stdout
    for name in ("../x.h5", ".x.h5", "x.sh", "a/b.h5"):
        with pytest.raises(ValueError):
            rx.init(name, 10, 1, 2**20)
    with pytest.raises(ValueError, match="disk"):
        rx.init("big.h5", 10**16, 1, 2**20)
    srv.shutdown()
    srv.server_close()
    r = _send(tmp_path, src, url, rx.key)                            # nobody listens
    assert r.returncode == 1 and "STOPPED" in r.stdout


def test_stops_when_parts_fail(tmp_path, src):
    rx = cr.Receiver(str(tmp_path / "out"))
    rx.write = lambda *a: (_ for _ in ()).throw(OSError("cut"))
    srv = cr.make_server(rx)
    r = _send(tmp_path, src, f"http://127.0.0.1:{srv.server_address[1]}", rx.key)
    assert r.returncode == 1 and "no progress" in r.stdout
    srv.shutdown()


def test_background_start(tmp_path, src):
    rx = cr.Receiver(str(tmp_path / "out"))
    srv = cr.make_server(rx)
    e = dict(os.environ, RKA_COLAB=f"http://127.0.0.1:{srv.server_address[1]}#{rx.key}", PART_MB="1", HOME=str(tmp_path),
             USER="x", DATA_ROOT=str(tmp_path / "root"), TMPDIR=str(tmp_path))
    e.pop("http_proxy", None)
    shards = tmp_path / "root" / "uav2_v1" / "shards"
    shards.mkdir(parents=True)
    src = src.rename(shards / src.name)
    r = subprocess.run(["bash", str(TRUBA / "send_colab.sh"), src.name], env=e, capture_output=True, text=True, timeout=30)
    assert "DONE" in r.stdout, r.stdout + r.stderr
    assert _md5(tmp_path / "out" / src.name) == _md5(src)
    time.sleep(0.2)
    assert not list(tmp_path.glob("tmp.*"))                          # the private curl file is gone
    srv.shutdown()


def test_move_big_frees_the_source(tmp_path):
    src, dst = tmp_path / "a.h5", tmp_path / "drive" / "a.h5"
    dst.parent.mkdir()
    data = os.urandom(9 * 2**20 + 77)
    src.write_bytes(data)
    left = []
    n = cr.move_big(str(src), str(dst), step=2**20, say=lambda *a, **k: left.append(src.stat().st_blocks * 512 if src.exists() else 0))
    assert n == len(data) and dst.read_bytes() == data and not src.exists() and os.listdir(dst.parent) == ["a.h5"]
    assert left[4] <= len(data) - 5 * 2**20 + 2**16                  # five steps later their space is free
