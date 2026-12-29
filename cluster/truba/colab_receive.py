"""Receive large files on Colab, sent by cluster/truba/send_colab.sh (TRUBA -> Colab without Google Drive).

TRUBA accepts no connection from outside, so TRUBA sends: this process listens on 127.0.0.1, a cloudflared tunnel gives
it a temporary https address.  The file comes in numbered parts, each with its md5; finished parts are remembered, so a
cut transfer (or a restarted cell in the same runtime) goes on where it was.  Every request needs the key; the server
only writes DEST/<name>.h5|.tar|.npz|.json and never sends file contents back.  Standard library only.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_PART = 95 * 2**20                                             # Cloudflare refuses bodies over 100 MB
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(h5|tar|npz|json)")


class Receiver:
    def __init__(self, dest: str, key: str | None = None):
        self.dest, self.key = dest, key or secrets.token_urlsafe(24)
        self.files: dict[str, dict] = {}
        self.lock = threading.Lock()
        os.makedirs(dest, exist_ok=True)

    def _p(self, name: str, ext: str = "") -> str:
        return os.path.join(self.dest, name + ext)

    def init(self, name: str, size: int, mtime: int, part: int) -> list[int]:
        """Parts still missing; a file with another size / date / part size starts again."""
        if not NAME.fullmatch(name) or size <= 0 or not 0 < part <= MAX_PART:
            raise ValueError("bad file name, size or part size")
        meta = {"size": size, "mtime": mtime, "part": part}
        n = -(-size // part)
        with self.lock:
            if self._json(name, ".ok") == meta and os.path.isfile(self._p(name)) and os.path.getsize(self._p(name)) == size:
                self.files[name] = dict(meta, n=n, done=set(range(n)), new=0, t0=time.time(), complete=True)
                return []
            done: set[int] = set()
            if self._json(name, ".meta") == meta and os.path.isfile(self._p(name, ".part")):
                with open(self._p(name, ".done")) as fh:
                    done = {int(x) for x in fh.read().split("\n")[:-1]}
            else:
                have = os.path.getsize(self._p(name)) if os.path.isfile(self._p(name)) else 0
                free = shutil.disk_usage(self.dest).free + have
                if free < size + 2**30:
                    raise ValueError(f"not enough disk: {free / 1e9:.0f} GB free, {size / 1e9:.0f} GB needed")
                for e in ("", ".ok", ".part", ".done", ".meta"):
                    if os.path.exists(self._p(name, e)):
                        os.remove(self._p(name, e))
                with open(self._p(name, ".part"), "wb") as fh:
                    fh.truncate(size)
                open(self._p(name, ".done"), "w").close()
                with open(self._p(name, ".meta"), "w") as fh:
                    json.dump(meta, fh)
            self.files[name] = dict(meta, n=n, done=done, new=0, t0=time.time(), complete=False)
            if len(done) == n:
                self._finish(name)
            return sorted(set(range(n)) - done)

    def _json(self, name: str, ext: str):
        try:
            with open(self._p(name, ext)) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def write(self, name: str, i: int, data: bytes, md5: str) -> str:
        f = self.files.get(name)
        if f is None or not 0 <= i < f["n"]:
            raise ValueError("unknown file or part")
        if len(data) != min(f["part"], f["size"] - i * f["part"]) or hashlib.md5(data).hexdigest() != md5:
            raise ValueError("damaged part")
        if i not in f["done"]:
            with open(self._p(name, ".part"), "r+b") as fh:
                fh.seek(i * f["part"])
                fh.write(data)
            with self.lock:
                if i not in f["done"]:
                    with open(self._p(name, ".done"), "a") as fh:
                        fh.write(f"{i}\n")
                    f["done"].add(i)
                    f["new"] += len(data)
                    if len(f["done"]) == f["n"]:
                        self._finish(name)
        return self.progress(name)

    def _finish(self, name: str) -> None:
        os.replace(self._p(name, ".part"), self._p(name))
        os.replace(self._p(name, ".meta"), self._p(name, ".ok"))
        os.remove(self._p(name, ".done"))
        self.files[name]["complete"] = True

    def progress(self, name: str) -> str:
        f = self.files[name]
        rate = f["new"] / max(time.time() - f["t0"], 1e-3)
        left = max(f["size"] - len(f["done"]) * f["part"], 0)
        eta = f", ~{left / rate / 60:.0f} dk" if rate > 0 and left else ""
        return f"{len(f['done'])}/{f['n']} parça, %{100 * len(f['done']) / f['n']:.0f}, {rate / 1e6:.0f} MB/s{eta}"


def make_server(rx: Receiver, port: int = 0) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300

        def log_message(self, *a):  # noqa: D102 - quiet
            pass

        def _reply(self, code: int, text: str) -> None:
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if code != 200:                                       # an unread body must not be parsed as a request
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _run(self, fn) -> None:
            if not hmac.compare_digest(self.headers.get("X-Key", "").encode(), rx.key.encode()):
                return self._reply(403, "wrong key\n")
            try:
                self._reply(200, fn())
            except (ValueError, TypeError) as exc:
                self._reply(400, f"{exc}\n")
            except OSError as exc:
                self._reply(500, f"{exc}\n")

        def do_GET(self):  # noqa: N802 - missing parts, one per line
            h = self.headers
            self._run(lambda: "".join(f"{i}\n" for i in rx.init(h.get("X-Name", ""), int(h.get("X-Size", 0)),
                                                                 int(h.get("X-Mtime", 0)), int(h.get("X-Part", 0)))))

        def do_PUT(self):  # noqa: N802 - one part
            def put() -> str:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= MAX_PART:
                    raise ValueError("bad part length")
                return rx.write(self.headers.get("X-Name", ""), int(self.headers.get("X-Index", -1)), self.rfile.read(n),
                                self.headers.get("X-MD5", "")) + "\n"
            self._run(put)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def open_tunnel(port: int, work: str) -> tuple[subprocess.Popen, str]:
    """cloudflared quick tunnel: (process, https address)."""
    os.makedirs(work, exist_ok=True)
    cf, log = os.path.join(work, "cloudflared"), os.path.join(work, "cloudflared.log")
    if not os.path.exists(cf):
        subprocess.run(["curl", "-fsSL", "-o", cf + ".tmp", "https://github.com/cloudflare/cloudflared/releases/latest/"
                        "download/cloudflared-linux-amd64"], check=True)
        os.chmod(cf + ".tmp", 0o755)
        os.replace(cf + ".tmp", cf)
    with open(log, "w") as fh:
        p = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"], stdout=fh,
                             stderr=subprocess.STDOUT)
    for _ in range(60):
        with open(log) as fh:
            text = fh.read()
        m = re.search(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", text)
        if m:
            return p, m.group(0)
        if p.poll() is not None:
            break
        time.sleep(1)
    p.terminate()
    raise RuntimeError("tünel adresi alınamadı:\n" + text[-2000:])


def receive(dest: str, name: str, work: str = "/content/tunnel") -> str:
    """Notebook entry: open the tunnel, print the TRUBA command, wait until `name` is complete; returns its path."""
    rx = Receiver(dest)
    srv = make_server(rx)
    tunnel = None
    try:
        tunnel, url = open_tunnel(srv.server_address[1], work)
        print("TRUBA'da çalıştırın (tek satır):\n")
        print(f"cd ~/rka_operator_network && RKA_COLAB='{url}#{rx.key}' bash cluster/truba/send_colab.sh {name}\n")
        print("Bu hücre dosya tamamlanana kadar çalışır; durdurmayın.", flush=True)
        last = ""
        while not (name in rx.files and rx.files[name]["complete"]):
            time.sleep(2)
            if tunnel.poll() is not None:
                raise RuntimeError("tünel kapandı: hücreyi yeniden çalıştırın, aktarım kaldığı yerden sürer")
            now = rx.progress(name) if name in rx.files else "TRUBA bekleniyor…"
            if now != last:
                print("\r" + now.ljust(70), end="", flush=True)
                last = now
        time.sleep(5)                                             # the sender's last question still gets its answer
        print("\n✅", os.path.join(dest, name))
        return os.path.join(dest, name)
    finally:
        srv.shutdown()
        srv.server_close()
        if tunnel is not None:
            tunnel.terminate()


def move_big(src: str, dst: str, step: int = 2**30, say=print) -> int:
    """Move a file to a mounted Google Drive folder on a machine without room for two copies (Drive keeps the whole
    file in a local cache until it is uploaded): after each GB is copied its space in `src` is given back.  `dst` gets its
    name only when complete.  A move that stops half-way needs a new transfer."""
    size, done, t0 = os.path.getsize(src), 0, time.time()
    tmp = dst + ".part"
    with open(src, "rb") as a, open(tmp, "wb") as b:
        while done < size:
            left = min(step, size - done)
            n = left
            while n:
                buf = a.read(min(n, 16 * 2**20))
                if not buf:
                    raise OSError(f"{src} is shorter than expected")
                b.write(buf)
                n -= len(buf)
            b.flush()
            subprocess.run(["fallocate", "--punch-hole", "--offset", str(done), "--length", str(left), src], check=True)
            done += left
            say(f"\r{done / 1e9:.0f} / {size / 1e9:.0f} GB kopyalandı, {done / 1e6 / max(time.time() - t0, 1e-3):.0f} MB/s ",
                end="", flush=True)
    if os.path.getsize(tmp) != size:
        raise OSError(f"{tmp}: wrong size")
    os.replace(tmp, dst)
    os.remove(src)
    say()
    return size
