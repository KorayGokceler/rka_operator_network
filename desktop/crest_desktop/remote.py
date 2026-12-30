"""The same application on a GPU server, reached through SSH.

``Remote.connect`` copies this installation to the server, installs its Python packages there, starts it and opens a
tunnel. The server listens on its own 127.0.0.1 only; nothing is opened to the internet. It keeps running when the
window closes, so a training run goes on. Uses the ``ssh`` program of the system and the user's own keys: the first
connection records the server's host key (``accept-new``), a changed one is refused. What the server answers is data
only; the access key it returns is checked before it is used."""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import paths
from .local import address, free_port, healthy

PORT, DRIVE_PORT = 8765, 8766                     # on the server
NEED_GB = 12                                      # PyTorch with CUDA and the other packages
SCRIPT = Path(__file__).with_name("remote.sh")
PARTS = ("backend", "python", "surrogate", "frontend/dist", "linux")
SKIP = {"__pycache__", "tests", "data", ".pytest_cache", "node_modules"}
KEY = re.compile(r"[A-Za-z0-9_-]{24,200}")             # what remote.sh makes
TARGET = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9.:_-]*")
#: messages of ssh -> what to do
HINTS = (("Permission denied", "Sunucu anahtarı kabul etmedi. Kullanıcı adını ve anahtar dosyasını denetleyin."),
         ("Could not resolve", "Sunucu adı bulunamadı."), ("Connection refused", "Sunucu bu kapıda bağlantı kabul etmiyor."),
         ("timed out", "Sunucuya ulaşılamadı (zaman aşımı)."), ("Host key verification failed", "Sunucunun kimliği daha önce kaydedilenden farklı. Aynı adreste yeni bir makine kiraladıysanız eski kaydı ssh-keygen -R ile silin."),
         ("UNPROTECTED PRIVATE KEY", "Anahtar dosyasını başka kullanıcılar okuyabiliyor; dosya izinlerini daraltın."),
         ("Too many authentication", "Çok fazla anahtar denendi; anahtar dosyasını seçin."))


class RemoteError(RuntimeError):
    pass


def files(root: Path) -> list[tuple[Path, str]]:
    out = []
    for part in PARTS:
        top = root / part
        for d, dirs, names in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x not in SKIP and not x.endswith(".egg-info"))
            out += [(Path(d) / n, (Path(d) / n).relative_to(root).as_posix()) for n in sorted(names) if not n.endswith((".pyc", ".gz"))]
    return out


def bundle(root: Path) -> tuple[str, bytes]:
    """(id, tar.gz) of the application files; the id is the hash of their contents."""
    items = files(root)
    if not any(n.startswith("backend/") for _, n in items) or not any(n == "linux/rka_solve" for _, n in items):
        raise RemoteError("Kurulumda sunucuya gönderilecek dosyalar eksik; uygulamayı yeniden kurun.")
    h, buf = hashlib.sha256(), io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for f, name in items:
            data = f.read_bytes()
            h.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o700 if name == "linux/rka_solve" else 0o600
            tar.addfile(info, io.BytesIO(data))
    return h.hexdigest()[:16], buf.getvalue()


class Remote:
    def __init__(self, target: str, port: Optional[int] = None, identity: str = "", root: Path = paths.ROOT):
        target = target.strip()
        m = re.fullmatch(r"ssh\s+(.*)", target)               # a pasted "ssh root@1.2.3.4 -p 22022 -i key" of a provider
        if m:
            target, port, identity = _pasted(m.group(1), port, identity)
        if not TARGET.fullmatch(target):
            raise RemoteError("Sunucu adresi kullanıcı@adres biçiminde olmalı, örneğin root@203.0.113.7")
        if port is not None and not 1 <= int(port) <= 65535:
            raise RemoteError("Kapı numarası 1 ile 65535 arasında olmalı")
        if identity and not Path(identity).expanduser().is_file():
            raise RemoteError(f"Anahtar dosyası bulunamadı: {identity}")
        self.target, self.port, self.identity, self.root = target, port, identity, root
        self.tunnel: Optional[subprocess.Popen[bytes]] = None
        self.gpu = ""

    def _ssh(self, *options: str) -> list[str]:
        exe = shutil.which("ssh")
        if not exe:
            raise RemoteError("Bu bilgisayarda ssh programı yok. Windows Ayarlar, İsteğe bağlı özellikler bölümünden OpenSSH İstemcisi’ni ekleyin.")
        # no agent or display forwarding, whatever the user's ssh configuration says: the server is often a rented one
        cmd = [exe, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
               "-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "PermitLocalCommand=no",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", *options]
        if self.port:
            cmd += ["-p", str(self.port)]
        if self.identity:
            cmd += ["-i", str(Path(self.identity).expanduser()), "-o", "IdentitiesOnly=yes"]
        return [*cmd, "--", self.target]

    @staticmethod
    def _quiet() -> dict[str, Any]:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if paths.WINDOWS else {}

    def step(self, name: str, *args: str, data: Optional[bytes] = None, timeout: float = 60) -> dict[str, str]:
        script = SCRIPT.read_bytes().replace(b"\r\n", b"\n")
        if data is None:
            cmd, stdin = [*self._ssh(), "bash", "-s", "--", name, *args], script
        else:
            # standard input is the archive: the script travels in the command line
            cmd, stdin = [*self._ssh(), "bash", "-c", _quote(script.decode()), "crest", name, *args], data
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, **self._quiet())
        except subprocess.TimeoutExpired as exc:
            raise RemoteError(f"Sunucu {timeout:.0f} saniyede yanıt vermedi") from exc
        out = dict(x.split("=", 1) for x in r.stdout.decode(errors="replace").splitlines() if re.match(r"[a-z_]+=", x))
        if r.returncode:
            err = r.stderr.decode(errors="replace")
            hint = next((text for key, text in HINTS if key in err), None)
            raise RemoteError(hint or " ".join(x for x in (out.get("error"), out.get("detail")) if x) or err.strip()[-300:] or "Sunucuda beklenmedik hata")
        return out

    def connect(self, say: Callable[[str], None], stop: Optional[threading.Event] = None) -> str:
        """Address of the application on the server (through the tunnel)."""
        def check() -> None:
            if stop and stop.is_set():
                raise RemoteError("Bağlantı iptal edildi")
        say("Sunucuya bağlanılıyor")
        app, archive = bundle(self.root)
        info = self.step("probe", app)
        self.gpu = info.get("gpu", "")
        check()
        free = info.get("free_gb") or "0"
        if info.get("env") != "ready" and (int(free) if free.isdigit() else 0) < NEED_GB:
            raise RemoteError(f"Sunucuda yer az: {info.get('free_gb')} GB boş, kurulum için en az {NEED_GB} GB gerekli")
        if info.get("app") != "ready":
            say(f"Uygulama gönderiliyor ({len(archive) / 1e6:.0f} MB)")
            self.step("receive", app, data=archive, timeout=1800)
        check()
        if info.get("env") != "ready":
            say("Sunucu hazırlanıyor. İlk seferde birkaç dakika sürebilir")
            self.step("setup", app, timeout=3600)
        check()
        say("Uygulama başlatılıyor")
        key = self.step("start", app, str(PORT), str(DRIVE_PORT), timeout=200).get("key", "")
        if not KEY.fullmatch(key):
            raise RemoteError("Sunucudan beklenmeyen bir yanıt geldi (erişim anahtarı okunamadı)")
        lp = self._open_tunnel()
        end = time.monotonic() + 90
        while time.monotonic() < end:
            check()
            if healthy(lp, key):
                return address(lp, key)
            if self.tunnel and self.tunnel.poll() is not None:
                raise RemoteError("Sunucuyla bağlantı kesildi")
            time.sleep(0.3)
        raise RemoteError("Sunucudaki uygulama yanıt vermiyor: " + (self._log() or "günlük boş"))

    def _log(self) -> str:
        try:
            r = subprocess.run([*self._ssh(), "bash", "-s", "--", "log"], input=SCRIPT.read_bytes(), capture_output=True, timeout=30, **self._quiet())
            return r.stdout.decode(errors="replace").strip().splitlines()[-1][:300]
        except (OSError, subprocess.SubprocessError, IndexError):
            return ""

    def _open_tunnel(self) -> int:
        self.close()
        lp = free_port()
        # Google's sign-in answers to a port of this computer; the server waits for it at the same number
        opts = ["-N", "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{lp}:127.0.0.1:{PORT}",
                "-L", f"127.0.0.1:{DRIVE_PORT}:127.0.0.1:{DRIVE_PORT}"]
        self.tunnel = subprocess.Popen(self._ssh(*opts), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, **self._quiet())
        return lp

    def alive(self) -> bool:
        return self.tunnel is not None and self.tunnel.poll() is None

    def close(self) -> None:
        if self.tunnel and self.tunnel.poll() is None:
            self.tunnel.terminate()
            self.tunnel.wait(10)
        self.tunnel = None


def _quote(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def _pasted(text: str, port: Optional[int], identity: str) -> tuple[str, Optional[int], str]:
    words, target = text.split(), ""
    i = 0
    while i < len(words):
        w = words[i]
        if w == "-p" and i + 1 < len(words) and words[i + 1].isdigit():
            port, i = int(words[i + 1]), i + 1
        elif w == "-i" and i + 1 < len(words):
            identity, i = identity or words[i + 1], i + 1
        elif not w.startswith("-") and not target:
            target = w
        i += 1
    return target, port, identity
