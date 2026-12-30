"""Google Drive: the user picks files in Google's own window and the application downloads them.

The flow is Google's one for desktop applications ("Google Picker for desktop apps"): the browser opens Google's page
with the single scope ``drive.file`` and ``trigger_onepick``; the user signs in and picks files there; Google sends the
browser back to a port on this computer with a code and the ids of the picked files. The application can read only those
files, never the rest of the Drive. PKCE protects the code. Nothing of the sign-in is stored: the tokens live in memory
until the download ends.

The installation needs an OAuth client of type "desktop app" (docs/KURULUM.md): RKA_GOOGLE_CLIENT (path of the JSON file
Google gives) or ``<data_dir>/google_client.json``.

Downloads continue after an interruption (``<name>.part`` + HTTP ranges) and are compared with Drive's MD5 checksum.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from .h5safe import UnsafeFile, check_untrusted_h5
from .library import Library, LibraryError
from .storage import write_json_atomic

log = logging.getLogger("rka.drive")

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
FILES_URL = "https://www.googleapis.com/drive/v3/files"
SCOPE = "https://www.googleapis.com/auth/drive.file"
SIGN_IN_S = 600.0            # the page in the browser may stay open this long
CHUNK = 4 << 20
RETRIES = 8


class DriveError(LibraryError):
    pass


def client_file(settings: Any) -> Path:
    env = os.environ.get("RKA_GOOGLE_CLIENT")
    return Path(env).expanduser() if env else Path(settings.data_dir) / "google_client.json"


def parse_client(text: str) -> dict[str, str]:
    try:
        d = json.loads(text)
        c = d.get("installed") or {}
        cid, secret = c.get("client_id"), c.get("client_secret", "")
    except (ValueError, AttributeError) as exc:
        raise DriveError("Bu dosya bir Google istemci dosyası değil") from exc
    if not cid:
        raise DriveError('İstemci dosyası "Masaüstü uygulaması" türünde olmalı' if d.get("web")
                         else "Bu dosya bir Google istemci dosyası değil")
    return {"client_id": str(cid), "client_secret": str(secret)}


def safe_name(name: str) -> str:
    """A file name that is valid on every system and cannot leave the download folder."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:180]
    if re.match(r"(?i)(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(\.|$)", s):      # a device, not a file, on Windows
        s = f"_{s}"
    return s or "drive.h5"


class _Session:
    """One sign-in: tokens of the picked files, in memory only."""

    def __init__(self, client: dict[str, str], opener: Callable[..., Any]):
        self.client, self.open = client, opener
        self.verifier = secrets.token_urlsafe(64)
        self.state = secrets.token_urlsafe(24)
        self.redirect = ""
        self.access = self.refresh = ""
        self.expires = 0.0

    def auth_url(self) -> str:
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self.verifier.encode()).digest()).rstrip(b"=").decode()
        return AUTH_URL + "?" + urllib.parse.urlencode({
            "client_id": self.client["client_id"], "redirect_uri": self.redirect, "response_type": "code", "scope": SCOPE,
            "code_challenge": challenge, "code_challenge_method": "S256", "state": self.state, "access_type": "offline",
            "prompt": "consent", "trigger_onepick": "true"})

    def _token(self, **kw: str) -> None:
        body = urllib.parse.urlencode({**self.client, **kw}).encode()
        try:
            with self.open(urllib.request.Request(TOKEN_URL, data=body), timeout=60) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raise DriveError(f"Google girişi reddetti (HTTP {exc.code}); yeniden bağlanın") from exc
        self.access, self.expires = d["access_token"], time.monotonic() + float(d.get("expires_in", 3600)) - 120
        self.refresh = d.get("refresh_token", self.refresh)

    def exchange(self, code: str) -> None:
        self._token(code=code, code_verifier=self.verifier, grant_type="authorization_code", redirect_uri=self.redirect)

    def get(self, url: str, headers: Optional[dict[str, str]] = None) -> Any:
        if time.monotonic() > self.expires and self.refresh:
            self._token(refresh_token=self.refresh, grant_type="refresh_token")
        return self.open(urllib.request.Request(url, headers={"Authorization": f"Bearer {self.access}", **(headers or {})}), timeout=60)


class DriveDownloads:
    def __init__(self, library: Library):
        self.library = library
        self.folder = library.own_folder / "drive"
        self.lock = threading.Lock()
        self.open: Callable[..., Any] = urllib.request.urlopen          # replaced in the tests
        self.server: Optional[HTTPServer] = None
        self.sign_in: Optional[str] = None                              # None | waiting | done | failed
        self.sign_in_error: Optional[str] = None
        self.items: list[dict[str, Any]] = []
        self.stop = threading.Event()
        self.retry_wait = 2.0

    # -- set-up
    def configured(self) -> bool:
        return client_file(self.library.settings).is_file()

    def _client(self) -> dict[str, str]:
        f = client_file(self.library.settings)
        if not f.is_file():
            raise DriveError("Google Drive bağlantısı bu kurulumda henüz açılmadı", 409)
        return parse_client(f.read_text(encoding="utf-8-sig"))

    def set_client(self, text: str) -> None:
        parse_client(text)
        f = client_file(self.library.settings)
        f.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(f, json.loads(text))
        if os.name != "nt":
            f.chmod(0o600)

    def view(self) -> dict[str, Any]:
        with self.lock:
            return {"configured": self.configured(), "sign_in": self.sign_in, "error": self.sign_in_error,
                    "folder": str(self.folder), "downloads": [dict(x) for x in self.items]}

    # -- sign-in and picking
    def connect(self) -> str:
        """Opens a port for Google's answer and returns the address the user's browser must open."""
        s = _Session(self._client(), self.open)
        self._close_server()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10          # seconds: a connection that sends nothing must not hold up Google's answer

            def do_GET(self) -> None:  # noqa: N802
                q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
                if not ("code" in q or "error" in q):                  # favicon and the like
                    self.send_error(404)
                    return
                if not secrets.compare_digest(q.get("state", "").encode(), s.state.encode()):   # not our request
                    self.send_error(400)
                    return
                error = None
                try:
                    if "error" in q:
                        raise DriveError("Google girişi iptal edildi" if q["error"] == "access_denied" else f"Google hatası: {q['error']}")
                    ids = [x for x in re.split(r"[,\s]+", q.get("picked_file_ids", "")) if re.fullmatch(r"[\w-]{5,200}", x)]
                    if not ids:
                        raise DriveError("Dosya seçilmedi")
                    s.exchange(q["code"])
                    outer._start(s, ids)
                except LibraryError as exc:
                    error = str(exc)
                except Exception as exc:  # noqa: BLE001 - shown to the user
                    log.exception("Drive girişi")
                    error = f"Google’a ulaşılamadı: {exc}"
                with outer.lock:
                    outer.sign_in, outer.sign_in_error = ("failed", error) if error else ("done", None)
                text = error or "Dosyalar indiriliyor. Bu sekmeyi kapatıp uygulamaya dönebilirsiniz."
                body = f'<!doctype html><meta charset="utf-8"><title>Crest Studio</title><p style="font:16px system-ui;margin:4em auto;max-width:32em">{html.escape(text)}</p>'.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                outer.answered.set()

            def log_message(self, *a: Any) -> None:                    # the address holds the code: never in a log
                pass

        self.answered = answered = threading.Event()
        # RKA_DRIVE_PORT: a fixed port when the application runs on a server behind an SSH tunnel (desktop/)
        srv = self.server = HTTPServer(("127.0.0.1", int(os.environ.get("RKA_DRIVE_PORT") or 0)), Handler)
        s.redirect = f"http://127.0.0.1:{srv.server_address[1]}"
        with self.lock:
            self.sign_in, self.sign_in_error = "waiting", None

        def serve() -> None:
            srv.timeout = 0.5
            end = time.monotonic() + SIGN_IN_S
            while time.monotonic() < end and not answered.is_set() and self.server is srv:
                srv.handle_request()
            srv.server_close()
            with self.lock:
                if self.server is srv:
                    self.server = None
                    if self.sign_in == "waiting":
                        self.sign_in, self.sign_in_error = "failed", "Google girişi zamanında tamamlanmadı"

        threading.Thread(target=serve, name="drive-sign-in", daemon=True).start()
        return s.auth_url()

    def _close_server(self) -> None:
        with self.lock:
            self.server = None

    # -- downloads
    def _start(self, s: _Session, ids: list[str]) -> None:
        self.stop.clear()
        items = []
        for i in ids:
            with s.get(f"{FILES_URL}/{i}?fields=id,name,size,md5Checksum,mimeType&supportsAllDrives=true") as r:
                m = json.loads(r.read())
            it = {"id": i, "name": safe_name(m.get("name", i)), "size_bytes": int(m.get("size", 0)), "md5": m.get("md5Checksum"),
                  "done_bytes": 0, "state": "queued", "error": None, "path": None, "bytes_per_s": None}
            if not it["name"].lower().endswith((".h5", ".hdf5")):
                it.update(state="failed", error="Yalnızca .h5 uzantılı veri seti dosyaları indirilebilir")
            items.append(it)
        with self.lock:
            busy = {x["id"] for x in self.items if x["state"] in ("queued", "running")}
            new = [x for x in items if x["id"] not in busy]
            self.items = [x for x in self.items if x["id"] not in {n["id"] for n in new}] + new
        threading.Thread(target=self._download_all, args=(s, new), name="drive-download", daemon=True).start()

    def _download_all(self, s: _Session, items: list[dict[str, Any]]) -> None:
        for it in items:
            if it["state"] != "queued":
                continue
            try:
                self._download(s, it)
                it.update(state="done")
            except Exception as exc:  # noqa: BLE001 - one file must not end the others
                stopped = self.stop.is_set()
                if not stopped and not isinstance(exc, LibraryError):
                    log.exception("Drive indirmesi")
                it.update(state="stopped" if stopped else "failed",
                          error=None if stopped else str(exc) if isinstance(exc, LibraryError) else f"İndirme durdu: {exc}")
        self.library.rescan()

    def _download(self, s: _Session, it: dict[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        dest = self.folder / it["name"]
        md5 = it["md5"]
        if dest.exists():
            if dest.stat().st_size == it["size_bytes"] and md5 and self._md5(dest, it) == md5:
                it.update(path=str(dest), done_bytes=it["size_bytes"])         # downloaded before
                return
            dest = dest.with_name(f"{dest.stem}-{it['id'][:6]}{dest.suffix}")   # another file of the same name
        part = self.folder / f".{it['id']}.part"
        have = part.stat().st_size if part.exists() else 0
        if have > it["size_bytes"]:
            part.unlink()
            have = 0
        free = shutil.disk_usage(self.folder).free
        if it["size_bytes"] - have > free - (1 << 30):
            raise DriveError(f"Diskte yer yok: {(it['size_bytes'] - have) / 1e9:.1f} GB gerekli, {free / 1e9:.1f} GB boş")
        it.update(state="running", done_bytes=have)
        digest = hashlib.md5(usedforsecurity=False)
        if have:                                               # the part that is already here counts for the checksum too
            with part.open("rb") as f:
                while b := f.read(CHUNK):
                    digest.update(b)
        fails, t0, n0 = 0, time.monotonic(), have
        while have < it["size_bytes"]:
            try:
                with s.get(f"{FILES_URL}/{it['id']}?alt=media&supportsAllDrives=true", {"Range": f"bytes={have}-"}) as r, part.open("ab") as f:
                    if have and getattr(r, "status", 206) != 206:
                        raise DriveError("Google indirmeyi kaldığı yerden sürdürmedi")
                    while b := r.read(CHUNK):
                        if self.stop.is_set():
                            raise DriveError("durduruldu")
                        f.write(b)
                        digest.update(b)
                        have += len(b)
                        fails = 0
                        it.update(done_bytes=have, bytes_per_s=(have - n0) / max(1e-3, time.monotonic() - t0))
            except LibraryError:
                raise
            except (OSError, urllib.error.URLError) as exc:    # includes HTTPError and dropped connections
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (403, 404):
                    raise DriveError("Google bu dosyayı vermiyor (izin ya da günlük indirme sınırı)") from exc
                fails += 1
                if fails > RETRIES:
                    raise
                if self.stop.wait(min(60.0, self.retry_wait * 2 ** fails)):
                    raise DriveError("durduruldu") from exc
                have = part.stat().st_size if part.exists() else 0
        if md5 and digest.hexdigest() != md5:
            part.unlink(missing_ok=True)
            raise DriveError("İndirilen dosya Drive’dakiyle aynı değil; yeniden indirin")
        try:
            check_untrusted_h5(part)
        except UnsafeFile as exc:
            part.unlink(missing_ok=True)
            raise DriveError(str(exc).replace(part.name, dest.name)) from exc
        except OSError as exc:
            part.unlink(missing_ok=True)
            raise DriveError("İndirilen dosya bir HDF5 veri dosyası değil") from exc
        part.replace(dest)
        it["path"] = str(dest)

    def _md5(self, p: Path, it: dict[str, Any]) -> str:
        it["state"] = "running"
        h = hashlib.md5(usedforsecurity=False)
        with p.open("rb") as f:
            while b := f.read(CHUNK):
                if self.stop.is_set():
                    raise DriveError("durduruldu")
                h.update(b)
        return h.hexdigest()

    def cancel(self) -> None:
        self._close_server()
        self.stop.set()
        with self.lock:
            if self.sign_in == "waiting":
                self.sign_in = None


_DRIVE: dict[int, DriveDownloads] = {}
_DLOCK = threading.Lock()


def get_drive(library: Library) -> DriveDownloads:
    with _DLOCK:
        d = _DRIVE.get(id(library))
        if d is None or d.library is not library:
            d = _DRIVE[id(library)] = DriveDownloads(library)
        return d
