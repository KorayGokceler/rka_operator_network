"""The window. ``python -m crest_desktop`` starts it; the installed shortcut does the same with pythonw."""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from . import paths
from .local import LocalServer, running
from .remote import Remote, RemoteError

TITLE = "Crest Studio"
PAGE = Path(__file__).with_name("connect.html")
log = logging.getLogger("crest_desktop")


def set_up_log() -> Path:
    f = paths.private_dir(paths.user_dir() / "logs") / "crest-studio.log"
    h = logging.handlers.RotatingFileHandler(f, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[h])
    if sys.stdout is None or sys.stderr is None:                 # pythonw has no console
        sys.stdout = sys.stderr = open(f.with_suffix(".out"), "a", encoding="utf-8", buffering=1)
    return f


class Api:
    """What the pages in the window may call (``window.pywebview.api``)."""

    def __init__(self) -> None:
        self._window: Any = None
        self._local = LocalServer()
        self._local_url: Optional[str] = None
        self._remote: Optional[Remote] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._server_page = ""                      # host:port of the server whose page the window shows
        self._state: dict[str, Any] = {"busy": False, "text": "", "error": None}

    # -- called by the pages
    def state(self) -> dict[str, Any]:
        c = paths.read("connection.json")
        return {**self._state, "where": "server" if self._remote and self._remote.alive() else "local",
                "gpu": self._remote.gpu if self._remote else "", "target": c.get("target", ""), "port": c.get("port"),
                "identity": c.get("identity", "")}

    def open_url(self, url: str) -> bool:
        """An address of the internet: in the browser of the user, not in this window."""
        if urlsplit(str(url)).scheme != "https":
            return False
        return webbrowser.open(str(url))

    def _from_server(self) -> bool:
        """Is the calling page the one of a server? Connecting, keys and files are for the page of this application."""
        try:
            url = self._window.get_current_url() or ""
        except Exception:  # noqa: BLE001 - no page yet
            return False
        return bool(self._server_page) and urlsplit(url).netloc == self._server_page

    def choose_key(self) -> str:
        import webview
        if self._from_server():
            return ""
        start = Path.home() / ".ssh"
        r = self._window.create_file_dialog(webview.FileDialog.OPEN, directory=str(start if start.is_dir() else Path.home()))
        return str(r[0]) if r else ""

    def show_connection(self) -> None:
        self._window.load_url(PAGE.as_uri())

    def use_local(self) -> None:
        if not self._from_server():
            self._run(self._open_local)

    def connect(self, target: str, port: Optional[int], identity: str) -> None:
        if not self._from_server():
            self._run(lambda: self._open_remote(target, port, identity))

    def cancel(self) -> None:
        self._stop.set()

    # -- work in the background; the page polls state()
    def _run(self, job: Any) -> None:
        with self._lock:
            if self._state["busy"]:
                return
            self._stop.clear()
            self._state = {"busy": True, "text": "", "error": None}

        def work() -> None:
            error = None
            try:
                job()
            except RemoteError as exc:
                error = str(exc)
            except Exception as exc:  # noqa: BLE001 - shown in the window
                log.exception("connection")
                error = f"{exc}"
            self._state = {"busy": False, "text": "", "error": error}

        threading.Thread(target=work, name="connect", daemon=True).start()

    def _say(self, text: str) -> None:
        log.info("%s", text)
        self._state = {**self._state, "text": text}

    def _open_local(self) -> None:
        self._say("Uygulama açılıyor")
        if self._local_url is None:
            self._local_url = running() or self._local.start()
        if self._remote:
            self._remote.close()
            self._remote = None
        self._show(self._local_url)

    def _show(self, url: str) -> None:
        self._server_page = urlsplit(url).netloc
        self._window.load_url(url)

    def _open_remote(self, target: str, port: Optional[int], identity: str) -> None:
        r = Remote(str(target), int(port) if port else None, str(identity or ""))
        try:
            url = r.connect(self._say, self._stop)
        except BaseException:
            r.close()
            raise
        if self._remote:
            self._remote.close()
        self._remote = r
        paths.write("connection.json", {"target": r.target, "port": r.port, "identity": r.identity})
        self._show(url)

    def _close(self) -> None:
        self._stop.set()
        if self._remote:
            self._remote.close()
        self._local.stop()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="crest-studio")
    ap.add_argument("--browser", action="store_true", help="use the web browser instead of a window")
    ap.add_argument("--self-test", metavar="FILE", help="open the window, write the title and texts of the page and whether "
                    "the page reaches the application to FILE, close")
    a = ap.parse_args(argv)
    log_file = set_up_log()
    api = Api()
    if a.browser:
        url = running() or api._local.start()
        print(f"Crest Studio: {url}")
        webbrowser.open(url)
        try:
            while api._local.thread and api._local.thread.is_alive():
                api._local.thread.join(1)
        except KeyboardInterrupt:
            api._local.stop()
        return 0
    try:
        import webview
    except ImportError:
        print("pywebview yok: pip install pywebview, ya da --browser ile açın", file=sys.stderr)
        return 2
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    api._window = webview.create_window(TITLE, PAGE.as_uri() + "#start", js_api=api, width=1440, height=900,
                                        min_size=(1024, 680), text_select=True)
    api._window.events.closed += api._close
    code = {"v": 0}

    def started() -> None:
        api._run(api._open_local)
        if a.self_test:
            code["v"] = _self_test(api, Path(a.self_test))
            api._window.destroy()

    # the storage folder keeps the language and theme between starts
    webview.start(started, private_mode=False, storage_path=str(paths.private_dir(paths.user_dir() / "desktop" / "web")))
    log.info("closed; log: %s", log_file)
    return code["v"]


def _self_test(api: Api, out: Path) -> int:
    """Used by the build: the page of the server must appear in the window."""
    import json
    import time
    text: Any = None
    for _ in range(240):
        time.sleep(0.5)
        try:
            text = api._window.evaluate_js("document.querySelector('.app-nav, nav') ? document.title + ' | ' + document.body.innerText.slice(0, 400) : null")
        except Exception:  # noqa: BLE001 - the page is changing
            continue
        if text or api._state["error"]:
            break
    time.sleep(2)
    # the page of the server can call the application: pywebview answers with eval, which its headers must allow
    bridge = None
    try:
        api._window.evaluate_js("window.__bridge=null;window.pywebview.api.state().then(s=>{window.__bridge=s.where})")
        for _ in range(40):
            time.sleep(0.25)
            bridge = api._window.evaluate_js("window.__bridge")
            if bridge:
                break
    except Exception:  # noqa: BLE001 - reported as "no bridge"
        log.exception("self test: window.pywebview.api")
    out.write_text(json.dumps({"page": text, "error": api._state["error"], "bridge": bridge}, ensure_ascii=False),
                   encoding="utf-8")
    hold = os.environ.get("CREST_SELF_TEST_HOLD")                # time for a screenshot
    time.sleep(float(hold) if hold else 0)
    return 0 if text and bridge else 1
