"""The server of this computer, inside the process of the application.

It listens on 127.0.0.1 at a free port and asks for a random access key on every request, so other users and web pages of
this computer cannot use it. Solver jobs and training runs are separate processes: they go on when the window closes and
are found again at the next start. A second start of the application finds the running one through ``server.json``."""
from __future__ import annotations

import os
import secrets
import socket
import sys
import threading
import time
import urllib.request
from typing import Any, Optional

from . import paths


class StartError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def healthy(port: int, key: str, timeout: float = 2.0) -> bool:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/health", headers={"Authorization": f"Bearer {key}"})
    try:
        # never through a proxy: it is this computer
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def address(port: int, key: str) -> str:
    return f"http://127.0.0.1:{port}/?token={key}"


def running() -> Optional[str]:
    """Address of an application that already runs for this user."""
    s = paths.read("server.json")
    if s.get("port") and s.get("key") and healthy(int(s["port"]), str(s["key"])):
        return address(int(s["port"]), str(s["key"]))
    return None


def gpu_device() -> str:
    """"cuda" if PyTorch is installed and can use a card, else "cpu"."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - no PyTorch, or its libraries do not load
        return "cpu"


def environment(port: int, key: str, device: str) -> dict[str, str]:
    data = paths.private_dir(paths.user_dir())
    env = {
        "RKA_DATA_DIR": str(data),
        "RKA_WORK_DIR": str(data / "work"),
        "RKA_MODEL_DIRS": os.environ.get("RKA_MODEL_DIRS") or str(data / "models"),
        "RKA_TUNNEL_TOKEN": key,
        "RKA_REQUIRE_TOKEN": "1",
        "RKA_DESKTOP": "1",                    # the window's bridge needs 'unsafe-eval' (backend/app/http_security.py)
        "RKA_PORT": str(port),
        "RKA_SURROGATE_DEVICE": device,
        "PYTHONPATH": os.pathsep.join(str(paths.ROOT / x) if x else str(paths.ROOT) for x in ("", "python", "surrogate")),
        "PYTHONUTF8": "1",
    }
    for d in ("work", "models", "datasets"):
        (data / d).mkdir(exist_ok=True)
    if paths.solver() and not os.environ.get("RKA_SOLVER_PATH"):
        env["RKA_SOLVER_PATH"] = str(paths.solver())
    return env


class LocalServer:
    def __init__(self) -> None:
        self.server: Any = None
        self.thread: Optional[threading.Thread] = None
        self.error: Optional[BaseException] = None

    def start(self, timeout: float = 120.0) -> str:
        port, key = free_port(), secrets.token_urlsafe(24)
        env = environment(port, key, gpu_device())
        os.environ.update(env)
        for p in reversed(env["PYTHONPATH"].split(os.pathsep)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import uvicorn
        from backend.app.settings import Settings, private_umask
        private_umask()
        settings = Settings.from_env()      # before backend.app.main: importing it takes the key out of the environment
        from backend.app.main import create_app
        # no access log: it would write the key of ?token=...
        self.server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, access_log=False,
                                                    log_config=None, timeout_graceful_shutdown=5))

        def run() -> None:
            try:
                self.server.run()
            except BaseException as exc:  # noqa: BLE001 - shown in the window
                self.error = exc

        self.thread = threading.Thread(target=run, name="server", daemon=True)
        self.thread.start()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.error or not self.thread.is_alive():
                raise StartError(f"Sunucu başlatılamadı: {self.error or 'beklenmedik biçimde kapandı'}")
            if healthy(port, key):
                paths.write("server.json", {"port": port, "key": key, "pid": os.getpid()})
                return address(port, key)
            time.sleep(0.1)
        raise StartError(f"Sunucu {timeout:.0f} saniyede yanıt vermedi")

    def stop(self) -> None:
        if self.server is None:
            return
        self.server.should_exit = True
        if self.thread:
            self.thread.join(20)
        self.server = None
        if paths.read("server.json").get("pid") == os.getpid():
            (paths.user_dir() / "desktop" / "server.json").unlink(missing_ok=True)
