"""What ``rka up`` (on the computer) and ``rka-entry`` (in the container) share: key, folders, settings, health."""
from __future__ import annotations

import json
import os
import secrets
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Optional

KEY_FILE = "access_key"
KEY_VAR = "RKA_TUNNEL_TOKEN"


def load_or_create_key(data: Path) -> tuple[str, bool]:
    """(access key stored in the data folder, True when it was created now)."""
    f = data / KEY_FILE
    try:
        key = f.read_text(encoding="utf-8").strip()
        if key:
            return key, False
    except FileNotFoundError:
        pass
    key = secrets.token_urlsafe(24)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(key + "\n")
    return key, True


def server_env(env: Mapping[str, str], *, data: Path, work: Path, host: str, port: int, key: str,
               code: Path, cpus: int, cpus_total: int) -> dict[str, str]:
    """Environment of the backend; anything the user has already set wins, except address, port and key."""
    out = dict(env)
    defaults = {
        "RKA_DATA_DIR": str(data),
        "RKA_DATASET_DIRS": str(data / "datasets"),
        "RKA_MODEL_DIRS": str(data / "models"),
        "RKA_EXPORT_DIR": str(data / "exports"),
        "RKA_TRAIN_STAGE_DIR": str(work / "shards_local"),
        "RKA_TRAIN_CACHE": str(work / "train_cache"),
        "MPLCONFIGDIR": str(work / "matplotlib"),
        "RKA_REQUIRE_TOKEN": "1",            # other users of this computer reach 127.0.0.1 too
    }
    if cpus < cpus_total:                    # the backend counts the cores of the machine, not our share of them
        defaults["RKA_THREADS"] = str(cpus)
        defaults["RKA_TRAIN_THREADS"] = str(max(1, cpus - 1))
    for k, v in defaults.items():
        if not out.get(k):
            out[k] = v
    out.update({"RKA_HOST": host, "RKA_PORT": str(port), KEY_VAR: key})
    paths = [str(code), str(code / "python"), str(code / "surrogate")]
    out["PYTHONPATH"] = os.pathsep.join(paths)
    return out


def make_folders(data: Path, work: Path) -> None:
    for d in (data / "datasets", data / "models", data / "exports", work):
        d.mkdir(parents=True, exist_ok=True)


def get_json(url: str, key: str = "", timeout: float = 5.0) -> Any:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    # never through a proxy: the address is always this computer
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def health(port: int, key: str = "", timeout: float = 5.0) -> tuple[Optional[dict[str, Any]], str]:
    """(answer of /api/health, "") or (None, why): "refused" (nobody listens), "key", "other" (not our server)."""
    try:
        d = get_json(f"http://127.0.0.1:{port}/api/health", key, timeout)
    except urllib.error.HTTPError as exc:
        return None, "key" if exc.code in (401, 403) else "other"
    except (urllib.error.URLError, OSError) as exc:
        return None, "refused" if "refused" in str(exc).lower() or "10061" in str(exc) else "other"
    except ValueError:
        return None, "other"
    return (d, "") if isinstance(d, dict) and d.get("status") == "ok" and "solver" in d else (None, "other")


def address(port: int, key: str) -> str:
    return f"http://127.0.0.1:{port}/?token={key}"
