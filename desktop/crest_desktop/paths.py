"""Folders of the installed application and its small settings file."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

#: the folder that holds backend/, python/, surrogate/, frontend/ (the installation folder, or the repository)
ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"


def user_dir() -> Path:
    """Where jobs, data sets and models of this user are kept (never inside the installation folder)."""
    if os.environ.get("RKA_DATA_DIR"):
        return Path(os.environ["RKA_DATA_DIR"]).expanduser()
    if WINDOWS:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "Crest Studio"


def private_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    if not WINDOWS:
        p.chmod(0o700)
    return p


def read(name: str) -> dict[str, Any]:
    try:
        d = json.loads((user_dir() / "desktop" / name).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write(name: str, value: dict[str, Any]) -> None:
    f = private_dir(user_dir() / "desktop") / name
    tmp = f.with_name(f.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)      # server.json holds the access key
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=1)
    tmp.replace(f)


def solver() -> Path | None:
    f = ROOT / "bin" / ("rka_solve.exe" if WINDOWS else "rka_solve")
    return f if f.is_file() else None
