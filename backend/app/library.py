"""Where the application takes data sets from: folders the user adds, and files picked in Google Drive.

A *source* is a folder on this computer: any local or network folder the user added, or the application's own data set
folder that Drive downloads go to. The sources extend ``settings.dataset_dirs`` / ``model_dirs``, so everything that
reads data sets (catalogue, training, design pages) sees them without knowing about this module. They are kept in
``<data_dir>/library.json``.

Files are always read from the disk of this computer. A Drive file is downloaded first and never streamed: training
reads random parts of files of many gigabytes, and a dropped connection must not end a training of a day.
"""
from __future__ import annotations

import json
import logging
import os
import string
import threading
from pathlib import Path
from typing import Any

from .catalog import get_catalog
from .storage import write_json_atomic

log = logging.getLogger("rka.library")

MAX_ENTRIES = 2000          # of one folder in the folder browser


class LibraryError(Exception):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


class Library:
    def __init__(self, settings: Any):
        self.settings = settings
        self.file = Path(settings.data_dir) / "library.json"
        self.lock = threading.Lock()
        self.fixed = [Path(p) for p in settings.dataset_dirs]           # given by the installation, not removable
        self.fixed_models = [Path(p) for p in settings.model_dirs]
        self.folders: list[str] = []
        try:
            self.folders = [str(x) for x in json.loads(self.file.read_text(encoding="utf-8")).get("folders", [])]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            log.warning("kütüphane okunamadı (%s): %s", self.file, exc)
        self._apply()

    @property
    def own_folder(self) -> Path:
        """Downloads and data sets made here."""
        return Path(self.settings.data_dir) / "datasets"

    def _apply(self) -> None:
        def join(first: list[Path], more: list[Path]) -> list[Path]:
            out: list[Path] = []
            for p in [*first, *more]:
                if p not in out:
                    out.append(p)
            return out
        added = [Path(f) for f in self.folders]
        self.settings.dataset_dirs = join(self.fixed, [self.own_folder, *added])
        # the first model folder is where new trainings go; it stays first
        self.settings.model_dirs = join(self.fixed_models or [Path(self.settings.data_dir) / "models"], added)

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.file, {"version": 1, "folders": self.folders})

    def rescan(self) -> None:
        get_catalog(self.settings).refresh()

    def view(self) -> dict[str, Any]:
        files = get_catalog(self.settings).files
        def row(p: Path, removable: bool) -> dict[str, Any]:
            mine = [f for f in files if f["root"] == str(p)]
            return {"path": str(p), "exists": p.is_dir(), "removable": removable, "own": p == self.own_folder,
                    "n_files": len(mine), "size_bytes": sum(f["size_bytes"] for f in mine)}
        added = {Path(f) for f in self.folders}
        return {"folders": [row(p, p in added and p not in self.fixed) for p in self.settings.dataset_dirs]}

    def add(self, path: str) -> None:
        p = Path(path.strip().strip('"')).expanduser()
        if not p.is_absolute():
            raise LibraryError("Klasörün tam yolunu girin")
        if p.is_file():
            p = p.parent
        if not p.is_dir():
            raise LibraryError(f"Klasör bulunamadı: {p}", 404)
        if not os.access(p, os.R_OK):
            raise LibraryError(f"Bu klasörü okuma izni yok: {p}", 403)
        p = p.resolve()
        if p == Path(p.anchor):
            raise LibraryError("Diskin tamamı yerine veri setinin bulunduğu klasörü seçin")
        with self.lock:
            if any(p == Path(q).resolve() for q in self.settings.dataset_dirs if Path(q).is_dir()):
                raise LibraryError("Bu klasör zaten ekli", 409)
            self.folders.append(str(p))
            self._save()
            self._apply()
        self.rescan()

    def remove(self, path: str) -> None:
        """Takes the folder out of the list. Nothing on the disk is deleted."""
        with self.lock:
            if path not in self.folders:
                raise LibraryError("Bu klasör listede yok ya da kurulumun parçası", 404)
            self.folders.remove(path)
            self._save()
            self._apply()
        self.rescan()

    # -- folder browser: a web page cannot open the system's own folder dialog
    @staticmethod
    def browse(path: str | None) -> dict[str, Any]:
        """Sub-folders and .h5 files of a folder (names and sizes only)."""
        home = Path.home()
        p = Path(path).expanduser() if path else home
        if not p.is_absolute() or not p.is_dir():
            raise LibraryError(f"Klasör bulunamadı: {p}", 404)
        p = p.resolve()
        folders, files = [], []
        try:
            with os.scandir(p) as it:
                for e in it:
                    if e.name.startswith((".", "$")):
                        continue
                    try:
                        if e.is_dir():
                            folders.append(e.name)
                        elif e.name.lower().endswith((".h5", ".hdf5")):
                            files.append({"name": e.name, "size_bytes": e.stat().st_size})
                    except OSError:
                        continue
        except PermissionError as exc:
            raise LibraryError(f"Bu klasörü okuma izni yok: {p}", 403) from exc
        places = [str(home)]
        if os.name == "nt":
            places += [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
        else:
            places += [str(m) for base in ("/media", "/mnt", "/run/media", "/Volumes") if Path(base).is_dir()
                       for m in sorted(Path(base).iterdir()) if m.is_dir()][:20]
        return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "places": places,
                "folders": sorted(folders, key=str.casefold)[:MAX_ENTRIES], "files": sorted(files, key=lambda f: f["name"].casefold())[:MAX_ENTRIES]}


_LIBS: dict[int, Library] = {}
_LLOCK = threading.Lock()


def get_library(settings: Any) -> Library:
    with _LLOCK:
        lib = _LIBS.get(id(settings))
        if lib is None or lib.settings is not settings:
            lib = _LIBS[id(settings)] = Library(settings)
        return lib
