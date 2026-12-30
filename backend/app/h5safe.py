"""HDF5 files that come from outside (data sets, downloads, results of a remote target) are data only.

HDF5 lets a file point at other files: external links, datasets whose values are stored in another file and virtual
datasets. Reading such a file would read files of this computer that its author chose. This application never writes
any of them, so a file that has one is refused before it is read.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import h5py

MAX_CHECKED = 20000
_checked: set[tuple[str, int, int]] = set()        # (path, size, time of change) of files found clean
_lock = threading.Lock()


class UnsafeFile(OSError):
    """An OSError: callers treat the file as one that cannot be read."""


def _refuse(path: str, why: str) -> UnsafeFile:
    return UnsafeFile(f"veri dosyası reddedildi ({Path(path).name}): {why}")


def check_untrusted_h5(path: str | os.PathLike[str]) -> None:
    """Raises UnsafeFile when the file refers to other files (OSError when it cannot be opened at all)."""
    path = os.path.abspath(path)
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    with _lock:
        if key in _checked:
            return
    with h5py.File(path, "r") as f:
        todo, seen = [f["/"]], set()
        while todo:
            group = todo.pop()
            for name in group:
                link = group.get(name, getlink=True)       # the link itself: nothing is followed
                if isinstance(link, h5py.SoftLink):        # a path in this file; what it passes is checked as well
                    continue
                if not isinstance(link, h5py.HardLink):
                    raise _refuse(path, "başka bir dosyaya bağlantı içeriyor")
                obj = group[name]
                if obj.id in seen:
                    continue
                seen.add(obj.id)
                if isinstance(obj, h5py.Group):
                    todo.append(obj)
                elif isinstance(obj, h5py.Dataset) and (obj.external or obj.is_virtual):
                    raise _refuse(path, "değerleri başka bir dosyada tutulan veri içeriyor")
    with _lock:
        if len(_checked) >= MAX_CHECKED:
            _checked.clear()
        _checked.add(key)
