"""JSON-file persistence under the data directory.

    data/geometries/<id>/{mesh.msh | original.<ext>, mesh_cache.npz, meta.json}
    data/jobs/<id>/{job.json, events.jsonl, result.h5, solver.log, meta.json}
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
from pathlib import Path
from typing import Any, Optional


def jsonable(o: Any) -> Any:
    """Recursively convert numpy types into JSON-serialisable Python types."""
    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.flush()
    os.replace(tmp, path)


def read_json(path: Path) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


class Store:
    """In-memory index of geometries and jobs, mirrored to JSON files."""

    def __init__(self, data_dir: Path):
        self.root = Path(data_dir).resolve()
        self.geom_root = self.root / "geometries"
        self.job_root = self.root / "jobs"
        self.geom_root.mkdir(parents=True, exist_ok=True)
        self.job_root.mkdir(parents=True, exist_ok=True)
        self.geometries: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self._load()

    # -- loading -----------------------------------------------------------
    def _load(self) -> None:
        for d in sorted(self.geom_root.iterdir()):
            meta = read_json(d / "meta.json") if d.is_dir() else None
            if isinstance(meta, dict) and meta.get("id") == d.name:
                self.geometries[d.name] = meta
        for d in sorted(self.job_root.iterdir()):
            meta = read_json(d / "meta.json") if d.is_dir() else None
            if isinstance(meta, dict) and meta.get("id") == d.name:
                self.jobs[d.name] = meta

    # -- ids / paths ---------------------------------------------------------
    def new_id(self, prefix: str) -> str:
        table = self.geometries if prefix == "g" else self.jobs
        while True:
            i = f"{prefix}_{secrets.token_hex(3)}"
            if i not in table:
                return i

    def geometry_dir(self, gid: str) -> Path:
        return self.geom_root / gid

    def job_dir(self, jid: str) -> Path:
        return self.job_root / jid

    # -- geometries ----------------------------------------------------------
    def save_geometry(self, meta: dict[str, Any]) -> None:
        d = self.geometry_dir(meta["id"])
        d.mkdir(parents=True, exist_ok=True)
        write_json_atomic(d / "meta.json", meta)
        self.geometries[meta["id"]] = meta

    def delete_geometry(self, gid: str) -> None:
        self.geometries.pop(gid, None)
        shutil.rmtree(self.geometry_dir(gid), ignore_errors=True)

    # -- jobs ------------------------------------------------------------------
    def save_job(self, meta: dict[str, Any]) -> None:
        d = self.job_dir(meta["id"])
        d.mkdir(parents=True, exist_ok=True)
        write_json_atomic(d / "meta.json", meta)
        self.jobs[meta["id"]] = meta

    def delete_job(self, jid: str) -> None:
        self.jobs.pop(jid, None)
        shutil.rmtree(self.job_dir(jid), ignore_errors=True)
