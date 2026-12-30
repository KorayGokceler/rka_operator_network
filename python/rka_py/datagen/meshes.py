"""Mesh every design of a remeshed family (UAV) beforehand: ``python -m rka_py.datagen meshes --profile uav2 --out DIR --manifest M``.

Plans the manifest, meshes every design in parallel and checks each mesh (closed, orientation, self-intersections, edge length,
number of unknowns).  A design without a valid mesh is replaced by the next Sobol point, so the manifest ends with usable designs
only.  Output: ``DIR/<design id>.npz`` with v (float32, m), t (int32), params, report; ``run`` reads them from RKA_MESH_DIR.
Re-running the same command continues where it stopped.  ``--from-manifest M`` meshes exactly the designs of a finished manifest
(the same Gmsh version gives the same meshes) and changes nothing in it.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .profiles import Profile


def key_of(params: Any) -> str:
    return hashlib.sha1(np.asarray(params, dtype=np.float64).tobytes(), usedforsecurity=False).hexdigest()[:16]


def _mesh_one(prof: dict[str, Any], params: list[float], out: str, max_unknowns: int | None) -> tuple[str, str, int, float]:
    """(key, reason or '', number of unknowns, seconds)."""
    from ..geometry.uav import uav_mesher
    from .run_design import remesh_report
    p, t0, k = Profile.from_dict(prof), time.monotonic(), key_of(params)
    try:
        v, t = uav_mesher(p).mesh(np.asarray(params))
        v = v.astype(np.float32)
        rep = remesh_report(v.astype(np.float64), t, p)
    except Exception as e:  # noqa: BLE001 - Gmsh raises plain Exception
        return k, str(e)[:200], 0, time.monotonic() - t0
    n = int(rep["n_unknowns"])
    if max_unknowns and n > max_unknowns:
        return k, f"{n} unknowns > {max_unknowns}", n, time.monotonic() - t0
    if not rep["valid"]:
        return k, "; ".join(rep["reasons"]), n, time.monotonic() - t0
    f = Path(out) / f"{k}.npz"
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, v=v, t=t.astype(np.int32), params=np.asarray(params, dtype=np.float64),
                            report=json.dumps(rep, default=float))
    tmp.replace(f)
    return k, "", n, time.monotonic() - t0


def build_meshes(profile: Profile, plan: Callable[[Callable[[dict[str, float]], bool]], dict[str, Any]], out: Path, jobs: int = 4,
                 max_unknowns: int | None = None, fixed: bool = False, log: Callable[[str], Any] = print) -> dict[str, Any]:
    """``plan(accept)`` returns a manifest whose designs all satisfy ``accept(params)``; ``fixed``: it always returns the same
    designs, so failures are only reported.  Returns the final manifest."""
    pool = out / "by_params"
    pool.mkdir(parents=True, exist_ok=True)
    bad_file = out / "rejected.json"
    bad: dict[str, str] = json.loads(bad_file.read_text()) if bad_file.is_file() else {}
    prof = profile.to_dict()
    first = True
    while True:
        man = plan(lambda x: key_of(list(x.values())) not in bad)
        todo = [d for d in man["designs"] if not (pool / f"{key_of(d['params'])}.npz").is_file()]
        log(f"{len(man['designs'])} designs, {len(todo)} to mesh, {len(bad)} replaced so far")
        if not todo or (fixed and not first):
            break
        first = False
        with ProcessPoolExecutor(jobs, max_tasks_per_child=8) as ex:
            fs = [ex.submit(_mesh_one, prof, d["params"], str(pool), max_unknowns) for d in todo]
            for i, f in enumerate(as_completed(fs)):
                k, why, n, dt = f.result()
                log(f"[{i + 1}/{len(todo)}] {k}: {why or 'ok'}, N={n}, {dt:.0f} s")
                if why:
                    bad[k] = why
                    bad_file.write_text(json.dumps(bad, indent=1))
    for d in man["designs"]:
        if fixed and not (pool / f"{key_of(d['params'])}.npz").is_file():
            continue
        dst = out / f"{d['id']}.npz"
        dst.unlink(missing_ok=True)
        dst.hardlink_to(pool / f"{key_of(d['params'])}.npz")
    return man
