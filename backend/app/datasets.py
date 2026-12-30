"""Surrogate datasets (TRUBA shards, docs/contracts/surrogate_dataset.md) in the UI.

A design of a shard becomes a *completed job* per frequency whose result file follows docs/contracts/result_hdf5.md,
so the Results page shows its RCS, surface currents (excitations with stored RWG coefficients) and iteration counts
like those of a job that ran here; the design's solved mesh becomes a geometry. Optionally a trained surrogate's
prediction of the same design is added as a second job. Used by the /api/datasets router (the "Veri seti" page)
and by ``python -m backend.import_shard``.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import h5py
import numpy as np

from .h5safe import check_untrusted_h5
from .storage import Store, jsonable, write_json_atomic

RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")
SPLITS = ("train", "val", "test", "ood")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


# ----------------------------------------------------------------------------------------------- discovery
def inside(path: Path, roots: Iterable[Path]) -> bool:
    """True if path (resolved) lies in one of the roots."""
    p = path.resolve()
    for r in roots:
        try:
            p.relative_to(r.resolve())
            return True
        except ValueError:
            continue
    return False


def list_shard_files(roots: Sequence[Path], max_depth: int = 3) -> list[dict[str, Any]]:
    """*.h5 files under the roots (up to max_depth levels), newest first."""
    out = []
    for r in roots:
        if not r.is_dir():
            continue
        base = len(r.resolve().parts)
        for dirpath, dirnames, filenames in os.walk(r):
            depth = len(Path(dirpath).resolve().parts) - base
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in filenames:
                if fn.endswith((".h5", ".hdf5")) and not fn.startswith("."):
                    p = Path(dirpath) / fn
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    out.append({"path": str(p.resolve()), "root": str(r), "name": str(p.relative_to(r)),
                                "size_bytes": st.st_size, "modified": st.st_mtime})
    return sorted(out, key=lambda x: -x["modified"])


def list_model_runs(roots: Sequence[Path], max_depth: int = 4) -> list[dict[str, Any]]:
    """Trained surrogate runs (directories with config.json and a checkpoint) under the roots."""
    out = []
    for r in roots:
        if not r.is_dir():
            continue
        base = len(r.resolve().parts)
        for dirpath, dirnames, filenames in os.walk(r):
            if len(Path(dirpath).resolve().parts) - base >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("tb", "cache")]
            if "config.json" in filenames and any(f.endswith(".ckpt") for f in filenames):
                p = Path(dirpath)
                out.append({"path": str(p.resolve()), "root": str(r), "name": str(p.relative_to(r)) or p.name})
    return sorted(out, key=lambda x: x["name"])


# ----------------------------------------------------------------------------------------------- shard reading
IMPORT_PRELOAD_MB = float(os.environ.get("RKA_IMPORT_PRELOAD_MB", "2048"))


def _open_h5(path: str, preload_mb: float = 0.0) -> h5py.File:
    check_untrusted_h5(path)
    if preload_mb > 0:
        try:
            if os.path.getsize(path) <= preload_mb * 2**20:
                return h5py.File(path, "r", driver="core", backing_store=False)
        except OSError:
            pass
    return h5py.File(path, "r")


class Shards:
    """The designs of a set of shard files (first group with status "ok" of every design id)."""

    def __init__(self, paths: Sequence[str | Path], preload_mb: float = 0.0):
        """preload_mb > 0: a file up to that size is read into memory in one sequential read when opened
        (h5py core driver). On a network mount (Google Drive) this replaces hundreds of small requests (one per
        stored current per frequency) by one transfer: used by the import of a design."""
        expanded: list[str] = []
        for p in paths:
            expanded += sorted(glob.glob(str(p))) or [str(p)]
        self.paths = [str(Path(p).resolve()) for p in expanded]
        self.files: list[h5py.File] = []
        try:
            for p in self.paths:
                self.files.append(_open_h5(p, preload_mb))
        except Exception:
            self.close()
            raise
        self.where: dict[str, h5py.File] = {}
        for f in self.files:
            if f.attrs.get("format") not in ("rka-surrogate", b"rka-surrogate") or "designs" not in f:
                continue
            for did, g in f["designs"].items():
                if _s(g.attrs.get("status", "")) == "ok" and did not in self.where:
                    self.where[did] = f

    def __enter__(self) -> "Shards":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        for f in self.files:
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass

    def ids(self) -> list[str]:
        return sorted(self.where)

    def attrs(self, did: str) -> dict[str, Any]:
        return dict(self.where[did].attrs)

    def file_of(self, did: str) -> str:
        return str(Path(self.where[did].filename).resolve())

    def group(self, did: str) -> h5py.Group:
        return self.where[did]["designs"][did]

    def topology(self, did: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        g, f = self.group(did), self.where[did]
        src = g if "triangles" in g else f["topology"]
        tri = np.asarray(src["triangles"], dtype=np.int64)
        rwg = {k: np.asarray(src["rwg"][k], dtype=np.int64) for k in RWG_KEYS}
        return tri, rwg

    def describe(self) -> list[dict[str, Any]]:
        """One row per design: id, split, N, parameters, frequencies, stored-current count."""
        rows = []
        for did in self.ids():
            g, at = self.group(did), self.attrs(did)
            names = [_s(p) for p in at.get("param_names", [])]
            nc = int(g["coeff_exc_index"].shape[0]) if "coeff_exc_index" in g else 0
            rows.append({
                "id": did, "file": self.file_of(did), "split": _s(g.attrs.get("split", "?")),
                "n_unknowns": int(g.attrs.get("n_unknowns", 0)),
                "solver_method": _s(g.attrs.get("solver_method", "")),
                "params": {n: float(x) for n, x in zip(names, np.asarray(g.attrs.get("params", [])))},
                "frequencies_hz": [float(x) for x in np.asarray(g.attrs["frequencies_hz"] if "frequencies_hz" in g.attrs
                                                                 else at["frequencies_hz"])],
                "grid_frequencies_hz": [float(x) for x in np.asarray(at["frequencies_hz"])],   # the file's nominal grid
                "n_excitations": int(np.asarray(at["phi_deg"]).size * len(at["polarizations"])),
                "n_current_excitations": nc,
            })
        return rows


def current_operator(v: np.ndarray, t: np.ndarray, rwg: dict[str, np.ndarray]):
    """Sparse (3 Nt, N) matrix A with J = A @ I: the x / y / z blocks of the triangle-centroid current of RWG
    coefficients I. Built once per mesh; applied to every stored current of every frequency in one product."""
    from scipy.sparse import csr_matrix
    c = v[t].mean(1)
    ln = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    tp, tm = np.asarray(rwg["tri_plus"]), np.asarray(rwg["tri_minus"])
    nt, n = t.shape[0], tp.size
    wp = (ln / (2 * area[tp]))[:, None] * (c[tp] - v[rwg["vert_plus"]])
    wm = (ln / (2 * area[tm]))[:, None] * (v[rwg["vert_minus"]] - c[tm])
    rows = np.concatenate([tp + k * nt for k in range(3)] + [tm + k * nt for k in range(3)])
    vals = np.concatenate([wp[:, k] for k in range(3)] + [wm[:, k] for k in range(3)])
    return csr_matrix((vals, (rows, np.tile(np.arange(n), 6))), shape=(3 * nt, n))   # duplicates are summed


def apply_currents(op, coef: np.ndarray) -> np.ndarray:
    """J (Nc, Nt, 3) of the coefficient rows coef (Nc, N) with an operator of current_operator."""
    nt = op.shape[0] // 3
    cf = np.atleast_2d(coef)
    J = np.asarray(op @ cf.real.T) + 1j * np.asarray(op @ cf.imag.T)             # (3 Nt, Nc)
    return J.reshape(3, nt, -1).transpose(2, 1, 0)


def triangle_currents(I: np.ndarray, v: np.ndarray, t: np.ndarray, rwg: dict[str, np.ndarray]) -> np.ndarray:
    """Complex surface current vectors J (Nt, 3) at the triangle centroids from RWG coefficients I (N,)."""
    return apply_currents(current_operator(v, t, rwg), np.asarray(I)[None])[0]


# ----------------------------------------------------------------------------------------------- result file
def write_result(path: Path, *, v, t, rwg, freq_hz: float, theta, phi, pols: list[str], sigma, F,
                 iterations: Optional[np.ndarray], coef_idx: np.ndarray, coef: Optional[np.ndarray], method: str,
                 config: dict, solve_seconds: float, peak_memory_bytes: int, solver_version: str,
                 current_op=None) -> None:
    """result_hdf5.md file of one monostatic frequency. sigma, F: (Na, Np, 2); coef: (Nc, N) complex or None.
    current_op: current_operator of the mesh (built here if not given)."""
    na, npol = sigma.shape[0], sigma.shape[1]
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "rka-result"
        f.attrs["format_version"] = 1
        f.attrs["solver_version"] = solver_version
        m = f.create_group("meta").attrs
        m["frequency_hz"] = float(freq_hz)
        m["wavelength_m"] = 299792458.0 / float(freq_hz)
        m["n_unknowns"] = int(rwg["tri_plus"].size)
        m["method"] = method
        m["formulation"] = "CFIE"
        m["alpha"] = 0.5
        m["solve_seconds"] = float(solve_seconds)
        m["total_seconds"] = float(solve_seconds)
        m["peak_memory_bytes"] = int(peak_memory_bytes)
        m["mode"] = "monostatic"
        m["config_json"] = json.dumps(config)
        f["mesh/vertices"] = np.asarray(v, np.float64)
        f["mesh/triangles"] = np.asarray(t, np.int32)
        for k in RWG_KEYS:
            f[f"mesh/rwg/{k}"] = np.asarray(rwg[k], np.int32)
        f["excitations/theta_deg"] = np.asarray(theta, np.float64)
        f["excitations/phi_deg"] = np.asarray(phi, np.float64)
        f["excitations/polarizations"] = np.array(pols, dtype=h5py.string_dtype())
        f["rcs/sigma_m2"] = np.asarray(sigma, np.float64)
        f["rcs/far_field_re"] = np.asarray(F.real, np.float64)
        f["rcs/far_field_im"] = np.asarray(F.imag, np.float64)
        it = np.full(na * npol, -1, np.int32) if iterations is None else np.asarray(iterations, np.int32)
        f["convergence/iterations"] = it
        f["convergence/residuals"] = np.zeros(0, np.float64)          # the dataset keeps no residual histories
        f["convergence/offsets"] = np.zeros(na * npol + 1, np.int64)
        if coef is not None and len(coef_idx):
            ok = np.all(np.isfinite(coef.real), axis=1) & np.all(np.isfinite(coef.imag), axis=1)
            idx, cf = np.asarray(coef_idx)[ok], coef[ok]
            if idx.size:
                J = apply_currents(current_operator(v, t, rwg) if current_op is None else current_op, cf)
                f["currents/excitation_index"] = idx.astype(np.int32)
                f["currents/triangle_J_re"] = J.real
                f["currents/triangle_J_im"] = J.imag
                f["currents/coefficient_excitation_index"] = idx.astype(np.int32)
                f["currents/coefficients_re"] = cf.real.astype(np.float64)
                f["currents/coefficients_im"] = cf.imag.astype(np.float64)


# ----------------------------------------------------------------------------------------------- UI records
def _find_geometry(store: Store, key: dict) -> Optional[str]:
    for gid, g in store.geometries.items():
        if g.get("dataset") == key and (store.geometry_dir(gid) / "mesh_cache.npz").is_file():
            return gid
    return None


def _find_job(store: Store, key: dict) -> Optional[dict]:
    for j in store.jobs.values():
        if j.get("dataset") == key and (store.job_dir(j["id"]) / "result.h5").is_file():
            return j
    return None


def add_geometry(store: Store, key: dict, name: str, v: np.ndarray, t: np.ndarray, params: dict) -> str:
    gid = _find_geometry(store, key)
    if gid:
        return gid
    from rka_py.geometry import mesh_stats
    gid = store.new_id("g")
    gdir = store.geometry_dir(gid)
    gdir.mkdir(parents=True)
    with open(gdir / "mesh.obj", "w") as fh:
        fh.write("".join(f"v {a:.9g} {b:.9g} {c:.9g}\n" for a, b, c in v))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in t))
    np.savez(gdir / "mesh_cache.npz", vertices=v, triangles=t.astype(np.int32))
    st = mesh_stats(v, t)
    keys = ("n_vertices", "n_triangles", "n_edges", "n_boundary_edges", "non_manifold_edges", "closed",
            "bbox_min", "bbox_max", "min_edge_m", "mean_edge_m", "max_edge_m")
    meta = {"id": gid, "name": name[:200], "source": "uploaded", "created_at": _now(), "params": params,
            "scale": 1.0, "filename": "mesh.obj", "_file": "mesh.obj", "status": "ready", "progress": None,
            "error": None, "dataset": key, **jsonable({k: st[k] for k in keys if k in st})}
    store.save_geometry(meta)
    return gid


def add_job(store: Store, key: dict, gid: str, name: str, result_writer: Callable[[Path], None], config: dict,
            mesh_info: dict, summary: dict, setup_info: Optional[dict] = None) -> dict:
    jid = store.new_id("j")
    jdir = store.job_dir(jid)
    jdir.mkdir(parents=True)
    result_writer(jdir / "result.h5")
    write_json_atomic(jdir / "job.json", {"mesh": {"file": str(store.geometry_dir(gid) / "mesh.obj"), "scale": 1.0},
                                          **config})
    now = _now()
    job = {"id": jid, "geometry_id": gid, "name": name[:200], "status": "completed", "created_at": now,
           "started_at": now, "finished_at": now, "config": config,
           "progress": {"stage": "done", "fraction": 1.0, "excitation": None, "n_excitations": None,
                        "iteration": None, "residual": None},
           "mesh_info": mesh_info, "setup_info": setup_info, "error": None, "summary": summary, "dataset": key}
    job = jsonable(job)
    store.save_job(job)
    return job


def job_config(freq_hz: float, theta: np.ndarray, phi: np.ndarray, pols: list[str], method: str,
               coef_idx: np.ndarray) -> dict:
    from .models import JobConfig
    cfg = JobConfig(frequency_hz=float(freq_hz), method="mlfma" if method == "mlfma" else "mom",
                    excitation={"mode": "monostatic", "theta_deg": sorted(set(np.round(theta, 9).tolist())),
                                "phi_deg": sorted(set(np.round(phi, 9).tolist())), "polarizations": pols},
                    outputs={"save_currents": "all", "save_coefficients": [int(i) for i in coef_idx], "save_rwg": True})
    return cfg.to_json_dict()


# ----------------------------------------------------------------------------------------------- surrogate
class SurrogateUnavailable(RuntimeError):
    pass


class Surrogate:
    """Predictions of a trained run (surrogate package) for designs of the shards."""

    def __init__(self, run: str, shard_paths: Sequence[str], device: str = "cpu"):
        repo = Path(__file__).resolve().parents[2]
        if str(repo / "surrogate") not in sys.path:
            sys.path.append(str(repo / "surrogate"))
        try:
            import torch  # noqa: F401
            from rka_surrogate.config import to_plain
            from rka_surrogate.inference import Ensemble
        except ImportError as exc:
            raise SurrogateUnavailable(f"surrogate paketi / PyTorch yüklü değil: {exc}") from exc
        try:
            self.ens = Ensemble([run], device, 0)
        except Exception as exc:  # noqa: BLE001
            raise SurrogateUnavailable(f"model yüklenemedi ({run}): {exc}") from exc
        self.dcfg = to_plain(self.ens.cfg["data"])
        self.dcfg.update(label_fraction=1.0, shards=list(shard_paths))
        self.paths = list(shard_paths)
        self.device = device
        self._ds: dict[str, Any] = {}
        self.name = Path(run).name if Path(run).name not in ("s0", "s1", "s2", "s3") else "/".join(Path(run).parts[-2:])

    def predict(self, did: str, split: str, fi: int, coef_idx: np.ndarray):
        import torch
        from rka_surrogate.data import RcsDataset, collate, to_device
        if split not in self._ds:
            self._ds[split] = RcsDataset(self.paths, self.dcfg, splits=[split], mode="eval", with_coefficients=False)
        ds = self._ds[split]
        hits = [i for i, (d, f) in enumerate(ds.items) if ds.designs[d]["id"] == did and f == fi]
        if not hits:
            raise KeyError(f"{did} / frequency {fi} not in the surrogate's view of the shards")
        b = to_device(collate([ds[hits[0]]]), self.device)
        m = self.ens.models[0]
        with torch.no_grad():
            o = m(b, return_coefficients=False)
            sigma = o["sigma"][0].float().cpu().numpy().astype(np.float64)
            F = o["F"][0].cpu().numpy().astype(np.complex128)
            coef = None
            if len(coef_idx):
                sub = dict(b)
                for k in ("exc_theta", "exc_phi", "exc_pol"):
                    sub[k] = b[k][:, torch.as_tensor(np.asarray(coef_idx), device=b[k].device)]
                coef = m.predict_coefficients(sub)[0].numpy().astype(np.complex128)
        return sigma, F, coef


_SURROGATES: dict[tuple, Surrogate] = {}
_SURROGATE_LOCK = threading.Lock()


def get_surrogate(run: str, shard_paths: Sequence[str], device: str = "cpu") -> Surrogate:
    key = (str(Path(run).resolve()), tuple(shard_paths), device)
    with _SURROGATE_LOCK:
        if key not in _SURROGATES:
            if len(_SURROGATES) >= 2:
                _SURROGATES.pop(next(iter(_SURROGATES)))
            _SURROGATES[key] = Surrogate(run, shard_paths, device)
        return _SURROGATES[key]


# ----------------------------------------------------------------------------------------------- import
def _jkey(key: dict) -> str:
    return json.dumps(key, sort_keys=True)


def _imported_jobs(store: Store) -> dict[str, dict]:
    """dataset key -> job, built once per import (instead of scanning every job for every frequency)."""
    return {_jkey(j["dataset"]): j for j in list(store.jobs.values()) if isinstance(j.get("dataset"), dict)}


def _lookup(store: Store, done: dict[str, dict], key: dict) -> Optional[dict]:
    j = done.get(_jkey(key))
    return j if j is not None and (store.job_dir(j["id"]) / "result.h5").is_file() else None


def _read_rows(g, rows: list[int], names: Sequence[str], with_coef: bool) -> dict[str, np.ndarray]:
    """{name: dataset[rows]} with one read per dataset (all rows: one contiguous read)."""
    out: dict[str, np.ndarray] = {}
    if not rows:
        return out
    for k in names:
        if k not in g or (k.startswith("coeff_") and not with_coef):
            continue
        d = g[k]
        if rows == list(range(rows[0], rows[-1] + 1)):
            out[k] = d[rows[0]:rows[-1] + 1]
        else:
            out[k] = d[rows]                                  # h5py: increasing index list along axis 0
    return out


def import_designs(store: Store, shards: Shards, designs: Sequence[str], freq_indices: Optional[Sequence[int]] = None,
                   model_run: Optional[str] = None, device: str = "cpu",
                   log: Callable[[str], None] = lambda s: None) -> list[dict[str, Any]]:
    """Adds a completed job per (design, frequency) (and per model prediction); returns one row per job
    {id, name, design, frequency_hz, kind: data|model, created: bool}. Already imported entries are reused."""
    missing = [d for d in designs if d not in shards.where]
    if missing:
        raise KeyError(f"tasarım bulunamadı (veya durumu 'ok' değil): {', '.join(missing)}")
    model = get_surrogate(model_run, shards.paths, device) if model_run else None
    done = _imported_jobs(store)
    out: list[dict[str, Any]] = []
    for did in designs:
        g, at = shards.group(did), shards.attrs(did)
        file = shards.file_of(did)
        freqs = np.asarray(g.attrs["frequencies_hz"] if "frequencies_hz" in g.attrs else at["frequencies_hz"],
                           np.float64)                      # the design's own frequencies (jittered sampling) if any
        fis = list(range(freqs.size)) if freq_indices is None else [int(x) for x in freq_indices]
        bad = [fi for fi in fis if not 0 <= fi < freqs.size]
        if bad:
            raise ValueError(f"frekans indeksi {bad} geçersiz (0..{freqs.size - 1})")
        v = np.asarray(g["vertices"], np.float64)
        t, rwg = shards.topology(did)
        theta0, phi0 = np.asarray(at["theta_deg"], np.float64), np.asarray(at["phi_deg"], np.float64)
        pols = [_s(p) for p in at["polarizations"]]
        family = _s(at.get("family", "dataset"))
        names = [_s(p) for p in at.get("param_names", [])]
        params = {n: float(x) for n, x in zip(names, np.asarray(g.attrs.get("params", [])))}
        split = _s(g.attrs.get("split", "?"))
        method = _s(g.attrs.get("solver_method", "mlfma"))
        gid = add_geometry(store, {"file": file, "design": did}, f"{did} [{split}] ({family})", v, t, params)
        na, npol = theta0.size, len(pols)
        edges = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
        mesh_info = {"event": "mesh", "n_vertices": int(v.shape[0]), "n_triangles": int(t.shape[0]),
                     "n_unknowns": int(rwg["tri_plus"].size), "closed": True,
                     "bbox_min": v.min(0).tolist(), "bbox_max": v.max(0).tolist()}
        coef_idx = np.asarray(g["coeff_exc_index"], np.int64) if "coeff_exc_index" in g else np.zeros(0, np.int64)
        peak = int(g.attrs.get("peak_memory_bytes", 0))
        keys = {fi: {"file": file, "design": did, "freq_index": fi, "kind": "data"} for fi in fis}
        todo = sorted({fi for fi in fis if _lookup(store, done, keys[fi]) is None})
        # every array of the design in ONE read (per dataset, the frequencies to import): a shard on a network
        # mount (Google Drive) pays per request, not per byte; the current operator once for all frequencies
        arr = _read_rows(g, todo, ("sigma_m2", "far_field_re", "far_field_im", "n_iterations", "coeff_re", "coeff_im",
                                   "solve_seconds_per_exc", "setup_seconds"), with_coef=bool(coef_idx.size))
        cop = current_operator(v, t, rwg) if todo and coef_idx.size and "coeff_re" in arr else None
        for fi in fis:
            f_hz = float(freqs[fi])
            mi = dict(mesh_info, max_edge_wavelengths=float(edges.max() * f_hz / 299792458.0))
            cfg = job_config(f_hz, theta0, phi0, pols, method, coef_idx)
            tag = f"{did} [{split}] · {f_hz / 1e9:g} GHz"
            key = keys[fi]
            job = _lookup(store, done, key)
            created = job is None
            if created:
                r = todo.index(fi)
                sigma = np.asarray(arr["sigma_m2"][r], np.float64).reshape(na, npol, 2)
                F = (np.asarray(arr["far_field_re"][r], np.float64)
                     + 1j * np.asarray(arr["far_field_im"][r], np.float64)).reshape(na, npol, 2)
                its = np.asarray(arr["n_iterations"][r]) if "n_iterations" in arr else None
                coef = None
                if cop is not None:
                    coef = np.asarray(arr["coeff_re"][r], np.float64) + 1j * np.asarray(arr["coeff_im"][r], np.float64)
                secs = float(np.nansum(np.asarray(arr["solve_seconds_per_exc"][r]))) if "solve_seconds_per_exc" in arr else 0.0
                secs += float(np.asarray(arr["setup_seconds"][r])) if "setup_seconds" in arr else 0.0

                def writer(path, sigma=sigma, F=F, its=its, coef=coef, f_hz=f_hz, cfg=cfg, secs=secs):
                    write_result(path, v=v, t=t, rwg=rwg, freq_hz=f_hz, theta=theta0, phi=phi0, pols=pols, sigma=sigma,
                                 F=F, iterations=its, coef_idx=coef_idx, coef=coef, method=method, config=cfg,
                                 solve_seconds=secs, peak_memory_bytes=peak, solver_version=f"dataset {family}",
                                 current_op=cop)
                setup = {"event": "setup", "method": "mlfma" if method == "mlfma" else "mom", "formulation": "CFIE",
                         "memory_bytes": peak}
                job = add_job(store, key, gid, f"{tag} · veri seti ({method.upper()})", writer, cfg, mi,
                              {"seconds": secs, "peak_memory_bytes": peak}, setup)
                done[_jkey(key)] = job
            out.append({"id": job["id"], "name": job["name"], "design": did, "frequency_hz": f_hz, "kind": "data",
                        "created": created})
            log(f"{tag}: job {job['id']}{'' if created else ' (already imported)'}")
            if model is None:
                continue
            mkey = {"file": file, "design": did, "freq_index": fi, "kind": "model", "model": str(Path(model_run).resolve())}
            mjob = _lookup(store, done, mkey)
            mcreated = mjob is None
            if mcreated:
                t0 = time.perf_counter()
                ps, pF, pc = model.predict(did, split, fi, coef_idx)
                dt = time.perf_counter() - t0

                def mwriter(path, ps=ps, pF=pF, pc=pc, f_hz=f_hz, cfg=cfg, dt=dt):
                    write_result(path, v=v, t=t, rwg=rwg, freq_hz=f_hz, theta=theta0, phi=phi0, pols=pols,
                                 sigma=ps.reshape(na, npol, 2), F=pF.reshape(na, npol, 2), iterations=None,
                                 coef_idx=coef_idx, coef=pc, method="surrogate", config=cfg,
                                 solve_seconds=dt, peak_memory_bytes=0, solver_version=f"surrogate {model.name}",
                                 current_op=cop)
                mjob = add_job(store, mkey, gid, f"{tag} · model tahmini ({model.name})", mwriter, cfg, mi,
                               {"seconds": dt, "peak_memory_bytes": 0})
                done[_jkey(mkey)] = mjob
            out.append({"id": mjob["id"], "name": mjob["name"], "design": did, "frequency_hz": f_hz, "kind": "model",
                        "created": mcreated})
            log(f"{tag}: model job {mjob['id']}{'' if mcreated else ' (already imported)'}")
    return out


def imported_index(store: Store) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(file, design) -> imported jobs [{id, freq_index, kind}] (for the design list of the UI)."""
    idx: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for j in store.jobs.values():
        k = j.get("dataset")
        if isinstance(k, dict) and "file" in k:
            idx.setdefault((k["file"], k["design"]), []).append(
                {"id": j["id"], "freq_index": k.get("freq_index"), "kind": k.get("kind", "data")})
    return idx
