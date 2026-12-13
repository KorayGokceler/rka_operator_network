"""Import designs of a surrogate dataset (TRUBA shards, docs/contracts/surrogate_dataset.md) into the web UI.

Every selected (design, frequency) becomes a *completed job* with a result file in the solver's own format
(docs/contracts/result_hdf5.md), so the Results page shows its RCS, surface currents (excitations with stored RWG
coefficients) and iteration counts exactly like a job that ran in the UI. Each design also becomes a geometry (the
mesh that was solved), named after the design id.

    python -m backend.import_shard "drive_shards/*.h5" --list                      # designs, splits, frequencies
    python -m backend.import_shard "drive_shards/*.h5" --designs d000012 d000140 --freqs 0 8
    python -m backend.import_shard "drive_shards/*.h5" --split test --limit 3 --freqs 4
    python -m backend.import_shard "drive_shards/*.h5" --designs d000012 --freqs 8 --model runs/anchor_Tall/s0

--model adds a second job per (design, frequency) with the surrogate's prediction of the same quantities (needs the
`surrogate` package and PyTorch). The data directory is RKA_DATA_DIR (default backend/data); restart the backend
afterwards so that it picks up the new geometries and jobs.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "surrogate"):   # fallbacks when not pip-installed
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from backend.app.settings import Settings  # noqa: E402
from backend.app.storage import Store, jsonable, write_json_atomic  # noqa: E402

RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


# ----------------------------------------------------------------------------------------------- shard reading
class Shards:
    """The designs of a set of shard files (first group with status "ok" of every design id)."""

    def __init__(self, pattern_or_paths: Sequence[str]):
        paths: list[str] = []
        for p in pattern_or_paths:
            paths += sorted(glob.glob(p)) or [p]
        self.files = [h5py.File(p, "r") for p in paths]
        self.where: dict[str, h5py.File] = {}
        for f in self.files:
            for did, g in f["designs"].items():
                if _s(g.attrs.get("status", "")) == "ok" and did not in self.where:
                    self.where[did] = f
        if not self.where:
            raise SystemExit(f"no designs with status 'ok' in {paths}")

    def close(self) -> None:
        for f in self.files:
            f.close()

    def ids(self) -> list[str]:
        return sorted(self.where)

    def attrs(self, did: str) -> dict[str, Any]:
        return dict(self.where[did].attrs)

    def group(self, did: str) -> h5py.Group:
        return self.where[did]["designs"][did]

    def topology(self, did: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        g, f = self.group(did), self.where[did]
        src = g if "triangles" in g else f["topology"]
        tri = np.asarray(src["triangles"], dtype=np.int64)
        rwg = {k: np.asarray(src["rwg"][k], dtype=np.int64) for k in RWG_KEYS}
        return tri, rwg


def triangle_currents(I: np.ndarray, v: np.ndarray, t: np.ndarray, rwg: dict[str, np.ndarray]) -> np.ndarray:
    """Complex surface current vectors J (Nt, 3) at the triangle centroids from RWG coefficients I (N,)."""
    c = v[t].mean(1)
    ln = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    J = np.zeros((t.shape[0], 3), complex)
    tp, tm = rwg["tri_plus"], rwg["tri_minus"]
    np.add.at(J, tp, (I * ln / (2 * area[tp]))[:, None] * (c[tp] - v[rwg["vert_plus"]]))
    np.add.at(J, tm, (I * ln / (2 * area[tm]))[:, None] * (v[rwg["vert_minus"]] - c[tm]))
    return J


# ----------------------------------------------------------------------------------------------- result file
def write_result(path: Path, *, v, t, rwg, freq_hz: float, theta, phi, pols: list[str], sigma, F,
                 iterations: Optional[np.ndarray], coef_idx: np.ndarray, coef: Optional[np.ndarray], method: str,
                 config: dict, solve_seconds: float, peak_memory_bytes: int, solver_version: str) -> None:
    """result_hdf5.md file of one monostatic frequency. sigma, F: (Na, Np, 2); coef: (Nc, N) complex or None."""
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
                J = np.stack([triangle_currents(c, v, t, rwg) for c in cf])
                f["currents/excitation_index"] = idx.astype(np.int32)
                f["currents/triangle_J_re"] = J.real
                f["currents/triangle_J_im"] = J.imag
                f["currents/coefficient_excitation_index"] = idx.astype(np.int32)
                f["currents/coefficients_re"] = cf.real.astype(np.float64)
                f["currents/coefficients_im"] = cf.imag.astype(np.float64)


# ----------------------------------------------------------------------------------------------- UI records
def add_geometry(store: Store, did: str, v: np.ndarray, t: np.ndarray, params: dict, family: str) -> str:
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
    meta = {"id": gid, "name": f"{did} ({family})", "source": "uploaded", "created_at": _now(), "params": params,
            "scale": 1.0, "filename": "mesh.obj", "_file": "mesh.obj", "status": "ready", "progress": None,
            "error": None, **jsonable({k: st[k] for k in keys if k in st})}
    store.save_geometry(meta)
    return gid


def add_job(store: Store, gid: str, name: str, result_writer, config: dict, mesh_info: dict, summary: dict,
            setup_info: Optional[dict] = None) -> str:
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
           "mesh_info": mesh_info, "setup_info": setup_info, "error": None, "summary": summary}
    store.save_job(jsonable(job))
    return jid


def job_config(freq_hz: float, theta: np.ndarray, phi: np.ndarray, pols: list[str], method: str,
               coef_idx: np.ndarray) -> dict:
    from backend.app.models import JobConfig
    cfg = JobConfig(frequency_hz=float(freq_hz), method="mlfma" if method == "mlfma" else "mom",
                    excitation={"mode": "monostatic", "theta_deg": sorted(set(np.round(theta, 9).tolist())),
                                "phi_deg": sorted(set(np.round(phi, 9).tolist())), "polarizations": pols},
                    outputs={"save_currents": "all", "save_coefficients": [int(i) for i in coef_idx], "save_rwg": True})
    return cfg.to_json_dict()


# ----------------------------------------------------------------------------------------------- surrogate
class Surrogate:
    """Predictions of a trained run (surrogate package) for one design and frequency of the shards."""

    def __init__(self, run: str, shard_paths: Sequence[str], device: str = "cpu"):
        import torch  # noqa: F401
        from rka_surrogate.config import to_plain
        from rka_surrogate.inference import Ensemble
        self.ens = Ensemble([run], device, 0)
        self.dcfg = to_plain(self.ens.cfg["data"])
        self.dcfg.update(label_fraction=1.0, shards=list(shard_paths))
        self.paths = list(shard_paths)
        self.device = device
        self._ds: dict[str, Any] = {}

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


# ----------------------------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help="shard files or glob patterns (quote the pattern)")
    ap.add_argument("--list", action="store_true", help="list the designs and exit")
    ap.add_argument("--designs", nargs="*", default=None, help="design ids (default: all of --split, up to --limit)")
    ap.add_argument("--split", default=None, help="train | val | test | ood")
    ap.add_argument("--limit", type=int, default=1, help="designs taken when --designs is not given")
    ap.add_argument("--freqs", nargs="*", type=int, default=None, help="frequency indices (default: all)")
    ap.add_argument("--model", default=None, help="trained surrogate run dir / checkpoint: also import its prediction")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default=None, help="UI data directory (default: RKA_DATA_DIR or backend/data)")
    a = ap.parse_args(argv)

    sh = Shards(a.shards)
    try:
        if a.list:
            rows = []
            for did in sh.ids():
                g = sh.group(did)
                fq = np.asarray(sh.attrs(did)["frequencies_hz"]) / 1e9
                has_c = "coeff_re" in g and g["coeff_re"].shape[1] > 0
                rows.append(f"{did}  split={_s(g.attrs.get('split', '?')):5s}  N={int(g.attrs.get('n_unknowns', 0)):7d}  "
                            f"freqs={len(fq)} ({fq.min():g}-{fq.max():g} GHz)  currents={'yes' if has_c else 'no'}")
            print("\n".join(rows))
            print(f"{len(rows)} designs")
            return 0
        if a.designs:
            missing = [d for d in a.designs if d not in sh.where]
            if missing:
                raise SystemExit(f"not found (or not 'ok'): {missing}")
            dids = list(a.designs)
        else:
            dids = [d for d in sh.ids() if a.split is None or _s(sh.group(d).attrs.get("split", "")) == a.split][: a.limit]
        settings = Settings.from_env()
        data_dir = Path(a.data_dir) if a.data_dir else settings.data_dir
        store = Store(data_dir)
        model = Surrogate(a.model, [str(f.filename) for f in sh.files], a.device) if a.model else None
        for did in dids:
            g, at = sh.group(did), sh.attrs(did)
            v = np.asarray(g["vertices"], np.float64)
            t, rwg = sh.topology(did)
            freqs = np.asarray(at["frequencies_hz"], np.float64)
            theta0, phi0 = np.asarray(at["theta_deg"], np.float64), np.asarray(at["phi_deg"], np.float64)
            pols = [_s(p) for p in at["polarizations"]]
            family = _s(at.get("family", "dataset"))
            names = [_s(p) for p in at.get("param_names", [])]
            params = {n: float(x) for n, x in zip(names, np.asarray(g.attrs.get("params", [])))}
            split = _s(g.attrs.get("split", "?"))
            method = _s(g.attrs.get("solver_method", "mlfma"))
            gid = add_geometry(store, did, v, t, params, family)
            na, npol = theta0.size, len(pols)
            mesh_info = {"event": "mesh", "n_vertices": int(v.shape[0]), "n_triangles": int(t.shape[0]),
                         "n_unknowns": int(rwg["tri_plus"].size), "closed": True,
                         "bbox_min": v.min(0).tolist(), "bbox_max": v.max(0).tolist()}
            coef_idx_all = np.asarray(g["coeff_exc_index"], np.int64) if "coeff_exc_index" in g else np.zeros(0, np.int64)
            for fi in (a.freqs if a.freqs is not None else range(freqs.size)):
                if not 0 <= fi < freqs.size:
                    raise SystemExit(f"frequency index {fi} out of 0..{freqs.size - 1}")
                f_hz = freqs[fi]
                lam = 299792458.0 / f_hz
                edges = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
                mi = dict(mesh_info, max_edge_wavelengths=float(edges.max() / lam))
                sigma = np.asarray(g["sigma_m2"][fi], np.float64).reshape(na, npol, 2)
                F = (np.asarray(g["far_field_re"][fi], np.float64)
                     + 1j * np.asarray(g["far_field_im"][fi], np.float64)).reshape(na, npol, 2)
                its = np.asarray(g["n_iterations"][fi]) if "n_iterations" in g else None
                coef = None
                if coef_idx_all.size and "coeff_re" in g:
                    coef = (np.asarray(g["coeff_re"][fi], np.float64) + 1j * np.asarray(g["coeff_im"][fi], np.float64))
                secs = float(np.nansum(np.asarray(g["solve_seconds_per_exc"][fi]))) if "solve_seconds_per_exc" in g else 0.0
                secs += float(np.asarray(g["setup_seconds"][fi])) if "setup_seconds" in g else 0.0
                peak = int(g.attrs.get("peak_memory_bytes", 0))
                cfg = job_config(f_hz, theta0, phi0, pols, method, coef_idx_all)
                tag = f"{did} [{split}] · {f_hz / 1e9:g} GHz"

                def writer(path, sigma=sigma, F=F, its=its, coef=coef, f_hz=f_hz, cfg=cfg, secs=secs, peak=peak):
                    write_result(path, v=v, t=t, rwg=rwg, freq_hz=f_hz, theta=theta0, phi=phi0, pols=pols, sigma=sigma,
                                 F=F, iterations=its, coef_idx=coef_idx_all, coef=coef, method=method, config=cfg,
                                 solve_seconds=secs, peak_memory_bytes=peak, solver_version=f"dataset {family}")
                setup = {"event": "setup", "method": "mlfma" if method == "mlfma" else "mom", "formulation": "CFIE",
                         "memory_bytes": peak}
                jid = add_job(store, gid, f"{tag} · veri seti ({method.upper()})", writer, cfg, mi,
                              {"seconds": secs, "peak_memory_bytes": peak}, setup)
                print(f"{tag}: job {jid} (geometry {gid})", flush=True)
                if model is not None:
                    t0 = time.perf_counter()
                    ps, pF, pc = model.predict(did, split, fi, coef_idx_all)
                    dt = time.perf_counter() - t0
                    run_name = Path(a.model).name if Path(a.model).name not in ("s0", "s1", "s2") else \
                        "/".join(Path(a.model).parts[-2:])

                    def mwriter(path, ps=ps, pF=pF, pc=pc, f_hz=f_hz, cfg=cfg, dt=dt):
                        write_result(path, v=v, t=t, rwg=rwg, freq_hz=f_hz, theta=theta0, phi=phi0, pols=pols,
                                     sigma=ps.reshape(na, npol, 2), F=pF.reshape(na, npol, 2), iterations=None,
                                     coef_idx=coef_idx_all, coef=pc, method="surrogate", config=cfg,
                                     solve_seconds=dt, peak_memory_bytes=0, solver_version=f"surrogate {run_name}")
                    mj = add_job(store, gid, f"{tag} · model tahmini ({run_name})", mwriter, cfg, mi,
                                 {"seconds": dt, "peak_memory_bytes": 0})
                    print(f"{tag}: model job {mj} ({dt:.2f} s)", flush=True)
        print(f"done; data directory {store.root}. Restart the backend to see the new jobs.")
    finally:
        sh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
