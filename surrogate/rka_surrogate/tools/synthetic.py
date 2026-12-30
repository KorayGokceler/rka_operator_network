"""Writer for the surrogate shard format + a synthetic shard generator that runs rka_solve (tests / smoke training).

NOTE: the official shard writer is `python/rka_py/datagen/` (data generation pipeline); this helper only exists so that
the surrogate package can be tested end-to-end without it.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

from .meshgen import icosphere, write_obj

RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")


def run_solver(solver: str | Path, vertices, triangles, cfg: dict, workdir: Path, name: str, threads: int = 2) -> Path:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    mesh = write_obj(workdir / f"{name}.obj", vertices, triangles)
    jp, out = workdir / f"{name}.json", workdir / f"{name}.h5"
    jp.write_text(json.dumps({"mesh": {"file": str(mesh)}, **cfg}))
    r = subprocess.run([str(solver), "--config", str(jp), "--output", str(out), "--threads", str(threads)],
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"rka_solve failed ({r.returncode}): {r.stderr[-500:]}")
    return out


def write_shard(path, *, designs: Sequence[dict], frequencies_hz, theta_deg, phi_deg, polarizations, triangles, rwg: dict,
                param_names: Sequence[str] = (), family: str = "synthetic", base_geometry: str = "icosphere-family") -> Path:
    """Write a shard in the docs/contracts/surrogate_dataset.md layout (fixed-topology family).

    designs: dicts with id, params, split, vertices (Nv,3), sigma_m2 (Nf,Na,Np,2), far_field (complex, same shape),
    coeff_exc_index (Nc,), coeff (Nf,Nc,N) complex, optional status, solve_seconds (Nf,), solve_seconds_per_exc
    (Nf, Na*Np), exc_mask (Nf, Na*Np)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format"], f.attrs["format_version"] = "rka-surrogate", 1
        f.attrs["family"], f.attrs["base_geometry"] = family, base_geometry
        f.attrs["param_names"] = np.array(list(param_names), dtype=h5py.string_dtype())
        npar = len(param_names)
        f.attrs["param_lo"] = np.zeros(npar)
        f.attrs["param_hi"] = np.ones(npar)
        f.attrs["frequencies_hz"] = np.asarray(frequencies_hz, dtype=np.float64)
        f.attrs["theta_deg"] = np.asarray(theta_deg, dtype=np.float64)
        f.attrs["phi_deg"] = np.asarray(phi_deg, dtype=np.float64)
        f.attrs["polarizations"] = np.array(list(polarizations), dtype=h5py.string_dtype())
        f.attrs["generator_version"], f.attrs["created_at"] = "rka_surrogate.tools.synthetic", time.strftime("%Y-%m-%dT%H:%M:%S")
        f.create_dataset("topology/triangles", data=np.asarray(triangles, dtype=np.int32))
        for k in RWG_KEYS:
            f.create_dataset(f"topology/rwg/{k}", data=np.asarray(rwg[k], dtype=np.int32))
        g = f.create_group("designs")
        for d in designs:
            h = g.create_group(d["id"])
            h.attrs["params"] = np.asarray(d.get("params", []), dtype=np.float64)
            h.attrs["split"] = d.get("split", "train")
            h.attrs["status"] = d.get("status", "ok")
            h.attrs["n_unknowns"] = int(rwg["tri_plus"].size)
            h.attrs["solver_method"] = "mom"
            h.attrs["solve_seconds"] = np.asarray(d.get("solve_seconds", np.zeros(len(frequencies_hz))), dtype=np.float64)
            h.attrs["max_rel_residual"] = np.zeros(len(frequencies_hz))
            h.attrs["mesh_quality"] = "{}"
            if h.attrs["status"] != "ok":
                continue
            h.create_dataset("vertices", data=np.asarray(d["vertices"], dtype=np.float32))
            h.create_dataset("sigma_m2", data=np.asarray(d["sigma_m2"], dtype=np.float32))
            F = np.asarray(d["far_field"])
            h.create_dataset("far_field_re", data=F.real.astype(np.float32))
            h.create_dataset("far_field_im", data=F.imag.astype(np.float32))
            h.create_dataset("coeff_exc_index", data=np.asarray(d["coeff_exc_index"], dtype=np.int32))
            C = np.asarray(d["coeff"])
            h.create_dataset("coeff_re", data=C.real.astype(np.float32), compression="gzip", compression_opts=1)
            h.create_dataset("coeff_im", data=C.imag.astype(np.float32), compression="gzip", compression_opts=1)
            for key in ("solve_seconds_per_exc", "exc_mask"):
                if d.get(key) is not None:
                    h.create_dataset(key, data=np.asarray(d[key], dtype=np.float32 if key != "exc_mask" else np.uint8))
    return path


def solve_icosphere_design(solver, vertices, triangles, freqs_hz, theta_deg, phi_deg, pols, coeff_every, workdir, name,
                           threads: int = 2):
    """Run rka_solve at every frequency; returns the label dict for write_shard plus the RWG topology."""
    sig, F, C, secs, per = [], [], [], [], []
    rwg = None
    cidx = None
    for i, f in enumerate(freqs_hz):
        cfg = {"frequency_hz": float(f), "solver": {"type": "direct"},
               "excitation": {"mode": "monostatic", "theta_deg": theta_deg, "phi_deg": phi_deg, "polarizations": list(pols)},
               "outputs": {"save_currents": "none", "save_coefficients": {"every": coeff_every}, "save_rwg": True}}
        t0 = time.time()
        out = run_solver(solver, vertices, triangles, cfg, workdir, f"{name}_f{i}", threads)
        dt = time.time() - t0
        with h5py.File(out, "r") as h:
            na, npol = h["rcs/sigma_m2"].shape[:2]
            sig.append(np.asarray(h["rcs/sigma_m2"]))
            F.append(np.asarray(h["rcs/far_field_re"]) + 1j * np.asarray(h["rcs/far_field_im"]))
            C.append(np.asarray(h["currents/coefficients_re"]) + 1j * np.asarray(h["currents/coefficients_im"]))
            cidx = np.asarray(h["currents/coefficient_excitation_index"])
            if rwg is None:
                rwg = {k: np.asarray(h[f"mesh/rwg/{k}"]) for k in RWG_KEYS}
                tri = np.asarray(h["mesh/triangles"])
                verts = np.asarray(h["mesh/vertices"])
            secs.append(float(h["meta"].attrs["solve_seconds"]))
        per.append(np.full(na * npol, secs[-1] / (na * npol)))
    return dict(vertices=verts, sigma_m2=np.stack(sig), far_field=np.stack(F), coeff_exc_index=cidx, coeff=np.stack(C),
                solve_seconds=np.asarray(secs), solve_seconds_per_exc=np.stack(per)), rwg, tri


def make_synthetic_shard(path, solver, workdir, n_designs: int = 5, freqs_hz=(1.0e9,), phi_deg=np.arange(0.0, 181.0, 20.0),
                         theta0: float = 90.0, pols=("theta", "phi"), coeff_every: int = 4, subdivisions: int = 2,
                         seed: int = 0, splits: Optional[Sequence[str]] = None, threads: int = 2, radius_range=(0.06, 0.10),
                         stretch_range=(0.8, 1.3)):
    """Icospheres of different radii / ellipsoid stretches (fixed topology), solved at `freqs_hz`, written as one shard."""
    rng = np.random.default_rng(seed)
    designs, rwg_ref, tri_ref = [], None, None
    for i in range(n_designs):
        r = rng.uniform(*radius_range)
        s = rng.uniform(*stretch_range, size=3)
        s = s / s.mean()
        v, t = icosphere(r, subdivisions, tuple(s))
        res, rwg, tri = solve_icosphere_design(solver, v, t, freqs_hz, theta0, list(phi_deg), pols, coeff_every, workdir, f"d{i}",
                                               threads)
        if rwg_ref is None:
            rwg_ref, tri_ref = rwg, tri
        n_na = len(phi_deg)
        res["sigma_m2"] = res["sigma_m2"].reshape(len(freqs_hz), n_na, len(pols), 2)
        res["far_field"] = res["far_field"].reshape(len(freqs_hz), n_na, len(pols), 2)
        res.update(id=f"d{i:06d}", params=[r, *s], split=(splits[i] if splits else "train"))
        designs.append(res)
    write_shard(path, designs=designs, frequencies_hz=freqs_hz, theta_deg=[theta0] * len(phi_deg), phi_deg=phi_deg,
                polarizations=pols, triangles=tri_ref, rwg=rwg_ref, param_names=["radius", "sx", "sy", "sz"])
    return path
