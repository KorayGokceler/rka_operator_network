"""Baseline check: the UNMORPHED PRIME (closed duct) at one frequency against the Austin RCS measurement.

    python -m rka_py.datagen.baseline --freq-ghz 5.12 --out baseline_5p12 [--phi-step 1] [--threads 8]

Solves the scale model (x0.0155, mesh edge lambda/10) with dense MoM + LU (all excitations share one factorisation;
N ~ 18k at 5.12 GHz: ~10 min on 8 cores, ~6 GB), downloads ``IVA-Reference Data.zip`` of the Austin benchmark suite
(UT Austin CEM group, see basemesh.py for the notice) and prints the Austin average error (both curves thresholded at
max(reference) - 80 dB, mean |difference| in dB) for VV = sigma_theta,theta and HH = sigma_phi,phi against the
measurement (``meas.m1_rcs*.{V,H}.txt``; columns: frequency, theta, phi, RCS in dBsm) and the reference simulation
(``ref_rcs*``).  Acceptance of the plan (phase 1): <~ 1 dB against the measurement.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from ..geometry import write_obj
from ..io.results import ResultFile, sigma_to_dbsm
from .basemesh import AUSTIN_BASE_URL, build_base_mesh, default_cache_dir
from .profiles import C0, get_profile
from .run_design import solver_path

REF_ZIP = "Problem IV-PRIME Aircrafts/Problem Set IVA-PEC Closed-Duct PRIME Aircrafts/IVA-Reference Data.zip"

__all__ = ["austin_error", "austin_phi_to_ours", "load_austin", "main"]


def austin_error(phi_s: np.ndarray, s_db: np.ndarray, phi_r: np.ndarray, r_db: np.ndarray) -> float:
    """Austin average error: both curves floored at max(ref) - 80 dB, mean |difference| on the reference grid."""
    s = np.interp(phi_r, phi_s, s_db)
    th = r_db.max() - 80.0
    return float(np.mean(np.abs(np.maximum(s, th) - np.maximum(r_db, th))))


def fetch_reference(dest: Path) -> Path:
    ref = dest / "ref"
    if not list(ref.glob("*.txt")):
        ref.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(AUSTIN_BASE_URL + urllib.parse.quote(REF_ZIP), timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(ref)
    return ref


def austin_phi_to_ours(phi_austin: np.ndarray) -> np.ndarray:
    """Austin's phi (0 deg = nose-on) in our frame (the IGES frame: nose at the smallest x, so phi = 0 deg is
    tail-on and 180 deg nose-on): phi_ours = 180 - phi_austin.  Without this mapping the curves are mirrored
    (PRIME 2.58 GHz: 5.1 / 3.5 dB Austin error for VV / HH instead of 0.5 / 0.6 dB)."""
    return 180.0 - np.asarray(phi_austin, dtype=float)


def load_austin(ref_dir: Path, kind: str, pol: str, freq_hz: float):
    """(phi in OUR frame, ascending; dBsm; file name) of the Austin file of ``kind`` (``meas.m1_rcs`` / ``ref_rcs``)
    and polarization (``V`` / ``H``) whose frequency matches ``freq_hz`` within 1 %."""
    for f in sorted(glob.glob(str(ref_dir / "**" / f"{kind}*.{pol}.txt"), recursive=True)):
        d = np.loadtxt(f)
        if abs(d[0, 0] - freq_hz) / freq_hz < 0.01:
            phi = austin_phi_to_ours(d[:, 2])
            o = np.argsort(phi)
            return phi[o], d[o, 3], os.path.basename(f)
    return None


def run_baseline(freq_ghz: float, out_dir: str | Path, *, phi_step: float = 1.0, threads: int = 8,
                 edge_mm: float | None = None, cache_dir: str | Path | None = None, solve: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = freq_ghz * 1e9
    edge = (edge_mm * 1e-3) if edge_mm else C0 / f / 10.0
    prof = get_profile("pilot", frequencies_hz=[f], mesh_edge_m=edge, phi_step=phi_step, threads=threads)
    bm = build_base_mesh(prof, cache_dir or default_cache_dir())
    mesh = out / "prime_baseline.obj"
    write_obj(str(mesh), bm.vertices, bm.triangles)
    job = {"mesh": {"file": str(mesh.resolve()), "scale": 1.0}, "frequency_hz": f, "formulation": {"type": "auto"},
           "method": "mom", "solver": {"type": "direct"},
           "excitation": {"mode": "monostatic", "theta_deg": 90.0,
                          "phi_deg": {"start": 0.0, "stop": 180.0, "step": phi_step}, "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none"}}
    (out / "job.json").write_text(json.dumps(job, indent=1))
    h5 = out / "result.h5"
    if solve:
        env = dict(os.environ, OMP_NUM_THREADS=str(threads))
        subprocess.run([solver_path(), "--config", str(out / "job.json"), "--output", str(h5), "--threads", str(threads)],
                       check=True, env=env, stdout=open(out / "solver.jsonl", "w"))
    ref = fetch_reference(out)
    res: dict = {"freq_ghz": freq_ghz, "n_unknowns": bm.info.get("n_unknowns"), "edge_mm": edge * 1e3, "errors_db": {}}
    with ResultFile(h5) as rf:
        phi = rf.phi_deg
        sig = rf.sigma_m2()                       # (Na, Np, 2)
    series = {"V": sigma_to_dbsm(sig[:, 0, 0]), "H": sigma_to_dbsm(sig[:, 1, 1])}   # VV = theta-theta, HH = phi-phi
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for a, pol, lab in zip(ax, ("V", "H"), ("VV (sigma_theta,theta)", "HH (sigma_phi,phi)")):
        a.plot(phi, series[pol], lw=1.3, label="RKA")
        for kind, style, name in (("ref_rcs", "k--", "Austin reference"), ("meas.m1_rcs", "r:", "Austin measurement")):
            got = load_austin(ref, kind, pol, f)
            if got:
                p, d, fname = got
                e = austin_error(phi, series[pol], p, d)
                res["errors_db"][f"{pol}:{name}"] = e
                a.plot(p, d, style, lw=1.0, label=f"{name} ({e:.2f} dB)")
        a.set(ylabel="dBsm", title=f"PRIME closed duct {freq_ghz} GHz {lab}")
        a.grid(alpha=0.3)
        a.legend()
    ax[1].set_xlabel("phi (deg), theta = 90")
    fig.tight_layout()
    fig.savefig(out / "baseline.png", dpi=90)
    (out / "baseline.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rka_py.datagen.baseline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freq-ghz", type=float, default=5.12)
    ap.add_argument("--out", default="baseline")
    ap.add_argument("--phi-step", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--edge-mm", type=float, default=None, help="mesh edge (default lambda/10)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-solve", action="store_true", help="reuse <out>/result.h5")
    a = ap.parse_args(argv)
    res = run_baseline(a.freq_ghz, a.out, phi_step=a.phi_step, threads=a.threads, edge_mm=a.edge_mm,
                       cache_dir=a.cache_dir, solve=not a.no_solve)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
