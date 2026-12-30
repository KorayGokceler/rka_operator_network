"""Physics refinement dial: start from a surrogate prediction and spend a FIXED, SMALL number of Krylov iterations of
the real solver (rka_solve, dense MoM or MLFMA) before computing sigma. Measures, per budget m, the accuracy of
sigma (RMS dB vs the shard labels), of the co-polar monostatic far field and of the RWG coefficients (vs a dense LU
reference solve of the same mesh), for several starts: the model ("model"), zero ("cold") and the physical-optics
Galerkin projection ("po").

    python -m rka_surrogate.tools.refine_bench --shard mini.h5 --designs d000180 d000200 --freq-index 2 \\
        --run sweeps/minibench/anchor_T256_long/s0 --phi-every 6 --iters 0 1 2 5 10 20 \\
        --methods mom mlfma --krylov gmres bicgstab --starts model cold po --work work/ --out refine.json
    # merge result files, curves + iterations needed to reach current rel-L2 thresholds (10 %, 5 %)
    python -m rka_surrogate.tools.refine_bench analyze refine.json more.json --thresholds 0.10 0.05

Each (design, method, krylov, start, m) is one rka_solve run with `solver.initial_guess` = the start,
`max_iter` = m and a tolerance that cannot be met (so exactly m iterations are spent; GMRES restart >= m, i.e. the
m-th GMRES iterate). m = 0 is the start itself (far field evaluated in Python with the exact RWG far-field integral,
which reproduces the solver's to float precision). Matvec count of a refinement: GMRES m (+1 for the initial residual
of a non-zero start), BiCGStab 2m (+1). A refinement in production would skip the final true-residual check that
rka_solve does at the end of a GMRES cycle (one extra matvec, not counted).

Primary metric: the surface-current error, relative L2 error of the RWG coefficients ||x - x_ref|| / ||x_ref|| per
excitation (coef_rel_mean / coef_rel = mean / median over excitations); secondary: sigma RMS dB.
Output JSON: {"rows": [...], "summary": [...]}; rows carry design, method, krylov, start, m, matvecs, coef_rel_mean,
coef_rel, rms_db, rms_db_all, F_rel (median |F - F_ref| / |F_ref| of the co-polar monostatic far field), residual
(median final relative residual), solve_s (solver time per excitation) and per_exc arrays.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np
import torch

from ..constants import wavenumber
from ..farfield import far_field
from ..metrics import sigma_metrics
from ..rwg import RWG_KEYS, rwg_quadrature
from .meshgen import write_obj

UNREACHABLE_TOL = 1e-14
PROBE_TOL = 0.999999                 # m = 0 probe: any start with relative residual < 1 reports it with 0 iterations


# ------------------------------------------------------------------------------------------------ shard access
def load_design(shard: str, design: str, freq_index: int):
    """Mesh (float64 vertices, triangles, RWG dict), frequency and labels of one shard design.

    Returns dict(v, t, rwg, freq_hz, phi_deg (Na,), theta_deg, pols, sigma (Na, Np, 2), F (Na, Np, 2) complex)."""
    with h5py.File(shard, "r") as f:
        g = f["designs"][design]
        topo = g if "triangles" in g else f["topology"]                    # per-design ("own") or shared topology
        t = np.asarray(topo["triangles"], dtype=np.int64)
        rwg = {k: np.asarray(topo["rwg"][k], dtype=np.int64) for k in RWG_KEYS}
        v = np.asarray(g["vertices"], dtype=np.float64)
        freqs = np.asarray(f.attrs["frequencies_hz"], dtype=np.float64)
        pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f.attrs["polarizations"]]
        out = dict(v=v, t=t, rwg=rwg, freq_hz=float(freqs[freq_index]), phi_deg=np.asarray(f.attrs["phi_deg"], np.float64),
                   theta_deg=np.asarray(f.attrs["theta_deg"], np.float64), pols=pols,
                   sigma=np.asarray(g["sigma_m2"][freq_index], np.float64),
                   F=np.asarray(g["far_field_re"][freq_index], np.float64) + 1j * np.asarray(g["far_field_im"][freq_index]))
    return out


def excitation_arrays(phi_deg: Sequence[float], theta_deg: float, n_pol: int):
    """(theta, phi, pol) per excitation of a job with one theta and a phi list (e = i_phi * n_pol + i_pol)."""
    phi = np.repeat(np.asarray(phi_deg, np.float64), n_pol)
    return np.full(phi.size, float(theta_deg)), phi, np.tile(np.arange(n_pol), len(phi_deg))


# ------------------------------------------------------------------------------------------------ starts
def po_start(d: dict, theta, phi, pol) -> np.ndarray:
    from ..physics import po_coefficients_galerkin
    k = wavenumber(d["freq_hz"])
    return np.stack([po_coefficients_galerkin(d["v"], d["t"], d["rwg"], k, float(a), float(b), int(p))
                     for a, b, p in zip(theta, phi, pol)])


def model_start(run: str, d: dict, theta, phi, pol) -> np.ndarray:
    from ..export_guess import _batch_for
    from ..data import to_device
    from ..inference import load_model
    model, cfg = load_model(run, "cpu")
    batch = to_device(_batch_for(None, dict(cfg["data"]), d["v"].astype(np.float32), d["t"].astype(np.int32),
                                 {k: x.astype(np.int32) for k, x in d["rwg"].items()}, d["freq_hz"], theta, phi, pol), "cpu")
    with torch.no_grad():
        return model.predict_coefficients(batch)[0].numpy().astype(np.complex128)


def write_guess(path, coeff: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f["excitation_index"] = np.arange(coeff.shape[0], dtype=np.int32)
        f["coeff_re"] = coeff.real.astype(np.float64)
        f["coeff_im"] = coeff.imag.astype(np.float64)


# ------------------------------------------------------------------------------------------------ far field
def monostatic_far_field(d: dict, coef: np.ndarray, theta, phi) -> np.ndarray:
    """Exact far field (E, 2) complex of RWG coefficients (E, N) at the incidence directions (monostatic)."""
    t64 = torch.float64
    rwg = {k: torch.as_tensor(x)[None] for k, x in d["rwg"].items()}
    quad = rwg_quadrature(torch.as_tensor(d["v"], dtype=t64)[None], torch.as_tensor(d["t"])[None], rwg, dtype=t64)
    k = torch.tensor([wavenumber(d["freq_hz"])], dtype=t64)
    th = torch.as_tensor(np.deg2rad(theta), dtype=t64)[None]
    ph = torch.as_tensor(np.deg2rad(phi), dtype=t64)[None]
    with torch.no_grad():
        F = far_field(torch.as_tensor(coef, dtype=torch.complex128)[None], quad, k, th, ph)
    return F[0].numpy()


# ------------------------------------------------------------------------------------------------ solver runs
def make_job(mesh: str, freq_hz: float, theta_deg: float, phi_deg: Sequence[float], pols: Sequence[str], method: str,
             krylov: str, max_iter: int, tol: float, guess: Optional[str], restart: int = 50,
             preconditioner: str = "auto") -> dict:
    solver = {"type": krylov}
    if krylov != "direct":
        solver.update(restart=max(restart, max_iter), tol=tol, max_iter=max_iter, preconditioner=preconditioner)
        if guess:
            solver["initial_guess"] = str(guess)
    job = {"mesh": {"file": str(mesh), "scale": 1.0}, "frequency_hz": float(freq_hz), "formulation": {"type": "auto"},
           "method": method, "solver": solver,
           "excitation": {"mode": "monostatic", "theta_deg": float(theta_deg), "phi_deg": [float(p) for p in phi_deg],
                          "polarizations": list(pols)},
           "outputs": {"save_currents": "none", "save_coefficients": True, "save_rwg": True}}
    if method == "mlfma":
        job["mlfma"] = {"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"}
    return job


def run_solver(solver_bin: str, job: dict, out: Path, threads: int = 1, timeout: float = 1800.0) -> dict:
    """Run rka_solve; returns sigma (Na,Np,2), F (Na,Np,2) complex, coef (E,N) complex, iterations (E,), residual (E,)
    (final relative residual), seconds (E,) per excitation, setup_s, formulation, wall_s."""
    jp = out.with_suffix(".json")
    jp.write_text(json.dumps(job))
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r = subprocess.run([str(solver_bin), "--config", str(jp), "--output", str(out), "--threads", str(threads)],
                       capture_output=True, text=True, timeout=timeout, env=env, check=False)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"rka_solve failed ({r.returncode}): {r.stderr[-1500:]}")
    ev = [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]
    done = {e["excitation"]: e for e in ev if e.get("event") == "excitation_done"}
    setup = next((e for e in ev if e.get("event") == "setup"), {})
    n = len(done)
    with h5py.File(out, "r") as f:
        sig = np.asarray(f["rcs/sigma_m2"])
        F = np.asarray(f["rcs/far_field_re"]) + 1j * np.asarray(f["rcs/far_field_im"])
        idx = np.asarray(f["currents/coefficient_excitation_index"])
        cre, cim = np.asarray(f["currents/coefficients_re"]), np.asarray(f["currents/coefficients_im"])
        coef = np.zeros((n, cre.shape[1]), complex)
        coef[idx] = cre + 1j * cim
        its = np.asarray(f["convergence/iterations"])
    res = np.array([done[e]["residual"] for e in range(n)])
    sec = np.array([done[e]["seconds"] for e in range(n)])
    return dict(sigma=sig, F=F, coef=coef, iterations=its, residual=res, seconds=sec, wall_s=wall,
                formulation=setup.get("formulation"), method=setup.get("method"))


# ------------------------------------------------------------------------------------------------ metrics
def refine_metrics(coef: np.ndarray, F: np.ndarray, coef_ref: np.ndarray, F_ref: np.ndarray, sigma_label: np.ndarray,
                   theta, phi, pol) -> dict:
    """coef (E,N), F (E,2) complex, F_ref (E,2), sigma_label (E,2) m^2 -> sigma RMS dB (co-pol, > -80 dBsm; and both
    rx pols), median / mean relative errors of the co-polar far field and of the coefficients."""
    pol = np.asarray(pol, int)
    sig = 4.0 * math.pi * np.abs(F) ** 2
    m = sigma_metrics(sig[None], sigma_label[None], np.ones((1, len(pol)), bool), theta, phi, pol)
    e = np.arange(len(pol))
    fco, fco_ref = F[e, pol], F_ref[e, pol]
    f_rel = np.abs(fco - fco_ref) / np.maximum(np.abs(fco_ref), 1e-300)
    c_rel = np.linalg.norm(coef - coef_ref, axis=1) / np.maximum(np.linalg.norm(coef_ref, axis=1), 1e-300)
    with np.errstate(divide="ignore"):
        db_err = 10.0 * np.log10(np.maximum(sig[e, pol], 1e-12) / np.maximum(sigma_label[e, pol], 1e-12))
    return dict(rms_db=m["rms_db"], rms_db_all=m["rms_db_all"], F_rel=float(np.median(f_rel)),
                F_rel_mean=float(np.mean(f_rel)), coef_rel=float(np.median(c_rel)), coef_rel_mean=float(np.mean(c_rel)),
                per_exc=dict(db_err=db_err.tolist(), F_rel=f_rel.tolist(), coef_rel=c_rel.tolist()))


def matvec_count(krylov: str, m: int, nonzero_start: bool) -> int:
    if m == 0:
        return 0
    return (2 * m if krylov == "bicgstab" else m) + int(nonzero_start)


# ------------------------------------------------------------------------------------------------ benchmark
def bench_design(shard: str, design: str, freq_index: int, solver_bin: str, work: Path, run: Optional[str],
                 phi_idx: Sequence[int], iters: Sequence[int], methods: Sequence[str], krylovs: Sequence[str],
                 starts: Sequence[str], threads: int = 1, full_tol: float = 1e-3, log=print) -> list[dict]:
    work = Path(work) / f"{design}_f{freq_index}"
    work.mkdir(parents=True, exist_ok=True)
    d = load_design(shard, design, freq_index)
    phi_list = d["phi_deg"][list(phi_idx)]
    theta0 = float(np.unique(d["theta_deg"])[0])
    th, ph, pol = excitation_arrays(phi_list, theta0, len(d["pols"]))
    lab = d["sigma"][list(phi_idx)].reshape(-1, 2)                              # (E, 2): [angle, tx] -> rows
    mesh = write_obj(work / "mesh.obj", d["v"], d["t"])

    ref = run_solver(solver_bin, make_job(mesh, d["freq_hz"], theta0, phi_list, d["pols"], "mom", "direct", 1, 0.0, None),
                     work / "ref.h5", threads)
    with h5py.File(work / "ref.h5", "r") as f:                                   # solver RWG order == shard RWG order
        for k in RWG_KEYS:
            if not np.array_equal(np.asarray(f[f"mesh/rwg/{k}"]), d["rwg"][k]):
                raise RuntimeError(f"{design}: solver RWG ordering differs from the shard ({k})")
    x_ref, F_ref = ref["coef"], ref["F"].reshape(-1, 2)
    rows = [dict(design=design, method="mom", krylov="direct", start="-", m=-1, matvecs=-1,
                 **refine_metrics(x_ref, F_ref, x_ref, F_ref, lab, th, ph, pol),
                 residual=float(np.median(ref["residual"])), solve_s=float(np.mean(ref["seconds"])), formulation=ref["formulation"])]
    log(f"[refine] {design} f{freq_index}: reference LU vs shard labels rms {rows[0]['rms_db']:.4f} dB "
        f"({ref['formulation']}, N={x_ref.shape[1]}, E={len(pol)})")

    x0 = {}
    for s in starts:
        t0 = time.perf_counter()
        if s == "model":
            if not run:
                raise ValueError("start 'model' needs --run")
            x0[s] = model_start(run, d, th, ph, pol)
        elif s == "po":
            x0[s] = po_start(d, th, ph, pol)
        elif s == "cold":
            x0[s] = np.zeros_like(x_ref)
        else:
            raise ValueError(f"unknown start {s}")
        dt = time.perf_counter() - t0
        write_guess(work / f"guess_{s}.h5", x0[s])
        F0 = monostatic_far_field(d, x0[s], th, ph)
        r = dict(design=design, method="-", krylov="-", start=s, m=0, matvecs=0,
                 **refine_metrics(x0[s], F0, x_ref, F_ref, lab, th, ph, pol), residual=float("nan"), solve_s=dt / len(pol))
        if s != "cold":     # initial relative residual of the start (1 matvec): a tolerance it meets -> 0 iterations
            pr = run_solver(solver_bin, make_job(mesh, d["freq_hz"], theta0, phi_list, d["pols"], methods[0], "gmres", 1,
                                                 PROBE_TOL, work / f"guess_{s}.h5"), work / "probe.h5", threads)
            r["per_exc"]["residual"] = np.where(pr["iterations"] == 0, pr["residual"], np.nan).tolist()
            r["residual"] = float(np.nanmedian(r["per_exc"]["residual"])) if (pr["iterations"] == 0).any() else float("nan")
        rows.append(r)
        log(f"[refine] {design} start={s:5s} m=0: rms {r['rms_db']:.3f} dB  F_rel {r['F_rel']:.3f}  coef_rel {r['coef_rel']:.3f}")

    for method in methods:
        for kry in krylovs:
            for s in starts:
                for m in [i for i in iters if i > 0]:
                    out = work / f"{method}_{kry}_{s}_m{m}.h5"
                    sol = run_solver(solver_bin, make_job(mesh, d["freq_hz"], theta0, phi_list, d["pols"], method, kry, m,
                                                          UNREACHABLE_TOL, work / f"guess_{s}.h5"), out, threads)
                    r = dict(design=design, method=method, krylov=kry, start=s, m=m,
                             matvecs=matvec_count(kry, m, s != "cold"),
                             **refine_metrics(sol["coef"], sol["F"].reshape(-1, 2), x_ref, F_ref, lab, th, ph, pol),
                             residual=float(np.median(sol["residual"])), solve_s=float(np.mean(sol["seconds"])),
                             iterations=float(np.mean(sol["iterations"])), formulation=sol["formulation"])
                    r["per_exc"]["residual"] = sol["residual"].tolist()
                    rows.append(r)
                    out.unlink(missing_ok=True)
                    log(f"[refine] {design} {method:5s} {kry:8s} start={s:5s} m={m:3d}: rms {r['rms_db']:.3f} dB  "
                        f"F_rel {r['F_rel']:.4f}  coef_rel {r['coef_rel']:.4f}  res {r['residual']:.2e}")
                # full solve to the production tolerance from this start (iterations = the cost of "full MLFMA")
                if full_tol > 0:
                    sol = run_solver(solver_bin, make_job(mesh, d["freq_hz"], theta0, phi_list, d["pols"], method, kry, 1000,
                                                          full_tol, work / f"guess_{s}.h5"), work / "full.h5", threads)
                    r = dict(design=design, method=method, krylov=kry, start=s, m=-1, full_tol=full_tol,
                             matvecs=-1, iterations=float(np.mean(sol["iterations"])),
                             **refine_metrics(sol["coef"], sol["F"].reshape(-1, 2), x_ref, F_ref, lab, th, ph, pol),
                             residual=float(np.median(sol["residual"])), solve_s=float(np.mean(sol["seconds"])))
                    rows.append(r)
                    log(f"[refine] {design} {method:5s} {kry:8s} start={s:5s} full tol {full_tol:g}: "
                        f"{r['iterations']:.1f} its, rms {r['rms_db']:.3f} dB, coef_rel {r['coef_rel']:.4f}")
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Mean over designs of each (method, krylov, start, m) (m = -1: full solve to tol / the LU reference)."""
    keys = sorted({(r["method"], r["krylov"], r["start"], r["m"]) for r in rows}, key=lambda k: (k[0], k[1], k[2], k[3]))
    out = []
    for k in keys:
        rs = [r for r in rows if (r["method"], r["krylov"], r["start"], r["m"]) == k]
        s = dict(method=k[0], krylov=k[1], start=k[2], m=k[3], n_designs=len(rs))
        for f in ("matvecs", "coef_rel_mean", "coef_rel", "rms_db", "rms_db_all", "F_rel", "F_rel_mean", "residual", "solve_s",
                  "iterations"):
            vals = [r[f] for r in rs if f in r and r[f] is not None and np.isfinite(r[f])]
            s[f] = float(np.mean(vals)) if vals else float("nan")
        out.append(s)
    return out


def residual_indicator(rows: list[dict], start: str = "model") -> dict:
    """Is the start's initial relative residual (ONE matvec) an error indicator? Spearman rank correlation, over all
    excitations of all designs, of the m = 0 residual with the current error (coef_rel) and with |sigma dB error|."""
    from scipy.stats import spearmanr
    res, ce, de = [], [], []
    for r in rows:
        if r["start"] == start and r["m"] == 0 and "residual" in r.get("per_exc", {}):
            res += r["per_exc"]["residual"]
            ce += r["per_exc"]["coef_rel"]
            de += [abs(x) for x in r["per_exc"]["db_err"]]
    res, ce, de = map(np.asarray, (res, ce, de))
    ok = np.isfinite(res) & np.isfinite(de)
    if ok.sum() < 3:
        return {}
    return dict(start=start, n=int(ok.sum()), spearman_coef=float(spearmanr(res[ok], ce[ok]).statistic),
                spearman_abs_db=float(spearmanr(res[ok], de[ok]).statistic),
                residual_median=float(np.median(res[ok])))


def merge_rows(*row_lists) -> list[dict]:
    """Concatenate rows of several runs; the first row of each (design, method, krylov, start, m) wins (the m = 0 rows
    and the LU reference are recomputed by every run)."""
    seen, out = set(), []
    for rows in row_lists:
        for r in rows:
            k = (r["design"], r["method"], r["krylov"], r["start"], r["m"], r.get("full_tol"))
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


def iterations_to_threshold(rows: list[dict], thresholds=(0.10, 0.05), method: str = "mlfma", krylov: str = "gmres",
                            key: str = "coef_rel") -> list[dict]:
    """Smallest budget m on the measured grid at which the current error (per-excitation rel-L2) is <= thr.

    Per (start, thr): `m_mean` = first m where the mean over all excitations of all designs is <= thr; `m_p50` /
    `m_p90` / `m_max` = percentiles over excitations of each excitation's first m (inf if not reached on the grid);
    `its_full` = mean iterations of the full solve to tol from that start (cost reference)."""
    out = []
    starts = sorted({r["start"] for r in rows if r["m"] >= 0 and r["start"] != "-"})
    for st in starts:
        curve = {}
        for r in rows:
            if r["start"] == st and r["m"] >= 0 and (r["m"] == 0 or (r["method"] == method and r["krylov"] == krylov)):
                curve.setdefault(r["m"], {})[r["design"]] = np.asarray(r["per_exc"][key], float)
        designs = sorted(set.intersection(*[set(v) for v in curve.values()])) if curve else []
        ms = sorted(m for m in curve if all(dz in curve[m] for dz in designs))
        if not designs or not ms:
            continue
        E = np.stack([np.concatenate([curve[m][dz] for dz in designs]) for m in ms])      # (n_m, n_exc)
        full = [r["iterations"] for r in rows if r["start"] == st and r["m"] < 0 and r["method"] == method
                and r["krylov"] == krylov and "iterations" in r and r["design"] in designs]
        for thr in thresholds:
            ok = E <= thr
            first = np.where(ok.any(0), np.asarray(ms)[np.argmax(ok, 0)], np.inf)
            mean_ok = [m for m, row in zip(ms, E) if row.mean() <= thr]
            out.append(dict(start=st, threshold=thr, designs=designs, n_exc=int(E.shape[1]), grid=ms,
                            m_mean=float(mean_ok[0]) if mean_ok else float("inf"),
                            m_p50=float(np.percentile(first, 50, method="higher")),
                            m_p90=float(np.percentile(first, 90, method="higher")),
                            m_max=float(first.max()), its_full=float(np.mean(full)) if full else float("nan")))
    return out


def format_table(summary: list[dict]) -> str:
    lines = ["| method | krylov | start | m | matvecs | current rel-L2 mean % | median % | sigma RMS dB | F rel median | residual |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        m = "full" if s["m"] < 0 else str(s["m"])
        if s["m"] < 0 and np.isfinite(s.get("iterations", float("nan"))):
            m = f"full ({s['iterations']:.1f} its)"
        lines.append(f"| {s['method']} | {s['krylov']} | {s['start']} | {m} | {s['matvecs']:.0f} | {100 * s['coef_rel_mean']:.1f} | "
                     f"{100 * s['coef_rel']:.1f} | {s['rms_db']:.3f} | {s['F_rel']:.4f} | {s['residual']:.2e} |")
    return "\n".join(lines)


def analyze_main(argv) -> None:
    ap = argparse.ArgumentParser(description="merge refine_bench result files; curves and iterations to thresholds")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.10, 0.05])
    ap.add_argument("--method", default="mlfma")
    ap.add_argument("--krylov", default="gmres")
    ap.add_argument("--out", default=None, help="write the merged rows + tables as JSON")
    a = ap.parse_args(argv)
    rows = merge_rows(*[json.load(open(f))["rows"] for f in a.files])
    summ = summarize(rows)
    thr = iterations_to_threshold(rows, a.thresholds, a.method, a.krylov)
    print(format_table(summ))
    print("\n| start | current rel-L2 <= | m (mean over exc.) | m p50 | m p90 | m max | full solve its (tol 1e-3) |")
    print("|---|---|---|---|---|---|---|")
    for t in thr:
        print(f"| {t['start']} | {100 * t['threshold']:.0f} % | {t['m_mean']:g} | {t['m_p50']:g} | {t['m_p90']:g} | "
              f"{t['m_max']:g} | {t['its_full']:.1f} |")
    ind = {s: residual_indicator(rows, s) for s in ("model", "po")}
    print("\nresidual indicator:", json.dumps(ind))
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": rows, "summary": summ, "thresholds": thr, "indicator": ind}, indent=1))


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "analyze":
        return analyze_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--designs", nargs="+", required=True)
    ap.add_argument("--freq-index", type=int, default=0)
    ap.add_argument("--run", default=None, help="trained model (run dir / checkpoint) for the 'model' start")
    ap.add_argument("--solver", default=os.environ.get("RKA_SOLVER_PATH"), help="rka_solve binary")
    ap.add_argument("--phi-every", type=int, default=6, help="use every k-th phi angle of the shard (both pols)")
    ap.add_argument("--iters", nargs="+", type=int, default=[0, 1, 2, 5, 10, 20])
    ap.add_argument("--methods", nargs="+", default=["mom", "mlfma"])
    ap.add_argument("--krylov", nargs="+", default=["gmres"])
    ap.add_argument("--starts", nargs="+", default=["model", "cold", "po"])
    ap.add_argument("--full-tol", type=float, default=1e-3, help="also solve to this tolerance (0: skip)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.solver:
        ap.error("give --solver or set RKA_SOLVER_PATH")
    torch.set_num_threads(a.threads)
    with h5py.File(a.shard, "r") as f:
        n_phi = len(f.attrs["phi_deg"])
    phi_idx = list(range(0, n_phi, a.phi_every))
    rows = []
    for des in a.designs:
        rows += bench_design(a.shard, des, a.freq_index, a.solver, Path(a.work), a.run, phi_idx, a.iters, a.methods,
                             a.krylov, a.starts, a.threads, a.full_tol)
        summ = summarize(rows)
        ind = residual_indicator(rows) if "model" in a.starts else {}
        Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows, "summary": summ, "indicator": ind}, indent=1))
    print(format_table(summarize(rows)))


if __name__ == "__main__":
    main()
