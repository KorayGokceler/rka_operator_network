"""Warm-start benchmark: how much Krylov (MLFMA / dense GMRES) work does a surrogate initial guess save?

For designs of a shard (mesh, RWG ordering and labels as stored) and one frequency, this tool writes the design mesh and
rka_solve jobs (monostatic, a contiguous window of the shard's excitations) and solves the same excitations with
different initial guesses (`solver.initial_guess`, docs/contracts/solver_cli.md):

    cold       x0 = 0 for every excitation (a guess file of zeros: GMRES skips the x0 matvec, the built-in warm start
               is suppressed)
    builtin    no guess file: rka_solve's own warm start (previous solution of the same polarisation, if the RHS moved
               by less than 70 %)
    po         Galerkin projection of the Physical-Optics current (physics.po_coefficients_galerkin)
    model      the trained surrogate's coefficients (export_guess)
    model_first  model guess only for the first excitation of each polarisation, builtin warm start afterwards
    model_rs   model scaled by the residual-optimal complex scalar  argmin_a ||b - a Z g||           (+1 matvec)
    ls_mp      residual least squares over {model, previous solution}                                   (+1 matvec)
    ls_mpp     residual least squares over {model, PO, previous solution}                               (+2 matvecs)
    noise_XX   truth + complex white noise with relative norm XX %          (model-independent reference curve)
    mdir_XX    truth + XX % of the model's own error direction (x + s ||x|| (m - x)/||m - x||)
    podir_XX   truth + XX % of the PO error direction

"truth" is a direct-LU solve of the same mesh (method mom, solver direct; `--reference mlfma` for large N: MLFMA at
tol 1e-6), checked against the shard coefficients and labels. The residual-space quantities need the dense impedance matrix: a small C++ helper (tools/zdump.cpp) is built
against an existing rka build tree; without it those variants (and r0) are skipped. "previous solution" is the exact
solution of the previous excitation of the same polarisation in the window (the solver's converged one differs by tol).

Recorded per (run, excitation): Krylov iterations (= MLFMA matvecs inside GMRES), an estimate of all matvecs
(+ x0 residual, restarts, final true-residual check), solver seconds, final residual, the guess's relative coefficient
error and relative residual r0 = ||b - Z g|| / ||b||; per run: setup seconds and the RMS dB difference of sigma against
the shard labels.

    OMP_NUM_THREADS=1 python -m rka_surrogate.tools.warmstart_bench --shard mini.h5 --designs d000180 d000200 \\
        --freq-index 2 --phi 30:50 --run .../anchor_T256_long/s0 --out bench_dir [--methods mlfma mom] [--tols 1e-3 1e-4]
    python -m rka_surrogate.tools.warmstart_bench --summarize bench_dir         # tables + fit from records.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

RWG_KEYS = ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")
C0 = 299792458.0
REPO = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------------------------------------ case / mesh
def parse_phi(spec: str) -> np.ndarray:
    """'30:50' -> phi indices 30..49; '0:90:4' -> stride 4; '3,5,9' -> explicit."""
    if ":" in spec:
        parts = [int(p) for p in spec.split(":")]
        return np.arange(*parts)
    return np.array([int(p) for p in spec.split(",")])


def load_case(shard: str, design: str, freq_index: int, phi_idx: Sequence[int]) -> dict:
    """Mesh (as solved), RWG ordering, labels of one design / frequency restricted to the phi window."""
    with h5py.File(shard, "r") as f:
        g = f["designs"][design]
        if "triangles" in g:
            tri = np.asarray(g["triangles"], np.int32)
            rwg = {k: np.asarray(g[f"rwg/{k}"], np.int32) for k in RWG_KEYS}
        else:
            tri = np.asarray(f["topology/triangles"], np.int32)
            rwg = {k: np.asarray(f[f"topology/rwg/{k}"], np.int32) for k in RWG_KEYS}
        v = np.asarray(g["vertices"], np.float64)
        freq = float(f.attrs["frequencies_hz"][freq_index])
        theta_all = np.asarray(f.attrs["theta_deg"], np.float64)
        phi_all = np.asarray(f.attrs["phi_deg"], np.float64)
        pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f.attrs["polarizations"]]
        sigma = np.asarray(g["sigma_m2"][freq_index], np.float64)                     # (Na, Np, 2)
        cidx = np.asarray(g["coeff_exc_index"], np.int64)
        cre, cim = g["coeff_re"][freq_index], g["coeff_im"][freq_index]
        coeff = np.asarray(cre, np.float64) + 1j * np.asarray(cim, np.float64)        # (Nc, N)
        split = g.attrs.get("split", "")
        split = split.decode() if isinstance(split, bytes) else str(split)
    phi_idx = np.asarray(phi_idx, np.int64)
    if np.unique(theta_all).size != 1:
        raise ValueError("benchmark expects a fixed-theta shard (theta is one value per family)")
    npol = len(pols)
    gexc = (phi_idx[:, None] * npol + np.arange(npol)[None, :]).ravel()              # global excitation per job exc
    return dict(design=design, split=split, freq_index=int(freq_index), freq_hz=freq, vertices=v, triangles=tri,
                rwg=rwg, theta_deg=float(theta_all[0]), phi_idx=phi_idx, phi_deg=phi_all[phi_idx], pols=pols,
                global_exc=gexc, sigma_label=sigma[phi_idx], label_coeff_index=cidx, label_coeff=coeff)


def exc_arrays(case: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(theta, phi, pol) per job excitation (e = i_phi_local * Np + i_pol, solver_cli.md)."""
    npol = len(case["pols"])
    phi = np.repeat(case["phi_deg"], npol)
    pol = np.tile(np.arange(npol), case["phi_deg"].size)
    return np.full(phi.size, case["theta_deg"]), phi, pol


def write_obj(path: Path, v: np.ndarray, t: np.ndarray) -> Path:
    with open(path, "w") as fh:
        for p in v:
            fh.write(f"v {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n")
        for tt in t:
            fh.write(f"f {tt[0] + 1} {tt[1] + 1} {tt[2] + 1}\n")
    return path


def job_config(case: dict, mesh: Path, *, method: str, tol: float, solver: str = "gmres", guess: Optional[Path] = None,
               save_coefficients=False, save_rwg: bool = False, restart: int = 50, max_iter: int = 400,
               preconditioner: str = "auto", mlfma: Optional[dict] = None) -> dict:
    s = {"type": solver, "restart": restart, "tol": tol, "max_iter": max_iter, "preconditioner": preconditioner}
    if guess is not None:
        s["initial_guess"] = str(guess)
    job = {"mesh": {"file": str(mesh), "scale": 1.0}, "frequency_hz": case["freq_hz"], "formulation": {"type": "auto"},
           "method": method, "solver": s,
           "excitation": {"mode": "monostatic", "theta_deg": case["theta_deg"], "phi_deg": [float(p) for p in case["phi_deg"]],
                          "polarizations": case["pols"]},
           "outputs": {"save_currents": "none", "save_coefficients": save_coefficients, "save_rwg": save_rwg}}
    if method == "mlfma":
        job["mlfma"] = mlfma or {"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"}
    return job


# ------------------------------------------------------------------------------------------------ solver runs
def find_solver(explicit: Optional[str] = None) -> Optional[str]:
    for p in (explicit, os.environ.get("RKA_SOLVER_PATH"), shutil.which("rka_solve")):
        if p and Path(p).is_file():
            return str(p)
    cands = sorted(REPO.glob("build/*/apps/rka_solve/rka_solve"), key=lambda p: p.stat().st_mtime)
    return str(cands[-1]) if cands else None


def run_solver(solver: str, job: dict, workdir: Path, name: str, threads: int = 1) -> dict:
    """Run rka_solve; returns events + result arrays (iterations, residual histories, sigma, coefficients, rwg)."""
    workdir.mkdir(parents=True, exist_ok=True)
    jp, out = workdir / f"{name}.job.json", workdir / f"{name}.h5"
    jp.write_text(json.dumps(job, indent=1))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    t0 = time.monotonic()
    r = subprocess.run([solver, "--config", str(jp), "--output", str(out), "--threads", str(threads)],
                       capture_output=True, text=True, env=env, check=False)
    wall = time.monotonic() - t0
    if r.returncode != 0:
        raise RuntimeError(f"rka_solve {name} failed ({r.returncode}): {r.stderr[-800:]}")
    events = [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")]
    done = {int(e["excitation"]): e for e in events if e.get("event") == "excitation_done"}
    res: dict = {"wall": wall, "stderr": r.stderr[-2000:]}
    with h5py.File(out, "r") as f:
        meta = dict(f["meta"].attrs)
        res["total_seconds"] = float(meta.get("total_seconds", wall))
        res["formulation"] = str(meta.get("formulation", ""))
        res["method"] = str(meta.get("method", ""))
        res["iterations"] = np.asarray(f["convergence/iterations"], np.int64)
        resid, off = np.asarray(f["convergence/residuals"]), np.asarray(f["convergence/offsets"])
        res["histories"] = [resid[off[e]:off[e + 1]] for e in range(off.size - 1)]
        res["sigma"] = np.asarray(f["rcs/sigma_m2"])
        if "currents/coefficients_re" in f:
            res["coeff_index"] = np.asarray(f["currents/coefficient_excitation_index"], np.int64)
            res["coeff"] = np.asarray(f["currents/coefficients_re"]) + 1j * np.asarray(f["currents/coefficients_im"])
        if "mesh/rwg/edge_v0" in f:
            res["rwg"] = {k: np.asarray(f[f"mesh/rwg/{k}"], np.int32) for k in RWG_KEYS}
            res["triangles"] = np.asarray(f["mesh/triangles"], np.int32)
    n = res["iterations"].size
    res["seconds"] = np.array([float(done[e]["seconds"]) if e in done else np.nan for e in range(n)])
    res["final_residual"] = np.array([float(done[e]["residual"]) if e in done else np.nan for e in range(n)])
    res["setup_seconds"] = max(res["total_seconds"] - float(np.nansum(res["seconds"])), 0.0)
    out.unlink(missing_ok=True)                       # results are kept in records.jsonl; the h5 is not needed
    return res


def write_guess(path: Path, exc_index: np.ndarray, coeff: np.ndarray) -> Path:
    with h5py.File(path, "w") as f:
        f["excitation_index"] = np.asarray(exc_index, np.int32)
        f["coeff_re"] = np.ascontiguousarray(coeff.real, dtype=np.float64)
        f["coeff_im"] = np.ascontiguousarray(coeff.imag, dtype=np.float64)
    return path


def iterations_to(history: np.ndarray, tol: float) -> int:
    """Iterations until the (implicit) relative residual first reaches tol (0 if the guess already does)."""
    h = np.asarray(history)
    hit = np.nonzero(h <= tol)[0]
    return int(hit[0] + 1) if hit.size else int(h.size)


def matvec_estimate(iterations: int, nonzero_guess: bool, restart: int = 50) -> int:
    """Operator applications of rka_solve's GMRES: Krylov iterations + x0 residual (nonzero x0) + one true residual at
    every restart and at convergence (verify_true_residual)."""
    if iterations == 0:
        return int(nonzero_guess)
    return int(iterations + int(nonzero_guess) + int(np.ceil(iterations / restart)))


# ------------------------------------------------------------------------------------------------ dense helpers
def build_zdump(build_dir: Optional[str], out_dir: Path) -> Optional[str]:
    """Compile tools/zdump.cpp against an rka build tree (static libs) -> path of the binary, or None."""
    src = Path(__file__).with_name("zdump.cpp")
    exe = out_dir / "zdump"
    if exe.is_file():
        return str(exe)
    cands = [Path(build_dir)] if build_dir else []
    sol = find_solver()
    if sol:
        cands.append(Path(sol).parents[2])
    for b in cands:
        libs = [b / "core/mom/librka_mom.a", b / "core/quadrature/librka_quadrature.a", b / "core/geometry/librka_geometry.a"]
        if not all(p.is_file() for p in libs):
            continue
        cxx = os.environ.get("CXX", "c++")
        inc = [f"-I{REPO / 'core' / m / 'include'}" for m in ("common", "geometry", "mom", "quadrature")]
        cmd = [cxx, "-O2", "-std=gnu++20", "-fopenmp", "-march=native", *inc, "-isystem", "/usr/include/eigen3", str(src),
               *map(str, libs), "-o", str(exe)]
        if subprocess.run(cmd, capture_output=True, check=False).returncode == 0:
            return str(exe)
    return None


def dense_matrix(zdump: str, mesh: Path, freq_hz: float, path: Path, threads: int = 1) -> np.ndarray:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    r = subprocess.run([zdump, str(mesh), repr(float(freq_hz)), str(path)], capture_output=True, text=True, env=env, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"zdump failed: {r.stderr[-500:]}")
    n = int(json.loads(r.stdout.strip().splitlines()[-1])["n_unknowns"])
    Z = np.fromfile(path, np.complex128).reshape(n, n).T          # column-major on disk
    path.unlink(missing_ok=True)
    return np.ascontiguousarray(Z)


def rel_err(g: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Row-wise ||g - x|| / ||x||."""
    return np.linalg.norm(g - x, axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-300)


def ls_combine(ZG: np.ndarray, G: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """argmin_c ||b - sum_i c_i Z g_i||  ->  (sum_i c_i g_i, c). ZG, G: (k, N) rows; b: (N,)."""
    c, *_ = np.linalg.lstsq(ZG.T, b, rcond=None)
    return c @ G, c


def synthetic_guess(x: np.ndarray, level: float, rng: np.random.Generator, direction: Optional[np.ndarray] = None) -> np.ndarray:
    """x + level * ||x|| * d/||d|| per row; d = complex white noise, or the given error direction (e.g. model - x)."""
    if direction is None:
        d = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    else:
        d = np.asarray(direction, dtype=complex)
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    nd = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-300)
    return x + level * nx * d / nd


def prev_index(n_exc: int, npol: int) -> np.ndarray:
    """Previous excitation of the same polarisation in the job's order (-1 for the first of each polarisation)."""
    e = np.arange(n_exc)
    return np.where(e >= npol, e - npol, -1)


def sigma_rms_db(sig: np.ndarray, ref: np.ndarray, floor_db: float = -60.0) -> tuple[float, float]:
    """(RMS, max) |dB difference| of co-polar sigma (Na, Np, 2) vs reference."""
    npol = sig.shape[1]
    co = np.stack([sig[:, p, p] for p in range(npol)], 1)
    cr = np.stack([ref[:, p, p] for p in range(npol)], 1)
    d = 10 * np.log10(np.maximum(co, 10 ** (floor_db / 10))) - 10 * np.log10(np.maximum(cr, 10 ** (floor_db / 10)))
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d)))


# ------------------------------------------------------------------------------------------------ guesses
def model_guess(run: str, case: dict, device: str = "cpu") -> tuple[np.ndarray, float]:
    import torch
    from ..export_guess import _batch_for
    from ..data import to_device
    from ..inference import load_model

    torch.set_num_threads(1)
    model, cfg = load_model(run, device)
    th, ph, pol = exc_arrays(case)
    t0 = time.monotonic()
    batch = to_device(_batch_for(None, dict(cfg["data"]), case["vertices"], case["triangles"], case["rwg"],
                                 case["freq_hz"], th, ph, pol), device)
    with torch.no_grad():
        coeff = model.predict_coefficients(batch)[0].numpy().astype(np.complex128)
    return coeff, time.monotonic() - t0


def po_guess(case: dict) -> np.ndarray:
    from ..physics import po_coefficients_galerkin

    th, ph, pol = exc_arrays(case)
    k = 2 * np.pi * case["freq_hz"] / C0
    return np.stack([po_coefficients_galerkin(case["vertices"], case["triangles"], case["rwg"], k, float(a), float(b), int(p))
                     for a, b, p in zip(th, ph, pol)])


# ------------------------------------------------------------------------------------------------ benchmark
def bench_case(case: dict, solver: str, out: Path, *, run: Optional[str], methods: Sequence[str], tols: Sequence[float],
               levels: Sequence[float], zdump: Optional[str], dense_variants: Sequence[str], threads: int = 1,
               all_tol_variants: Sequence[str] = (), reference: str = "lu", reference_tol: float = 1e-6,
               seed: int = 0, variants: Optional[Sequence[str]] = None, log=None) -> list[dict]:
    """All runs of one (design, frequency): returns per-run records (with per-excitation arrays as lists)."""
    log = log or (lambda *a: print(*a, flush=True))
    tag = f"{case['design']}_f{case['freq_index']}"
    wd = out / tag
    wd.mkdir(parents=True, exist_ok=True)
    mesh = write_obj(wd / "mesh.obj", case["vertices"], case["triangles"])
    npol = len(case["pols"])
    n_exc = case["global_exc"].size
    eidx = np.arange(n_exc)

    # ---- reference: direct LU on the same mesh, all coefficients + RWG ordering
    if reference == "lu":
        rjob = job_config(case, mesh, method="mom", tol=1e-6, solver="direct", save_coefficients=True, save_rwg=True)
    else:                                   # large N: tight-tolerance MLFMA as "truth" (LU would need 16 N^2 bytes)
        rjob = job_config(case, mesh, method="mlfma", tol=reference_tol, save_coefficients=True, save_rwg=True,
                          max_iter=2000)
    ref = run_solver(solver, rjob, wd, "reference", threads)
    same_rwg = all(np.array_equal(ref["rwg"][k], case["rwg"][k]) for k in RWG_KEYS)
    same_tri = np.array_equal(ref["triangles"], case["triangles"])
    X = ref["coeff"][np.argsort(ref["coeff_index"])]                           # (E, N) exact
    ref_db = sigma_rms_db(ref["sigma"], case["sigma_label"])
    lab = {int(e): i for i, e in enumerate(case["label_coeff_index"])}
    stored = [(j, lab[int(g)]) for j, g in enumerate(case["global_exc"]) if int(g) in lab]
    coef_vs_label = float(np.max([rel_err(X[j], case["label_coeff"][i]) for j, i in stored])) if stored else float("nan")
    log(f"[{tag}] reference ({reference}): rwg order equal {same_rwg}, triangles equal {same_tri}, sigma vs labels "
        f"rms {ref_db[0]:.2e} dB (max {ref_db[1]:.2e}), max coeff rel diff vs shard {coef_vs_label:.2e} "
        f"({len(stored)} stored exc), {ref['total_seconds']:.1f} s")
    if not same_rwg:
        raise RuntimeError("solver RWG ordering differs from the shard: guesses would be scrambled")

    Z = B = None
    if zdump:
        Z = dense_matrix(zdump, mesh, case["freq_hz"], wd / "Z.bin", threads)
        B = X @ Z.T                                                            # b_e = Z x_e  (rows)

    # ---- guesses
    rng = np.random.default_rng(seed)
    guesses: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}               # name -> (exc_index, coeff, extra matvecs)
    guesses["cold"] = (eidx, np.zeros_like(X), 0)
    t0 = time.monotonic()
    P = po_guess(case)
    po_s = time.monotonic() - t0
    guesses["po"] = (eidx, P, 0)
    M = None
    model_s = float("nan")
    if run:
        M, model_s = model_guess(run, case)
        guesses["model"] = (eidx, M, 0)
        first = eidx[:npol]
        guesses["model_first"] = (first, M[first], 0)
    if Z is not None:
        pv = prev_index(n_exc, npol)
        ZP = P @ Z.T
        if M is not None:
            ZM = M @ Z.T
            a = np.einsum("en,en->e", ZM.conj(), B) / np.einsum("en,en->e", ZM.conj(), ZM)
            guesses["model_rs"] = (eidx, a[:, None] * M, 1)
            for name, use_po in (("ls_mp", False), ("ls_mpp", True)):
                G = np.zeros_like(X)
                for e in eidx:
                    rows, zrows = [M[e]], [ZM[e]]
                    if use_po:
                        rows.append(P[e]); zrows.append(ZP[e])
                    if pv[e] >= 0:
                        rows.append(X[pv[e]]); zrows.append(B[pv[e]])          # Z x_prev = b_prev (no matvec)
                    G[e], _ = ls_combine(np.array(zrows), np.array(rows), B[e])
                guesses[name] = (eidx, G, 1 + int(use_po))
        a = np.einsum("en,en->e", ZP.conj(), B) / np.einsum("en,en->e", ZP.conj(), ZP)
        guesses["po_rs"] = (eidx, a[:, None] * P, 1)
    for lv in levels:
        pct = int(round(100 * lv))
        guesses[f"noise_{pct:02d}"] = (eidx, synthetic_guess(X, lv, rng), 0)
        if M is not None:
            guesses[f"mdir_{pct:02d}"] = (eidx, synthetic_guess(X, lv, rng, M - X), 0)
        guesses[f"podir_{pct:02d}"] = (eidx, synthetic_guess(X, lv, rng, P - X), 0)
    if variants:
        guesses = {k: v for k, v in guesses.items() if k in variants}

    def guess_stats(gi: np.ndarray, gc: np.ndarray) -> tuple[list, list]:
        err = np.full(n_exc, np.nan)
        r0 = np.full(n_exc, np.nan)
        err[gi] = rel_err(gc, X[gi])
        if Z is not None:
            r0[gi] = np.linalg.norm(B[gi] - gc @ Z.T, axis=1) / np.linalg.norm(B[gi], axis=1)
        return err.tolist(), r0.tolist()

    # builtin warm start: what the solver's own x0 is (previous solution, if the RHS moved < 70 %)
    builtin_err = np.ones(n_exc)
    builtin_r0 = np.ones(n_exc)
    if Z is not None:
        pv = prev_index(n_exc, npol)
        for e in eidx:
            if pv[e] >= 0 and np.linalg.norm(B[e] - B[pv[e]]) < 0.7 * np.linalg.norm(B[e]):
                builtin_err[e] = rel_err(X[pv[e]], X[e])
                builtin_r0[e] = np.linalg.norm(B[e] - B[pv[e]]) / np.linalg.norm(B[e])

    records = []
    common = dict(design=case["design"], split=case["split"], freq_index=case["freq_index"], freq_hz=case["freq_hz"],
                  phi_idx=case["phi_idx"].tolist(), n_unknowns=int(X.shape[1]), n_exc=n_exc, model_seconds=model_s,
                  po_seconds=po_s, ref_sigma_rms_db=ref_db[0], ref_coeff_vs_shard=coef_vs_label,
                  stored=np.isin(case["global_exc"], case["label_coeff_index"]).tolist())
    # Explicit guesses are deterministic: GMRES from the same x0 follows the same residual history at any tol, so they run
    # once at the tightest tol and the looser tols are read off the history (derived=True). The builtin warm start (its
    # x0 is the previous solution AT that tol) and the variants in `all_tol_variants` run at every tol.
    tmin = min(tols)
    plan = [(m, t, v) for m in methods for v in ["builtin", *guesses] if m == "mlfma" or v in dense_variants
            for t in (tols if v in ("builtin", "model_first", *all_tol_variants) else [tmin])]
    for method, tol, var in plan:
        gpath = None
        if var != "builtin":
            gi, gc, extra = guesses[var]
            gpath = write_guess(wd / f"guess_{var}.h5", gi, gc)
            err, r0 = guess_stats(gi, gc)
            if var == "model_first":                                          # other excitations use the builtin start
                rest = np.setdiff1d(eidx, gi)
                err = np.where(np.isin(eidx, rest), builtin_err, err).tolist()
                r0 = np.where(np.isin(eidx, rest), builtin_r0, r0).tolist()
        else:
            extra = 0
            err, r0 = builtin_err.tolist(), builtin_r0.tolist()
        name = f"{method}_{var}_tol{tol:g}"
        res = run_solver(solver, job_config(case, mesh, method=method, tol=tol, guess=gpath), wd, name, threads)
        nonzero = [var not in ("cold",) and (var != "builtin" or e >= npol) for e in eidx]
        its = res["iterations"]
        db = sigma_rms_db(res["sigma"], case["sigma_label"])
        rec = dict(common, method=method, tol=tol, variant=var, formulation=res["formulation"], derived=False,
                   iterations=its.tolist(), matvecs=[matvec_estimate(int(i), nz) + extra for i, nz in zip(its, nonzero)],
                   extra_matvecs=extra, seconds=res["seconds"].tolist(), setup_seconds=res["setup_seconds"],
                   total_seconds=res["total_seconds"], final_residual=res["final_residual"].tolist(),
                   guess_rel_err=err, guess_r0=r0, sigma_rms_db=db[0], sigma_max_db=db[1],
                   residual_history=[np.asarray(h).round(8).tolist() for h in res["histories"]])
        records.append(rec)
        for t in tols:
            if t == tol or var in ("builtin", "model_first", *all_tol_variants):
                continue
            r0a = np.asarray(r0, float)
            its_t = np.array([0 if (its[e] == 0 or (np.isfinite(r0a[e]) and r0a[e] <= t)) else iterations_to(h, t)
                              for e, h in enumerate(res["histories"])])
            sec = np.where(its > 0, res["seconds"] * its_t / np.maximum(its, 1), res["seconds"])
            records.append(dict(rec, tol=t, derived=True, iterations=its_t.tolist(),
                                matvecs=[matvec_estimate(int(i), nz) + extra for i, nz in zip(its_t, nonzero)],
                                seconds=sec.tolist(), residual_history=None))
        log(f"[{tag}] {name:28s} its mean {its.mean():6.2f} sum {its.sum():5d}  solve {np.nansum(res['seconds']):6.2f} s "
            f"setup {res['setup_seconds']:5.2f} s  err {np.nanmean(err):.3f} r0 {np.nanmean(r0):.3f}  "
            f"sigma rms {db[0]:.3f} dB")
        if gpath is not None:
            gpath.unlink(missing_ok=True)
    return records


# ------------------------------------------------------------------------------------------------ analysis
def case_key(r: dict) -> tuple:
    return (r["design"], r["freq_index"], tuple(r["phi_idx"]))


def stored_mask(r: dict, stored: Optional[set] = None) -> np.ndarray:
    """Job excitations whose coefficients the shard stores (the surface-current metric is defined on those)."""
    if r.get("stored") is not None:
        return np.asarray(r["stored"], bool)
    npol = r["n_exc"] // len(r["phi_idx"])
    g = (np.asarray(r["phi_idx"])[:, None] * npol + np.arange(npol)[None, :]).ravel()
    return np.isin(g, sorted(stored)) if stored else np.zeros(g.size, bool)


def current_error_stats(rr: Sequence[dict], stored: Optional[set] = None) -> dict:
    """Surface-current error of the guess, ||I_guess - I_true|| / ||I_true|| per excitation (%): mean / median over all
    excitations of the window and over the shard's stored-coefficient excitations."""
    e = np.concatenate([np.asarray(r["guess_rel_err"], float) for r in rr])
    m = np.concatenate([stored_mask(r, stored) for r in rr])
    es = e[m & np.isfinite(e)]
    e = e[np.isfinite(e)]
    f = lambda x, fn: float(100 * fn(x)) if x.size else float("nan")
    return dict(cur_err_mean=f(e, np.mean), cur_err_median=f(e, np.median), cur_err_stored_mean=f(es, np.mean),
                cur_err_stored_median=f(es, np.median), n_stored=int(es.size))


def summarize(records: list[dict], baseline: str = "cold", stored: Optional[set] = None) -> list[dict]:
    """Per (method, tol, variant), pooled over the cases (design, frequency, phi window) that ran both the variant and the
    baseline: guess current error (mean / median %, all and stored-coefficient excitations), r0, iterations and matvecs per
    excitation, matvec saving vs the cold start and vs the builtin warm start (same cases), solve seconds, sigma RMS dB."""
    out = []
    for method, tol in sorted({(r["method"], r["tol"]) for r in records}):
        rs = [r for r in records if r["method"] == method and r["tol"] == tol]
        idx = {(case_key(r), r["variant"]): r for r in rs}
        variants = list(dict.fromkeys(r["variant"] for r in rs))
        for v in variants:
            cases = [c for (c, vv) in idx if vv == v]
            rr = [idx[(c, v)] for c in cases]
            n = sum(r["n_exc"] for r in rr)
            mv, it = sum(np.sum(r["matvecs"]) for r in rr), sum(np.sum(r["iterations"]) for r in rr)
            def ref(name):
                cs = [c for c in cases if (c, name) in idx]
                if not cs:
                    return float("nan")
                own = sum(np.sum(idx[(c, v)]["matvecs"]) for c in cs)
                return 1 - own / max(sum(np.sum(idx[(c, name)]["matvecs"]) for c in cs), 1)
            out.append(dict(method=method, tol=tol, variant=v, n_exc=n, n_cases=len(rr), **current_error_stats(rr, stored),
                            guess_r0=float(np.nanmean([x for r in rr for x in r["guess_r0"]])),
                            its_per_exc=it / n, matvecs_per_exc=mv / n,
                            saving_vs_cold=ref(baseline), saving_vs_builtin=ref("builtin"),
                            solve_s=float(sum(np.nansum(r["seconds"]) for r in rr)),
                            setup_s=float(sum(r["setup_seconds"] for r in rr)),
                            sigma_rms_db=float(np.mean([r["sigma_rms_db"] for r in rr]))))
    return out


def fit_saving(records: list[dict], method: str, tol: float) -> dict:
    """Least-squares fit of iterations(e) = a + s * log10(r0_e) over all explicit-guess excitations (cold: r0 = 1).
    -s = iterations saved per decade of initial residual; a = cold iterations. Also the same against the coefficient
    error (log10 err), which is what a surrogate's accuracy is measured in."""
    pts = {"r0": ([], []), "err": ([], [])}
    for r in records:
        if r["method"] != method or r["tol"] != tol or r["variant"] in ("builtin", "model_first"):
            continue
        for i, a, b in zip(r["iterations"], r["guess_r0"], r["guess_rel_err"]):
            if r["variant"] == "cold":
                a, b = 1.0, 1.0
            for key, val in (("r0", a), ("err", b)):
                if val is not None and np.isfinite(val):
                    pts[key][0].append(np.log10(max(val, 1e-12)))
                    pts[key][1].append(i)
    out = {}
    for key, (xs, ys) in pts.items():
        x, y = np.asarray(xs, float), np.asarray(ys, float)
        if x.size < 3 or np.ptp(x) == 0:
            continue
        A = np.stack([np.ones_like(x), x], 1)
        (c0, sl), *_ = np.linalg.lstsq(A, y, rcond=None)
        out[key] = {"cold_its": float(c0), "its_per_decade": float(sl), "rms": float(np.sqrt(np.mean((y - A @ [c0, sl]) ** 2))),
                    "n": int(x.size)}
    return out


def markdown(summary: list[dict], fits: dict) -> str:
    lines = ["| method | tol | variant | cases | guess current err mean / median % (stored exc) | r0 | its/exc | "
             "matvecs/exc | saving vs cold | vs builtin | solve s | sigma rms dB vs labels |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['tol']:g} | {s['variant']} | {s['n_cases']} | {s['cur_err_mean']:.1f} / "
                     f"{s['cur_err_median']:.1f} ({s['cur_err_stored_mean']:.1f} / {s['cur_err_stored_median']:.1f}) | "
                     f"{s['guess_r0']:.3f} | {s['its_per_exc']:.2f} | {s['matvecs_per_exc']:.2f} | "
                     f"{100 * s['saving_vs_cold']:+.1f} % | {100 * s['saving_vs_builtin']:+.1f} % | {s['solve_s']:.1f} | "
                     f"{s['sigma_rms_db']:.3f} |")
    lines.append("")
    for k, f in fits.items():
        for key, label in (("r0", "log10(r0)"), ("err", "log10(current err)")):
            if key in f:
                lines.append(f"- fit {k}: iterations = {f[key]['cold_its']:.1f} + {f[key]['its_per_decade']:.2f} {label} "
                             f"(rms {f[key]['rms']:.1f}, n = {f[key]['n']})")
    return "\n".join(lines)


def load_records(out: Path) -> list[dict]:
    p = out / "records.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.is_file() else []


def report(out: Path, shard: Optional[str] = None) -> str:
    recs = load_records(out)
    stored = None
    if shard:
        with h5py.File(shard, "r") as f:
            g = f["designs"][recs[0]["design"]] if recs else None
            stored = set(np.asarray(g["coeff_exc_index"]).tolist()) if g is not None else None
    summ = summarize(recs, stored=stored)
    fits = {f"{m} tol {t:g}": fit_saving(recs, m, t) for m, t in sorted({(r["method"], r["tol"]) for r in recs})}
    md = markdown(summ, fits)
    (out / "summary.md").write_text(md + "\n")
    (out / "summary.json").write_text(json.dumps({"summary": summ, "fits": fits}, indent=1))
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard"), ap.add_argument("--designs", nargs="*", default=[])
    ap.add_argument("--freq-index", type=int, nargs="*", default=[2])
    ap.add_argument("--phi", default="30:50", help="phi-index window of the shard (start:stop[:stride] or a,b,c)")
    ap.add_argument("--run", help="trained model run dir / checkpoint (model guesses); omit for PO / synthetic only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--solver"), ap.add_argument("--build-dir", help="rka build tree for zdump (default: the solver's)")
    ap.add_argument("--methods", nargs="*", default=["mlfma", "mom"])
    ap.add_argument("--tols", nargs="*", type=float, default=[1e-3, 1e-4])
    ap.add_argument("--levels", nargs="*", type=float, default=[0.1, 0.3, 0.5])
    ap.add_argument("--dense-variants", nargs="*", default=["builtin", "cold", "po", "model"],
                    help="variants also run with dense GMRES (method mom) as a check")
    ap.add_argument("--variants", nargs="*", default=None, help="restrict to these guess variants")
    ap.add_argument("--all-tol-variants", nargs="*", default=[],
                    help="explicit-guess variants also solved at every tol (default: tightest tol + history read-off)")
    ap.add_argument("--no-dense-matrix", action="store_true", help="skip zdump (no r0, no residual-LS variants; needed for "
                    "large N: Z takes 16 N^2 bytes)")
    ap.add_argument("--reference", choices=["lu", "mlfma"], default="lu",
                    help="truth solve: dense LU (small N) or MLFMA at --reference-tol (large N)")
    ap.add_argument("--reference-tol", type=float, default=1e-6)
    ap.add_argument("--threads", type=int, default=1), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize", action="store_true", help="only rebuild summary.md from records.jsonl")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summarize:
        solver = find_solver(a.solver)
        if not solver:
            ap.error("rka_solve not found (--solver or RKA_SOLVER_PATH)")
        zd = None if a.no_dense_matrix else build_zdump(a.build_dir, out)
        if not a.no_dense_matrix and not zd:
            print("[warmstart_bench] zdump could not be built: residual-space variants skipped")
        for d in a.designs:
            for fi in a.freq_index:
                case = load_case(a.shard, d, fi, parse_phi(a.phi))
                recs = bench_case(case, solver, out, run=a.run, methods=a.methods, tols=a.tols, levels=a.levels, zdump=zd,
                                  dense_variants=a.dense_variants, threads=a.threads, seed=a.seed, variants=a.variants,
                                  all_tol_variants=a.all_tol_variants, reference=a.reference,
                                  reference_tol=a.reference_tol)
                with open(out / "records.jsonl", "a") as fh:
                    for r in recs:
                        fh.write(json.dumps(r) + "\n")
    print(report(out, a.shard))


if __name__ == "__main__":
    main()
