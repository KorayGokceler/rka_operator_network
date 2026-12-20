"""Cost / storage model of a data-generation profile (``python -m rka_py.datagen budget --profile large``).

Dense MoM + direct LU (``pilot``)
    t(freq) = A N^2 (fill) + B N^3 (LU) + n_exc * C N^2 (back substitution + far field)
    A, B, C fitted to ``rka_solve`` runs on 4 threads (stand-in aircraft, N = 2.1k ... 7.9k; see
    docs/DATA_GENERATION.md); memory ~ 16 N^2 bytes (complex128 matrix) + 200 N.
MLFMA + GMRES (``large``)
    setup, SAI and matvec times are taken from the measured scaling of core/mlfma/README.md (sphere, CFIE, 4 threads,
    digits 3, GMRES(50) tol 1e-3: N = 9.7k ... 1.0M), log-log interpolated.  The sphere needs 11-23 iterations; the
    aircraft is ASSUMED to need ``iter_factor`` x as many (default 3.5, plausible 2-5; the TRUBA pilot of the large
    profile measures it).  Cost per excitation = iterations x matvec x 1.25 (preconditioner + orthogonalisation).
    Thread efficiency relative to 4 threads is an assumption (0.9 at 8, 0.8 at 16, 0.75 at 20 threads).
"""

from __future__ import annotations

import numpy as np

from .profiles import Profile

# dense MoM fit (4 threads): t = A N^2 + B N^3 [s], per-excitation C N^2 [s]
MOM_A, MOM_B, MOM_C = 1.95e-7, 1.63e-11, 6.0e-10
# core/mlfma/README.md scaling table (4 threads)
_ML_N = np.array([9720, 50430, 201720, 499230, 1004670], dtype=float)
_ML_SETUP = np.array([0.87, 4.4, 17.1, 43.2, 90.7])
_ML_SAI = np.array([0.39, 1.9, 7.8, 18.9, 39.2])
_ML_MATVEC = np.array([0.017, 0.076, 0.32, 1.02, 1.995])
_ML_ITS = np.array([11, 14, 18, 20, 23], dtype=float)
THREAD_EFF = {4: 1.0, 8: 0.9, 16: 0.8, 20: 0.75, 32: 0.65}


def _loglog(n: float, ys: np.ndarray) -> float:
    if n < _ML_N[0]:
        return float(ys[0] * n / _ML_N[0])
    if n > _ML_N[-1]:
        return float(ys[-1] * n / _ML_N[-1])
    return float(np.exp(np.interp(np.log(n), np.log(_ML_N), np.log(ys))))


def thread_speedup(threads: int) -> float:
    """Speed-up over 4 threads (assumed efficiency table, interpolated)."""
    ks = sorted(THREAD_EFF)
    eff = float(np.interp(threads, ks, [THREAD_EFF[k] for k in ks]))
    return threads / 4.0 * eff


def estimate(profile: Profile, n_unknowns: int, *, iter_factor: float = 3.5, threads: int | None = None,
             n_designs: int = 1, frac: float = 1.0) -> dict[str, float]:
    """Per-design and total cost.  ``frac`` = fraction of the (frequency x excitation) labels simulated."""
    th = threads or profile.threads
    sp = thread_speedup(th)
    N = float(n_unknowns)
    nf, ne = profile.n_freq, profile.n_exc
    if profile.method == "mom":
        setup = (MOM_A * N**2 + MOM_B * N**3) / sp
        per_exc = MOM_C * N**2 / sp
        its = 1.0
        mem = 16 * N**2 + 200 * N + 64 * 2**20
    else:
        setup = (_loglog(N, _ML_SETUP) + _loglog(N, _ML_SAI)) / sp
        its = float(np.interp(N, _ML_N, _ML_ITS)) * iter_factor
        per_exc = its * _loglog(N, _ML_MATVEC) * 1.25 / sp
        mem = 4000 * N + 816 * N + 351 * N + 24 * N + 64 * 2**20
    full_design_s = nf * (setup + ne * per_exc)
    design_s = nf * (setup + frac * ne * per_exc)
    nc = len(profile.coeff_excitations())
    bytes_sigma = nf * ne * 2 * 4 * 3                         # sigma, F_re, F_im (f32)
    bytes_coeff = nf * nc * N * 8                             # complex64 (re + im float32)
    bytes_design = bytes_sigma + bytes_coeff + 3 * 4 * N * 0.6 + 6 * 4 * N + nf * ne * 9
    return {
        "n_unknowns": N, "threads": th, "setup_s_per_freq": setup, "iterations_assumed": its, "s_per_excitation": per_exc,
        "full_design_wall_s": full_design_s, "design_wall_s": design_s,
        "core_hours_per_full_design": full_design_s * th / 3600.0,
        "core_hours_total": design_s * th / 3600.0 * n_designs,
        "memory_gb": mem / 1e9,
        "bytes_per_design": bytes_design, "coeff_bytes_per_design": bytes_coeff,
        "bytes_total": bytes_design * n_designs,
    }


def wall_days(total_core_hours: float, cores: int = 160, efficiency: float = 1.0) -> float:
    return total_core_hours / (cores * efficiency) / 24.0


def budget_table(profile: Profile, n_unknowns: int | None = None, n_designs: int | None = None,
                 iter_factor: float | None = None) -> str:
    """Markdown table for the docs: one row per scenario."""
    default_n = {"pilot": 17796, "large": 66000, "ship1": 133000}.get(profile.name, 66000)
    ns = [n_unknowns] if n_unknowns else ([default_n] if profile.name in ("pilot", "ship1") else [66513, 155000])
    nd = n_designs or {"pilot": 300, "ship1": 150}.get(profile.name, 240)
    rows = ["| N | iterations (assumed) | s/excitation | setup s/freq | full design wall [h] | core-h/design | total core-h | wall on 160 cores [days] | peak mem [GB] | GB/design | GB total |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    facs = [1.0] if profile.method == "mom" else ([iter_factor] if iter_factor else [2.0, 3.5, 5.0])
    for n in ns:
        for fct in facs:
            e = estimate(profile, n, iter_factor=fct, n_designs=nd)
            rows.append(f"| {n:,} | {e['iterations_assumed']:.0f} (x{fct:g}) | {e['s_per_excitation']:.2f} | "
                        f"{e['setup_s_per_freq']:.0f} | {e['full_design_wall_s'] / 3600:.2f} | "
                        f"{e['core_hours_per_full_design']:.1f} | {e['core_hours_total']:,.0f} | "
                        f"{wall_days(e['core_hours_total'], 160, 0.95):.1f} | {e['memory_gb']:.1f} | "
                        f"{e['bytes_per_design'] / 1e9:.3f} | {e['bytes_total'] / 1e9:.1f} |")
    return "\n".join(rows)
