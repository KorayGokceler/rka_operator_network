"""Synthetic result.h5 files (docs/contracts/result_hdf5.md) generated from analytic solutions.

Used to test ``compare.py`` before the real solver exists, and handy as a stand-in dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from rka_py.analytic import mie_pec_rcs
from rka_py.analytic.mie import C0
from rka_py.geometry.shapes import icosphere

_POLS = ("theta", "phi")


def _angles(spec) -> np.ndarray:
    if isinstance(spec, dict):
        n = int(np.floor((spec["stop"] - spec["start"]) / spec["step"] + 1e-9)) + 1
        return spec["start"] + spec["step"] * np.arange(n)
    return np.atleast_1d(np.asarray(spec, dtype=float))


def write_synthetic_mie_result(
    path: str,
    radius_m: float,
    frequency_hz: float,
    excitation_theta=0.0,
    excitation_phi=0.0,
    mode: str = "bistatic",
    obs_theta=None,
    obs_phi=0.0,
    noise_db: float = 0.0,
    seed: int = 0,
) -> str:
    """Write a result file whose RCS is the exact Mie solution (optionally perturbed by
    uniform random dB noise of amplitude ``noise_db``)."""
    th_i, ph_i = _angles(excitation_theta), _angles(excitation_phi)
    # Cartesian product, theta fastest (solver_cli.md)
    ex_phi, ex_theta = np.meshgrid(ph_i, th_i, indexing="ij")
    ex_theta, ex_phi = ex_theta.ravel(), ex_phi.ravel()
    na = ex_theta.size
    rng = np.random.default_rng(seed)

    if mode == "bistatic":
        ot = _angles(np.arange(0, 181, 1.0) if obs_theta is None else obs_theta)
        op = _angles(obs_phi)
        pp, tt = np.meshgrid(op, ot, indexing="ij")  # theta fastest
        obs_t, obs_p = tt.ravel(), pp.ravel()
        no = obs_t.size
        shape = (na, 2, no, 2)
    else:
        obs_t = obs_p = None
        shape = (na, 2, 2)
    sigma = np.zeros(shape)
    far = np.zeros(shape, dtype=complex)
    for ia in range(na):
        for ip, pol in enumerate(_POLS):
            if mode == "bistatic":
                r = mie_pec_rcs(radius_m, frequency_hz, ex_theta[ia], ex_phi[ia], pol, obs_t, obs_p)
                sigma[ia, ip, :, 0], sigma[ia, ip, :, 1] = r["sigma_theta"], r["sigma_phi"]
                far[ia, ip, :, 0], far[ia, ip, :, 1] = r["F_theta"], r["F_phi"]
            else:
                r = mie_pec_rcs(radius_m, frequency_hz, ex_theta[ia], ex_phi[ia], pol,
                                ex_theta[ia], ex_phi[ia])
                sigma[ia, ip, 0], sigma[ia, ip, 1] = r["sigma_theta"], r["sigma_phi"]
                far[ia, ip, 0], far[ia, ip, 1] = r["F_theta"], r["F_phi"]
    if noise_db:
        sigma = sigma * 10.0 ** (rng.uniform(-noise_db, noise_db, sigma.shape) / 10.0)

    verts, tris = icosphere(radius_m, 4)
    cfg = {"frequency_hz": frequency_hz, "synthetic": True}
    lam = C0 / frequency_hz
    n_unk = 30 * 16 * 3 // 2
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "rka-result"
        f.attrs["format_version"] = 1
        f.attrs["solver_version"] = "synthetic-mie"
        m = f.create_group("meta")
        m.attrs.update(
            frequency_hz=frequency_hz, wavelength_m=lam, n_unknowns=n_unk, method="mom",
            formulation="CFIE", alpha=0.5, solve_seconds=0.0, total_seconds=0.0,
            peak_memory_bytes=0, mode=mode, config_json=json.dumps(cfg),
        )
        f.create_dataset("mesh/vertices", data=verts)
        f.create_dataset("mesh/triangles", data=tris.astype(np.int32))
        f.create_dataset("excitations/theta_deg", data=ex_theta)
        f.create_dataset("excitations/phi_deg", data=ex_phi)
        f.create_dataset("excitations/polarizations", data=np.array(_POLS, dtype=h5py.string_dtype()))
        f.create_dataset("rcs/sigma_m2", data=sigma)
        f.create_dataset("rcs/far_field_re", data=far.real)
        f.create_dataset("rcs/far_field_im", data=far.imag)
        if mode == "bistatic":
            f.create_dataset("rcs/obs_theta_deg", data=obs_t)
            f.create_dataset("rcs/obs_phi_deg", data=obs_p)
        f.create_dataset("convergence/residuals", data=np.array([1.0, 1e-3] * (na * 2)))
        f.create_dataset("convergence/offsets", data=np.arange(0, 2 * na * 2 + 1, 2, dtype=np.int64))
        f.create_dataset("convergence/iterations", data=np.full(na * 2, 2, dtype=np.int32))
    return path
