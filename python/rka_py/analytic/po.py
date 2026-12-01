"""Physical-optics (PO) RCS of a flat rectangular PEC plate.

The plate lies in the z = 0 plane, centred at the origin, with side ``length_x`` along x and
``length_y`` along y.  Conventions follow docs/CONVENTIONS.md (exp(+jwt), incidence
"comes from" (theta_i, phi_i), sigma_<rx>_<tx>).

The PO current on the illuminated face is J = 2 n x H_inc (n = +z if cos(theta_i) > 0 else -z);
the shadow face carries no current.  With the CONVENTIONS far-field operator

    F = -(j k eta0 / 4 pi) (I - r r) . int J exp(+j k r.r') dS'

the closed form is

    F = -(j k / 2 pi) * A * sinc(k q_x a/2) sinc(k q_y b/2) * (I - r r) . [k_i (n.e) - e (n.k_i)],
    q = r_hat + r_hat_i,    sinc(u) = sin(u)/u,

and for monostatic observation along the incidence direction

    sigma = (4 pi A^2 / lambda^2) cos^2(theta) [sinc(k a sin(theta) cos(phi)) sinc(k b sin(theta) sin(phi))]^2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import constants

C0: float = float(constants.c)


def _rhat(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1
    )


def _that(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], axis=-1
    )


def _phat(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)


def po_plate_bistatic(
    length_x: float,
    length_y: float,
    frequency_hz: float,
    theta_inc_deg: Any,
    phi_inc_deg: Any,
    theta_obs_deg: Any,
    phi_obs_deg: Any,
) -> dict[str, np.ndarray]:
    """PO bistatic RCS of a rectangular plate.

    All angle arguments broadcast against each other.  Returns ``sigma_<rx>_<tx>`` [m^2] and
    complex ``F_<rx>_<tx>`` [V] for all four polarization combinations.
    """
    ti, pi_, to, po = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (theta_inc_deg, phi_inc_deg, theta_obs_deg, phi_obs_deg))
    )
    shape = ti.shape
    ti, pi_, to, po = (np.deg2rad(v.ravel()) for v in (ti, pi_, to, po))
    k = 2.0 * np.pi * frequency_hz / C0
    area = length_x * length_y

    r_obs = _rhat(to, po)
    r_inc = _rhat(ti, pi_)
    k_inc = -r_inc
    nrm = np.zeros_like(r_inc)
    ci = np.cos(ti)
    nrm[:, 2] = np.where(ci > 1e-12, 1.0, np.where(ci < -1e-12, -1.0, 0.0))

    q = r_obs + r_inc
    sx = k * q[:, 0] * length_x / 2.0
    sy = k * q[:, 1] * length_y / 2.0
    shape_fn = np.sinc(sx / np.pi) * np.sinc(sy / np.pi)

    out: dict[str, np.ndarray] = {}
    pol_vec = {"theta": _that(ti, pi_), "phi": _phat(ti, pi_)}
    rx_vec = {"theta": _that(to, po), "phi": _phat(to, po)}
    for tx, e in pol_vec.items():
        n_dot_e = np.sum(nrm * e, axis=1)
        n_dot_k = np.sum(nrm * k_inc, axis=1)
        jvec = k_inc * n_dot_e[:, None] - e * n_dot_k[:, None]  # = (eta0/2) J
        for rx, p in rx_vec.items():
            # (I - r r) . J projected on p equals p . J since p is transverse to r_obs
            f = -(1j * k / (2.0 * np.pi)) * area * shape_fn * np.sum(p * jvec, axis=1)
            out[f"F_{rx}_{tx}"] = f.reshape(shape)
            out[f"sigma_{rx}_{tx}"] = (4.0 * np.pi * np.abs(f) ** 2).reshape(shape)
    return out


def po_plate_monostatic(
    length_x: float,
    length_y: float,
    frequency_hz: float,
    theta_deg: Any,
    phi_deg: Any = 0.0,
    pol: str = "theta",
) -> np.ndarray:
    """PO monostatic RCS sigma [m^2] (co-polarized) of a rectangular plate in the z=0 plane.

    ``theta_deg``/``phi_deg`` are the incidence (= observation) angles.  For this simple PO
    model sigma_theta_theta == sigma_phi_phi and the cross-polar terms vanish.
    """
    if pol not in ("theta", "phi"):
        raise ValueError("pol must be 'theta' or 'phi'")
    res = po_plate_bistatic(
        length_x, length_y, frequency_hz, theta_deg, phi_deg, theta_deg, phi_deg
    )
    sig = res[f"sigma_{pol}_{pol}"]
    return float(sig) if np.ndim(sig) == 0 else sig
