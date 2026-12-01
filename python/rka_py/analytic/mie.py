"""Mie series for a perfectly conducting (PEC) sphere.

Conventions (docs/CONVENTIONS.md, binding)
------------------------------------------
* Time dependence exp(+j*omega*t); scattered field E_s = exp(-jkr)/r * F(theta, phi).
* The incident plane wave *comes from* (theta_i, phi_i) and travels along
  k_i = -r_hat(theta_i, phi_i).  Polarization "theta" -> theta_hat(theta_i, phi_i),
  "phi" -> phi_hat(theta_i, phi_i), unit amplitude.
* sigma_pq = 4*pi*|F_p|^2 with p = receive polarization and q = transmit polarization.
  In dictionary keys the order is ``sigma_<rx>_<tx>`` (``sigma_phi_theta`` = receive
  phi, transmit theta).

Method
------
The classical Bohren & Huffman (BH) formulation (exp(-i*omega*t)) is evaluated in a
"BH frame" whose z' axis is the propagation direction and whose x' axis is the incident
E-field.  The PEC limit of the Mie coefficients is

    a_n = psi_n'(x) / xi_n'(x),     b_n = psi_n(x) / xi_n(x),     x = k a,

with the Riccati-Bessel functions psi_n(x) = x j_n(x), xi_n(x) = x h_n^(1)(x).  The
exp(+j omega t) far field is the complex conjugate of the BH field:

    F = 1/(j k) * [ conj(S2) cos(phi') theta_hat' - conj(S1) sin(phi') phi_hat' ]   (x' pol)
    F = 1/(j k) * [ conj(S2) sin(phi') theta_hat' + conj(S1) cos(phi') phi_hat' ]   (y' pol)

where S1, S2 are the usual amplitude functions.  The pi_n / tau_n angular functions are
generated with the BH upward recurrence, which is exact (and free of 1/sin(theta)
singularities) at theta = 0 and theta = 180 degrees.

The number of terms is Wiscombe's  n_max = x + 4.05 x^(1/3) + 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import constants
from scipy.special import spherical_jn, spherical_yn

C0: float = float(constants.c)

_SIGMA_FLOOR: float = 1e-40  # -> -400 dBsm

ArrayLike = Any


# ----------------------------------------------------------------------------------------
# dB helpers
# ----------------------------------------------------------------------------------------
def rcs_to_dbsm(sigma: ArrayLike) -> np.ndarray | float:
    """Convert RCS in m^2 to dBsm, flooring at -400 dBsm (sigma <= 1e-40 m^2, incl. 0)."""
    s = np.asarray(sigma, dtype=float)
    out = 10.0 * np.log10(np.maximum(s, _SIGMA_FLOOR))
    return float(out) if out.ndim == 0 else out


def dbsm_to_rcs(dbsm: ArrayLike) -> np.ndarray | float:
    """Convert dBsm to RCS in m^2."""
    out = 10.0 ** (np.asarray(dbsm, dtype=float) / 10.0)
    return float(out) if out.ndim == 0 else out


# ----------------------------------------------------------------------------------------
# Series coefficients
# ----------------------------------------------------------------------------------------
def wiscombe_nmax(x: float) -> int:
    """Number of Mie terms required for size parameter x (Wiscombe 1980)."""
    return int(np.ceil(x + 4.05 * x ** (1.0 / 3.0) + 2.0))


def mie_pec_coefficients(x: float, n_max: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mie coefficients (a_n, b_n), n = 1..n_max, of a PEC sphere with x = k*a.

    a_n is the electric (TM) coefficient, b_n the magnetic (TE) coefficient (BH notation).
    """
    if x <= 0.0:
        raise ValueError("size parameter must be positive")
    if n_max is None:
        n_max = wiscombe_nmax(x)
    n = np.arange(1, n_max + 1)
    j = spherical_jn(n, x)
    y = spherical_yn(n, x)
    jp = spherical_jn(n, x, derivative=True)
    yp = spherical_yn(n, x, derivative=True)
    psi = x * j
    dpsi = j + x * jp
    chi = x * y  # xi = psi + i*chi
    dchi = y + x * yp
    with np.errstate(all="ignore"):
        a = dpsi / (dpsi + 1j * dchi)
        b = psi / (psi + 1j * chi)
    a = np.where(np.isfinite(a), a, 0.0)
    b = np.where(np.isfinite(b), b, 0.0)
    return a.astype(complex), b.astype(complex)


def _pi_tau(mu: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Angular functions pi_n(mu), tau_n(mu), n=1..n_max; arrays of shape (n_max, len(mu)).

    pi_n = P_n^1(cos t)/sin t,  tau_n = d P_n^1(cos t)/dt  (BH recurrence; valid at mu = +-1).
    """
    mu = np.asarray(mu, dtype=float)
    pi = np.zeros((n_max + 1, mu.size))
    tau = np.zeros((n_max + 1, mu.size))
    pi[1] = 1.0
    tau[1] = mu
    for n in range(2, n_max + 1):
        pi[n] = ((2 * n - 1) * mu * pi[n - 1] - n * pi[n - 2]) / (n - 1)
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi[1:], tau[1:]


def mie_pec_amplitudes(x: float, theta_rad: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """BH amplitude functions S1(theta), S2(theta) (exp(-i w t) convention) for PEC sphere.

    theta is the angle from the forward direction (theta = 0 forward, pi back).
    """
    th = np.atleast_1d(np.asarray(theta_rad, dtype=float))
    shape = th.shape
    mu = np.cos(th.ravel())
    n_max = wiscombe_nmax(x)
    a, b = mie_pec_coefficients(x, n_max)
    pi, tau = _pi_tau(mu, n_max)
    n = np.arange(1, n_max + 1)
    w = ((2 * n + 1) / (n * (n + 1.0)))[:, None]
    s1 = np.sum(w * (a[:, None] * pi + b[:, None] * tau), axis=0)
    s2 = np.sum(w * (a[:, None] * tau + b[:, None] * pi), axis=0)
    return s1.reshape(shape), s2.reshape(shape)


# ----------------------------------------------------------------------------------------
# Cross sections
# ----------------------------------------------------------------------------------------
def _ka(radius_m: float, frequency_hz: float) -> float:
    return 2.0 * np.pi * float(frequency_hz) / C0 * float(radius_m)


def mie_pec_monostatic(radius_m: float, frequency_hz: ArrayLike) -> np.ndarray | float:
    """Monostatic (backscatter) RCS sigma [m^2] of a PEC sphere.

    sigma = pi/k^2 * | sum_n (2n+1) (-1)^n (a_n - b_n) |^2.  Vectorized over frequency;
    scalar input gives a Python float.
    """
    f = np.asarray(frequency_hz, dtype=float)
    out = np.zeros(f.shape)
    for idx in np.ndindex(f.shape):
        fi = float(f[idx])
        if fi <= 0.0:
            continue
        x = _ka(radius_m, fi)
        k = 2.0 * np.pi * fi / C0
        a, b = mie_pec_coefficients(x)
        n = np.arange(1, a.size + 1)
        s = np.sum((2 * n + 1) * (-1.0) ** n * (a - b))
        out[idx] = np.pi / k**2 * abs(s) ** 2
    return float(out) if out.ndim == 0 else out


def mie_pec_cross_sections(radius_m: float, frequency_hz: float) -> dict[str, float]:
    """Scattering / extinction / backscatter cross sections [m^2] (PEC: no absorption)."""
    x = _ka(radius_m, frequency_hz)
    k = 2.0 * np.pi * frequency_hz / C0
    a, b = mie_pec_coefficients(x)
    n = np.arange(1, a.size + 1)
    c_sca = 2.0 * np.pi / k**2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2))
    c_ext = 2.0 * np.pi / k**2 * np.sum((2 * n + 1) * (a + b).real)
    sig_b = np.pi / k**2 * abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2
    return {
        "sigma_scattering": float(c_sca),
        "sigma_extinction": float(c_ext),
        "sigma_backscatter": float(sig_b),
        "ka": float(x),
    }


# ----------------------------------------------------------------------------------------
# General far field
# ----------------------------------------------------------------------------------------
def _sph_basis(theta: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    r = np.stack([st * cp, st * sp, ct], axis=-1)
    th = np.stack([ct * cp, ct * sp, -st], axis=-1)
    ph = np.stack([-sp, cp, np.zeros_like(sp)], axis=-1)
    return r, th, ph


def _far_field(
    radius_m: float,
    frequency_hz: float,
    theta_inc_deg: float,
    phi_inc_deg: float,
    theta_obs_deg: ArrayLike,
    phi_obs_deg: ArrayLike,
) -> dict[str, np.ndarray]:
    """Complex far-field components F_{rx}_{tx} (shape = broadcast of the observation angles)."""
    if frequency_hz <= 0.0 or radius_m <= 0.0:
        raise ValueError("radius_m and frequency_hz must be positive")
    k = 2.0 * np.pi * frequency_hz / C0
    x = k * radius_m
    to, po = np.broadcast_arrays(
        np.asarray(theta_obs_deg, dtype=float), np.asarray(phi_obs_deg, dtype=float)
    )
    shape = to.shape
    tor, por = np.deg2rad(to.ravel()), np.deg2rad(po.ravel())

    ti, pi_ = np.deg2rad(float(theta_inc_deg)), np.deg2rad(float(phi_inc_deg))
    ri_, thi_, phii_ = _sph_basis(np.array([ti]), np.array([pi_]))
    ri, thi, phi_hat_i = ri_[0], thi_[0], phii_[0]
    # BH frame axes expressed in the lab frame: x' = theta_hat_i, y' = -phi_hat_i, z' = -r_hat_i
    # (right handed: theta x (-phi) = -r).  Columns of rot map BH components -> lab components.
    rot = np.stack([thi, -phi_hat_i, -ri], axis=1)

    r_obs, th_obs, ph_obs = _sph_basis(tor, por)
    r_bh = r_obs @ rot  # = rot^T r_obs
    theta_bh = np.arccos(np.clip(r_bh[:, 2], -1.0, 1.0))
    phi_bh = np.arctan2(r_bh[:, 1], r_bh[:, 0])
    _, th_bh_hat, ph_bh_hat = _sph_basis(theta_bh, phi_bh)

    # theta_bh is the scattering angle measured from the propagation direction z'
    s1, s2 = mie_pec_amplitudes(x, theta_bh)
    cs1, cs2 = np.conj(s1), np.conj(s2)
    cp_, sp_ = np.cos(phi_bh), np.sin(phi_bh)
    pref = 1.0 / (1j * k)

    # x'-polarized incidence ("theta" polarization)
    fx_bh = pref * (
        (cs2 * cp_)[:, None] * th_bh_hat - (cs1 * sp_)[:, None] * ph_bh_hat
    )
    # y'-polarized incidence; incident "phi" polarization = -y'
    fy_bh = pref * (
        (cs2 * sp_)[:, None] * th_bh_hat + (cs1 * cp_)[:, None] * ph_bh_hat
    )
    f_tx = {"theta": fx_bh @ rot.T, "phi": -(fy_bh @ rot.T)}  # lab Cartesian (row-vector @ rot^T)

    out: dict[str, np.ndarray] = {}
    for tx, vec in f_tx.items():
        out[f"theta_{tx}"] = np.sum(vec * th_obs, axis=1).reshape(shape)
        out[f"phi_{tx}"] = np.sum(vec * ph_obs, axis=1).reshape(shape)
    return out


def _pack(
    radius_m: float,
    frequency_hz: float,
    theta_inc_deg: float,
    phi_inc_deg: float,
    theta_obs_deg: ArrayLike,
    phi_obs_deg: ArrayLike,
) -> dict[str, Any]:
    to, po = np.broadcast_arrays(
        np.asarray(theta_obs_deg, dtype=float), np.asarray(phi_obs_deg, dtype=float)
    )
    f = _far_field(radius_m, frequency_hz, theta_inc_deg, phi_inc_deg, to, po)
    res: dict[str, Any] = {
        "theta_deg": to,
        "phi_deg": po,
        "frequency_hz": float(frequency_hz),
        "ka": float(_ka(radius_m, frequency_hz)),
    }
    for key, val in f.items():  # key = "<rx>_<tx>"
        res[f"sigma_{key}"] = 4.0 * np.pi * np.abs(val) ** 2
        res[f"F_{key}"] = val
    res["F"] = dict(f)
    # F_matrix[..., tx, rx] with index 0 = theta, 1 = phi  (HDF5 layout [tx_pol, rx])
    res["F_matrix"] = np.stack(
        [
            np.stack([f["theta_theta"], f["phi_theta"]], axis=-1),
            np.stack([f["theta_phi"], f["phi_phi"]], axis=-1),
        ],
        axis=-2,
    )
    return res


def mie_pec_bistatic(
    radius_m: float,
    frequency_hz: float,
    theta_deg: ArrayLike,
    phi_deg: ArrayLike = 0.0,
) -> dict[str, Any]:
    """Bistatic RCS of a PEC sphere for incidence from theta_i = 0 (travelling toward -z).

    Parameters
    ----------
    theta_deg, phi_deg : observation angles (broadcast against each other).
        theta = 0 is backscatter, theta = 180 deg is forward scatter.

    Returns
    -------
    dict with
      ``sigma_theta_theta, sigma_phi_theta, sigma_theta_phi, sigma_phi_phi`` [m^2]
          (name = sigma_<rx>_<tx>; shape = broadcast observation shape),
      ``F`` : dict {"theta_theta", "phi_theta", "theta_phi", "phi_phi"} -> complex F_<rx>_<tx>
          [V] (E0 = 1 V/m, E_s = exp(-jkr)/r * F), also available flat as ``F_theta_theta`` ...,
      ``F_matrix`` : complex array (..., 2 tx, 2 rx), index 0 = theta, 1 = phi,
      ``theta_deg``, ``phi_deg``, ``frequency_hz``, ``ka``.
    For theta_i = 0 and phi_i = 0, "theta" polarization is E || x and "phi" is E || y.
    """
    return _pack(radius_m, frequency_hz, 0.0, 0.0, theta_deg, phi_deg)


def mie_pec_rcs(
    radius_m: float,
    frequency_hz: float,
    theta_inc_deg: float,
    phi_inc_deg: float,
    pol: str,
    theta_obs_deg: ArrayLike,
    phi_obs_deg: ArrayLike,
) -> dict[str, Any]:
    """RCS for arbitrary incidence direction and polarization (sphere is rotation invariant).

    Returns the same keys as :func:`mie_pec_bistatic` plus ``sigma_co`` / ``sigma_cross`` /
    ``F_theta`` / ``F_phi`` for the requested transmit polarization ``pol`` ("theta"|"phi").
    Monostatic: pass the incidence angles as the observation angles.
    """
    if pol not in ("theta", "phi"):
        raise ValueError("pol must be 'theta' or 'phi'")
    res = _pack(radius_m, frequency_hz, theta_inc_deg, phi_inc_deg, theta_obs_deg, phi_obs_deg)
    res["pol"] = pol
    res["theta_inc_deg"] = float(theta_inc_deg)
    res["phi_inc_deg"] = float(phi_inc_deg)
    res["F_theta"] = res[f"F_theta_{pol}"]
    res["F_phi"] = res[f"F_phi_{pol}"]
    res["sigma_theta"] = res[f"sigma_theta_{pol}"]
    res["sigma_phi"] = res[f"sigma_phi_{pol}"]
    res["sigma_co"] = res[f"sigma_{pol}_{pol}"]
    res["sigma_cross"] = res[f"sigma_{'phi' if pol == 'theta' else 'theta'}_{pol}"]
    return res
