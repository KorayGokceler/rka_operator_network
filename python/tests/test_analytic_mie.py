import numpy as np
import pytest

from rka_py.analytic import (
    dbsm_to_rcs,
    mie_pec_bistatic,
    mie_pec_cross_sections,
    mie_pec_monostatic,
    mie_pec_rcs,
    rcs_to_dbsm,
)
from rka_py.analytic.mie import C0

A = 1.0


def freq_for_ka(ka, a=A):
    return ka * C0 / (2 * np.pi * a)


def independent_backscatter(x, nmax=None):
    """Back-scatter efficiency via BH upward recurrences (different code path from the module)."""
    nmax = nmax or int(x + 4.05 * x ** (1 / 3) + 2)
    psi = np.zeros(nmax + 1)
    xi = np.zeros(nmax + 1, dtype=complex)
    psim1, psi0 = np.cos(x), np.sin(x)
    # xi_n = x h1_n(x): xi_0 = sin x - i cos x, xi_-1 = cos x + i sin x
    xim1, xi0 = np.cos(x) + 1j * np.sin(x), np.sin(x) - 1j * np.cos(x)
    psi[0] = psi0
    xi[0] = xi0
    pm, xm = psim1, xim1
    for n in range(1, nmax + 1):
        psi[n] = (2 * n - 1) / x * psi[n - 1] - (pm if n == 1 else psi[n - 2])
        xi[n] = (2 * n - 1) / x * xi[n - 1] - (xm if n == 1 else xi[n - 2])
    tot = 0j
    for n in range(1, nmax + 1):
        pm_n = psi[n - 1]
        xm_n = xi[n - 1]
        dpsi = pm_n - n * psi[n] / x
        dxi = xm_n - n * xi[n] / x
        a, b = dpsi / dxi, psi[n] / xi[n]
        tot += (2 * n + 1) * (-1) ** n * (a - b)
    return abs(tot) ** 2 / x**2  # sigma / (pi a^2)


def test_rayleigh_limit():
    for ka in (1e-3, 1e-2):
        s = mie_pec_monostatic(A, freq_for_ka(ka))
        k = ka / A
        assert s == pytest.approx(9 * np.pi * k**4 * A**6, rel=2e-3)


def test_optical_limit():
    ka = np.linspace(200, 300, 400)
    s = mie_pec_monostatic(A, freq_for_ka(ka)) / (np.pi * A**2)
    assert np.all(np.isfinite(s))
    assert abs(s.mean() - 1.0) < 0.01
    assert abs(mie_pec_monostatic(A, freq_for_ka(300.0)) / (np.pi * A**2) - 1.0) < 5e-3


def test_known_values_ka1():
    s = mie_pec_monostatic(A, freq_for_ka(1.0)) / (np.pi * A**2)
    assert 3.62 < s < 3.66  # first resonance peak region (~3.64)
    # resonance peak sits near ka ~ 1
    ka = np.linspace(0.8, 1.3, 501)
    sn = mie_pec_monostatic(A, freq_for_ka(ka)) / (np.pi * A**2)
    assert 3.6 < sn.max() < 3.7
    assert 0.9 < ka[np.argmax(sn)] < 1.1


@pytest.mark.parametrize("ka", [0.5, 1.0, 3.0, 10.0, 30.0])
def test_against_independent_recurrence(ka):
    s = mie_pec_monostatic(A, freq_for_ka(ka)) / (np.pi * A**2)
    assert s == pytest.approx(independent_backscatter(ka), rel=1e-7)


@pytest.mark.parametrize("ka", [0.3, 1.0, 3.0, 10.0, 50.0, 100.0])
def test_extinction_equals_scattering(ka):
    cs = mie_pec_cross_sections(A, freq_for_ka(ka))
    assert cs["sigma_extinction"] == pytest.approx(cs["sigma_scattering"], rel=1e-9)


@pytest.mark.parametrize("ka", [1.0, 3.0, 10.0])
def test_integrated_bistatic_equals_total_scattering(ka):
    f = freq_for_ka(ka)
    mu, w = np.polynomial.legendre.leggauss(150)
    th = np.rad2deg(np.arccos(mu))
    nphi = 24
    ph = np.rad2deg(np.linspace(0, 2 * np.pi, nphi, endpoint=False))
    T, P = np.meshgrid(th, ph, indexing="ij")
    r = mie_pec_bistatic(A, f, T, P)
    csca = mie_pec_cross_sections(A, f)["sigma_scattering"]
    for tx in ("theta", "phi"):
        pw = (r[f"sigma_theta_{tx}"] + r[f"sigma_phi_{tx}"]) / (4 * np.pi)
        assert np.sum(pw * w[:, None]) * 2 * np.pi / nphi == pytest.approx(csca, rel=1e-6)


@pytest.mark.parametrize("ka", [1.0, 3.0, 10.0])
def test_optical_theorem_and_time_convention(ka):
    """C_ext = -4 pi Im(F_fwd . e*)/k for exp(+jwt): checks the sign convention of F."""
    f = freq_for_ka(ka)
    k = ka / A
    r = mie_pec_bistatic(A, f, [180.0], [0.0])  # forward direction, phi=0
    # theta_hat(180,0) = (-1,0,0), phi_hat = (0,1,0); incident pol theta = x, pol phi = y
    f_x = -r["F_theta_theta"][0]  # x component of the field for x-polarized incidence
    f_y = r["F_phi_phi"][0]
    cext = mie_pec_cross_sections(A, f)["sigma_extinction"]
    assert -4 * np.pi * f_x.imag / k == pytest.approx(cext, rel=1e-9)
    assert -4 * np.pi * f_y.imag / k == pytest.approx(cext, rel=1e-9)
    assert f_x == pytest.approx(f_y)
    # forward amplitude: no polarization conversion
    assert abs(r["F_phi_theta"][0]) < 1e-12 and abs(r["F_theta_phi"][0]) < 1e-12


def test_backscatter_matches_monostatic():
    for ka in (0.7, 3.0, 12.0):
        f = freq_for_ka(ka)
        r = mie_pec_bistatic(A, f, [0.0], [0.0])
        mono = mie_pec_monostatic(A, f)
        assert r["sigma_theta_theta"][0] == pytest.approx(mono, rel=1e-10)
        assert r["sigma_phi_phi"][0] == pytest.approx(mono, rel=1e-10)
        assert r["sigma_phi_theta"][0] < 1e-12 * mono
        # at theta_obs = 0 the observation basis rotates with phi_obs; the total power is invariant
        for ph in (0.0, 37.0, 90.0):
            r2 = mie_pec_bistatic(A, f, [0.0], [ph])
            c2 = np.cos(np.deg2rad(ph)) ** 2
            assert r2["sigma_theta_theta"][0] == pytest.approx(mono * c2, rel=1e-9, abs=1e-14)
            assert r2["sigma_phi_phi"][0] == pytest.approx(mono * c2, rel=1e-9, abs=1e-14)
            assert r2["sigma_theta_theta"][0] + r2["sigma_phi_theta"][0] == pytest.approx(mono, rel=1e-10)


def test_e_h_plane_symmetry_and_cross_pol():
    f = freq_for_ka(4.0)
    th = np.linspace(0, 180, 91)
    r0 = mie_pec_bistatic(A, f, th, 0.0)
    r90 = mie_pec_bistatic(A, f, th, 90.0)
    smax = r0["sigma_theta_theta"].max()
    assert np.max(r0["sigma_phi_theta"]) < 1e-20 * smax
    assert np.max(r0["sigma_theta_phi"]) < 1e-20 * smax
    # at phi = 90 the roles of the incident polarizations swap
    np.testing.assert_allclose(r90["sigma_phi_theta"], r0["sigma_phi_phi"], rtol=1e-9, atol=1e-30)
    np.testing.assert_allclose(r90["sigma_theta_phi"], r0["sigma_theta_theta"], rtol=1e-9, atol=1e-30)
    # general phi: sigma_thth + sigma_phith is polarization independent of phi for a sphere
    r45 = mie_pec_bistatic(A, f, th, 45.0)
    tot_t = r45["sigma_theta_theta"] + r45["sigma_phi_theta"]
    tot_p = r45["sigma_theta_phi"] + r45["sigma_phi_phi"]
    assert np.all(tot_t > 0) and np.all(tot_p > 0)


def test_output_structure_and_broadcast():
    f = freq_for_ka(2.0)
    r = mie_pec_bistatic(A, f, np.arange(0, 181, 5.0), 0.0)
    for key in ("sigma_theta_theta", "sigma_phi_theta", "sigma_theta_phi", "sigma_phi_phi"):
        assert r[key].shape == (37,)
        assert r["F"][key.replace("sigma_", "")].shape == (37,)
        assert np.iscomplexobj(r["F"][key.replace("sigma_", "")])
    assert r["F_matrix"].shape == (37, 2, 2)
    r2 = mie_pec_bistatic(A, f, np.arange(3)[:, None] * 10.0, np.array([0.0, 30.0]))
    assert r2["sigma_theta_theta"].shape == (3, 2)


def test_general_incidence_consistency():
    f = freq_for_ka(3.0)
    mono = mie_pec_monostatic(A, f)
    for ti, pi_ in [(0, 0), (180, 0), (40, 25), (90, 0), (123, 211)]:
        for pol in ("theta", "phi"):
            r = mie_pec_rcs(A, f, ti, pi_, pol, ti, pi_)
            assert float(r["sigma_co"]) == pytest.approx(mono, rel=1e-9)
            assert float(r["sigma_cross"]) < 1e-18 * mono
    # theta_i = 0 equals the dedicated bistatic function
    th = np.linspace(0, 180, 19)
    b = mie_pec_bistatic(A, f, th, 20.0)
    g = mie_pec_rcs(A, f, 0.0, 0.0, "theta", th, 20.0)
    np.testing.assert_allclose(g["F_theta"], b["F_theta_theta"])
    np.testing.assert_allclose(g["F_phi"], b["F_phi_theta"])
    g = mie_pec_rcs(A, f, 0.0, 0.0, "phi", th, 20.0)
    np.testing.assert_allclose(g["F_phi"], b["F_phi_phi"])


def test_theta_i_180_forward_is_theta_0():
    f = freq_for_ka(3.0)
    g = mie_pec_rcs(A, f, 180.0, 0.0, "theta", [0.0, 180.0], [0.0, 0.0])
    # incidence from -z: forward scatter is toward +z (obs theta=0), backscatter at theta=180
    assert g["sigma_theta"][0] > 10 * g["sigma_theta"][1] or g["sigma_theta"][0] > g["sigma_theta"][1]
    assert g["sigma_theta"][1] == pytest.approx(mie_pec_monostatic(A, f), rel=1e-9)
    b = mie_pec_bistatic(A, f, [180.0, 0.0], 0.0)
    assert g["sigma_theta"][0] == pytest.approx(b["sigma_theta_theta"][0], rel=1e-9)


def test_reciprocity_general_incidence():
    f = freq_for_ka(5.0)
    rng = np.random.default_rng(1)
    for _ in range(4):
        ti, pi_, to, po = rng.uniform(0, 180), rng.uniform(0, 360), rng.uniform(0, 180), rng.uniform(0, 360)
        a = mie_pec_rcs(A, f, ti, pi_, "theta", to, po)
        b = mie_pec_rcs(A, f, to, po, "theta", ti, pi_)
        b2 = mie_pec_rcs(A, f, to, po, "phi", ti, pi_)
        a2 = mie_pec_rcs(A, f, ti, pi_, "phi", to, po)
        # sigma_{p q}(obs o | inc i) = sigma_{q p}(obs i | inc o)
        assert float(a["sigma_theta_theta"]) == pytest.approx(float(b["sigma_theta_theta"]), rel=1e-8)
        assert float(a["sigma_phi_theta"]) == pytest.approx(float(b2["sigma_theta_phi"]), rel=1e-7, abs=1e-12)
        assert float(a2["sigma_theta_phi"]) == pytest.approx(float(b["sigma_phi_theta"]), rel=1e-7, abs=1e-12)
        assert float(a2["sigma_phi_phi"]) == pytest.approx(float(b2["sigma_phi_phi"]), rel=1e-8)


def test_stability_and_vectorization():
    ka = np.array([1e-3, 0.01, 1.0, 50.0, 300.0, 500.0])
    s = mie_pec_monostatic(A, freq_for_ka(ka))
    assert s.shape == ka.shape and np.all(np.isfinite(s)) and np.all(s > 0)
    assert isinstance(mie_pec_monostatic(A, 1e8), float)
    assert mie_pec_monostatic(A, np.array([])).shape == (0,)
    r = mie_pec_bistatic(A, freq_for_ka(300.0), np.linspace(0, 180, 13), 0.0)
    assert np.all(np.isfinite(r["sigma_theta_theta"]))
    # radius scaling: sigma depends on ka only up to a^2
    assert mie_pec_monostatic(2.0, 1e8) == pytest.approx(4 * mie_pec_monostatic(1.0, 2e8), rel=1e-9)


def test_dbsm_helpers():
    assert rcs_to_dbsm(1.0) == 0.0
    assert rcs_to_dbsm(0.0) == -400.0
    assert rcs_to_dbsm(100.0) == pytest.approx(20.0)
    np.testing.assert_allclose(dbsm_to_rcs(rcs_to_dbsm(np.array([0.5, 2.0]))), [0.5, 2.0])
    assert dbsm_to_rcs(-400.0) == pytest.approx(1e-40)
    assert rcs_to_dbsm(np.array([0.0, 1.0])).tolist() == [-400.0, 0.0]
