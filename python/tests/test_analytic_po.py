import numpy as np
import pytest

from rka_py.analytic import po_plate_bistatic, po_plate_monostatic
from rka_py.analytic.mie import C0

F = 3e9
LAM = C0 / F


def test_broadside_peak():
    a, b = 0.5, 0.4
    s = po_plate_monostatic(a, b, F, 0.0, 0.0)
    assert s == pytest.approx(4 * np.pi * (a * b) ** 2 / LAM**2, rel=1e-12)


@pytest.mark.parametrize("theta,phi", [(10, 0), (30, 0), (45, 30), (20, 90), (60, 45)])
def test_closed_form_monostatic(theta, phi):
    a, b = 0.5, 0.3
    k = 2 * np.pi / LAM
    th, ph = np.deg2rad(theta), np.deg2rad(phi)
    sinc = lambda u: np.sinc(u / np.pi)  # noqa: E731
    ref = (4 * np.pi * (a * b) ** 2 / LAM**2) * np.cos(th) ** 2 * (
        sinc(k * a * np.sin(th) * np.cos(ph)) * sinc(k * b * np.sin(th) * np.sin(ph))
    ) ** 2
    for pol in ("theta", "phi"):
        assert po_plate_monostatic(a, b, F, theta, phi, pol) == pytest.approx(ref, rel=1e-10)


def test_symmetric_about_plate_plane_and_vectorized():
    th = np.linspace(0, 80, 17)
    s1 = po_plate_monostatic(0.5, 0.5, F, th, 0.0)
    s2 = po_plate_monostatic(0.5, 0.5, F, 180.0 - th, 0.0)
    assert s1.shape == th.shape
    np.testing.assert_allclose(s1, s2, rtol=1e-9)


def test_cross_pol_zero_monostatic():
    r = po_plate_bistatic(0.5, 0.5, F, 30.0, 20.0, 30.0, 20.0)
    assert r["sigma_phi_theta"] == pytest.approx(0.0, abs=1e-20)


def test_specular_bistatic_peak():
    # specular direction (theta_o = theta_i, phi_o = phi_i + 180): pattern maximum
    a = 0.5
    s_spec = po_plate_bistatic(a, a, F, 30.0, 0.0, 30.0, 180.0)["sigma_theta_theta"]
    s_off = po_plate_bistatic(a, a, F, 30.0, 0.0, 40.0, 180.0)["sigma_theta_theta"]
    assert s_spec > s_off
    assert s_spec == pytest.approx(4 * np.pi * a**4 / LAM**2 * np.cos(np.deg2rad(30.0)) ** 2, rel=1e-9)
