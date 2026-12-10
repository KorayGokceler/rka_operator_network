from __future__ import annotations

import numpy as np
import pytest
import torch

from rka_py.analytic import po_plate_monostatic
from rka_surrogate.constants import C0, wavenumber
from rka_surrogate.farfield import far_field, sigma_from_far_field
from rka_surrogate.physics import (incident_vectors, po_coefficients_collocation, po_coefficients_galerkin, po_envelope,
                                   phase_factor)
from rka_surrogate.rwg import RWG_KEYS, build_rwg_topology, rwg_geometry, rwg_quadrature
from rka_surrogate.tools.meshgen import icosphere, plate

F0 = 1e9


def _plate_setup(nx=30):
    lam = C0 / F0
    v, t = plate(3 * lam, 3 * lam, nx, nx)
    return v, t, build_rwg_topology(t), 3 * lam


def _quad(v, t, rwg):
    tt = torch.tensor
    return rwg_quadrature(tt(v)[None], tt(t, dtype=torch.long)[None], {k: tt(rwg[k], dtype=torch.long)[None] for k in RWG_KEYS})


def test_galerkin_po_plate_vs_analytic():
    v, t, rwg, side = _plate_setup()
    k = wavenumber(F0)
    quad = _quad(v, t, rwg)
    thetas = np.array([0.0, 10.0, 20.0, 30.0])
    coef = np.stack([po_coefficients_galerkin(v, t, rwg, k, th, 0.0, 0) for th in thetas])
    F = far_field(torch.tensor(coef)[None], quad, torch.tensor([k]), torch.tensor(np.deg2rad(thetas))[None],
                  torch.zeros(1, 4, dtype=torch.float64))[0, :, 0].numpy()
    sig = sigma_from_far_field(torch.tensor(F)).numpy()
    lam = C0 / F0
    po_ref = po_plate_monostatic(side, side, F0, thetas, 0.0, "theta")
    broadside = 4 * np.pi * side ** 4 / lam ** 2
    print("\nPO galerkin broadside dBsm", 10 * np.log10(sig[0]), "formula", 10 * np.log10(broadside),
          "analytic", 10 * np.log10(po_ref[0]))
    assert abs(10 * np.log10(sig[0] / broadside)) < 0.3
    # compare the pattern in linear units relative to broadside (dB differences are meaningless inside the sinc nulls)
    assert np.abs(sig - po_ref).max() / po_ref[0] < 0.045, (sig, po_ref)


def test_collocation_po_plate():
    v, t, rwg, side = _plate_setup()
    k = wavenumber(F0)
    g = {kk: torch.tensor(a)[None] for kk, a in rwg_geometry(v, t, rwg).items()}
    th = torch.deg2rad(torch.tensor([[0.0, 15.0]], dtype=torch.float64))
    khat, e = incident_vectors(th, torch.zeros_like(th), torch.zeros_like(th, dtype=torch.long))
    cr, ci = po_coefficients_collocation(g["mid"][:, None], g["nu"][:, None], g["n_p"][:, None], g["n_m"][:, None],
                                         torch.tensor([k]).view(1, 1, 1), khat[:, :, None], e[:, :, None])
    F = far_field(torch.complex(cr, ci), _quad(v, t, rwg), torch.tensor([k]), th, torch.zeros_like(th))[0, :, 0]
    sig = sigma_from_far_field(F).numpy()
    ref = po_plate_monostatic(side, side, F0, np.array([0.0, 15.0]), 0.0, "theta")
    assert abs(10 * np.log10(sig[0] / ref[0])) < 0.5
    assert np.abs(sig - ref).max() / ref[0] < 0.05, (sig, ref)


def test_po_lit_shadow_and_phase():
    v, f = icosphere(1.0, 2)
    from rka_surrogate.rwg import triangle_geometry
    _, n, cen = triangle_geometry(v, f)
    khat = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)    # theta_i = 0: wave travels toward -z
    e = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    J = po_envelope(torch.tensor(n), khat, e).numpy()
    lit = cen[:, 2] > 0.2
    shadow = cen[:, 2] < -0.2
    assert np.abs(J[shadow]).max() == 0 and np.linalg.norm(J[lit], axis=1).min() > 0
    # at the pole |J| = 2/eta0
    pole = np.argmax(cen[:, 2])
    assert np.linalg.norm(J[pole]) * 376.73 / 2 == pytest.approx(1.0, abs=0.05)
    c, s = phase_factor(torch.tensor(2.0), khat, torch.tensor([0.0, 0.0, 0.5], dtype=torch.float64))
    assert float(c) == pytest.approx(np.cos(1.0)) and float(s) == pytest.approx(np.sin(1.0))   # exp(-j k khat.x), khat.x = -0.5
