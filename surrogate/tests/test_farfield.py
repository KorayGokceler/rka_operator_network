from __future__ import annotations

import numpy as np
import torch

from rka_py.io import ResultFile
from rka_surrogate.constants import wavenumber
from rka_surrogate.farfield import far_field, sigma_from_far_field
from rka_surrogate.rwg import RWG_KEYS, build_rwg_topology, rwg_quadrature


def _batch_from_result(path, dtype=torch.float64):
    with ResultFile(path) as rf:
        v, t = rf.mesh()
        rwg = rf.rwg()
        idx, C = rf.coefficient_subset()
        F = rf.far_field()                 # (Na, Np, 2)
        th, ph, f = rf.theta_deg, rf.phi_deg, rf.frequency_hz
        npol = len(rf.polarizations)
    E = C.shape[0]
    ang = np.repeat(np.arange(len(th)), npol)
    tt = torch.tensor
    quad = rwg_quadrature(tt(v)[None].to(dtype), tt(t, dtype=torch.long)[None],
                          {k: tt(rwg[k], dtype=torch.long)[None] for k in RWG_KEYS})
    coef = tt(C)[None].to(torch.complex128 if dtype == torch.float64 else torch.complex64)
    k = tt([wavenumber(f)], dtype=dtype)
    thr, phr = np.deg2rad(th[ang]), np.deg2rad(ph[ang])
    ref = F.reshape(-1, 2)[idx]
    return quad, coef, k, tt(thr)[None].to(dtype), tt(phr)[None].to(dtype), ref


def test_rwg_topology_matches_solver(sphere_result, plate_result):
    for path, _, _ in (sphere_result, plate_result):
        with ResultFile(path) as rf:
            v, t = rf.mesh()
            ref = rf.rwg()
        mine = build_rwg_topology(t)
        for k in RWG_KEYS:
            np.testing.assert_array_equal(mine[k], ref[k], err_msg=k)


def test_far_field_matches_solver_sphere(sphere_result):
    quad, coef, k, th, ph, ref = _batch_from_result(sphere_result[0])
    F = far_field(coef, quad, k, th, ph)[0].numpy()
    err = np.abs(F - ref).max() / np.abs(ref).max()
    assert err < 1e-6, err
    # sigma through the same path; relative accuracy per component above the numerical floor
    sig = sigma_from_far_field(torch.tensor(F)).numpy()
    sig_ref = 4 * np.pi * np.abs(ref) ** 2
    big = sig_ref > 1e-4 * sig_ref.max()
    assert np.abs(sig[big] / sig_ref[big] - 1).max() < 1e-5


def test_far_field_matches_solver_plate(plate_result):
    quad, coef, k, th, ph, ref = _batch_from_result(plate_result[0])
    F = far_field(coef, quad, k, th, ph)[0].numpy()
    assert np.abs(F - ref).max() / np.abs(ref).max() < 1e-6


def test_float32_chunked_checkpointed_far_field(sphere_result):
    quad, coef, k, th, ph, ref = _batch_from_result(sphere_result[0], torch.float32)
    coef = coef.clone().requires_grad_(True)
    F = far_field(coef, quad, k, th, ph, chunk=97, grad_checkpoint=True)
    err = (F[0].detach().numpy() - ref).__abs__().max() / np.abs(ref).max()
    assert err < 2e-5, err
    F.abs().sum().backward()
    assert torch.isfinite(coef.grad.abs()).all() and coef.grad.abs().max() > 0
