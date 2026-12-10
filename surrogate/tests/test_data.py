from __future__ import annotations

import numpy as np
import torch

from rka_surrogate.data import RcsDataset, collate, mirror_labels, mirror_symmetric
from rka_surrogate.features import N_FEATURES


def test_dataset_items_and_collate(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(token_budget=120, n_exc_per_item=8, max_coef_exc=2), splits=["train"])
    assert len(ds.designs) == 3 and len(ds) == 6          # 3 designs x 2 frequencies
    it = ds[0]
    assert it["exc_theta"].shape == (8,) and it["coef_re"].shape[0] == 2 and it["coef_re"].shape[1] == 480
    assert it["tok_feat"].shape == (120, N_FEATURES) and abs(it["tok_w"].sum() - 1) < 1e-5
    b = collate([ds[0], ds[3]])
    assert b["verts"].shape[0] == 2 and b["tok_feat"].shape == (2, 120, N_FEATURES)
    assert b["interp_idx"].max() < 120 and b["edge_index"].shape[0] == 2
    # edge indices of item 2 are offset by T
    assert int(b["edge_index"].max()) >= 120
    np.testing.assert_allclose(b["interp_w"].sum(-1)[b["rwg_mask"]], 1.0, atol=1e-5)
    # coefficient excitations come first and are labelled
    assert bool(b["coef_mask"].all())


def test_partial_labels_and_eval_mode(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(token_budget=None, label_fraction=0.3, label_block=2, n_exc_per_item=100), splits=["train"],
                    mode="eval")
    des = ds.designs[0]
    frac = des["mask"].mean()
    assert 0.1 < frac < 0.6
    it = ds[0]
    assert it["exc_mask"].shape == (20,) and it["exc_mask"].sum() == des["mask"][0].sum()
    # both polarisations of a labelled angle are labelled together
    m = des["mask"][0].reshape(10, 2)
    assert (m[:, 0] == m[:, 1]).all()
    spent, full = ds.label_cost()
    assert 0 < spent < full


def test_mirror_symmetry_and_label_transform(sphere_result):
    from rka_py.io import ResultFile
    path, v, t = sphere_result
    assert mirror_symmetric(v)
    assert not mirror_symmetric(v + np.array([0.0, 0.01, 0.0]) * np.sin(7 * v[:, :1]))
    with ResultFile(path) as rf:
        th, ph = rf.theta_deg, rf.phi_deg
        F = rf.far_field()                              # (Na, Np, 2)
    # fixture has phi in {0, 40}; mirror of phi = 40 is phi = -40 which equals F(phi=40) with signs only if the
    # solver result for -40 matches: check the sign rule through the stored phi = 0 / 180-degree-symmetric cases instead
    # (phi = 0 maps onto itself, so F must be (F_th, -F_ph) / (-F_th, F_ph) -> cross terms vanish, co-pol invariant)
    i0 = np.flatnonzero(np.isclose(ph, 0.0))
    pol = np.array([0, 1])
    for i in i0:
        Fm = mirror_labels(F[i], pol)
        np.testing.assert_allclose(np.abs(Fm), np.abs(F[i]))
        np.testing.assert_allclose(np.diag(Fm[:, [0, 1]]), np.diag(F[i]), atol=1e-12)    # co-pol F_tt, F_pp unchanged


def test_mirror_rule_against_solver(solve):
    """Far field of the mirrored excitation (theta, -phi) of a y-symmetric body equals the sign-flipped original."""
    from rka_py.io import ResultFile
    from rka_surrogate.tools.meshgen import icosphere
    v, t = icosphere(0.08, 2, (1.2, 0.9, 1.0))
    assert mirror_symmetric(v)
    cfg = {"frequency_hz": 1.2e9, "excitation": {"mode": "monostatic", "theta_deg": [70.0], "phi_deg": [40.0, -40.0],
                                                  "polarizations": ["theta", "phi"]}}
    with ResultFile(solve(v, t, cfg)) as rf:
        F = rf.far_field()                              # (2, 2, 2): [angle, tx, rx]
        sig = rf.sigma_m2()
    np.testing.assert_allclose(mirror_labels(F[0], np.array([0, 1])), F[1], rtol=2e-2, atol=2e-2 * np.abs(F).max())
    np.testing.assert_allclose(sig[0], sig[1], rtol=3e-2, atol=3e-2 * sig.max())
