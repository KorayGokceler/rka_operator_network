from __future__ import annotations


import numpy as np
import pytest
import torch

from rka_surrogate.config import load_config, parse_overrides
from rka_surrogate.layers import (FiLM, LinearAttention, LocalMessagePassing, MassAwareBlock, MultiScaleRFF, RandomFourierFeatures,
                                  mass_weights)
from rka_surrogate.losses import compute_loss, sector_mask
from rka_surrogate.metrics import sigma_metrics


def test_rff_approximates_gaussian_kernel():
    torch.manual_seed(0)
    r = RandomFourierFeatures(3, 8192, length_scale=0.5)
    x, y = torch.randn(20, 3) * 0.4, torch.randn(20, 3) * 0.4
    approx = (r(x) * r(y)).sum(-1)
    exact = torch.exp(-((x - y) ** 2).sum(-1) / (2 * 0.5 ** 2))
    assert (approx - exact).abs().max() < 0.05
    ms = MultiScaleRFF(3, 96, [0.1, 0.3, 1.0])
    assert ms(x).shape == (20, ms.out_dim) and ms.out_dim == 96


def test_mass_weights_and_mass_aware_attention_is_discretisation_independent():
    torch.manual_seed(0)
    area = torch.tensor([[1.0, 2.0, 3.0, 0.0]])
    mask = torch.tensor([[True, True, True, False]])
    w = mass_weights(area, mask)
    assert abs(float(w.sum()) - 1) < 1e-6 and float(w[0, 3]) == 0
    att = LinearAttention(16, 4).eval()
    x = torch.randn(1, 3, 16)
    m3 = torch.ones(1, 3, dtype=torch.bool)
    w3 = torch.tensor([[0.2, 0.3, 0.5]])
    out = att(x, x, x, mask=m3, weights=w3)
    # split every token into two copies with half the weight: same global operator, same output at the original tokens
    x2 = x.repeat_interleave(2, dim=1)
    out2 = att(x, x2, x2, mask=torch.ones(1, 6, dtype=torch.bool), weights=w3.repeat_interleave(2, dim=1) / 2)
    torch.testing.assert_close(out, out2, rtol=1e-5, atol=1e-6)
    # padding does not change valid outputs
    xp = torch.cat([x, torch.randn(1, 2, 16)], 1)
    outp = att(xp, xp, xp, mask=torch.tensor([[True] * 3 + [False] * 2]), weights=torch.cat([w3, torch.zeros(1, 2)], 1))
    torch.testing.assert_close(out, outp[:, :3], rtol=1e-5, atol=1e-6)
    blk = MassAwareBlock(16, 4).eval()
    assert blk(x, m3, w3).shape == x.shape
    g, b = FiLM(8, 16)(torch.randn(2, 8))
    assert float(g.abs().max()) == 0 and float(b.abs().max()) == 0           # identity at init


def test_local_message_passing_is_local():
    torch.manual_seed(0)
    mp = LocalMessagePassing(16).eval()
    # two disconnected chains of 3 tokens (flattened B*T indices)
    ei = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])
    h = torch.randn(1, 6, 16)
    x, n, sp, m = torch.rand(1, 6, 3), torch.nn.functional.normalize(torch.randn(1, 6, 3), dim=-1), torch.ones(1), torch.ones(1, 6, dtype=torch.bool)
    out = mp(h, x, n, sp, ei, m)
    h2 = h.clone()
    h2[0, 0, 0] += 1.0                                # one channel: LayerNorm removes a shift of all channels
    out2 = mp(h2, x, n, sp, ei, m)
    assert (out2[0, 3:] - out[0, 3:]).abs().max() == 0          # component B untouched
    assert (out2[0, 1] - out[0, 1]).abs().max() > 0             # neighbour changes
    assert (out2[0, 2] - out[0, 2]).abs().max() == 0            # two hops away: only one round of message passing


def _batch(K=6):
    th = torch.full((1, K), 90.0)
    ph = torch.tensor([[0.0, 10.0, 20.0, 60.0, 90.0, 120.0]])
    sig = torch.rand(1, K, 2) + 0.1
    F = torch.complex(torch.randn(1, K, 2), torch.randn(1, K, 2))
    return dict(freq_hz=torch.tensor([1e9], dtype=torch.float64), exc_theta=th, exc_phi=ph, exc_pol=torch.zeros(1, K, dtype=torch.long),
                exc_mask=torch.ones(1, K, dtype=torch.bool), sigma=sig, F_re=F.real, F_im=F.imag), sig, F


def test_losses_vanish_for_perfect_prediction_and_respect_the_mask():
    b, sig, F = _batch()
    lam2 = (299792458.0 / 1e9) ** 2
    out = {"sigma_norm": sig / lam2, "F": F, "sigma": sig}
    t = compute_loss(out, b, {})
    assert float(t["total"]) < 1e-9
    # wrong prediction on an excitation without label must not matter
    b2 = dict(b, exc_mask=torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool))
    bad = {"sigma_norm": out["sigma_norm"].clone(), "F": F.clone(), "sigma": sig}
    bad["sigma_norm"][0, 5] *= 100.0
    bad["F"][0, 5] *= 10.0
    assert float(compute_loss(bad, b2, {})["total"]) < 1e-9
    assert float(compute_loss(bad, b, {})["total"]) > 1e-2
    # sector: |angle to nose (theta 90, phi 0)| <= 30 deg -> phi 0, 10, 20 only
    assert sector_mask(b, dict(nose_theta_deg=90.0, nose_phi_deg=0.0, sector_deg=30.0))[0].tolist() == [True, True, True, False, False, False]
    # coefficient term
    out_c = dict(out, coeff=torch.complex(torch.ones(1, 1, 5), torch.zeros(1, 1, 5)))
    bc = dict(b, coef_re=torch.ones(1, 1, 5) * 2, coef_im=torch.zeros(1, 1, 5), coef_mask=torch.ones(1, 1, dtype=torch.bool))
    assert float(compute_loss(out_c, bc, {})["coef"]) == pytest.approx(0.25)


def test_metrics():
    rng = np.random.default_rng(0)
    n, E = 8, 12
    label = 10 ** rng.uniform(-9, 0, (n, E, 2))
    pol = np.tile([0, 1], E // 2)
    phi = np.repeat(180.0 - np.arange(E // 2) * 15.0, 2)          # around the PRIME nose (phi = 180 deg)
    th = np.full(E, 90.0)
    m = sigma_metrics(label, label, np.ones((n, E), bool), th, phi, pol)
    assert m["rms_db"] == 0 and m["sector_err_db"] == 0
    pred = label * 10 ** (2.0 / 10)                                  # +2 dB everywhere
    m = sigma_metrics(pred, label, np.ones((n, E), bool), th, phi, pol)
    assert m["rms_db"] == pytest.approx(2.0, abs=1e-6) and m["sector_err_db"] == pytest.approx(2.0, abs=1e-6)
    assert m["spearman"] == pytest.approx(1.0)                       # a constant shift keeps the ranking
    # entries below -80 dBsm are excluded from the RMS
    tiny = label.copy()
    tiny[:, :, :] = 1e-12
    tiny[:, :2, :] = 1e-3
    pred2 = tiny.copy()
    pred2[:, 2:, :] *= 100
    m2 = sigma_metrics(pred2, tiny, np.ones((n, E), bool), th, phi, pol)
    assert m2["rms_db"] == 0.0
    # partially labelled: unlabeled excitations are ignored
    mk = np.zeros((n, E), bool)
    mk[:, :4] = True
    wrong = label.copy()
    wrong[:, 4:] *= 1e3
    assert sigma_metrics(wrong, label, mk, th, phi, pol)["rms_db"] == 0.0


def test_relative_l2_of_the_linear_sigma_curve():
    rng = np.random.default_rng(1)
    n, E = 5, 12
    label = 10 ** rng.uniform(-6, 0, (n, E, 2))
    pol = np.tile([0, 1], E // 2)
    phi = np.repeat(np.arange(E // 2) * 30.0, 2)
    th = np.full(E, 90.0)
    ones = np.ones((n, E), bool)
    m = sigma_metrics(label, label, ones, th, phi, pol)
    assert m["rel_l2"] == 0.0 and m["rel_l2_median"] == 0.0
    m = sigma_metrics(label * 1.1, label, ones, th, phi, pol)          # +10 % everywhere -> 0.1 on every curve
    assert m["rel_l2"] == pytest.approx(0.1) and m["rel_l2_median"] == pytest.approx(0.1)
    # a deep null predicted 30 dB too high barely moves the energy-weighted error (unlike the dB metrics)
    lab = np.ones((1, E, 2))
    lab[0, 0, 0] = 1e-6
    pr = lab.copy()
    pr[0, 0, 0] = 1e-3
    m = sigma_metrics(pr, lab, np.ones((1, E), bool), th, phi, pol)
    assert m["rel_l2"] < 1e-3
    # only the co-polar receive channel and the labelled angles count
    cross = label.copy()
    cross[np.arange(n)[:, None], np.arange(E)[None], 1 - pol[None]] *= 5
    assert sigma_metrics(cross, label, ones, th, phi, pol)["rel_l2"] == pytest.approx(0.0)
    mk = np.zeros((n, E), bool)
    mk[:, :6] = True
    wrong = label.copy()
    wrong[:, 6:] *= 3
    assert sigma_metrics(wrong, label, mk, th, phi, pol)["rel_l2"] == pytest.approx(0.0)


def test_config_overrides():
    ov = parse_overrides(["model.dim=64", "data.shards=[a.h5,b.h5]", "train.lr=3e-4", "model.po_residual=false"])
    cfg = load_config(None, ov)
    assert cfg.model.dim == 64 and cfg.data.shards == ["a.h5", "b.h5"] and cfg.train.lr == 3e-4 and cfg.model.po_residual is False
    assert load_config(None).loss.floor_db == 50.0


def test_rank_loss_penalises_swapped_designs_only():
    b, sig, F = _batch()
    lam2 = (299792458.0 / 1e9) ** 2
    cat = lambda t, s=1.0: torch.cat([t, t * s, t * s * s], 0)                     # noqa: E731
    b3 = {k: (torch.cat([v] * 3, 0) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v) for k, v in b.items()}
    lab = cat(sig, 2.0)                                                             # designs ranked 0 < 1 < 2 (3 dB steps)
    b3["sigma"] = lab
    cfg = dict(rank=1.0, nose_theta_deg=90.0, nose_phi_deg=0.0, sector_deg=30.0)
    good = {"sigma_norm": cat(sig, 1.5) / lam2, "F": cat(F), "sigma": cat(sig)}    # wrong scale, right order
    bad = {"sigma_norm": cat(sig, 0.7) / lam2, "F": cat(F), "sigma": cat(sig)}     # reversed order
    lg, lb = compute_loss(good, b3, cfg)["rank"], compute_loss(bad, b3, cfg)["rank"]
    assert float(lb) > float(lg) > 0
    assert float(compute_loss(good, b3, dict(cfg, rank=0.0))["rank"]) == 0.0
