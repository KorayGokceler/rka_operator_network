"""The GPU-friendly forms give the same numbers as the plain ones."""
import torch

from rka_surrogate.backbones import AnchorAttention
from rka_surrogate.layers import gather_rows


def test_gather_rows_matches_advanced_indexing():
    torch.manual_seed(0)
    x = torch.randn(2, 7, 3, 2, dtype=torch.float64, requires_grad=True)
    idx = torch.randint(0, 7, (2, 5, 4))
    c = torch.randn(2, 5, 4, 3, 2, dtype=torch.float64)
    want = x[torch.arange(2)[:, None, None], idx]
    got = gather_rows(x, idx)
    assert torch.equal(got, want)
    g1, = torch.autograd.grad((want * c).sum(), x)
    g2, = torch.autograd.grad((got * c).sum(), x)
    assert torch.allclose(g1, g2)


def test_mass_bias_as_a_key_feature_equals_the_mask():
    torch.manual_seed(0)
    x, pos = torch.randn(2, 20, 48, dtype=torch.float64), torch.randn(2, 20, 3, dtype=torch.float64)
    idx = torch.stack([torch.randperm(20)[:6] for _ in range(2)])
    logw = torch.log(torch.rand(2, 6, dtype=torch.float64) * 1e-4)
    logw[1, 4:] = float("-inf")                                                  # two invalid anchors
    a = AnchorAttention(48, 3, flash=False).double()
    ctx = dict(anchor_idx=idx, anchor_logw=logw, anchor_x=gather_rows(pos, idx), x=pos)
    want = a(x, None, ctx)
    g1 = torch.autograd.grad(want.square().sum(), list(a.parameters()))
    a.flash = True
    got = a(x, None, ctx)
    g2 = torch.autograd.grad(got.square().sum(), list(a.parameters()))
    assert torch.allclose(got, want, rtol=1e-10)
    assert all(torch.allclose(p, q, rtol=1e-8, atol=1e-10) for p, q in zip(g1, g2))
