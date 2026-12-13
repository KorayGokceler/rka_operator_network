"""Token mixers (backbones.py): masking, mesh independence (mass weighting), RoPE relativity, model integration."""
from __future__ import annotations

import pytest
import torch

from rka_surrogate.backbones import (AnchorAttention, MixerBlock, Rope3d, SliceAttention, anchor_context, anchor_mass,
                                     batched_fps)
from rka_surrogate.layers import mass_weights


def _cloud(B=2, T=50, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, T, 3, generator=g) - 0.5
    h = torch.randn(B, T, D, generator=g)
    w = torch.rand(B, T, generator=g) + 0.1
    mask = torch.ones(B, T, dtype=torch.bool)
    if B > 1:
        mask[1, 40:] = False
    return x, h, mass_weights(w, mask), mask


def test_fps_picks_distinct_valid_points_and_flags_short_items():
    x, _, _, mask = _cloud()
    idx, valid = batched_fps(x, mask, 45)
    assert valid[0].all() and valid[1, :40].all() and not valid[1, 40:].any()
    for b, n in ((0, 45), (1, 40)):
        sel = idx[b, :n]
        assert sel.unique().numel() == n and mask[b, sel].all()


def test_anchor_mass_partitions_the_weights():
    x, _, w, mask = _cloud()
    idx, valid = batched_fps(x, mask, 12)
    m = anchor_mass(x, w, mask, idx, valid, chunk=7)
    torch.testing.assert_close(m.sum(1), (w * mask).sum(1))
    assert (m[valid] > 0).all()


def test_rope_scores_depend_on_relative_position_only():
    rope = Rope3d(12).double()
    q, k = torch.randn(1, 2, 5, 12, dtype=torch.float64), torch.randn(1, 2, 7, 12, dtype=torch.float64)
    xq, xk = torch.rand(1, 5, 3, dtype=torch.float64), torch.rand(1, 7, 3, dtype=torch.float64)
    s0 = rope(q, xq) @ rope(k, xk).transpose(-1, -2)
    sh = torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64)
    s1 = rope(q, xq + sh) @ rope(k, xk + sh).transpose(-1, -2)
    torch.testing.assert_close(s0, s1, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("kind", ["transolver", "anchor_full", "anchor_sub"])
def test_mixers_ignore_padding(kind):
    torch.manual_seed(0)
    x, h, w, mask = _cloud(B=1, T=30)
    if kind == "transolver":
        mix = SliceAttention(16, 4, 8)
    else:
        mix = AnchorAttention(16, 2, rope=True)
    n_anchor = 64 if kind == "anchor_full" else 10

    def run(x, h, w, mask):
        ctx = dict(w=w, x=x)
        ctx.update(anchor_context(x, w, mask, n_anchor))
        return mix(h, mask, ctx)

    ref = run(x, h, w, mask)
    pad = 9
    xp = torch.cat([x, torch.randn(1, pad, 3)], 1)
    hp = torch.cat([h, torch.randn(1, pad, 16)], 1)
    wp = torch.cat([w, torch.zeros(1, pad)], 1)
    mp = torch.cat([mask, torch.zeros(1, pad, dtype=torch.bool)], 1)
    out = run(xp, hp, wp, mp)
    torch.testing.assert_close(out[:, :30], ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kind", ["transolver", "anchor_full"])
def test_mixers_are_mass_weighted_quadratures(kind):
    """Splitting every token into two coincident half-weight tokens must not change the output (mesh independence)."""
    torch.manual_seed(1)
    x, h, w, mask = _cloud(B=1, T=20)
    mix = SliceAttention(16, 4, 8) if kind == "transolver" else AnchorAttention(16, 2, rope=True)

    def run(x, h, w, mask):
        ctx = dict(w=w, x=x)
        ctx.update(anchor_context(x, w, mask, 10_000))
        return mix(h, mask, ctx)

    ref = run(x, h, w, mask)
    out = run(torch.cat([x, x], 1), torch.cat([h, h], 1), torch.cat([w, w], 1) / 2, torch.cat([mask, mask], 1))
    torch.testing.assert_close(out[:, :20], ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out[:, 20:], ref, rtol=1e-4, atol=1e-5)


def test_mixer_block_masks_padding_and_backprops():
    x, h, w, mask = _cloud()
    blk = MixerBlock(16, SliceAttention(16, 4, 8))
    out = blk(h.requires_grad_(), mask, dict(w=w, x=x))
    assert (out[1, 40:] == 0).all()
    out.sum().backward()
    assert torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0


# ------------------------------------------------------------------------------------ model integration (rka_solve)
VARIANTS = {
    "transolver": dict(backbone="transolver", n_slices=8),
    "anchor": dict(backbone="anchor", n_anchors=40),
    "anchor_nomp_headmix": dict(backbone="anchor", n_anchors=40, local_mp=False, head_mix_layers=1, head_mix_slices=4),
    "galerkin_headmix": dict(head_mix_layers=2, head_mix_slices=4),
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_start_at_po_and_train(tiny_shard, name):
    from test_model import SMALL, _batch
    from rka_surrogate.model import RcsOperator
    ds, b = _batch(tiny_shard, 100, mode="train", n=2)
    torch.manual_seed(0)
    ref = RcsOperator(**SMALL).eval()
    m = RcsOperator(**SMALL, **VARIANTS[name])
    with torch.no_grad():
        po, out0 = ref(b)["F"], m.eval()(b)["F"]
    torch.testing.assert_close(out0, po, rtol=1e-4, atol=1e-9)        # zero-initialised head: every variant == PO
    m.train()
    for p in m.head_out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    out = m(b)
    assert torch.isfinite(out["sigma"]).all()
    (out["sigma_norm"].log1p().sum() + out["coeff"].abs().sum()).backward()
    trunk = [p for n, p in m.named_parameters() if n.startswith("blocks.")]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trunk)
    assert sum(float(p.grad.abs().sum()) for p in trunk) > 0


@pytest.mark.parametrize("name", ["transolver", "anchor_nomp_headmix"])
def test_variants_checkpointing_is_exact(tiny_shard, name):
    from test_model import SMALL, _batch
    from rka_surrogate.model import RcsOperator
    ds, b = _batch(tiny_shard, 100, mode="train", n=2)
    res = []
    for ckpt in (False, True):
        torch.manual_seed(1)
        m = RcsOperator(**SMALL, **VARIANTS[name], grad_checkpoint=ckpt)
        m.train()
        for p in m.head_out.parameters():
            torch.nn.init.normal_(p, std=0.05)
        out = m(b)
        out["sigma_norm"].log1p().sum().backward()
        res.append((out["F"].detach(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    torch.testing.assert_close(res[0][0], res[1][0], rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(res[0][1], res[1][1], rtol=2e-3, atol=1e-6)
