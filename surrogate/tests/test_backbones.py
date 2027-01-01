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
    "anchor_enrich": dict(backbone="anchor", n_anchors=40, enrich_waves=2),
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


@pytest.mark.parametrize("name", ["transolver", "anchor_nomp_headmix", "anchor_enrich"])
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


def test_enriched_decoder_matches_reference(tiny_shard):
    """Enriched decoding == sum_j w_nj [J0_j + sum_m J_mj exp(-j k g_mj.(c_n - x_j))] projected on nu_n, times the phase."""
    from test_model import SMALL, _batch
    from rka_surrogate.model import RcsOperator
    from rka_surrogate.physics import incident_vectors
    from rka_surrogate.rwg import RWG_KEYS, rwg_quadrature
    ds, b = _batch(tiny_shard, 100, mode="train", n=2)
    torch.manual_seed(3)
    m = RcsOperator(**SMALL, enrich_waves=2).eval()
    for p in m.head_out.parameters():
        torch.nn.init.normal_(p, std=0.3)
    with torch.no_grad():
        h = m.encode(b)
        k = m.wavenumber(b).float()
        th, ph = torch.deg2rad(b["exc_theta"][:, :3]), torch.deg2rad(b["exc_phi"][:, :3])
        kh, ee = incident_vectors(th, ph, b["exc_pol"][:, :3])
        Jr, Ji, G = m._token_currents(h, b, kh, ee, b["exc_pol"][:, :3], m.freq(k * b["L"]))
        g_, Wr, Wi = G
        assert g_.abs().max() > 0.05 and Wr.abs().max() > 0
        rwg = {kk: b[f"rwg_{kk}"].long() for kk in RWG_KEYS}
        quad = rwg_quadrature(b["verts"], b["tris"].long(), rwg, b["rwg_mask"], 6, dtype=torch.float32)
        er, ei = m._fine_coef_fn(Jr, Ji, b, quad, k, kh, G)(0, quad.mid.shape[1])
        got = torch.complex(er, ei)
        J = torch.complex(Jr, Ji)                                                   # (B,E,T,3)
        W = torch.complex(Wr, Wi)                                                   # (B,E,T,M,3)
        xt = b["tok_x"] * b["L"][:, None, None] + b["center"][:, None, :]
        ar = torch.arange(2)[:, None, None]
        idx, w = b["interp_idx"].long(), b["interp_w"]
        dx = quad.mid[:, :, None, :] - xt[ar, idx]                                  # (B,N,K,3)
        Gs = g_.permute(0, 2, 1, 3, 4)[ar, idx]                                     # (B,N,K,E,M,3)
        Ws = W.permute(0, 2, 1, 3, 4)[ar, idx]
        Js = J.permute(0, 2, 1, 3)[ar, idx]                                         # (B,N,K,E,3)
        pw = torch.exp(-1j * k[:, None, None, None, None] * (dx[:, :, :, None, None, :] * Gs).sum(-1))   # (B,N,K,E,M)
        tot = Js + (Ws * pw[..., None]).sum(4)                                      # (B,N,K,E,3)
        env = ((tot * w[..., None, None]).sum(2) * quad.nu[:, :, None, :]).sum(-1)  # (B,N,E)
        ref = env.permute(0, 2, 1) * torch.exp(-1j * k[:, None, None] * torch.einsum("bnx,bex->ben", quad.mid, kh))
    torch.testing.assert_close(got, ref.to(got.dtype), rtol=2e-4, atol=1e-6 * float(ref.abs().max()))


def test_fast_anchor_selection_is_the_plain_farthest_point_sampling():
    from rka_surrogate.backbones import batched_fps, fps_indices
    for seed, t, n in ((0, 400, 399), (1, 3000, 700), (2, 50, 1)):
        x = torch.randn(t, 3, generator=torch.Generator().manual_seed(seed))
        want = batched_fps(x[None], torch.ones(1, t, dtype=torch.bool), n)[0][0]
        assert torch.equal(torch.from_numpy(fps_indices(x.numpy(), n)), want)
