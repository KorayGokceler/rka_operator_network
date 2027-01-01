"""GPU-efficiency options (docs/arsiv/gpu-efficiency.md): fused head, precomputed anchors, mixed-precision safety
(bf16 / fp16 autocast), the trace-based cost model. Synthetic sphere designs only (no solver needed), all small."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from rka_surrogate.config import resolve_derived
from rka_surrogate.gpu_cost import GPUS, OpTrace, predict_seconds, synthetic_batch, trace_step
from rka_surrogate.layers import LinearAttention, RandomFourierFeatures
from rka_surrogate.losses import compute_loss
from rka_surrogate.model import RcsOperator, film_linear

SMALL = dict(dim=32, n_blocks=2, n_heads=4, rff_dim=16, head_dim=32, cond_dim=16, exc_chunk=5, backbone="anchor",
             n_anchors=24)


@pytest.fixture(scope="module")
def syn():
    torch.set_num_threads(1)
    return synthetic_batch(900, 96, 10, B=2, Kc=2, freq_hz=12e9, anchors=24)[0]


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    m = RcsOperator(**dict(SMALL, **kw))
    torch.manual_seed(seed + 1)
    for p in m.head_out.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return m


def _run(m, batch, amp=None):
    m.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=amp or torch.bfloat16, enabled=amp is not None):
        out = m(batch)
        loss = compute_loss(out, batch, {})["total"]
    loss.backward()
    grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    return out, loss.detach(), grads


def test_film_linear_is_exact():
    torch.manual_seed(0)
    lin = torch.nn.Linear(16 + 3, 8)
    h, g, b, x = torch.randn(2, 7, 16), torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(2, 5, 7, 3)
    ref = lin(torch.cat([h[:, None] * (1 + g[:, :, None]) + b[:, :, None], x], -1))
    torch.testing.assert_close(film_linear(lin, h, g, b, x), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("extra", [{}, dict(head_mix_layers=1, head_mix_slices=4), dict(decoder="xattn")])
def test_fused_head_and_mp_match_unfused(extra):
    batch = synthetic_batch(700, 64, 6, B=1, Kc=2, freq_hz=12e9, fine_features=extra.get("decoder") == "xattn")[0]
    ref_m, fus_m = _model(**extra), _model(**extra, fused_head=True, fused_mp=True)
    fus_m.load_state_dict(ref_m.state_dict())
    if extra.get("decoder") == "xattn":
        for m in (ref_m, fus_m):
            torch.nn.init.normal_(m.fine_out.weight, std=0.05)
        fus_m.fine_out.load_state_dict(ref_m.fine_out.state_dict())
    o1, l1, g1 = _run(ref_m, batch)
    o2, l2, g2 = _run(fus_m, batch)
    torch.testing.assert_close(o2["F"], o1["F"], rtol=1e-4, atol=1e-9)
    torch.testing.assert_close(l2, l1, rtol=1e-4, atol=1e-7)
    for n in g1:                                             # fp32 rounding only: per-tensor relative L2
        assert float((g2[n] - g1[n]).norm()) <= 1e-3 * float(g1[n].norm()) + 1e-9, n


def test_precomputed_anchors_match_in_model_fps(syn):
    m = _model()
    with torch.no_grad():
        a = m(syn)["F"]
        b = m({k: v for k, v in syn.items() if not k.startswith("anchor_")})["F"]
    assert syn["anchor_idx"].shape == (2, 24)
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-12)


def test_resolve_anchors_auto():
    cfg = resolve_derived(dict(model=dict(backbone="anchor", n_anchors=512), data=dict(anchors="auto")))
    assert cfg["data"]["anchors"] == 512
    cfg = resolve_derived(dict(model=dict(backbone="galerkin"), data=dict(anchors="auto")))
    assert cfg["data"]["anchors"] is None


def test_fused_mp_isolated_nodes_get_no_message():
    from rka_surrogate.layers import LocalMessagePassing
    torch.manual_seed(0)
    a, b = LocalMessagePassing(8), LocalMessagePassing(8, fused=True)
    b.load_state_dict(a.state_dict())
    for p in a.parameters():
        torch.nn.init.normal_(p, std=0.3)
    b.load_state_dict(a.state_dict())
    h, x, n = torch.randn(1, 6, 8), torch.rand(1, 6, 3), torch.nn.functional.normalize(torch.randn(1, 6, 3), dim=-1)
    ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])                # nodes 4, 5 have no edges
    mask = torch.ones(1, 6, dtype=torch.bool)
    torch.testing.assert_close(b(h, x, n, torch.ones(1), ei, mask), a(h, x, n, torch.ones(1), ei, mask), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("amp", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backbone", ["anchor", "galerkin"])
def test_autocast_train_step_runs_and_stays_close(syn, amp, backbone):
    """bf16/fp16 autocast used to crash (index_add_ dtype in the local message passing); now it runs and the loss,
    sigma and the predicted coefficients stay close to fp32."""
    m = _model(backbone=backbone, fused_head=True, fused_mp=True)
    o32, l32, g32 = _run(m, syn)
    o, l, g = _run(m, syn, amp)
    assert torch.isfinite(l) and all(torch.isfinite(v).all() for v in g.values())
    db = lambda s: 10 * torch.log10(s.double() + 1e-30)                                  # noqa: E731
    assert (db(o["sigma_norm"]) - db(o32["sigma_norm"])).abs().mean() < 0.1
    rel = (o["coeff"] - o32["coeff"]).abs().norm() / o32["coeff"].abs().norm()
    assert rel < 0.02, rel
    gv, gv32 = torch.cat([v.flatten() for v in g.values()]), torch.cat([g32[n].flatten() for n in g])
    assert torch.nn.functional.cosine_similarity(gv.double(), gv32.double(), dim=0) > 0.98


def test_untrained_model_far_field_is_fp32_under_autocast(syn):
    """Zero head = PO: every remaining operation (phase extraction, far field) must stay in fp32 under bf16 autocast."""
    torch.manual_seed(0)
    m = RcsOperator(**SMALL).eval()
    with torch.no_grad():
        ref = m(syn)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(syn)
            coef = m.predict_coefficients(syn)
        coef32 = m.predict_coefficients(syn)
    torch.testing.assert_close(out["F"], ref["F"], rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(coef, coef32, rtol=1e-5, atol=1e-12)


def test_rff_projection_is_fp32_under_autocast():
    rff = RandomFourierFeatures(3, 64, length_scale=0.05)
    x = torch.rand(4, 3) * 30.0                                    # wavelength-scaled coordinates: |Bx| ~ 10^3 rad
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = rff(x)
    torch.testing.assert_close(y.float(), rff(x), rtol=0, atol=1e-5)


def test_linear_attention_reductions_fp32_under_autocast():
    torch.manual_seed(0)
    att = LinearAttention(32, 4)
    x = torch.randn(1, 5000, 32)
    w = torch.full((1, 5000), 1.0 / 5000)                           # 2e-4 per token: fp16 subnormal territory after phi(k)
    ref = att(x, x, x, weights=w)
    with torch.autocast("cpu", dtype=torch.float16):
        out = att(x, x, x, weights=w)
    assert (out.float() - ref).abs().max() / ref.abs().max() < 1e-2


def test_op_trace_counts_matmul_flops_and_peak_memory():
    lin = torch.nn.Linear(64, 32)
    x = torch.randn(128, 64, requires_grad=True)
    with OpTrace() as tr:
        y = lin(x)
        big = torch.zeros(1000, 1000)                              # 4 MB live
        del big
        y.sum().backward()
    tot = tr.trace.totals()
    assert tot["flops"] == pytest.approx(3 * 2 * 128 * 64 * 32, rel=0.01)      # forward + 2 backward matmuls
    assert tr.trace.peak_live >= 4_000_000 and tot["kernels"] > 3


def test_trace_step_and_prediction(syn):
    m = _model(fused_head=True)
    tr = trace_step(m, syn, train=True, amp_dtype=torch.bfloat16)
    assert tr.totals()["flops"] > 0 and tr.peak_live > 0 and tr.base_bytes > 0
    for g in GPUS:
        p = predict_seconds(tr, g)
        assert p["step_s"] >= p["gpu_s"] > 0 and p["step_s"] >= p["cpu_dispatch_s"]
    assert predict_seconds(tr, "A100-40")["gpu_s"] <= predict_seconds(tr, "T4")["gpu_s"]   # tiny: latency bound


@pytest.mark.skipif(not os.environ.get("RKA_SLOW"), reason="torch.compile takes minutes on the CPU (set RKA_SLOW=1)")
def test_compiled_parts_match_eager(syn):
    ref_m, cm = _model(), _model(compile=True)
    cm.load_state_dict(ref_m.state_dict())
    o1, l1, _ = _run(ref_m, syn)
    o2, l2, _ = _run(cm, syn)
    torch.testing.assert_close(o2["F"], o1["F"], rtol=1e-3, atol=1e-9)


def test_anchors_are_kept_in_the_feature_cache(tiny_shard, tmp_path, monkeypatch):
    """Selected once (in the preparation processes), read back afterwards; another anchor count selects its own."""
    from rka_surrogate import backbones
    from rka_surrogate.data import RcsDataset
    cfg = dict(token_budget=60, anchors=16, cache_dir=str(tmp_path))
    want = RcsDataset(tiny_shard, dict(cfg, cache_dir=None), splits=["train"], mode="train").cache(0)
    RcsDataset(tiny_shard, cfg, splits=["train"], mode="train")
    calls, orig = [], backbones.precompute_anchors
    monkeypatch.setattr(backbones, "precompute_anchors", lambda *a: calls.append(a[2]) or orig(*a))
    got = RcsDataset(tiny_shard, cfg, splits=["train"], mode="train").cache(0)
    assert calls == []
    for k in ("anchor_idx", "anchor_valid", "anchor_mass"):
        assert np.array_equal(getattr(got, k), getattr(want, k)) and getattr(got, k).dtype == getattr(want, k).dtype
    other = RcsDataset(tiny_shard, dict(cfg, anchors=12), splits=["train"], mode="train").cache(0)
    assert other.anchor_idx.shape == (12,) and set(calls) == {12}
