"""Query independence, mixed-precision gradients and sampling weights on small CPU meshes."""
from unittest.mock import patch

import pytest
import torch

from rka_surrogate.features import FEATURE_NAMES
from rka_surrogate.gpu_cost import synthetic_batch
from rka_surrogate.losses import compute_loss, current_query_loss, sample_rwgs
from rka_surrogate.model import RcsOperator


def setup_case(decoder):
    torch.manual_seed(17)
    b, _ = synthetic_batch(420, 64, 4, B=2, Kc=2, anchors=16, fine_features=True)
    m = RcsOperator(backbone="anchor", decoder=decoder, dim=32, n_heads=4, head_dim=32,
                    rff_dim=8, cond_dim=16, n_blocks=1, n_anchors=16, dec_dim=32, dec_heads=4,
                    dec_head_dim=16, dec_chunk=47, grad_checkpoint=True, head_mix_layers=1)
    # Exercise the learned corrections, which are initially zero for the PO prior.
    torch.nn.init.normal_(m.head_out.weight, std=0.02)
    if decoder != "interp":
        torch.nn.init.normal_(m.fine_out.weight, std=0.02)
    return b, m


@pytest.mark.parametrize("decoder", ["anchored", "interp", "xattn"])
def test_queries_match_full_mesh(decoder):
    b, m = setup_case(decoder)
    ids = torch.randint(b["rwg_mask"].shape[1], (2, 87))
    with torch.no_grad():
        full = m(b)
    ref = full["coeff"].gather(2, ids[:, None].expand(-1, 2, -1))
    with patch("rka_surrogate.model.rwg_quadrature", side_effect=AssertionError):
        sub = m.current_coefficients(b, ids)[:, :2]
        torch.testing.assert_close(sub, ref, atol=2e-6, rtol=1e-4)
        terms, _ = current_query_loss(m, b, {}, 0, 0)
        torch.testing.assert_close(terms["coef"], compute_loss(full, b, {})["coef"])
    sub.abs().mean().backward()
    if decoder == "anchored":
        for p in (m.pool.message[0].weight, m.readout.kv.weight, m.dec_xattn.kv.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_anchored_query_bfloat16():
    b, m = setup_case("anchored")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        terms, _ = current_query_loss(m, b, {}, 56, 0.2)
    terms["total"].backward()
    assert torch.isfinite(m.readout.q.weight.grad).all()


def test_edge_mixture_weights_and_padding():
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    feat = torch.zeros(2, 4, len(FEATURE_NAMES))
    feat[0, 0, FEATURE_NAMES.index("is_sharp")] = 1
    ids = torch.tensor([[0, 1], [0, 1]])
    with patch("torch.multinomial", return_value=ids) as draw:
        _, weights = sample_rwgs(dict(rwg_mask=mask, rwg_feat=feat), 2, 0.5)
    probs = torch.tensor([[0.625, 0.125, 0.125, 0.125], [0.5, 0.5, 0., 0.]])
    torch.testing.assert_close(draw.call_args.args[0], probs)
    torch.testing.assert_close(weights * probs.gather(1, ids), torch.full_like(weights, 0.5))


def test_current_warmup_and_missing_labels():
    from rka_surrogate.train import RcsLightning

    b, m = setup_case("anchored")
    module = RcsLightning(dict(model=m.cfg, loss={"coef": 3.0},
                               train=dict(current_only_steps=2, full_field_every=4, rwg_queries=30)))
    with patch.object(module, "log"), torch.no_grad():
        with patch("rka_surrogate.model.rwg_quadrature", side_effect=AssertionError):
            assert torch.isfinite(module.training_step(b, 0))
        assert module._last_train_terms["query_step"] == 1
        b["coef_mask"][0] = False
        b["coef_re"][0] = b["coef_im"][0] = 0
        assert torch.isfinite(module.training_step(b, 1))
        assert module._last_train_terms["query_step"] == 0
        assert "F" in module._last_train_terms
