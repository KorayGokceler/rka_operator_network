"""Learned cross-attention decoder (model.decoder = xattn, decoder.py)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rka_surrogate.data import RcsDataset, collate
from rka_surrogate.model import RcsOperator
from test_model import SMALL, _batch

XA = dict(decoder="xattn", dec_dim=16, dec_heads=4, dec_head_dim=16)


def _randomise(m, std=0.05):
    for mod in (m.head_out, m.fine_out):
        for p in mod.parameters():
            torch.nn.init.normal_(p, std=std)


def test_untrained_xattn_is_full_mesh_po(tiny_shard):
    """PO is evaluated at every RWG: an untrained xattn model with few tokens == the untrained T = N model."""
    _, full = _batch(tiny_shard, None, n=2)
    _, few = _batch(tiny_shard, 60, n=2, fine_features=True, interp_k=6)
    assert "rwg_feat" in few and "rwg_feat" not in full
    torch.manual_seed(0)
    ref = RcsOperator(**SMALL).eval()
    m = RcsOperator(**SMALL, **XA).eval()
    with torch.no_grad():
        got, want = m(few)["F"], ref(full)["F"]
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5 * float(want.abs().max()))


def test_xattn_trains_end_to_end(tiny_shard):
    _, b = _batch(tiny_shard, 60, mode="train", n=2, fine_features=True)
    torch.manual_seed(0)
    m = RcsOperator(**SMALL, **XA, backbone="anchor", n_anchors=20).train()
    _randomise(m)
    out = m(b)
    assert torch.isfinite(out["sigma"]).all() and out["coeff"].shape[-1] == b["rwg_feat"].shape[1]
    (out["sigma_norm"].log1p().sum() + out["coeff"].abs().sum()).backward()
    for prefix in ("blocks.", "dec_xattn.", "fine_head.", "encoder."):
        ps = [p for n, p in m.named_parameters() if n.startswith(prefix)]
        assert ps and all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps), prefix
        assert sum(float(p.grad.abs().sum()) for p in ps) > 0, prefix


def test_xattn_checkpointing_and_chunking_are_exact(tiny_shard):
    _, b = _batch(tiny_shard, 60, mode="train", n=2, fine_features=True)
    res = []
    for ckpt, chunk, dchunk in ((False, None, 4096), (True, 37, 50)):
        torch.manual_seed(1)
        m = RcsOperator(**SMALL, **XA, grad_checkpoint=ckpt, fine_chunk=chunk, dec_chunk=dchunk).train()
        _randomise(m)
        out = m(b)
        out["sigma_norm"].log1p().sum().backward()
        res.append((out["F"].detach(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    torch.testing.assert_close(res[0][0], res[1][0], rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(res[0][1], res[1][1], rtol=2e-3, atol=1e-6)


def test_xattn_predict_coefficients_matches_forward(tiny_shard):
    _, b = _batch(tiny_shard, 60, mode="train", n=2, fine_features=True)
    torch.manual_seed(2)
    m = RcsOperator(**SMALL, **XA).eval()
    _randomise(m, 0.2)
    with torch.no_grad():
        kc = b["coef_re"].shape[1]
        got = m.predict_coefficients(b)[:, :kc]
        ref = m(b)["coeff"]
    torch.testing.assert_close(got, ref.to(got.dtype), rtol=1e-4, atol=1e-6 * float(ref.abs().max()))


def test_xattn_ignores_rwg_padding(tiny_shard):
    """A design padded to a larger N (collated with a bigger one) predicts the same far field."""
    ds = RcsDataset(tiny_shard, dict(token_budget=60, fine_features=True), splits=["train"], mode="eval")
    it = ds[0]
    big = dict(it)
    n = it["rwg_tri_plus"].shape[0]
    torch.manual_seed(3)
    m = RcsOperator(**SMALL, **XA).eval()
    _randomise(m, 0.2)
    with torch.no_grad():
        a = m(collate([it]))["F"][0]
        b = collate([it, big])                                   # same item twice: no padding
        # pad item 0 artificially: append 7 dummy RWGs (mask False)
        pb = collate([it])
        for key in [k for k in pb if k.startswith("rwg_") and k != "rwg_mask"] + ["interp_idx", "interp_w"]:
            t = pb[key]
            pb[key] = torch.cat([t, torch.zeros((1, 7) + tuple(t.shape[2:]), dtype=t.dtype)], dim=1)
        pb["rwg_mask"] = torch.cat([pb["rwg_mask"], torch.zeros(1, 7, dtype=torch.bool)], dim=1)
        c = m(pb)["F"][0]
    assert n > 0 and b["rwg_feat"].shape[1] == n
    torch.testing.assert_close(c, a, rtol=1e-5, atol=1e-9)


def test_fine_feature_cache_is_rebuilt_when_needed(tiny_shard, tmp_path):
    ds0 = RcsDataset(tiny_shard, dict(token_budget=60, cache_dir=str(tmp_path)), splits=["train"], mode="eval")
    assert ds0.cache(0).rwg_feat is None and "rwg_feat" not in ds0[0]
    ds1 = RcsDataset(tiny_shard, dict(token_budget=60, cache_dir=str(tmp_path), fine_features=True), splits=["train"], mode="eval")
    f = ds1.cache(0).rwg_feat
    assert f is not None and f.shape[0] == ds1[0]["rwg_tri_plus"].shape[0]
    np.testing.assert_array_equal(ds1[0]["tok_feat"], ds0[0]["tok_feat"])
    ds2 = RcsDataset(tiny_shard, dict(token_budget=60, cache_dir=str(tmp_path), fine_features=True), splits=["train"], mode="eval")
    np.testing.assert_array_equal(ds2.cache(0).rwg_feat, f)
    ds3 = RcsDataset(tiny_shard, dict(token_budget=60, cache_dir=str(tmp_path)), splits=["train"], mode="eval")
    assert ds3.cache(0).rwg_feat is None


def test_xattn_rejects_missing_features(tiny_shard):
    _, b = _batch(tiny_shard, 60, n=1)
    m = RcsOperator(**SMALL, **XA).eval()
    with pytest.raises(KeyError, match="fine_features"):
        m(b)
