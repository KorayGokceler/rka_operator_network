"""Context conditioning (hybrid MLFMA + model): data sampling, the token projection of solved coefficients, the
zero-initialised context path, fine-tuning from an unconditioned checkpoint and the per-k evaluation."""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rka_surrogate.constants import ETA0
from rka_surrogate.data import RcsDataset, collate, context_eval_ids
from rka_surrogate.model import RcsOperator, tangent_frame

SMALL = dict(dim=32, n_blocks=2, n_heads=4, rff_dim=16, head_dim=32, cond_dim=16, exc_chunk=7, backbone="anchor", n_anchors=16)


def test_context_eval_ids_spread_and_subset():
    coef = np.arange(0, 182, 4)
    ids = context_eval_ids(coef, np.arange(182), 4)
    assert ids.size == 4 and np.isin(ids, coef).all() and np.all(np.diff(ids) > 0)
    assert context_eval_ids(coef, np.arange(182), 0).size == 0
    assert context_eval_ids(coef, np.arange(10), 8).size == 3          # only labelled stored excitations qualify


def test_context_projection_recovers_tangential_field():
    """Flat patch, constant tangential envelope J: the per-token least-squares projection returns eta0 [J.t1, J.t2]."""
    rng = np.random.default_rng(0)
    T, N, K = 5, 60, 3
    tok_x = np.c_[rng.uniform(-0.5, 0.5, (T, 2)), np.zeros(T)]
    mid = np.c_[rng.uniform(-0.5, 0.5, (N, 2)), np.zeros(N)] * 0.3
    ang = rng.uniform(0, 2 * np.pi, N)
    nu = np.c_[np.cos(ang), np.sin(ang), np.zeros(N)]
    idx = np.stack([rng.permutation(T)[:K] for _ in range(N)])
    w = rng.uniform(0.2, 1.0, (N, K))
    w /= w.sum(1, keepdims=True)
    J = np.array([0.003, -0.002, 0.0]) + 1j * np.array([0.001, 0.004, 0.0])
    k, th, ph, pol = 20.0, 60.0, 30.0, 1
    from rka_surrogate.physics import incident_vectors
    kh, _ = incident_vectors(torch.tensor([np.deg2rad(th)]), torch.tensor([np.deg2rad(ph)]), torch.tensor([pol]))
    coef = (nu @ J) * np.exp(-1j * k * mid @ kh[0].numpy())           # I_n = nu_n . J exp(-j k khat . c_n)
    t = lambda a, dt=torch.float64: torch.tensor(np.asarray(a), dtype=dt)[None]          # noqa: E731
    batch = dict(tok_feat=t(np.zeros((T, 4))), tok_x=t(tok_x), tok_n=t(np.tile([0, 0, 1.0], (T, 1))),
                 tok_mask=torch.ones(1, T, dtype=torch.bool), interp_idx=t(idx, torch.long), interp_w=t(w),
                 rwg_mask=torch.ones(1, N, dtype=torch.bool), ctx_re=t(coef.real[None]), ctx_im=t(coef.imag[None]),
                 ctx_theta=t([th]), ctx_phi=t([ph]), ctx_pol=t([pol], torch.long), ctx_mask=torch.ones(1, 1, dtype=torch.bool))
    m = RcsOperator(**SMALL, context=True, ctx_damp=1e-9).double()
    ctx = m.context_tokens(batch, SimpleNamespace(mid=t(mid), nu=t(nu)), torch.tensor([k], dtype=torch.float64))
    f = ctx["feat"][0, 0]                                              # (T, 18)
    t1, t2 = tangent_frame(batch["tok_n"][0])
    re = f[:, 0:2] + f[:, 4:6]                                         # (a_re - PO) + PO
    exp_re = ETA0 * torch.stack([t1 @ t(J.real)[0], t2 @ t(J.real)[0]], -1)
    exp_im = ETA0 * torch.stack([t1 @ t(J.imag)[0], t2 @ t(J.imag)[0]], -1)
    np.testing.assert_allclose(re.numpy(), exp_re.numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(f[:, 2:4].numpy(), exp_im.numpy(), rtol=1e-6, atol=1e-8)


def test_dataset_context_sampling(tiny_shard):
    cfg = dict(token_budget=60, n_exc_per_item=8, max_coef_exc=1)
    plain = RcsDataset(tiny_shard, cfg, splits=["train"], seed=3)
    off = RcsDataset(tiny_shard, dict(cfg, ctx_max=0), splits=["train"], seed=3)
    a, b = plain[1], off[1]
    assert "ctx_re" not in a and "ctx_re" not in b
    np.testing.assert_array_equal(a["exc_id"], b["exc_id"])          # ctx_max = 0 draws nothing extra
    ds = RcsDataset(tiny_shard, dict(cfg, ctx_max=3), splits=["train"], seed=0)
    ks = set()
    for i in range(len(ds)):
        for _ in range(4):
            it = ds[i]
            d, f = ds.items[i]
            ctx = it["ctx_id"]
            ks.add(ctx.size)
            assert np.isin(ctx, ds.designs[d]["coef_idx"]).all()
            assert not np.isin(it["exc_id"], ctx).any()                  # contexts are never targets
            assert it["ctx_re"].shape == (ctx.size, 480)
            cre, cim = ds.read_coefficients(d, f, ctx)
            np.testing.assert_array_equal(cre, it["ctx_re"])
    assert ks >= {0, 3}
    i0, i1 = ds[0], ds[1]
    b = collate([i0, i1])
    assert b["ctx_re"].shape == (2, max(i0["ctx_id"].size, i1["ctx_id"].size), 480)
    assert b["ctx_mask"].sum(1).tolist() == [i0["ctx_id"].size, i1["ctx_id"].size]
    ev = RcsDataset(tiny_shard, dict(cfg, ctx_eval=2), splits=["train"], mode="eval")
    it = ev[0]
    assert it["ctx_id"].size == 2 and not it["exc_mask"][it["ctx_id"]].any()
    assert it["exc_mask"].sum() == ev.designs[0]["mask"][0].sum() - 2


def test_context_model_zero_init_and_training(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(token_budget=60, n_exc_per_item=8, max_coef_exc=1, ctx_max=3), splits=["train"], seed=1)
    items = []
    for i in range(len(ds)):                                             # one batch with k = 0 and one with k > 0
        it = ds[i]
        if it["ctx_id"].size > 0 and len(items) < 2:
            items.append(it)
    b = collate(items)
    torch.manual_seed(0)
    base = RcsOperator(**SMALL)
    torch.manual_seed(0)
    ctxm = RcsOperator(**SMALL, context=True)
    missing, unexpected = ctxm.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("ctx_") for k in missing)
    with torch.no_grad():
        for p in base.head_out.parameters():                           # a non-trivial (non-PO) base model
            p.normal_(0, 0.05)
        ctxm.head_out.load_state_dict(base.head_out.state_dict())
        o0, o1 = base(b), ctxm(b)
        nob = {k: v for k, v in b.items() if not k.startswith("ctx_")}
        o2 = ctxm(nob)
    np.testing.assert_allclose(o0["F"].numpy(), o1["F"].numpy(), rtol=1e-5, atol=1e-12)    # zero-init == base
    np.testing.assert_allclose(o0["F"].numpy(), o2["F"].numpy(), rtol=1e-5, atol=1e-12)    # k = 0 without keys
    with torch.no_grad():
        for p in (ctxm.ctx_out.weight, ctxm.ctx_in_out.weight):
            p.normal_(0, 0.05)
        o3 = ctxm(b)
        b_perm = dict(b, ctx_re=b["ctx_re"] * 1.5)
        o4 = ctxm(b_perm)
    assert (o3["F"] - o0["F"]).abs().max() > 0 and (o4["F"] - o3["F"]).abs().max() > 0       # the context is used
    ctxm.train()
    out = ctxm(b)
    from rka_surrogate.losses import compute_loss
    compute_loss(out, b, {})["total"].backward()
    for name in ("ctx_out.weight", "ctx_in_out.weight", "ctx_enc.0.weight", "ctx_q.weight", "ctx_bias.0.weight", "ctx_null"):
        g = dict(ctxm.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    co = ctxm.predict_coefficients(b)
    assert co.shape == (2, b["exc_theta"].shape[1], 480) and torch.isfinite(co.real).all()


def test_finetune_init_from_and_context_eval(tiny_shard, tmp_path):
    from rka_surrogate.config import load_config
    from rka_surrogate.context_eval import run_context_eval, table
    from rka_surrogate.train import train_one
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 60, "data.n_exc_per_item": 6, "data.batch_size": 2,
          "model.dim": 32, "model.head_dim": 32, "model.rff_dim": 16, "model.cond_dim": 16, "model.n_blocks": 1,
          "model.backbone": "anchor", "model.n_anchors": 16, "train.max_steps": 3, "train.max_epochs": 5,
          "train.accelerator": "cpu", "train.progress_bar": False, "train.warmup_steps": 1}
    base_run = str(tmp_path / "base")
    base_ck = train_one(load_config(None, ov), 0, base_run)
    ctx_cfg = load_config(None, dict(ov, **{"model.context": True, "data.ctx_max": 2, "data.ctx_eval": 1,
                                            "train.init_from": base_run}))
    ctx_ck = train_one(ctx_cfg, 0, str(tmp_path / "ctx"))
    assert os.path.isfile(ctx_ck)
    rows = run_context_eval({"base": base_ck, "ctx": ctx_ck}, str(tiny_shard), splits=["val"], ks=[0, 2])
    assert len(rows) == 4 and all(np.isfinite(r["rms_db"]) and np.isfinite(r["coef_rel_mean"]) for r in rows)
    n = {(r["run"], r["k"]): r["n_coef"] for r in rows}
    assert n[("base", 2)] < n[("base", 0)]                             # solved contexts are not scored
    assert "| ctx | val | 2 |" in table(rows)
    ref = run_context_eval({"base": base_ck}, str(tiny_shard), splits=["val"], ks=[2], transfer=True)
    assert [r["run"] for r in ref] == ["base", "base+nearest", "base+span", "base+span_only"]
    assert all(np.isfinite(r["rms_db"]) and np.isfinite(r["coef_rel_mean"]) for r in ref)
    # both references reproduce the solved context excitations themselves
    from rka_surrogate.context_eval import _transfer_item
    from rka_surrogate.inference import load_model
    model, cfg = load_model(base_ck)
    ds = RcsDataset(str(tiny_shard), dict(cfg["data"], ctx_eval=2), splits=["val"], mode="eval")
    it = ds[0]
    d, f = ds.items[0]
    cre, cim = ds.read_coefficients(d, f, it["ctx_id"])
    for mode in ("nearest", "span", "span_only"):
        _, pc = _transfer_item(model, collate([it]), ds, d, f, it["ctx_id"], mode, ridge=1e-8)
        tr = cre + 1j * cim
        err = np.linalg.norm(pc[it["ctx_id"]].numpy() - tr, axis=1) / np.linalg.norm(tr, axis=1)
        assert err.max() < 1e-3, (mode, err)


def test_context_transfer_head(tiny_shard):
    """ctx_transfer: residual transfer at RWG resolution; null-dominated = no transfer, a context transferred to itself
    reproduces its solved coefficients, gradients reach the transfer weights."""
    ds = RcsDataset(tiny_shard, dict(token_budget=60, n_exc_per_item=8, max_coef_exc=1, ctx_max=3), splits=["train"], seed=1)
    items = [it for it in (ds[i] for i in range(len(ds))) if it["ctx_id"].size > 0][:2]
    b = collate(items)
    torch.manual_seed(0)
    plain = RcsOperator(**SMALL, context=True)
    torch.manual_seed(0)
    m = RcsOperator(**SMALL, context=True, ctx_transfer=True)
    m.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        m.tr_null.fill_(60.0)
        np.testing.assert_allclose(m(b)["F"].numpy(), plain(b)["F"].numpy(), rtol=1e-5, atol=1e-12)
        # target = the first context excitation, all weight on it -> the solved coefficients (envelope residual exact)
        m.tr_null.fill_(-60.0)
        m.tr_bias[2].weight.zero_()
        m.tr_bias[2].bias.fill_(0.0)
        one = dict(b, exc_theta=b["ctx_theta"][:, :1], exc_phi=b["ctx_phi"][:, :1], exc_pol=b["ctx_pol"][:, :1],
                   ctx_mask=b["ctx_mask"] & (torch.arange(b["ctx_mask"].shape[1]) == 0)[None])
        pc = m.predict_coefficients(one)[:, 0]
    tr = torch.complex(b["ctx_re"][:, 0], b["ctx_im"][:, 0])
    rel = (pc - tr).abs().pow(2).sum(-1).sqrt() / tr.abs().pow(2).sum(-1).sqrt()
    assert float(rel.max()) < 1e-4, rel
    m.tr_null.data.fill_(6.0)
    m.train()
    from rka_surrogate.losses import compute_loss
    compute_loss(m(b), b, {})["total"].backward()
    for name in ("tr_q.weight", "tr_bias.2.weight", "tr_null"):        # (tr_bias.2 was zeroed above)
        g = dict(m.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
