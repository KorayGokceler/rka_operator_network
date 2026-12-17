"""Training side of the AB-UPT query decoder (model.decoder=query): pointwise current loss on the query RWGs,
optional token-RWG term (loss.coef_tok), coef_rel_err, config.resolve_derived, coefficient-validation dataset."""
from __future__ import annotations

import json
import math
import os

import pytest
import torch

from rka_surrogate.config import resolve_derived
from rka_surrogate.losses import DEFAULT_LOSS, coef_rel_err, compute_loss

B, K, KC, N, NF = 2, 5, 3, 40, 4


def _cplx(*shape, g):
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _base(g):
    """A batch / output pair with the far-field keys compute_loss needs (no coefficients)."""
    batch = {"exc_mask": torch.ones(B, K, dtype=torch.bool), "freq_hz": torch.full((B,), 1e10, dtype=torch.float64),
             "sigma": torch.rand(B, K, 2, generator=g) + 0.1, "F_re": torch.randn(B, K, 2, generator=g),
             "F_im": torch.randn(B, K, 2, generator=g), "exc_theta": torch.full((B, K), 90.0),
             "exc_phi": torch.linspace(0, 360, K).repeat(B, 1), "exc_pol": torch.zeros(B, K, dtype=torch.long),
             "coef_mask": torch.tensor([[True, True, False], [True, False, True]])}
    out = {"sigma_norm": torch.rand(B, K, 2, generator=g) + 0.1, "F": _cplx(B, K, 2, g=g)}
    return out, batch


def _full_rel2(pred, re, im):
    Il = torch.complex(re, im)
    return ((pred[:, :re.shape[1]] - Il).abs() ** 2).sum(-1) / (Il.abs() ** 2).sum(-1)


def test_query_loss_equals_full_formula_when_every_rwg_is_a_query():
    g = torch.Generator().manual_seed(0)
    out, batch = _base(g)
    pred, lab = _cplx(B, K, N, g=g), _cplx(B, KC, N, g=g)
    full_out = dict(out, coeff=pred)
    full_batch = dict(batch, coef_re=lab.real, coef_im=lab.imag)
    perm = torch.stack([torch.randperm(N, generator=g) for _ in range(B)])           # queries in any order
    q_out = dict(out, coeff_q=torch.gather(pred[:, :KC], 2, perm[:, None].expand(B, KC, N)))
    ql = torch.gather(lab, 2, perm[:, None].expand(B, KC, N))
    q_batch = dict(batch, q_idx=perm, q_mask=torch.ones(B, N, dtype=torch.bool), q_coef_re=ql.real, q_coef_im=ql.imag)
    tf, tq = compute_loss(full_out, full_batch, {}), compute_loss(q_out, q_batch, {})
    cm = batch["coef_mask"]
    ref = _full_rel2(pred, lab.real, lab.imag)[cm].mean()
    assert tf["coef"] == pytest.approx(float(ref), rel=1e-5)
    assert tq["coef"] == pytest.approx(float(tf["coef"]), rel=1e-5)
    assert tq["total"] == pytest.approx(float(tf["total"]), rel=1e-5)
    rf, rq = coef_rel_err(full_out, full_batch), coef_rel_err(q_out, q_batch)
    assert rf.shape == (int(cm.sum()),) and torch.allclose(rf, rq, rtol=1e-5)
    assert torch.allclose(rq, _full_rel2(pred, lab.real, lab.imag)[cm].sqrt(), rtol=1e-5)
    assert "coef_tok" not in tq                                       # weight 0 (default): no token term


def test_padded_queries_are_ignored():
    g = torch.Generator().manual_seed(1)
    out, batch = _base(g)
    Q = 12
    pred, lab = _cplx(B, KC, Q, g=g), _cplx(B, KC, Q, g=g)
    mask = torch.ones(B, Q, dtype=torch.bool)
    mask[1, 8:] = False                                                # item 1 has only 8 query RWGs
    qb = dict(batch, q_idx=torch.zeros(B, Q, dtype=torch.long), q_mask=mask, q_coef_re=lab.real, q_coef_im=lab.imag)
    t0 = compute_loss(dict(out, coeff_q=pred), qb, {})
    junk = pred.clone()
    junk[1, :, 8:] = 1e6                                               # garbage at the padded queries
    lab2 = lab.clone()
    lab2[1, :, 8:] = -3e5
    qb2 = dict(qb, q_coef_re=lab2.real, q_coef_im=lab2.imag)
    t1 = compute_loss(dict(out, coeff_q=junk), qb2, {})
    assert t1["coef"] == pytest.approx(float(t0["coef"]), rel=1e-6)
    r = coef_rel_err(dict(out, coeff_q=junk), qb2)
    # reference: item 0 over 12 queries, item 1 over its first 8
    r0 = _full_rel2(pred[0:1], lab.real[0:1], lab.imag[0:1])[0]
    r1 = _full_rel2(pred[1:2, :, :8], lab.real[1:2, :, :8], lab.imag[1:2, :, :8])[0]
    ref = torch.cat([r0[batch["coef_mask"][0]], r1[batch["coef_mask"][1]]]).sqrt()
    assert torch.allclose(r, ref, rtol=1e-5)
    assert torch.isfinite(t1["total"])


def test_coef_tok_term_weighting():
    g = torch.Generator().manual_seed(2)
    out, batch = _base(g)
    Q, T = 10, 7
    qp, ql = _cplx(B, KC, Q, g=g), _cplx(B, KC, Q, g=g)
    tp, tl = _cplx(B, KC, T, g=g), _cplx(B, KC, T, g=g)
    tmask = torch.ones(B, T, dtype=torch.bool)
    tmask[0, 5:] = False
    o = dict(out, coeff_q=qp, coeff_tok=tp)
    b = dict(batch, q_idx=torch.zeros(B, Q, dtype=torch.long), q_mask=torch.ones(B, Q, dtype=torch.bool),
             q_coef_re=ql.real, q_coef_im=ql.imag, tok_rwg=torch.zeros(B, T, dtype=torch.long), tok_mask=tmask,
             tok_coef_re=tl.real, tok_coef_im=tl.imag)
    t0 = compute_loss(o, b, {})
    assert "coef_tok" not in t0
    t1 = compute_loss(o, b, {"coef_tok": 0.5})
    cm = batch["coef_mask"]
    m = tmask.float()[:, None, :]
    rel2 = (((tp - torch.complex(tl.real, tl.imag)).abs() ** 2) * m).sum(-1) / ((tl.abs() ** 2) * m).sum(-1)
    assert t1["coef_tok"] == pytest.approx(float(rel2[cm].mean()), rel=1e-5)
    assert t1["coef"] == pytest.approx(float(t0["coef"]), rel=1e-6)
    assert t1["total"] == pytest.approx(float(t0["total"] + 0.5 * t1["coef_tok"]), rel=1e-5)
    assert DEFAULT_LOSS["coef_tok"] == 0.0
    # weight > 0 but no token labels in the batch (evaluation): no term, no error
    b_eval = {k: v for k, v in b.items() if not k.startswith("tok_coef")}
    assert "coef_tok" not in compute_loss(o, b_eval, {"coef_tok": 0.5})


def test_no_coefficients_gives_zero_coef_term_and_none_rel_err():
    g = torch.Generator().manual_seed(3)
    out, batch = _base(g)
    b = {k: v for k, v in batch.items() if k != "coef_mask"}
    t = compute_loss(out, b, {})
    assert float(t["coef"]) == 0.0 and coef_rel_err(out, b) is None


def test_resolve_derived_query_decoder():
    cfg = resolve_derived({"model": {"decoder": "query", "backbone": "anchor"}, "data": {"fine_features": False}})
    assert cfg["data"]["fine_features"] is True and cfg["data"]["query"] is True
    with pytest.raises(ValueError, match="anchor"):
        resolve_derived({"model": {"decoder": "query", "backbone": "galerkin"}, "data": {}})
    with pytest.raises(ValueError, match="anchor"):
        resolve_derived({"model": {"decoder": "query"}, "data": {}})          # model default backbone: galerkin
    x = resolve_derived({"model": {"decoder": "xattn"}, "data": {}})
    assert x["data"]["fine_features"] is True and "query" not in x["data"]
    i = resolve_derived({"model": {"decoder": "interp", "backbone": "anchor"}, "data": {}})
    assert "query" not in i["data"] and "fine_features" not in i["data"]


def test_coef_val_dataset_disables_queries(monkeypatch):
    import rka_surrogate.train as tr
    seen = {}

    class Fake:
        def __init__(self, shards, cfg, splits=None, mode=None, with_coefficients=None, seed=None):
            seen.update(cfg=cfg, mode=mode, with_coefficients=with_coefficients, splits=splits)

    monkeypatch.setattr(tr, "RcsDataset", Fake)
    cfg = {"data": {"shards": "x.h5", "val_splits": ["val"], "query": True, "n_query": 4096, "fine_features": True,
                    "mirror_augment": True}}
    assert isinstance(tr.build_coef_val_dataset(cfg, 8), Fake)
    c = seen["cfg"]
    assert c["n_query"] == 0 and c["fine_features"] is True and c["max_coef_exc"] == 8 and not c["mirror_augment"]
    assert seen["with_coefficients"] is True and seen["splits"] == ["val"]


def test_training_step_logs_coef_rel_from_query_outputs():
    """training_step: train/coef_rel (MetricsLog) comes from the query outputs (coeff_q vs q_coef_*)."""
    from rka_surrogate.train import RcsLightning
    g = torch.Generator().manual_seed(4)
    out, batch = _base(g)
    Q = 6
    qp, ql = _cplx(B, KC, Q, g=g), _cplx(B, KC, Q, g=g)
    o = dict(out, coeff_q=qp)
    b = dict(batch, tok_feat=torch.zeros(B, 3, 2), q_idx=torch.zeros(B, Q, dtype=torch.long),
             q_mask=torch.ones(B, Q, dtype=torch.bool), q_coef_re=ql.real, q_coef_im=ql.imag)

    class Stub:
        def __call__(self, batch):
            return o

    mod = RcsLightning.__new__(RcsLightning)
    torch.nn.Module.__init__(mod)
    mod.cfg = {"loss": {}}
    object.__setattr__(mod, "model", Stub())
    mod.log = lambda *a, **k: None
    loss = RcsLightning.training_step(mod, b, 0)
    assert torch.isfinite(loss)
    r = coef_rel_err(o, b)
    assert mod._last_train_terms["coef_rel"] == pytest.approx(float(r.mean()), rel=1e-6)
    assert mod._last_train_terms["coef"] == pytest.approx(float((r ** 2).mean()), rel=1e-5)


@pytest.mark.slow
def test_query_training_end_to_end(tiny_shard, tmp_path):
    """Short run with model.decoder=query (anchor backbone): train/coef_rel from the query RWGs, val/coef_rel over all
    RWGs (coefficient-validation set without queries). Active once the data and model parts support the decoder."""
    from rka_surrogate.config import load_config
    from rka_surrogate.model import RcsOperator
    from rka_surrogate.train import train_one
    mk = {"model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32, "model.cond_dim": 16,
          "model.exc_chunk": 12, "model.backbone": "anchor", "model.n_anchors": 30, "model.decoder": "query"}
    try:
        RcsOperator(**{k.split(".", 1)[1]: v for k, v in mk.items()})
    except (ValueError, TypeError) as exc:
        pytest.skip(f"model without the query decoder: {exc}")
    torch.set_num_threads(2)
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 12, "data.batch_size": 2,
          "data.n_query": 100, **mk, "train.max_epochs": 2, "train.max_steps": -1, "train.lr": 2e-3,
          "train.warmup_steps": 2, "train.val_coef": True, "train.val_coef_exc": 4, "train.monitor": "val/coef_rel",
          "train.log_every_n_steps": 1, "train.progress_bar": False, "log_dir": str(tmp_path)}
    run = str(tmp_path / "run")
    best = train_one(load_config(None, ov), 0, run)
    assert os.path.basename(best).startswith("best-") and "coef_rel=" in best
    h = json.load(open(os.path.join(run, "progress.json")))["history"][-1]
    assert math.isfinite(h["val/coef_rel"]) and 0.0 < h["val/coef_rel"] < 10.0
    rows = [json.loads(x) for x in open(os.path.join(run, "metrics.jsonl"))]
    tr = [r["metrics"] for r in rows if r.get("split") == "train"]
    assert tr and all(math.isfinite(r["train/coef_rel"]) and r["train/coef_rel"] > 0 for r in tr)
    assert all(math.isfinite(r["train/coef"]) for r in tr)
