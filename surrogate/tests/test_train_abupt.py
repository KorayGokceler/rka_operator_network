"""Training side of the paper-faithful AB-UPT architecture (model.arch=abupt): anchor / query current losses, far-field
terms only in full steps, Lion, train.ff_every, config.resolve_derived, the deterministic coefficient-validation set,
build_model, and a short end-to-end run (slow; skips while AbuptOperator / the abupt data keys are missing)."""
from __future__ import annotations

import inspect
import json
import math
import os

import numpy as np
import pytest
import torch

from rka_surrogate.config import resolve_derived
from rka_surrogate.losses import DEFAULT_LOSS, coef_rel_err, compute_loss

B, K, KC, A, Q, N = 2, 5, 3, 16, 10, 40


def _cplx(*shape, g):
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _batch(g):
    """An abupt training batch: far-field labels of K excitations, current labels at the anchors / queries."""
    a_lab, q_lab = _cplx(B, KC, A, g=g), _cplx(B, KC, Q, g=g)
    a_mask = torch.ones(B, A, dtype=torch.bool)
    a_mask[1, 12:] = False                                   # item 1: only 12 anchors (padding)
    q_mask = torch.ones(B, Q, dtype=torch.bool)
    q_mask[0, 7:] = False
    return {"exc_mask": torch.ones(B, K, dtype=torch.bool), "freq_hz": torch.full((B,), 1e10, dtype=torch.float64),
            "sigma": torch.rand(B, K, 2, generator=g) + 0.1, "F_re": torch.randn(B, K, 2, generator=g),
            "F_im": torch.randn(B, K, 2, generator=g), "exc_theta": torch.full((B, K), 90.0),
            "exc_phi": torch.linspace(0, 360, K).repeat(B, 1), "exc_pol": torch.zeros(B, K, dtype=torch.long),
            "coef_mask": torch.tensor([[True, True, False], [True, False, True]]),
            "a_idx": torch.zeros(B, A, dtype=torch.long), "a_mask": a_mask, "a_coef_re": a_lab.real,
            "a_coef_im": a_lab.imag, "q_idx": torch.zeros(B, Q, dtype=torch.long), "q_mask": q_mask,
            "q_coef_re": q_lab.real, "q_coef_im": q_lab.imag}


def _rel2(pred, lab, mask):
    m = mask.float()[:, None, :]
    return (((pred - lab).abs() ** 2) * m).sum(-1) / ((lab.abs() ** 2) * m).sum(-1)


def _lab(b, p):
    return torch.complex(b[f"{p}_coef_re"], b[f"{p}_coef_im"])


def test_anchor_loss_equals_hand_computation_without_far_field():
    g = torch.Generator().manual_seed(0)
    b = {k: v for k, v in _batch(g).items() if not k.startswith("q_")}
    pa = _cplx(B, KC, A, g=g)
    t = compute_loss({"coeff_a": pa}, b, {"coef": 3.0})
    cm = b["coef_mask"]
    ref = _rel2(pa, _lab(b, "a"), b["a_mask"])[cm].mean()
    assert float(t["coef"]) == pytest.approx(float(ref), rel=1e-5)
    assert float(t["total"]) == pytest.approx(3.0 * float(ref), rel=1e-5)
    for k in ("sigma", "F", "sector", "rank", "coef_tok"):        # no far field: no sigma / F / sector terms
        assert k not in t
    r = coef_rel_err({"coeff_a": pa}, b)
    assert torch.allclose(r, _rel2(pa, _lab(b, "a"), b["a_mask"])[cm].sqrt(), rtol=1e-5)


def test_anchor_and_query_terms_have_equal_weight():
    g = torch.Generator().manual_seed(1)
    b = _batch(g)
    pa, pq = _cplx(B, KC, A, g=g), _cplx(B, KC, Q, g=g)
    t = compute_loss({"coeff_a": pa, "coeff_q": pq}, b, {})
    cm = b["coef_mask"]
    ra, rq = _rel2(pa, _lab(b, "a"), b["a_mask"]), _rel2(pq, _lab(b, "q"), b["q_mask"])
    assert float(t["coef"]) == pytest.approx(float((0.5 * ra[cm].mean() + 0.5 * rq[cm].mean())), rel=1e-5)
    r = coef_rel_err({"coeff_a": pa, "coeff_q": pq}, b)
    assert torch.allclose(r, (0.5 * (ra + rq))[cm].sqrt(), rtol=1e-5)
    assert float(t["coef"]) == pytest.approx(float((r ** 2).mean()), rel=1e-5)     # loss = mean of the squared error


def test_padded_anchors_and_queries_are_ignored():
    g = torch.Generator().manual_seed(2)
    b = _batch(g)
    pa, pq = _cplx(B, KC, A, g=g), _cplx(B, KC, Q, g=g)
    t0 = compute_loss({"coeff_a": pa, "coeff_q": pq}, b, {})
    pa2, pq2 = pa.clone(), pq.clone()
    pa2[1, :, 12:] = 1e6
    pq2[0, :, 7:] = -1e6
    b2 = dict(b)
    are = b["a_coef_re"].clone()
    are[1, :, 12:] = 7e5
    b2["a_coef_re"] = are
    t1 = compute_loss({"coeff_a": pa2, "coeff_q": pq2}, b2, {})
    assert float(t1["coef"]) == pytest.approx(float(t0["coef"]), rel=1e-6)


def test_far_field_terms_present_only_with_far_field():
    g = torch.Generator().manual_seed(3)
    b = _batch(g)
    pa = _cplx(B, KC, A, g=g)
    ff = {"sigma_norm": torch.rand(B, K, 2, generator=g) + 0.1, "F": _cplx(B, K, 2, g=g)}
    t = compute_loss(dict(ff, coeff_a=pa), b, {})
    for k in ("sigma", "F", "coef", "sector", "rank"):
        assert k in t and torch.isfinite(t[k])
    c = dict(DEFAULT_LOSS)
    ref = sum(c[k] * float(t[k]) for k in ("sigma", "F", "coef", "sector", "rank"))
    assert float(t["total"]) == pytest.approx(ref, rel=1e-5)
    t_no = compute_loss({"coeff_a": pa}, b, {})
    assert float(t_no["coef"]) == pytest.approx(float(t["coef"]), rel=1e-6)      # same current term in both steps
    assert set(t_no) == {"coef", "total"}


def test_full_n_validation_error_masks_padded_rwgs():
    """coef-val batch (full labels coef_re (B,Kc,N)): val/coef_rel over all N valid RWGs; padded RWGs ignored."""
    g = torch.Generator().manual_seed(4)
    b = _batch(g)
    lab = _cplx(B, KC, N, g=g)
    lab[1, :, 30:] = 0                                       # padding (zero labels) ...
    pred = _cplx(B, KC, N, g=g)
    rwg_mask = torch.ones(B, N, dtype=torch.bool)
    rwg_mask[1, 30:] = False
    vb = {k: v for k, v in b.items() if not k.startswith(("a_coef", "q_"))}
    vb.update(coef_re=lab.real, coef_im=lab.imag, rwg_mask=rwg_mask)
    r = coef_rel_err({"coeff": pred}, vb)                    # ... but garbage predictions there
    ref = _rel2(pred, lab, rwg_mask)[b["coef_mask"]].sqrt()
    assert torch.allclose(r, ref, rtol=1e-5)


# ------------------------------------------------------------------------------------------------ Lion
def _lion_reference(params, grads_per_step, lr, wd, b1=0.9, b2=0.99):
    """The published algorithm (Chen et al. 2023, Alg. 2) in float64 numpy:
    c = b1 m + (1 - b1) g;  theta <- theta - lr (sign(c) + wd theta);  m <- b2 m + (1 - b2) g."""
    th = [p.copy() for p in params]
    m = [np.zeros_like(p) for p in params]
    for grads in grads_per_step:
        for i, gr in enumerate(grads):
            c = b1 * m[i] + (1 - b1) * gr
            th[i] = th[i] - lr * (np.sign(c) + wd * th[i])
            m[i] = b2 * m[i] + (1 - b2) * gr
    return th


def test_lion_matches_reference_on_a_tiny_problem():
    from rka_surrogate.train import Lion
    g = torch.Generator().manual_seed(5)
    X, y = torch.randn(32, 4, generator=g, dtype=torch.float64), torch.randn(32, 1, generator=g, dtype=torch.float64)
    lin = torch.nn.Linear(4, 1).double()
    p0 = [p.detach().numpy().copy() for p in lin.parameters()]
    opt = Lion(lin.parameters(), lr=1e-2, weight_decay=0.05)
    for _ in range(25):
        opt.zero_grad()
        loss = ((lin(X) - y) ** 2).mean()
        loss.backward()
        opt.step()
    # the reference trajectory: Lion with the analytic gradients of the mean squared error at its own iterates
    th = [p.copy() for p in p0]
    m = [np.zeros_like(p) for p in p0]
    Xn, yn = X.numpy(), y.numpy()
    for _ in range(25):
        W, bb = th
        r = Xn @ W.T + bb - yn
        gW, gb = 2 * (r.T @ Xn) / len(Xn), 2 * r.sum(0) / len(Xn)
        for i, gr in enumerate((gW, gb)):
            c = 0.9 * m[i] + 0.1 * gr
            th[i] = th[i] - 1e-2 * (np.sign(c) + 0.05 * th[i])
            m[i] = 0.99 * m[i] + 0.01 * gr
    for p, ref in zip(lin.parameters(), th):
        np.testing.assert_allclose(p.detach().numpy(), ref, rtol=1e-10, atol=1e-12)
    # pure update rule with fixed gradients (no closure), and the closure path
    p = torch.nn.Parameter(torch.tensor([0.5, -1.0, 0.0], dtype=torch.float64))
    gs = [np.array([0.2, -0.3, 0.0]), np.array([-1.0, 0.1, 2.0]), np.array([0.05, 0.05, -0.05])]
    o = Lion([p], lr=0.1, betas=(0.8, 0.95), weight_decay=0.2)
    for i, gr in enumerate(gs):
        p.grad = torch.tensor(gr)
        if i == 1:
            called = []
            o.step(lambda: called.append(1) or torch.tensor(0.0))
            assert called == [1]
        else:
            o.step()
    ref = _lion_reference([np.array([0.5, -1.0, 0.0])], [[x] for x in gs], 0.1, 0.2, 0.8, 0.95)[0]
    np.testing.assert_allclose(p.detach().numpy(), ref, rtol=1e-12)


def test_make_optimizer_choices():
    from rka_surrogate.train import Lion, make_optimizer
    ps = [torch.nn.Parameter(torch.zeros(3))]
    assert isinstance(make_optimizer(ps, {"lr": 1e-3, "weight_decay": 0.0}), torch.optim.AdamW)       # default
    o = make_optimizer(ps, {"optimizer": "lion", "lr": 5e-5, "weight_decay": 0.05})
    assert isinstance(o, Lion) and o.param_groups[0]["lr"] == 5e-5 and o.param_groups[0]["weight_decay"] == 0.05
    assert o.param_groups[0]["betas"] == (0.9, 0.99)
    with pytest.raises(ValueError, match="optimizer"):
        make_optimizer(ps, {"optimizer": "sgd", "lr": 1e-3, "weight_decay": 0.0})


# ------------------------------------------------------------------------------------------------ Lightning module
def _module(monkeypatch, model, cfg):
    from rka_surrogate.train import RcsLightning
    monkeypatch.setattr(RcsLightning, "global_step", property(lambda self: self.__dict__.get("_fake_step", 0)))
    mod = RcsLightning.__new__(RcsLightning)
    torch.nn.Module.__init__(mod)
    mod.cfg = cfg
    mod.arch = cfg["model"].get("arch", "rcs")
    mod.ff_every = int(cfg["train"].get("ff_every", 0))
    mod.ema = None
    object.__setattr__(mod, "model", model)
    mod.log = lambda *a, **k: None
    mod._val, mod._val_raw, mod._val_loss = [], [], []
    return mod


class _MockAbupt:
    """Records the forward mode; "train" -> anchor coefficients only, "full" -> + far field (as AbuptOperator)."""

    def __init__(self, g):
        self.modes = []
        self.pa = _cplx(B, KC, A, g=g)
        self.ff = {"sigma_norm": torch.rand(B, K, 2, generator=g) + 0.1, "F": _cplx(B, K, 2, g=g),
                   "sigma": torch.rand(B, K, 2, generator=g)}

    def __call__(self, batch, mode="auto"):
        self.modes.append(mode)
        out = {"coeff_a": self.pa}
        if mode == "full":
            out.update(self.ff)
            if "coef_re" in batch:
                out["coeff"] = _cplx(*batch["coef_re"].shape,
                                     g=torch.Generator().manual_seed(9))
        return out


def test_ff_every_triggers_full_mode_on_the_right_steps(monkeypatch):
    g = torch.Generator().manual_seed(6)
    b = {k: v for k, v in _batch(g).items() if not k.startswith("q_")}
    m = _MockAbupt(g)
    mod = _module(monkeypatch, m, {"model": {"arch": "abupt"}, "train": {"ff_every": 3}, "loss": {}})
    seen = []
    for step in range(7):
        mod._fake_step = step
        loss = mod.training_step(b, step)
        assert torch.isfinite(loss)
        seen.append("sigma" in mod._last_train_terms)
    assert m.modes == ["train", "train", "full", "train", "train", "full", "train"]       # the 3rd, 6th step
    assert seen == [md == "full" for md in m.modes]
    assert "coef_rel" in mod._last_train_terms
    # ff_every 0 (default): never a full step; arch rcs: the model is called without a mode
    m0 = _MockAbupt(g)
    mod0 = _module(monkeypatch, m0, {"model": {"arch": "abupt"}, "train": {}, "loss": {}})
    for step in range(4):
        mod0._fake_step = step
        mod0.training_step(b, step)
    assert m0.modes == ["train"] * 4

    class Rcs:
        def __call__(self, batch, **kw):
            assert not kw
            return dict(m.ff, coeff_a=m.pa)

    modr = _module(monkeypatch, Rcs(), {"model": {}, "train": {"ff_every": 2}, "loss": {}})
    modr._fake_step = 1
    assert torch.isfinite(modr.training_step(b, 0))


def test_validation_and_coef_metrics_use_full_mode(monkeypatch):
    from rka_surrogate.train import RcsLightning
    g = torch.Generator().manual_seed(7)
    b = _batch(g)
    m = _MockAbupt(g)
    mod = _module(monkeypatch, m, {"model": {"arch": "abupt"}, "train": {}, "loss": {}})
    vb = {k: v for k, v in b.items() if not k.startswith(("a_coef", "q_"))}
    vb.update(freq_idx=torch.zeros(B, dtype=torch.long))
    RcsLightning.validation_step(mod, vb, 0)
    assert m.modes == ["full"] and len(mod._val) == 1

    lab = _cplx(1, KC, N, g=g)

    class DS:
        rng = None

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return i

    import rka_surrogate.train as tr
    item = {k: v[:1] for k, v in vb.items()}
    item.update(coef_re=lab.real, coef_im=lab.imag, coef_mask=torch.ones(1, KC, dtype=torch.bool))
    monkeypatch.setattr(tr, "collate", lambda items: dict(item))
    monkeypatch.setattr(RcsLightning, "device", property(lambda self: torch.device("cpu")))
    mod.coef_val_ds = DS()
    m.modes.clear()
    cm = RcsLightning.coef_metrics(mod, model=m)
    assert m.modes == ["full", "full"] and math.isfinite(cm["coef_rel"]) and cm["coef_rel"] > 0


def test_metrics_log_averages_each_term_over_the_steps_that_had_it(tmp_path):
    from types import SimpleNamespace

    from rka_surrogate.train import MetricsLog
    ml = MetricsLog(str(tmp_path / "m.jsonl"), every_n=4, min_interval_s=0.0)
    ml._last_step = 0
    tr = SimpleNamespace(global_step=0, callback_metrics={}, current_epoch=0, optimizers=[])
    pm = SimpleNamespace()
    for s in range(4):
        pm._last_train_terms = {"coef": torch.tensor(1.0 + s)}
        if s == 3:
            pm._last_train_terms["sigma"] = torch.tensor(2.0)
        tr.global_step = s + 1
        ml.on_train_batch_end(tr, pm, None, None, s)
    row = json.loads(open(tmp_path / "m.jsonl").read().splitlines()[-1])
    assert row["metrics"]["train/coef"] == pytest.approx(2.5) and row["metrics"]["train/sigma"] == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------ config / datasets
def test_resolve_derived_abupt():
    cfg = resolve_derived({"model": {"arch": "abupt", "decoder": "query", "backbone": "galerkin"},
                           "data": {"fine_features": False, "query": True, "anchors": "auto", "n_query": 0}})
    d = cfg["data"]
    assert d["abupt"] is True and d["fine_features"] is True and d["query"] is False and d["anchors"] is None
    assert d["n_query"] == 0                                  # left as configured (paper (i): 0)
    with pytest.raises(ValueError, match="arch"):
        resolve_derived({"model": {"arch": "nope"}, "data": {}})
    r = resolve_derived({"model": {"arch": "rcs", "backbone": "anchor", "n_anchors": 64}, "data": {"anchors": "auto",
                                                                                                  "abupt": True}})
    assert r["data"]["anchors"] == 64 and r["data"]["abupt"] is False
    x = resolve_derived({"model": {}, "data": {}})
    assert "abupt" not in x["data"]


def test_coef_val_dataset_is_deterministic_abupt(monkeypatch):
    import rka_surrogate.train as tr
    seen = {}

    class Fake:
        def __init__(self, shards, cfg, splits=None, mode=None, with_coefficients=None, seed=None, deterministic=False):
            seen.update(cfg=cfg, mode=mode, with_coefficients=with_coefficients, deterministic=deterministic)

    monkeypatch.setattr(tr, "RcsDataset", Fake)
    cfg = {"model": {"arch": "abupt"}, "data": {"shards": "x.h5", "val_splits": ["val"], "n_query": 16384,
                                                "mirror_augment": True}}
    assert isinstance(tr.build_coef_val_dataset(cfg, 8), Fake)
    c = seen["cfg"]
    assert seen["deterministic"] is True and seen["with_coefficients"] is True and seen["mode"] == "train"
    assert c["n_query"] == 0 and c["abupt"] is True and c["fine_features"] is True and c["max_coef_exc"] == 8
    tr.build_coef_val_dataset({"model": {}, "data": {"shards": "x.h5", "val_splits": ["val"]}}, 4)
    assert seen["deterministic"] is True and "abupt" not in seen["cfg"]          # harmless for the other archs


def test_coef_val_dataset_items_repeat(tiny_shard):
    """Real dataset: two coefficient-validation datasets give the same anchors / geometry for the same item."""
    from rka_surrogate.data import RcsDataset
    from rka_surrogate.train import build_coef_val_dataset
    if "deterministic" not in inspect.signature(RcsDataset).parameters:
        pytest.skip("data package without the AB-UPT dataset (deterministic=...)")
    cfg = resolve_derived({"model": {"arch": "abupt"},
                           "data": {"shards": str(tiny_shard), "val_splits": ["val"], "token_budget": 120,
                                    "n_anchor": 50, "n_query": 30, "geo_points": 200, "geo_supernodes": 40}})
    d1, d2 = build_coef_val_dataset(cfg, 4), build_coef_val_dataset(cfg, 4)
    d2.rng = np.random.default_rng(123)
    a, b = d1[0], d2[0]
    for k in ("a_idx", "geo_idx", "sn_idx"):
        assert k in a and np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    assert "coef_re" in a and "a_coef_re" not in a and "q_idx" not in a
    assert np.asarray(a["coef_re"]).shape[-1] == np.asarray(a["rwg_feat"]).shape[0]


def test_build_model_fallback(monkeypatch):
    import rka_surrogate.model as mm
    import rka_surrogate.train as tr
    monkeypatch.delattr(mm, "build_model", raising=False)
    m = tr.build_model({"arch": "rcs", "dim": 16, "n_blocks": 1, "n_heads": 2, "rff_dim": 8, "head_dim": 16,
                        "cond_dim": 8})
    assert isinstance(m, mm.RcsOperator)
    with pytest.raises(ValueError, match="build_model"):
        tr.build_model({"arch": "abupt"})


# ------------------------------------------------------------------------------------------------ end to end
@pytest.mark.slow
def test_abupt_training_end_to_end(tiny_shard, tmp_path):
    """Short run with model.arch=abupt: Lion, anchor + query loss, an ff_every step, val/coef_rel over all RWGs."""
    try:
        from rka_surrogate.abupt import AbuptOperator  # noqa: F401
        from rka_surrogate.model import build_model  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"model package without AbuptOperator / build_model: {exc}")
    from rka_surrogate.config import load_config
    from rka_surrogate.data import RcsDataset
    from rka_surrogate.train import train_one
    if "deterministic" not in inspect.signature(RcsDataset).parameters:
        pytest.skip("data package without the AB-UPT dataset")
    torch.set_num_threads(2)
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 12, "data.batch_size": 1,
          "data.n_anchor": 120, "data.n_query": 60, "data.geo_points": 240, "data.geo_supernodes": 48,
          "data.geo_max_degree": 8, "data.max_coef_exc": 2, "data.val_batch_size": 2, "data.val_num_workers": 1,
          "model.arch": "abupt", "model.dim": 32, "model.n_heads": 2, "model.n_blocks": 2, "model.head_dim": 32,
          "model.cond_dim": 16, "model.exc_chunk": 12,
          "train.optimizer": "lion", "train.lr": 1e-3, "train.weight_decay": 0.05, "train.ff_every": 3,
          "train.max_epochs": 2, "train.max_steps": -1, "train.warmup_steps": 2, "train.ema_decay": 0.99,
          "train.val_coef": True, "train.val_coef_exc": 2, "train.monitor": "val/coef_rel",
          "train.log_every_n_steps": 1, "train.progress_bar": False, "log_dir": str(tmp_path)}
    run = str(tmp_path / "run")
    best = train_one(load_config(None, ov), 0, run)
    assert os.path.basename(best).startswith("best-") and "coef_rel=" in best
    h = json.load(open(os.path.join(run, "progress.json")))["history"][-1]
    assert math.isfinite(h["val/coef_rel"]) and 0.0 < h["val/coef_rel"] < 10.0
    assert math.isfinite(h["val/sigma"])                     # validation decodes all RWGs -> far field
    rows = [json.loads(x) for x in open(os.path.join(run, "metrics.jsonl"))]
    tr = [r["metrics"] for r in rows if r.get("split") == "train"]
    assert tr and all(math.isfinite(r["train/coef"]) and r["train/coef_rel"] > 0 for r in tr)
    assert any("train/sigma" in r for r in tr)               # the ff_every steps


def test_init_from_loads_weights_into_model_and_ema(tmp_path):
    """train.init_from (fine-tuning): the checkpoint's model.* weights (the EMA weights) go into the model and its EMA
    copy; a run directory resolves to its best checkpoint."""
    from rka_surrogate.config import load_config
    from rka_surrogate.train import RcsLightning, warm_start
    ov = {"model.arch": "abupt", "model.dim": 32, "model.n_heads": 2, "model.n_blocks": 2, "model.head_dim": 32,
          "model.cond_dim": 16, "train.ema_decay": 0.99}
    cfg = load_config(None, ov)
    src, dst = RcsLightning(cfg), RcsLightning(cfg)
    torch.manual_seed(5)
    for p in src.model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"state_dict": {f"model.{k}": v for k, v in src.model.state_dict().items()}},
               run / "best-epoch=03-coef_rel=0.1590.ckpt")
    torch.save({"state_dict": {}}, run / "last.ckpt")
    path = warm_start(dst, str(run))
    assert path.endswith("coef_rel=0.1590.ckpt")
    for (k, a), b, e in zip(src.model.state_dict().items(), dst.model.state_dict().values(),
                            dst.ema.model.state_dict().values()):
        assert torch.equal(a, b) and torch.equal(a, e), k
