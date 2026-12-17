"""Training-efficiency options: lr schedules, EMA of the weights, val coefficient metric (train.py)."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
import torch

from rka_surrogate.train import Ema, lr_factor


@pytest.mark.parametrize("schedule", ["cosine", "wsd", "onecycle", "constant"])
def test_lr_factor_warmup_peak_and_end(schedule):
    total, warm = 1000, 100
    f = np.array([lr_factor(s, total, warm, schedule, min_ratio=0.01, decay_frac=0.2) for s in range(total)])
    assert np.all(f > 0) and np.all(f <= 1.0 + 1e-12)
    assert np.all(np.diff(f[:warm]) > 0)                      # warm-up rises
    assert f[warm] == pytest.approx(1.0, abs=1e-3)              # peak right after the warm-up
    if schedule == "constant":
        assert f[-1] == 1.0
    else:
        assert f[-1] == pytest.approx(0.01, abs=2e-3)           # decays to min_ratio
        assert np.all(np.diff(f[warm:]) <= 1e-12)               # monotone after the peak


def test_lr_factor_wsd_is_flat_until_the_decay():
    f = [lr_factor(s, 1000, 50, "wsd", min_ratio=0.0, decay_frac=0.25) for s in range(1000)]
    assert all(v == 1.0 for v in f[50:750])
    assert f[875] == pytest.approx(0.5, abs=0.01)


def test_lr_factor_rejects_unknown_schedule():
    with pytest.raises(ValueError):
        lr_factor(0, 10, 0, "linear")


def test_ema_tracks_the_average_and_ignores_the_init():
    lin = torch.nn.Linear(3, 1)
    ema = Ema(lin, decay=0.9)
    with torch.no_grad():
        lin.weight.fill_(1.0)
        lin.bias.fill_(2.0)
    for _ in range(200):
        ema.update(lin)
    assert torch.allclose(ema.model.weight, lin.weight, atol=1e-6)
    with torch.no_grad():
        lin.weight.fill_(0.0)
    ema.update(lin)                                              # d = 0.9 once the warm-up is over
    assert torch.allclose(ema.model.weight, torch.full_like(lin.weight, 0.9), atol=1e-6)
    assert not any(p.requires_grad for p in ema.model.parameters())


@pytest.mark.slow
def test_ema_wsd_val_coef_training_and_resume(tiny_shard, tmp_path):
    """Short run with EMA + wsd + val coefficient metric: metrics logged, checkpoint holds the EMA weights,
    --resume restores the raw weights and the EMA."""
    from rka_surrogate.config import load_config
    from rka_surrogate.inference import load_model
    from rka_surrogate.train import RcsLightning, train_one
    torch.set_num_threads(2)
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 12, "data.batch_size": 2,
          "model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32, "model.cond_dim": 16,
          "model.exc_chunk": 12, "train.max_epochs": 4, "train.max_steps": -1, "train.lr": 2e-3, "train.warmup_steps": 2,
          "train.schedule": "wsd", "train.ema_decay": 0.9, "train.ema_val_raw": True, "train.val_coef": True, "train.val_coef_exc": 4,
          "train.log_every_n_steps": 1, "train.progress_bar": False, "log_dir": str(tmp_path)}
    run = str(tmp_path / "run")
    train_one(load_config(None, ov), 0, run)
    h = json.load(open(os.path.join(run, "progress.json")))["history"][-1]
    for k in ("val/rms_db", "val_raw/rms_db", "val/coef_rel", "val/coef_rel_median", "val/coef_rel_rms", "train/grad_norm"):
        assert k in h and math.isfinite(h[k]), k
    assert 0.0 < h["val/coef_rel"] < 5.0
    # val/total = val/loss (no current term: the val loader has no coefficients) + coef weight * val/coef, the
    # train/total formula; val/coef = mean squared relative error (the loss term), train/coef_rel = val/coef_rel's metric
    assert h["val/coef"] == pytest.approx(h["val/coef_rel_rms"] ** 2, rel=1e-5)
    assert h["val/total"] == pytest.approx(h["val/loss"] + 1.0 * h["val/coef"], rel=1e-5)
    rows = [json.loads(x) for x in open(os.path.join(run, "metrics.jsonl"))]
    tr = [r["metrics"] for r in rows if r.get("split") == "train"]
    va = [r["metrics"] for r in rows if r.get("split") == "val"]
    assert tr and all(0.0 < r["train/coef_rel"] < 5.0 for r in tr)
    assert va and all({"val/total", "val/coef", "val/coef_rel"} <= set(r) for r in va)
    ck = torch.load(os.path.join(run, "last.ckpt"), map_location="cpu", weights_only=False)
    raw = ck["raw_model_state"]
    assert any(not torch.equal(raw[k], ck["state_dict"][k]) for k in raw if raw[k].is_floating_point())
    model, _ = load_model(os.path.join(run, "last.ckpt"))         # inference sees the EMA weights
    k0 = next(k for k in raw if raw[k].is_floating_point())
    assert torch.equal(model.state_dict()[k0[len("model."):]], ck["state_dict"][k0])
    mod = RcsLightning(load_config(None, ov))                      # resume path: raw weights back in the model
    sd = {k: v.clone() for k, v in ck["state_dict"].items()}
    ck2 = dict(ck, state_dict=sd)
    mod.on_load_checkpoint(ck2)
    mod.load_state_dict(ck2["state_dict"])
    assert torch.equal(mod.model.state_dict()[k0[len("model."):]], raw[k0])
    assert torch.equal(mod.ema.model.state_dict()[k0[len("model."):]], ck["state_dict"][k0])
    # continue training from the checkpoint for one more epoch
    ov2 = dict(ov, **{"train.max_epochs": 5})
    train_one(load_config(None, ov2), 0, run, resume=os.path.join(run, "last.ckpt"))
    assert json.load(open(os.path.join(run, "progress.json")))["status"] == "finished"


@pytest.mark.slow
def test_time_based_last_checkpoint_before_validation(tiny_shard, tmp_path):
    """train.ckpt_every_min writes last.ckpt during training, before the first validation (slow models validate
    rarely); 0 keeps the old behaviour (checkpoints only at validation)."""
    import pytorch_lightning as pl
    from rka_surrogate.config import load_config
    from rka_surrogate.train import train_one
    torch.set_num_threads(2)

    class Probe(pl.Callback):
        def __init__(self, path):
            self.path, self.seen = path, []

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            self.seen.append((trainer.global_step, os.path.isfile(self.path)))

    for every, expect in ((1e-6, True), (0, False)):
        run = str(tmp_path / f"run{every}")
        ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 12, "data.batch_size": 1,
              "model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32, "model.cond_dim": 16,
              "model.exc_chunk": 12, "train.max_epochs": 1, "train.max_steps": -1, "train.warmup_steps": 1,
              "train.ckpt_every_min": every, "train.ema_decay": 0.9, "train.log_every_n_steps": 1,
              "train.progress_bar": False,
              "log_dir": str(tmp_path)}
        probe = Probe(os.path.join(run, "last.ckpt"))
        train_one(load_config(None, ov), 0, run, extra_callbacks=(probe,))
        assert len(probe.seen) >= 2
        # Lightning runs checkpoint callbacks last: the probe of batch 2 sees what batch 1 saved (before validation)
        assert probe.seen[1][1] is expect
        assert os.path.isfile(os.path.join(run, "last.ckpt"))      # end of the run (validation) as before
        if expect:
            ck = torch.load(os.path.join(run, "last.ckpt"), map_location="cpu", weights_only=False)
            assert "raw_model_state" in ck            # EMA + raw weights: "Devam ettir" restores both


@pytest.mark.slow
def test_monitor_coef_rel_held_out_frequency_and_freq_terms(tiny_shard, tmp_path):
    """train.monitor = val/coef_rel names / selects the best checkpoint by the surface-current error;
    data.train_freq_indices keeps frequencies out of training only; model.freq_terms sizes the kL embedding."""
    import glob
    from rka_surrogate.config import load_config
    from rka_surrogate.inference import load_model
    from rka_surrogate.train import build_datasets, find_checkpoint, train_one
    torch.set_num_threads(2)
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 12, "data.batch_size": 2,
          "model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32, "model.cond_dim": 16,
          "model.exc_chunk": 12, "model.freq_terms": 3, "train.max_epochs": 2, "train.max_steps": -1,
          "train.warmup_steps": 2, "train.val_coef": True, "train.val_coef_exc": 4, "train.monitor": "val/coef_rel",
          "train.log_every_n_steps": 1, "train.progress_bar": False, "log_dir": str(tmp_path)}
    cfg = load_config(None, ov)
    train_all, val = build_datasets(cfg)
    nf = len({f for _, f in val.items})
    if nf > 1:
        held = load_config(None, dict(ov, **{"data.train_freq_indices": [0]}))
        tr, va = build_datasets(held)
        assert {f for _, f in tr.items} == {0} and {f for _, f in va.items} == {f for _, f in val.items}
    run = str(tmp_path / "run")
    train_one(cfg, 0, run)
    best = glob.glob(os.path.join(run, "best-*.ckpt"))
    assert len(best) == 1 and "-coef_rel=" in os.path.basename(best[0])
    assert find_checkpoint(run) == best[0]
    model, _ = load_model(best[0])
    assert model.freq.mlp[0].in_features == 2 + 2 * 3
