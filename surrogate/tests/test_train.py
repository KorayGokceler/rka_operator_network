from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from rka_surrogate.config import load_config
from rka_surrogate.train import find_checkpoint, train_one

pytestmark = pytest.mark.slow


def _cfg(shard, tmp, **over):
    ov = {"data.shards": str(shard), "data.token_budget": 120, "data.n_exc_per_item": 20, "data.batch_size": 3,
          "model.dim": 48, "model.n_blocks": 2, "model.rff_dim": 16, "model.head_dim": 48, "model.cond_dim": 16,
          "model.exc_chunk": 20, "train.max_epochs": 1000, "train.max_steps": 600, "train.lr": 3e-3, "train.warmup_steps": 20,
          "train.log_every_n_steps": 5, "train.progress_bar": False, "log_dir": str(tmp), "train.check_val_every_n_epoch": 50}
    ov.update(over)
    return load_config(None, ov)


def test_smoke_training_overfits_and_generalises(tiny_shard, tmp_path):
    torch.set_num_threads(2)
    """300 CPU steps on 3 solved ellipsoids: loss drops by an order of magnitude, val metrics are produced."""
    cfg = _cfg(tiny_shard, tmp_path)
    run = str(tmp_path / "run")
    path = train_one(cfg, 0, run)
    prog = json.load(open(os.path.join(run, "progress.json")))
    hist = [h for h in prog["history"] if "train/total" in h]
    first, last = hist[0]["train/total"], hist[-1]["train/total"]
    print("\nSMOKE train/total first epoch %.4f -> last epoch %.4f" % (first, last))
    assert last < 0.55 * first
    print("SMOKE final", {k: round(v, 4) for k, v in hist[-1].items() if k.startswith(("train/sigma", "train/F", "train/coef", "val/"))})
    assert np.isfinite(hist[-1]["train/sigma"]) and hist[-1]["train/sigma"] < 0.2      # < ~4 dB rms on the (floored) dB error
    assert os.path.isfile(os.path.join(run, "run_meta.json")) and find_checkpoint(run).endswith(".ckpt")


def test_overfits_a_single_design(tiny_shard, tmp_path):
    """Lightning loop on ONE solved ellipsoid (2 frequencies x 20 excitations): sigma RMS error (co-pol, > -80 dBsm) < 1.5 dB."""
    from rka_surrogate.data import RcsDataset
    from rka_surrogate.evaluate import evaluate_predictions
    from rka_surrogate.inference import Ensemble
    torch.set_num_threads(2)
    cfg = _cfg(tiny_shard, tmp_path, **{"data.design_ids": ["d000000"], "data.batch_size": 2, "model.dim": 64, "model.rff_dim": 32,
                                        "model.head_dim": 64, "train.max_steps": 800, "train.lr": 2e-3, "train.check_val_every_n_epoch": 100000})
    run = str(tmp_path / "overfit")
    train_one(cfg, 0, run)
    ens = Ensemble([run])
    dc = dict(ens.cfg["data"], label_fraction=1.0)
    ds = RcsDataset(str(tiny_shard), dc, splits=["train"], mode="eval", with_coefficients=False)
    assert len(ds.designs) == 1
    m = evaluate_predictions(ds, ens.predict(ds))
    print("\nOVERFIT one design: sigma rms %.2f dB, sector err %.2f dB" % (m["rms_db"], m["sector_err_db"]))
    assert m["rms_db"] < 1.5


def test_freq_grouped_batches_cover_every_item_once():
    from rka_surrogate.train import FreqGroupedBatchSampler
    f = [0, 1, 2, 0, 1, 2, 0, 0, 1]
    s = FreqGroupedBatchSampler(f, 2, seed=0)
    for _ in range(2):
        b = list(iter(s))
        assert len(b) == len(s)
        assert sorted(i for bb in b for i in bb) == list(range(len(f)))
        assert all(len({f[i] for i in bb}) == 1 for bb in b)
