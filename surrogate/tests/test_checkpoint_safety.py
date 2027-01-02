"""A checkpoint is data: loading one never runs code, and the checkpoints the trainer writes still load."""
from __future__ import annotations

import os
import pickle

import pytest
import torch


class _Marker:
    """Unpickling this object creates a file."""

    def __init__(self, path: str):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


def _bad_checkpoints(tmp_path):
    marker = tmp_path / "ran"
    zipped = tmp_path / "zipped.ckpt"
    torch.save({"state_dict": {}, "hyper_parameters": {"cfg": _Marker(str(marker))}}, zipped)
    plain = tmp_path / "plain.ckpt"
    plain.write_bytes(pickle.dumps({"state_dict": _Marker(str(marker))}))
    return marker, [zipped, plain]


def test_load_model_and_warm_start_refuse_objects(tmp_path):
    from rka_surrogate.inference import load_model
    from rka_surrogate.train import warm_start
    marker, files = _bad_checkpoints(tmp_path)
    for f in files:
        for call in (lambda p: load_model(p), lambda p: warm_start(torch.nn.Module(), p)):
            with pytest.raises((ValueError, RuntimeError)):
                call(str(f))
            assert not marker.exists()


@pytest.mark.slow
def test_trainer_checkpoints_load_and_a_bad_resume_runs_nothing(tiny_shard, tmp_path):
    from rka_surrogate.config import load_config
    from rka_surrogate.inference import load_model
    from rka_surrogate.train import train_one
    torch.set_num_threads(2)
    ov = {"data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 6, "data.batch_size": 2,
          "model.dim": 16, "model.n_blocks": 1, "model.n_heads": 2, "model.rff_dim": 8, "model.head_dim": 16,
          "model.cond_dim": 8, "train.max_epochs": 1, "train.max_steps": -1, "train.ema_decay": 0.9,
          "train.progress_bar": False, "log_dir": str(tmp_path)}
    run = str(tmp_path / "run")
    train_one(load_config(None, ov), 0, run)
    load_model(run)                                                                    # inference
    train_one(load_config(None, dict(ov, **{"train.init_from": run})), 0, str(tmp_path / "tuned"))   # fine-tuning
    train_one(load_config(None, dict(ov, **{"train.max_epochs": 2})), 0, run, resume=os.path.join(run, "last.ckpt"))
    assert [f for f in os.listdir(run) if f.startswith("last")] == ["last.ckpt"]       # one name: always the newest state
    marker, files = _bad_checkpoints(tmp_path)
    for f in files:
        with pytest.raises(Exception):
            train_one(load_config(None, ov), 0, str(tmp_path / "bad"), resume=str(f))
        assert not marker.exists()
