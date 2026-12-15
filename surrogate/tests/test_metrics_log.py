"""MetricsLog: <run>/metrics.jsonl rows (means of the train loss terms per interval, val rows, start / end events)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from rka_surrogate.train import MetricsLog


def _trainer(step, **kw):
    opt = SimpleNamespace(param_groups=[{"lr": 1e-3}])
    cb = SimpleNamespace(monitor="val/coef_rel", best_model_score=torch.tensor(0.5), best_model_path="/r/best.ckpt")
    return SimpleNamespace(global_step=step, current_epoch=0, optimizers=[opt], callback_metrics=kw.get("cm", {}),
                           checkpoint_callback=cb, estimated_stepping_batches=100, max_steps=100, max_epochs=10,
                           sanity_checking=False)


def test_rows_average_the_terms_and_flush_at_the_end(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = MetricsLog(str(path), every_n=2, min_interval_s=0.0)
    module = torch.nn.Linear(2, 2)
    log.on_train_start(_trainer(0), module)
    for step, v in enumerate([4.0, 2.0, 1.0], start=1):
        module._last_train_terms = {"total": torch.tensor(v), "sigma": torch.tensor(v / 2)}
        log.on_train_batch_end(_trainer(step, cm={"train/grad_norm": torch.tensor(0.7)}), module, None, None, step)
    log.on_validation_end(_trainer(3, cm={"val/loss": torch.tensor(1.5), "val_raw/rms_db": torch.tensor(2.0),
                                          "train/total": torch.tensor(9.0), "val/nan": torch.tensor(float("nan"))}), module)
    log.on_train_end(_trainer(3), module)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows[0]["event"] == "start" and rows[0]["total_steps"] == 100 and rows[0]["monitor"] == "val/coef_rel"
    tr = [r for r in rows if r.get("split") == "train"]
    assert [r["step"] for r in tr] == [2, 3]
    assert tr[0]["metrics"]["train/total"] == 3.0 and tr[0]["metrics"]["train/sigma"] == 1.5     # mean of steps 1-2
    assert tr[0]["lr"] == 1e-3 and tr[0]["metrics"]["train/grad_norm"] == pytest.approx(0.7)
    assert tr[1]["metrics"]["train/total"] == 1.0                                            # flushed by on_train_end
    va = [r for r in rows if r.get("split") == "val"][0]
    assert va["metrics"] == {"val/loss": 1.5, "val_raw/rms_db": 2.0}
    end = rows[-1]
    assert end["event"] == "end" and end["status"] == "finished" and end["best"]["score"] == 0.5


def test_unwritable_path_never_raises(tmp_path):
    log = MetricsLog(str(tmp_path / "missing_dir" / "x" / "metrics.jsonl"), every_n=1, min_interval_s=0.0)
    (tmp_path / "missing_dir").write_text("a file, not a directory")
    module = torch.nn.Linear(1, 1)
    log.on_train_start(_trainer(0), module)
    module._last_train_terms = {"total": torch.tensor(1.0)}
    log.on_train_batch_end(_trainer(1), module, None, None, 0)
