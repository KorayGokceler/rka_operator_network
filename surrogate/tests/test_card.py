"""Model card, data sheet and the leak check between splits (small hand-written files, no solver, no training)."""
from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from rka_py.datagen.sheet import geometry_source, read_sheet, render as render_sheet
from rka_surrogate import card
from rka_surrogate.config import load_config
from rka_surrogate.splits import check_splits, find_leaks, split_table
from rka_surrogate.train import train_one

NAMES = ["a", "b"]


def _data(path, designs, base="standin"):
    with h5py.File(path, "w") as f:
        a = f.attrs
        a["format"], a["family"], a["base_geometry"] = "rka-surrogate", "tiny", base
        a["param_names"] = np.array(NAMES, dtype="S")
        a["param_lo"], a["param_hi"] = np.array([0.0, -1.0]), np.array([1.0, 1.0])
        a["frequencies_hz"] = np.array([1e9, 2e9])
        a["theta_deg"], a["phi_deg"], a["polarizations"] = np.array([90.0]), np.array([0.0, 90.0]), np.array(["theta"], dtype="S")
        for did, split, params in designs:
            g = f.create_group(f"designs/{did}")
            g.attrs["status"], g.attrs["split"], g.attrs["params"] = "ok", split, np.asarray(params, float)
            g.attrs["max_rel_residual"] = np.array([1e-4, 2e-4])
            g.create_dataset("vertices", data=np.zeros((3, 3)))
    return path


GOOD = [("d0", "train", [0.1, 0.0]), ("d1", "train", [0.5, 0.2]), ("d2", "val", [0.3, 0.1]), ("d3", "test", [0.8, -0.5])]


def _run(tmp_path, data):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"data": {"shards": str(data), "train_freq_indices": [0]}, "model": {"arch": "rcs"}, "seed": 3}))
    (run / "last.ckpt").write_bytes(b"not a real checkpoint: the card only hashes it")
    return run


def test_a_design_in_two_splits_is_found_and_stops_training(tmp_path):
    a = _data(tmp_path / "a.h5", GOOD)
    assert find_leaks(split_table(str(a))) == []
    # the same id in another file with other parameters is another design (ids restart per plan)
    _data(tmp_path / "b.h5", [("d0", "test", [0.9, 0.9])])
    check_splits([str(a), str(tmp_path / "b.h5")])
    # the same parameters in train and test are a leak, whatever the id
    bad = _data(tmp_path / "bad.h5", GOOD + [("d9", "test", [0.5, 0.2])])
    with pytest.raises(ValueError, match="two splits"):
        check_splits(str(bad))
    with pytest.raises(ValueError, match="d1 \\(train\\) = d9 \\(test\\)"):
        train_one(load_config(None, {"data.shards": str(bad), "log_dir": str(tmp_path / "log")}), 0, str(tmp_path / "log" / "run"))


def test_card_without_an_evaluation_says_not_measured(tmp_path):
    run = _run(tmp_path, _data(tmp_path / "a.h5", GOOD))
    assert card.main(["--run", str(run)]) == 0
    c = json.loads((run / "MODEL_CARD.json").read_text())
    assert c["metrics"] == {} and c["domain"]["frequency_hz"] == [1e9, 1e9]      # only the training frequency
    assert c["domain"]["parameters"] == {"a": [0.0, 1.0], "b": [-1.0, 1.0]}
    assert c["domain"]["parameters_sampled"]["a"] == [0.1, 0.5]
    assert c["data"]["splits"]["test"] == ["d3"] and c["data"]["leak_check"] == {"leaks": []}
    assert c["model"]["seed"] == 3 and len(c["model"]["checkpoint"]["sha256"]) == 64 and c["model"]["git_commit"] is None
    md = (run / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "| RMS hata (dB) | ölçülmedi | ölçülmedi |" in md and "kaydedilmemiş" in md


def test_card_takes_only_numbers_that_belong_to_this_model(tmp_path):
    run = _run(tmp_path, _data(tmp_path / "a.h5", GOOD))
    sha = card.file_info(run / "last.ckpt")["sha256"]
    entry = {"run": str(run), "splits": ["test"], "checkpoint_sha256": sha, "rms_db": 1.5, "sector_err_db": 0.7,
             "spearman": float("nan"), "n_test_designs": 1, "abs_err_db_max": 6.0}
    path = tmp_path / "eval.json"
    path.write_text(json.dumps([entry]))
    c = card.build_card(str(run), str(path))
    assert c["metrics"]["test"] == {"rms_db": 1.5, "sector_db": 0.7, "max_db": 6.0, "n_designs": 1,
                                    "splits_recorded": True, "weights_recorded": True}
    assert "| Sıralama uyumu (Spearman) | ölçülmedi |" in card.render(c)
    for wrong in ({"run": "other"}, {"splits": ["train"]}, {"checkpoint_sha256": "0" * 64}):
        path.write_text(json.dumps([dict(entry, **wrong)]))
        with pytest.raises(ValueError):
            card.build_card(str(run), str(path))


def test_data_sheet(tmp_path):
    a = _data(tmp_path / "a.h5", GOOD, base="austin-prime")
    with h5py.File(a, "a") as f:
        g = f.create_group("designs/d8")
        g.attrs["status"], g.attrs["reason"] = "failed", "mesh: not closed"
    s = read_sheet(a)
    assert s["designs"]["ok"] == 4 and s["designs"]["splits"] == {"train": 2, "val": 1, "test": 1}
    assert s["residual"]["max"] == 2e-4 and s["parameters"][0]["used"] == [0.1, 0.8]
    text = render_sheet([s])
    assert "CC BY-SA 4.0" in text and "d8: mesh: not closed" in text and "Çözücü sürümü (tasarım sayısı): kaydedilmemiş (4)" in text
    assert geometry_source("generic-uav-v1")["licence"] != geometry_source(None)["licence"] == "kaydedilmemiş"
