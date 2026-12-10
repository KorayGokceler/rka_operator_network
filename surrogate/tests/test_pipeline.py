"""End-to-end: solved synthetic shard -> deep-ensemble training (partial labels) -> evaluate / acquire / export_guess."""
from __future__ import annotations

import json
import os

import h5py
import numpy as np
import pytest
import torch

from rka_surrogate import acquire, evaluate, export_guess
from rka_surrogate.config import load_config
from rka_surrogate.data import RcsDataset
from rka_surrogate.inference import Ensemble
from rka_surrogate.train import train_one

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def trained(tiny_shard, tmp_path_factory):
    torch.set_num_threads(2)
    out = tmp_path_factory.mktemp("runs")
    cfg = load_config(None, {
        "data.shards": str(tiny_shard), "data.token_budget": 120, "data.n_exc_per_item": 20, "data.batch_size": 3,
        "data.label_fraction": 0.6, "data.label_block": 2, "model.dim": 48, "model.n_blocks": 2, "model.rff_dim": 16,
        "model.head_dim": 48, "model.cond_dim": 16, "model.exc_chunk": 20,  "train.max_epochs": 1000,
        "train.max_steps": 700, "train.lr": 2e-3, "train.warmup_steps": 20, "train.progress_bar": False,
        "train.check_val_every_n_epoch": 100, "log_dir": str(out)})
    run = out / "ens"
    for m in range(2):
        train_one(cfg, m, str(run / f"m{m}"))
    return run, cfg


def test_partial_label_training_curve(trained):
    run, _ = trained
    hist = json.load(open(run / "m0" / "progress.json"))["history"]
    tot = [h["train/total"] for h in hist if "train/total" in h]
    print("\nENSEMBLE member 0: train/total first %.3f -> last %.3f (%d epochs)" % (tot[0], tot[-1], len(tot)))
    assert tot[-1] < 0.75 * tot[0]
    meta = json.load(open(run / "m0" / "run_meta.json"))
    assert meta["label_fraction"] == 0.6 and 0 < meta["label_seconds_spent"] < meta["label_seconds_full"]


def test_evaluate_reports_accuracy_and_speedup(trained, tiny_shard, tmp_path):
    run, _ = trained
    out = tmp_path / "rep.json"
    res = evaluate.main(["--runs", str(run), "--shards", str(tiny_shard), "--test-splits", "test", "val", "--out", str(out)])
    r = res[0]
    print("\nEVAL", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "per_frequency"})
    assert np.isfinite(r["rms_db"]) and np.isfinite(r["sector_err_db"]) and r["n_test_items"] == 4
    assert 0.0 < r["budget_fraction"] < 1.0 and r["speedup"] > 0 and np.isfinite(r["T_train_s"])
    assert json.load(open(out))[0]["run"] == str(run)
    # baselines share the evaluation
    for b in ("gp", "mlp"):
        rb = evaluate.main(["--baseline", b, "--shards", str(tiny_shard), "--test-splits", "test", "val"])[0]
        print("BASELINE", b, round(rb["rms_db"], 2), round(rb["sector_err_db"], 2))
        assert np.isfinite(rb["rms_db"])


def test_acquire_ranks_by_uncertainty_per_cost(trained, tiny_shard, tmp_path):
    run, _ = trained
    out = tmp_path / "sel.json"
    acquire.main(["--runs", str(run), "--pool-shards", str(tiny_shard), "--block-angles", "3", "--budget-seconds", "1e9",
                  "--out", str(out)])
    sel = json.load(open(out))
    assert sel["items"] and all(i["uncertainty_db"] >= 0 for i in sel["items"])
    scores = [i["score"] for i in sel["items"]]
    assert scores == sorted(scores, reverse=True)
    ds = RcsDataset(str(tiny_shard), dict(label_fraction=0.6, label_block=2, preload=False), splits=["train", "val", "test"], mode="none")
    by_id = {d["id"]: d for d in ds.designs}
    for it in sel["items"][:20]:       # never re-selects an excitation that already has a label
        des = by_id[it["design"]]
        assert not des["mask"][it["frequency_index"]][it["excitations"]].any()
    small = tmp_path / "sel2.json"
    acquire.main(["--runs", str(run), "--pool-shards", str(tiny_shard), "--block-angles", "3", "--budget-seconds",
                  str(sel["total_cost_s"] / 3), "--out", str(small)])
    s2 = json.load(open(small))
    assert 0 < len(s2["items"]) < len(sel["items"]) and s2["total_cost_s"] <= sel["total_cost_s"] / 3 + 1e-9


def test_export_guess_warm_starts_solver(trained, solve, tmp_path):
    from rka_py.io import ResultFile
    from rka_surrogate.tools.meshgen import icosphere
    run, _ = trained
    v, t = icosphere(0.08, 2, (1.1, 0.95, 0.95))
    job = {"frequency_hz": 1.1e9, "method": "mom", "solver": {"type": "gmres", "tol": 1e-3, "preconditioner": "none"},
           "excitation": {"mode": "monostatic", "theta_deg": 90, "phi_deg": [0, 30, 60, 90, 120, 150, 180],
                          "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none", "save_rwg": True}}
    cold = solve(v, t, job)
    guess = tmp_path / "guess.h5"
    export_guess.main(["--run", str(run / "m0"), "--result", str(cold), "--out", str(guess)])
    with h5py.File(guess) as f:
        assert f["coeff_re"].shape == (14, 480) and list(f["excitation_index"][:3]) == [0, 1, 2]
    warm = solve(v, t, {**job, "solver": {**job["solver"], "initial_guess": str(guess)}})
    with ResultFile(cold) as a, ResultFile(warm) as b:
        ic, iw = a.iterations(), b.iterations()
        print("\nWARM START iterations (surrogate guess):", ic.sum(), "->", iw.sum())
        np.testing.assert_allclose(a.sigma_m2(), b.sigma_m2(), rtol=2e-2, atol=1e-3 * a.sigma_m2().max())
    assert iw.sum() <= 1.35 * ic.sum()     # an under-trained smoke model is not expected to beat the solver warm start
