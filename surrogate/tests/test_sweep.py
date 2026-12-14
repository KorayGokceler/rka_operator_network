"""Sweep driver: trains/evaluates every variant, writes the table, skips finished runs on restart."""
from __future__ import annotations

import json
import os

import yaml

from rka_surrogate.sweep import main


def test_sweep_runs_variants_and_resumes(tiny_shard, tmp_path):
    sw = dict(name="t", seeds=[0], common={
        "train.max_steps": 2, "train.max_epochs": 1, "train.accelerator": "cpu", "train.progress_bar": False,
        "train.log_every_n_steps": 1, "data.token_budget": 100, "data.n_exc_per_item": 6, "data.batch_size": 1,
        "model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32, "model.cond_dim": 16},
        variants={"po": {"train.max_steps": 0}, "galerkin": {}, "anchor_mix": {"model.backbone": "anchor", "model.n_anchors": 30, "model.head_mix_layers": 1,
                                                 "model.head_mix_slices": 4}})
    p = tmp_path / "sw.yaml"
    p.write_text(yaml.safe_dump(sw))
    out = tmp_path / "out"
    args = ["--sweep", str(p), "--shards", str(tiny_shard), "--out", str(out), "--device", "cpu", "--splits", "val", "test", "ood"]
    res = main(args)
    assert {r["variant"] for r in res} == {"po", "galerkin", "anchor_mix"}
    for r in res:
        assert set(r["splits"]) == {"val", "test"}                        # the tiny shard has no ood designs
        assert r["splits"]["val"]["rms_db"] > 0 and r["n_params"] > 0
        assert 0 < r["splits"]["val"]["coef_rel_l2"] < 10                # surface-current error (primary metric)
    md = (out / "results.md").read_text()
    assert "anchor_mix" in md and "val RMS dB" in md and "ood RMS" not in md and "val current relL2 %" in md
    mtime = os.path.getmtime(out / "galerkin" / "s0" / "result.json")
    res2 = main(args + ["--only", "galerkin"])                             # finished runs are not retrained
    assert os.path.getmtime(out / "galerkin" / "s0" / "result.json") == mtime and len(res2) == 3
    assert json.load(open(out / "results.json"))[0]["seed"] == 0
