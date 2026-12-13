"""Diagnostic report: error breakdown bins, report.md / report.json / PNGs for one and two (untrained) runs."""
from __future__ import annotations

import json
import os

import numpy as np

from rka_surrogate.config import load_config, to_plain
from rka_surrogate.report import error_breakdown, main, phi_bin_index, run_name


def _save_untrained(cfg, seed: int, run_dir: str) -> str:
    """Initial model as <run_dir>/last.ckpt (rka_surrogate.sweep.save_untrained where available)."""
    from rka_surrogate import sweep
    os.makedirs(run_dir, exist_ok=True)
    if hasattr(sweep, "save_untrained"):
        return sweep.save_untrained(cfg, seed, run_dir)
    import torch
    from rka_surrogate.model import RcsOperator
    torch.manual_seed(seed)
    plain = to_plain(cfg)
    model = RcsOperator(**plain["model"])
    path = os.path.join(run_dir, "last.ckpt")
    torch.save({"hyper_parameters": {"cfg": plain}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}}, path)
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump({"train_seconds": 0.0, "label_fraction": 1.0}, f)
    return path


def test_phi_bins_and_run_names():
    assert phi_bin_index([0, 29.9, 30, 179.9, 180, 181, 360, -10]).tolist() == [0, 0, 1, 5, 5, 6, 0, 11]
    assert run_name("sweeps/arch/galerkin/s0") == "galerkin/s0"
    assert run_name("runs/frac50/") == "frac50"


def test_breakdown_bins_cover_valid_entries():
    rng = np.random.default_rng(0)
    n, na = 4, 19
    phi = np.repeat(np.linspace(0, 180, na), 2)
    pol = np.tile([0, 1], na)
    label = 10 ** (rng.uniform(-9, 1, size=(n, 2 * na, 2)))          # -90 .. +10 dBsm: some below the threshold
    label[0, 3, :] = np.nan                                              # NaN label
    mask = np.ones((n, 2 * na), bool)
    mask[1, ::3] = False                                                 # partial labels
    pred = label * 10 ** (rng.normal(0, 0.2, size=label.shape))
    br = error_breakdown(pred, np.nan_to_num(label), mask & np.isfinite(label).all(-1), phi, pol, -80.0)
    br_nan = error_breakdown(pred, label, mask, phi, pol, -80.0)         # NaN without mask: excluded as well
    assert br_nan["n_valid"] == br["n_valid"] > 0
    for kind in ("polarization", "phi", "level"):
        assert sum(b["n"] for b in br[kind]) == br["n_valid"], kind
    assert [b["bin"] for b in br["level"]] == ["0..-10 dB", "-10..-20 dB", "-20..-30 dB", "-30..-50 dB", "below -50 dB"]
    assert br["phi"][-1]["bin"].startswith("150-180") and "nose-on" in br["phi"][-1]["bin"]
    assert len(br["worst"]) == n and br["worst"][0]["rms_db"] >= br["worst"][-1]["rms_db"]
    assert br["errors"].size == br["n_valid"] and np.isfinite(br["overall"]["rms_db"])


def test_report_two_runs(tiny_shard, tmp_path):
    cfg = load_config(None, {"model.dim": 32, "model.n_blocks": 1, "model.rff_dim": 16, "model.head_dim": 32,
                             "model.cond_dim": 16, "data.token_budget": 100, "data.shards": str(tiny_shard)})
    runs = [str(tmp_path / "runs" / "a" / "s0"), str(tmp_path / "runs" / "b" / "s0")]
    for seed, r in enumerate(runs):
        _save_untrained(cfg, seed, r)
    out = tmp_path / "rep"
    args = ["--shards", str(tiny_shard), "--splits", "val", "test", "ood", "--out", str(out), "--device", "cpu",
            "--max-designs", "1"]
    rep = main(["--run", runs[0], "--run", runs[1]] + args)
    assert rep["splits_evaluated"] == ["val", "test"] and rep["skipped_splits"] == ["ood"]   # no ood designs
    md = (out / "report.md").read_text()
    assert "## Comparison" in md and "a/s0" in md and "b/s0" in md and "By phi sector" in md and "ood RMS" not in md
    js = json.loads((out / "report.json").read_text())
    assert len(js["runs"]) == 2 and len(js["comparison"]) == 2
    for r in js["runs"]:
        assert set(r["splits"]) == {"val", "test"} and (out / r["histogram"]).is_file()
        for sp, s in r["splits"].items():
            br = s["breakdown"]
            assert br["n_valid"] == s["metrics"]["n_entries"] > 0
            for kind in ("polarization", "phi", "level"):
                assert sum(b["n"] for b in br[kind]) == br["n_valid"]
            assert 1 <= len(br["worst"]) <= 5 and s["metrics"]["rms_db"] > 0 and len(s["per_frequency_rms_db"]) == 2
    for sp in ("val", "test"):
        assert len(js["plots"][sp]) == 1
        for p in js["plots"][sp]:
            assert (out / p).is_file() and (out / p).stat().st_size > 0 and p in md

    single = main(["--run", runs[0], "--shards", str(tiny_shard), "--splits", "test", "--out", str(tmp_path / "rep1")])
    assert len(single["runs"]) == 1 and "## Comparison" not in (tmp_path / "rep1" / "report.md").read_text()
