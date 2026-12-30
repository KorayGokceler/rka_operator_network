"""data.val_fraction: hash-based val carve-out of the train designs (shards generated without a val split)."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")

from rka_surrogate.data import RcsDataset, design_split  # noqa: E402

from .test_training import make_shard  # noqa: E402


def test_design_split_rule():
    ids = [f"d{i:06d}" for i in range(2000)]
    val = [d for d in ids if design_split(d, "train", 0.1) == "val"]
    assert 150 < len(val) < 250                                      # ~10 %
    assert val == [d for d in ids if design_split(d, "train", 0.1) == "val"]       # deterministic
    assert all(design_split(d, "train", 0.0) == "train" for d in ids)
    assert all(design_split(d, s, 0.9) == s for d in ids[:50] for s in ("test", "ood", "val"))
    assert set(val) <= {d for d in ids if design_split(d, "train", 0.2) == "val"}   # nested fractions


def test_dataset_val_fraction(tmp_path):
    shard = make_shard(tmp_path / "s.h5", splits=("train",) * 8 + ("test",))
    cfg = dict(preload=False, val_fraction=0.5)
    with pytest.raises(ValueError):
        RcsDataset(str(shard), dict(preload=False), splits=["val"], mode="none")    # no val split in the shard
    tr = {d["id"] for d in RcsDataset(str(shard), cfg, splits=["train"], mode="none").designs}
    va = RcsDataset(str(shard), cfg, splits=["val"], mode="none").designs
    assert va and tr and not tr & {d["id"] for d in va}
    assert tr | {d["id"] for d in va} == {f"d{i:06d}" for i in range(8)}
    assert all(d["split"] == "val" for d in va)
    te = RcsDataset(str(shard), cfg, splits=["test"], mode="none").designs
    assert [d["id"] for d in te] == ["d000008"]


def test_presets_hold_out_val():
    from backend.app.train_config import EXTRA_KEYS, preset_overrides
    assert "data.val_fraction" in EXTRA_KEYS
    for dev in ("cpu", "gpu"):
        assert preset_overrides("sunum", dev, None)[1]["data.val_fraction"] == 0.1
