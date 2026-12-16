"""Parallel feature preparation (RcsDataset.preload with data.prepare_workers): the same caches as one by one."""
import numpy as np

from rka_surrogate.data import _CACHE_KEYS, RcsDataset


def test_parallel_preload_matches_serial(tiny_shard, tmp_path):
    cfg = dict(token_budget=64, val_fraction=0.0)
    serial = RcsDataset([str(tiny_shard)], dict(cfg, cache_dir=str(tmp_path / "a"), prepare_workers=0),
                        splits=["train", "val", "test"], mode="eval")
    logs = []
    par = RcsDataset([str(tiny_shard)], dict(cfg, cache_dir=str(tmp_path / "b"), prepare_workers=3, preload=False),
                     splits=["train", "val", "test"], mode="eval")
    par.preload(log=logs.append)
    assert any("processes" in m for m in logs) and len(list((tmp_path / "b").glob("*.npz"))) == len(par.designs)
    for d in range(len(par.designs)):
        a, b = serial.cache(d), par.cache(d)
        for k in _CACHE_KEYS:
            assert np.array_equal(np.asarray(getattr(a, k)), np.asarray(getattr(b, k))), k
    again = RcsDataset([str(tiny_shard)], dict(cfg, cache_dir=str(tmp_path / "b"), prepare_workers=3, preload=False),
                       splits=["train", "val", "test"], mode="eval")
    logs.clear()
    again.preload(log=logs.append)
    assert logs == []                                             # everything on disk: no pool at all
