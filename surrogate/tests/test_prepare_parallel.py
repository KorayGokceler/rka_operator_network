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


def test_selected_points_outlive_the_machine(tiny_shard, tmp_path, monkeypatch):
    """RKA_FEATURE_KEEP_DIR: a new machine (empty cache_dir, shard at another path) reads the selected points back and gets
    the same features; damaged files, changed settings and an unusable folder only mean that the points are selected again."""
    import shutil

    from rka_surrogate import data as D
    keep = tmp_path / "keep"
    monkeypatch.setenv("RKA_FEATURE_KEEP_DIR", str(keep))
    calls = []
    real = D.select_tokens
    monkeypatch.setattr(D, "select_tokens", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(D, "_selection_code", lambda: "v1")

    def load(name, **kw):
        folder = tmp_path / name
        folder.mkdir()
        shard = shutil.copy(tiny_shard, folder / "s.h5")
        calls.clear()
        ds = D.RcsDataset(str(shard), dict(dict(token_budget=64, anchors=16, cache_dir=str(folder / "c"), prepare_workers=1), **kw),
                          splits=["train"])
        return [ds.cache(d) for d in range(len(ds.designs))]
    first = load("a")
    files = sorted(keep.glob("*.npz"))
    assert len(calls) == len(files) == len(first) > 1 and first[0].anchor_idx.size == 16
    second = load("b")
    assert not calls
    for x, y in zip(first, second, strict=True):
        for k in (*D._CACHE_KEYS, *D._ANCHOR_KEYS):
            np.testing.assert_array_equal(getattr(x, k), getattr(y, k), err_msg=k)
    files[0].write_bytes(files[0].read_bytes()[:200])               # upload cut off
    load("c")
    assert len(calls) == 1 and D._load_picks(str(files[0]), 10 ** 9)
    load("d", token_budget=48)
    assert len(calls) == len(first)
    monkeypatch.setattr(D, "_selection_code", lambda: "v2")
    load("e")
    assert len(calls) == len(first)
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("RKA_FEATURE_KEEP_DIR", str(tmp_path / "file" / "x"))
    assert len(load("f")) == len(first)
