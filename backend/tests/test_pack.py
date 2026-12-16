"""Packed dataset file (rka_surrogate.tools.pack_dataset): one file, precomputed features, same training data."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

pytest.importorskip("torch")

from rka_surrogate.data import FEATURE_ARRAYS, RcsDataset, feature_key  # noqa: E402
from rka_surrogate.tools.pack_dataset import pack  # noqa: E402

from .test_training import make_shard  # noqa: E402


def _rename(path, mapping):
    with h5py.File(path, "a") as f:
        for a, b in mapping.items():
            f.move(f"designs/{a}", f"designs/{b}")


@pytest.fixture()
def shards(tmp_path, monkeypatch):
    a = make_shard(tmp_path / "a.h5", splits=("train", "train", "val"))
    b = make_shard(tmp_path / "b.h5", splits=("train", "test"))
    _rename(b, {"d000000": "d000010", "d000001": "d000011"})
    import rka_surrogate.tools.meshgen as mg
    ico = mg.icosphere
    monkeypatch.setattr(mg, "icosphere", lambda r, level: ico(r, 2))           # another topology
    c = make_shard(tmp_path / "c.h5", splits=("ood",))
    monkeypatch.setattr(mg, "icosphere", ico)
    _rename(c, {"d000000": "d000020"})
    (tmp_path / "broken.h5").write_bytes(b"\x89HDF\r\n" + b"\0" * 90)          # like the 96-byte Drive files
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["x"] = np.arange(3)
    return tmp_path, [a, b, c, tmp_path / "broken.h5", tmp_path / "other.h5"]


def test_pack_roundtrip_and_features(shards):
    tmp, paths = shards
    out = str(tmp / "pack.h5")
    rep = pack([str(p) for p in paths], out, tokens=[40, None], workers=2)
    assert rep["designs"] == 6 and rep["own_topology"] == 1
    assert sorted(rep["skipped_files"]) == ["broken.h5", "other.h5"]
    assert rep["splits"] == {"train": 3, "val": 1, "test": 1, "ood": 1}
    cfg = dict(token_budget=40, preload=False)
    k = feature_key(cfg)
    assert k in rep["features"] and feature_key(dict(token_budget=None)) in rep["features"]
    with h5py.File(out, "r") as f:
        assert f.attrs["format"] == "rka-surrogate" and int(f.attrs["pack_format_version"]) == 1
        assert "triangles" in f["designs/d000020"] and "triangles" not in f["designs/d000010"]
        assert set(f[f"features/{k}"]) == {"d000000", "d000001", "d000002", "d000010", "d000011", "d000020"}
    splits = ["train", "val", "test", "ood"]
    p = RcsDataset(out, cfg, splits=splits, mode="eval")
    s = RcsDataset([str(x) for x in paths[:3]], cfg, splits=splits, mode="eval")
    assert [d["id"] for d in p.designs] == sorted(d["id"] for d in s.designs)
    si = {d["id"]: i for i, d in enumerate(s.designs)}
    for i, d in enumerate(p.designs):
        x, y = p.cache(i), s.cache(si[d["id"]])
        assert x.triangles.shape == y.triangles.shape                           # own topology is used
        for a in FEATURE_ARRAYS:
            assert np.array_equal(getattr(x, a), getattr(y, a)), (d["id"], a)
        assert np.allclose(d["sigma"], s.designs[si[d["id"]]]["sigma"]) and np.array_equal(d["coef_idx"], s.designs[si[d["id"]]]["coef_idx"])
    item_p, item_s = p[0], s[si[p.designs[0]["id"]] * len(p.designs[0]["freq_idx"])]
    assert np.allclose(item_p["sigma"], item_s["sigma"]) and np.array_equal(item_p["interp_idx"], item_s["interp_idx"])
    # another token budget: computed on the fly as before
    q = RcsDataset(out, dict(token_budget=24, preload=False), splits=["train"], mode="eval")
    assert q.cache(0).n_tokens == 24


def test_catalog_reports_pack(shards):
    from app.catalog import _describe_file
    tmp, paths = shards
    out = str(tmp / "pack.h5")
    pack([str(p) for p in paths[:2]], out, tokens=[40], workers=1)
    d = _describe_file(out)
    assert d["pack"]["features"] == [feature_key(dict(token_budget=40))] and d["pack"]["sources"] == 2
    assert len(d["designs"]) == 5 and _describe_file(str(paths[0]))["pack"] is None
    row = d["designs"][0]
    assert row["grid_frequencies_hz"] == row["frequencies_hz"]
