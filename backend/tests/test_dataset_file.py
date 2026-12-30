"""One-file datasets made on the cluster (``python -m rka_py.datagen pack | subset``): catalog + training loader."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from backend.app.catalog import _describe_file  # noqa: E402
from rka_py.datagen.dataset import build_dataset  # noqa: E402
from rka_surrogate.data import RcsDataset  # noqa: E402

from .test_training import make_shard  # noqa: E402


def test_pack_and_subset_are_listed_and_loadable(tmp_path):
    a = make_shard(tmp_path / "a.h5", splits=("train", "train", "val"))
    full, small = tmp_path / "full.h5", tmp_path / "small.h5"
    rep = build_dataset([str(a)], str(full), log=lambda s: None)
    assert rep["designs"] == 3
    build_dataset([str(full)], str(small), freq_indices=[1], coef="stride:4", field="stride:2",
                  splits=["train"], log=lambda s: None)

    d = _describe_file(str(full))
    assert d["pack"]["sources"] == 1 and d["pack"]["subset"] is None
    assert d["pack"]["splits"] == {"train": 2, "val": 1}
    d = _describe_file(str(small))
    assert d["pack"]["subset"]["coef"] == "stride:4" and d["pack"]["subset"]["freq_indices"] == [1]
    assert len(d["designs"]) == 2
    assert _describe_file(str(a))["pack"] is None                               # a plain shard

    cfg = dict(preload=False, n_exc_per_item=4, max_coef_exc=4)
    for path, n in ((full, 3), (small, 2)):
        ds = RcsDataset(str(path), cfg, splits=["train", "val"], mode="eval")
        assert len(ds.designs) == n
        assert all(len(x["freqs"]) == (2 if path == full else 1) for x in ds.designs)
