"""Dataset catalogue: shard files opened in worker processes, the persistent cache makes a restart re-open nothing."""
from __future__ import annotations

from pathlib import Path

import h5py

from backend.app.catalog import Catalog
from backend.tests.test_training import make_shard


def test_parallel_scan_and_persistent_cache(tmp_path: Path):
    root = tmp_path / "rka"
    for i in range(3):
        make_shard(root / "shards" / f"s{i}.h5")
    with h5py.File(root / "other.h5", "w") as f:           # not a shard: remembered but hidden
        f.attrs["format"] = "rka-result"
    (root / "broken.h5").write_bytes(b"not hdf5")           # unreadable: reported, scan goes on
    cache = tmp_path / "drive_cache" / "dataset_catalog.json"

    c = Catalog([root], [], cache, workers=2)
    c.refresh(wait=True)
    assert sorted(f["name"] for f in c.files) == ["shards/s0.h5", "shards/s1.h5", "shards/s2.h5"]
    assert all(f["n_designs"] == 5 for f in c.files) and len(c.designs) == 3
    assert c.n_other == 1 and [Path(e["path"]).name for e in c.errors] == ["broken.h5"]
    assert c.progress["opened"] == 5 and cache.is_file()

    c2 = Catalog([root], [], cache, workers=2)               # a new Colab session: same Drive cache file
    c2.refresh(wait=True)
    assert c2.progress["opened"] == 1                        # only the unreadable file is tried again
    assert sorted(f["name"] for f in c2.files) == sorted(f["name"] for f in c.files)
    assert c2.designs == c.designs

    seq = Catalog([root], [], None, workers=1)               # sequential path gives the same answer
    seq.refresh(wait=True)
    assert seq.designs == c.designs and seq.n_other == 1


def test_both_endings_of_data_set_files_are_listed(tmp_path: Path):
    from backend.app.datasets import list_shard_files

    for n in ("a.h5", "b.hdf5", ".hidden.hdf5", "c.txt"):
        (tmp_path / n).write_bytes(b"")
    assert {f["name"] for f in list_shard_files([tmp_path])} == {"a.h5", "b.hdf5"}
