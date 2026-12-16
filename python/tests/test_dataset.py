"""One-file datasets: `datagen pack` (every design, unchanged) and `datagen subset` (designs, frequencies, labels)."""
import json

import h5py
import numpy as np
import pytest

from rka_py.datagen import cli
from rka_py.datagen.dataset import ExcSpec, build_dataset
from rka_py.datagen.shard import ShardWriter

from test_datagen import fake_record, tiny_profile

PHI = np.arange(0.0, 181.0, 45.0)          # tiny_profile: 5 angles x 2 polarizations = 10 excitations
POLS = ["theta", "phi"]


def test_exc_spec():
    have = np.arange(10)
    assert ExcSpec.parse("all").select(have, "d", PHI, POLS).tolist() == list(range(10))
    assert ExcSpec.parse("none").select(have, "d", PHI, POLS).size == 0
    assert ExcSpec.parse("stride:4").select(have, "d", PHI, POLS).tolist() == [0, 5, 8]       # pol alternates
    sets = {tuple(ExcSpec.parse("stride:4:rotate").select(have, f"d{i}", PHI, POLS)) for i in range(40)}
    assert len(sets) > 1                                                     # designs differ
    assert set(np.concatenate([np.array(s) for s in sets])) == set(range(10))  # together: everything
    c = ExcSpec.parse("count:3")
    a = c.select(have, "d1", PHI, POLS, seed=1)
    assert a.size == 3 and np.array_equal(a, c.select(have, "d1", PHI, POLS, seed=1))
    assert ExcSpec.parse("phi:0,91").select(have, "d", PHI, POLS).tolist() == [0, 1, 4, 5]    # nearest: 90
    assert ExcSpec.parse("phi:45:phi").select(have, "d", PHI, POLS).tolist() == [3]
    assert ExcSpec.parse("stride:2").select(np.array([1, 3]), "d", PHI, POLS).tolist() == [3]  # 0,3,4,7,8 ∩ have
    for bad in ("stride", "stride:0", "count:x", "phi:1:both", "foo", "stride:2:rot"):
        with pytest.raises(ValueError):
            ExcSpec.parse(bad)


@pytest.fixture()
def inputs(tmp_path):
    prof = tiny_profile(coeff_every=1)                                       # every current stored
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    with ShardWriter(a, prof) as w:
        for i, sp in enumerate(("train", "train", "test")):
            w.write_design(fake_record(prof, f"d{i:06d}", sp, seed=i))
    with ShardWriter(b, prof, round_index=1) as w:
        w.write_design(fake_record(prof, "d000003", "ood", seed=3, rwg_shift=1))   # another topology
        w.write_design(fake_record(prof, "d000001", "train", seed=11, rwg_shift=1, round_=1))  # newer round wins
    (tmp_path / "broken.h5").write_bytes(b"\x89HDF\r\n" + b"\0" * 90)
    return prof, tmp_path, [str(a), str(b), str(tmp_path / "broken.h5")]


def test_pack_keeps_everything(inputs):
    prof, tmp, paths = inputs
    out = tmp / "full.h5"
    rep = build_dataset(paths, str(out), log=lambda s: None)
    assert rep["designs"] == 4 and rep["skipped_files"] == ["broken.h5"] and rep["own_topology"] == 2
    assert rep["splits"] == {"train": 2, "test": 1, "ood": 1}
    with h5py.File(out, "r") as f, h5py.File(paths[1], "r") as fb:
        assert "subset_spec" not in f.attrs and json.loads(f.attrs["pack_splits"])["train"] == 2
        g, src = f["designs/d000001"], fb["designs/d000001"]
        assert int(g.attrs["round"]) == 1 and np.array_equal(g["coeff_re"][()], src["coeff_re"][()])
        assert "triangles" in g and np.array_equal(g["rwg/tri_plus"][()], fb["topology/rwg/tri_plus"][()])
        assert "triangles" not in f["designs/d000000"]
        assert f["designs/d000000/coeff_exc_index"].shape == (prof.n_exc,)


def test_subset_selection(inputs):
    prof, tmp, paths = inputs
    full = tmp / "full.h5"
    build_dataset(paths, str(full), log=lambda s: None)
    out = tmp / "small.h5"
    assert cli.main(["subset", str(full), "--out", str(out), "--freqs", "1", "--coef", "stride:4",
                     "--eval-coef", "none", "--field", "phi:0,90", "--splits", "train,test"]) == 0
    with h5py.File(out, "r") as f, h5py.File(full, "r") as s:
        assert sorted(f["designs"]) == ["d000000", "d000001", "d000002"]
        assert np.allclose(f.attrs["frequencies_hz"], [prof.frequencies_hz[1]])
        spec = json.loads(f.attrs["subset_spec"])
        assert spec["coef"] == "stride:4" and spec["freq_indices"] == [1]
        for did in ("d000000", "d000001"):
            g, src = f[f"designs/{did}"], s[f"designs/{did}"]
            assert g["coeff_exc_index"][()].tolist() == [0, 5, 8]
            assert g["coeff_re"].shape == (1, 3, src["coeff_re"].shape[2])
            for j, e in enumerate([0, 5, 8]):
                assert np.array_equal(g["coeff_re"][0, j], src["coeff_re"][1, e])
                assert np.array_equal(g["coeff_im"][0, j], src["coeff_im"][1, e])
            sig, ssrc = g["sigma_m2"][()].reshape(1, 10, 2), src["sigma_m2"][1].reshape(10, 2)
            keep = [0, 1, 4, 5]
            assert np.array_equal(sig[0, keep], ssrc[keep]) and np.isnan(np.delete(sig[0], keep, 0)).all()
            assert g["label_mask"][()].tolist() == [[1, 1, 0, 0, 1, 1, 0, 0, 0, 0]]
            assert g.attrs["solve_seconds"].shape == (1,) and g["n_iterations"].shape == (1, 10)
        assert f["designs/d000002/coeff_exc_index"].shape == (0,)                 # test: --eval-coef none
    try:
        from rka_surrogate.data import RcsDataset
    except ImportError:
        return
    ds = RcsDataset(str(out), {"preload": False, "max_coef_exc": 8, "token_budget": None}, splits=["train"],
                    mode="none")
    assert [int(m.sum()) for m in ds.designs[0]["mask"]] == [4]                  # field labels left
    assert ds.designs[0]["coef_idx"].tolist() == [0, 5, 8]
