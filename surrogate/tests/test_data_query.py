"""Query RWGs of the AB-UPT style decoder (data.query / data.n_query): q_idx, q_feat, q_coef_*, tok_rwg, tok_coef_*."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from rka_surrogate.data import _CACHE_KEYS, RcsDataset, collate
from rka_surrogate.features import N_FEATURES

BASE = dict(token_budget=120, n_exc_per_item=8, max_coef_exc=2, fine_features=True)


def _h5_coef(ds, it):
    """Full stored coefficient rows (Kc, N) of the current-labelled excitations of an item, read directly from h5."""
    des = ds.designs[it["design"]]
    kc = it["coef_mask"].shape[0]
    with h5py.File(des["path"], "r") as f:
        g = f["designs"][des["id"]]
        slots = [int(np.flatnonzero(des["coef_idx"] == e)[0]) for e in it["exc_id"][:kc]]
        re = np.stack([np.asarray(g["coeff_re"][it["freq_idx"], s], np.float32) for s in slots])
        im = np.stack([np.asarray(g["coeff_im"][it["freq_idx"], s], np.float32) for s in slots])
    return re, im


def test_query_item_keys_and_labels(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=100), splits=["train"], seed=3)
    ref = RcsDataset(tiny_shard, dict(BASE, query=False), splits=["train"], seed=3)
    it, it0 = ds[0], ref[0]
    N, T = it["rwg_tri_plus"].shape[0], it["tok_feat"].shape[0]
    assert N == 480 and T == 120
    for k in ("coef_re", "coef_im", "rwg_feat"):
        assert k not in it
    q = it["q_idx"]
    assert q.shape == (100,) and q.dtype == np.int64 and np.unique(q).size == 100 and q.min() >= 0 and q.max() < N
    assert it["q_feat"].shape == (100, N_FEATURES) and it["q_feat"].dtype == np.float32
    np.testing.assert_array_equal(it["q_feat"], ref.cache(it["design"]).rwg_feat[q])
    assert it["tok_rwg"].shape == (T,) and it["tok_rwg"].dtype == np.int64 and it["tok_rwg"].max() < N
    np.testing.assert_array_equal(it["tok_feat"], ref.cache(it["design"]).rwg_feat[it["tok_rwg"]])
    kc = it["coef_mask"].shape[0]
    assert kc == 2 and it["coef_mask"].all()
    for k, w in (("q_coef_re", 100), ("q_coef_im", 100), ("tok_coef_re", T), ("tok_coef_im", T)):
        assert it[k].shape == (kc, w) and it[k].dtype == np.float32, k
    # same seed, same excitation draw: the query=False dataset reads the same full rows
    np.testing.assert_array_equal(it["exc_id"], it0["exc_id"])
    np.testing.assert_array_equal(it["q_coef_re"], it0["coef_re"][:, q])
    np.testing.assert_array_equal(it["q_coef_im"], it0["coef_im"][:, q])
    np.testing.assert_array_equal(it["tok_coef_re"], it0["coef_re"][:, it["tok_rwg"]])
    np.testing.assert_array_equal(it["tok_coef_im"], it0["coef_im"][:, it["tok_rwg"]])
    re, im = _h5_coef(ds, it)
    np.testing.assert_array_equal(it["q_coef_re"], re[:, q])
    np.testing.assert_array_equal(it["tok_coef_im"], im[:, it["tok_rwg"]])
    assert np.abs(it["q_coef_re"]).max() > 0
    # resampled every call
    assert not np.array_equal(ds[0]["q_idx"], q)


def test_query_all_rwgs_when_n_query_large(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=10_000), splits=["train"])
    it = ds[1]
    np.testing.assert_array_equal(np.sort(it["q_idx"]), np.arange(480))
    assert it["q_coef_re"].shape == (2, 480)


def test_query_needs_rwg_features(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=50, fine_features=False), splits=["train"])
    with pytest.raises(ValueError, match="fine_features"):
        ds[0]


def test_no_query_unchanged(tiny_shard):
    for cfg in (dict(BASE, query=False), dict(BASE, query=True, n_query=0)):    # n_query=0: coefficient-validation set
        it = RcsDataset(tiny_shard, cfg, splits=["train"])[0]
        assert it["coef_re"].shape == (2, 480) and it["rwg_feat"].shape == (480, N_FEATURES)
        assert it["tok_rwg"].shape == (120,) and it["tok_rwg"].dtype == np.int64
        assert not any(k.startswith("q_") or k.startswith("tok_coef") for k in it)
    # eval mode never ships queries, keeps rwg_feat
    it = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=100), splits=["train"], mode="eval")[0]
    assert "q_idx" not in it and "rwg_feat" in it and "tok_rwg" in it
    b = collate([it])
    assert b["tok_rwg"].shape == (1, 120) and "q_idx" not in b


def test_query_collate_pads(tiny_shard):
    a = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=100, token_budget=120), splits=["train"])[0]
    b = RcsDataset(tiny_shard, dict(BASE, query=True, n_query=60, token_budget=80), splits=["train"])[0]
    # make the second item look like a smaller design (fewer RWGs / tokens / current-labelled excitations)
    b = dict(b, coef_mask=b["coef_mask"][:1], q_coef_re=b["q_coef_re"][:1], q_coef_im=b["q_coef_im"][:1],
             tok_coef_re=b["tok_coef_re"][:1], tok_coef_im=b["tok_coef_im"][:1])
    bt = collate([a, b])
    assert bt["tok_rwg"].shape == (2, 120) and bt["tok_rwg"].dtype.is_floating_point is False
    assert (bt["tok_rwg"][1, 80:] == 0).all() and bt["tok_mask"][1, :80].all() and not bt["tok_mask"][1, 80:].any()
    np.testing.assert_array_equal(bt["tok_rwg"][1, :80].numpy(), b["tok_rwg"])
    assert bt["q_idx"].shape == (2, 100) and str(bt["q_idx"].dtype) == "torch.int64"
    assert bt["q_mask"][0].all() and bt["q_mask"][1, :60].all() and not bt["q_mask"][1, 60:].any()
    assert (bt["q_idx"][1, 60:] == 0).all()
    assert bt["q_feat"].shape == (2, 100, N_FEATURES) and (bt["q_feat"][1, 60:] == 0).all()
    np.testing.assert_array_equal(bt["q_feat"][1, :60].numpy(), b["q_feat"])
    for k, w in (("q_coef_re", 100), ("q_coef_im", 100), ("tok_coef_re", 120), ("tok_coef_im", 120)):
        assert bt[k].shape == (2, 2, w) and str(bt[k].dtype) == "torch.float32", k
    np.testing.assert_array_equal(bt["q_coef_re"][1, 0, :60].numpy(), b["q_coef_re"][0])
    assert (bt["q_coef_re"][1, 1] == 0).all() and (bt["q_coef_re"][1, 0, 60:] == 0).all()
    assert (bt["tok_coef_im"][1, 0, 80:] == 0).all()
    assert bt["coef_mask"].tolist() == [[True, True], [True, False]]
    assert "coef_re" not in bt and "rwg_feat" not in bt


def test_old_cache_without_tok_ids_is_rebuilt(tiny_shard, tmp_path):
    cfg = dict(BASE, cache_dir=str(tmp_path), prepare_workers=0)
    ds = RcsDataset(tiny_shard, cfg, splits=["train"])
    files = sorted(tmp_path.glob("*.npz"))
    assert len(files) == len(ds.designs)
    tok = {d: ds.cache(d).tok_ids.copy() for d in range(len(ds.designs))}
    for p in files:                                     # rewrite as the previous format (no tok_ids)
        with np.load(p) as z:
            old = {k: z[k] for k in z.files if k != "tok_ids"}
        np.savez(p, **old)
    for nw in (0, 3):                                   # serial cache() path and the parallel preload path
        ds2 = RcsDataset(tiny_shard, dict(cfg, prepare_workers=nw, preload=False), splits=["train"])
        logs = []
        ds2.preload(log=logs.append)
        assert any("processes" in m for m in logs) == (nw > 1)      # the pool rebuilds the stale files
        for d in range(len(ds2.designs)):
            np.testing.assert_array_equal(ds2.cache(d).tok_ids, tok[d])
        for p in files:
            with np.load(p) as z:
                assert "tok_ids" in z.files and set(_CACHE_KEYS) <= set(z.files)
        if nw == 0:
            for p in files:
                with np.load(p) as z:
                    old = {k: z[k] for k in z.files if k != "tok_ids"}
                np.savez(p, **old)


@pytest.mark.parametrize("query", [False, True])
def test_bad_coefficient_rows_are_masked(tiny_shard, tmp_path, query):
    """An unfinished / failed solve can leave NaN or all-zero current rows in a shard: they must not be labels
    (coef_mask False, zeroed) and the coef loss must stay finite."""
    import shutil
    import torch
    from rka_surrogate.losses import compute_loss
    shard = tmp_path / "bad.h5"
    shutil.copy(tiny_shard, shard)
    with h5py.File(shard, "r+") as f:
        for g in f["designs"].values():
            g["coeff_re"][:, 0] = np.nan          # slot 0: NaN (every frequency)
            g["coeff_re"][:, 1] = 0.0             # slot 1: all zero
            g["coeff_im"][:, 1] = 0.0
    ds = RcsDataset(shard, dict(BASE, max_coef_exc=100, query=query, n_query=100), splits=["train"], seed=0)
    seen_bad = seen_good = 0
    for i in range(len(ds)):
        it = ds[i]
        des = ds.designs[it["design"]]
        kc = it["coef_mask"].shape[0]
        slots = np.array([int(np.flatnonzero(des["coef_idx"] == e)[0]) for e in it["exc_id"][:kc]])
        np.testing.assert_array_equal(it["coef_mask"], slots >= 2)
        lab = [it[k] for k in (("q_coef_re", "q_coef_im") if query else ("coef_re", "coef_im"))]
        assert all(np.isfinite(x).all() for x in lab)
        assert all((x[~it["coef_mask"]] == 0).all() for x in lab)
        seen_bad += int((~it["coef_mask"]).sum())
        seen_good += int(it["coef_mask"].sum())
    assert seen_bad > 0 and seen_good > 0
    b = {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v) for k, v in collate([ds[0], ds[1]]).items()}
    shape = b["q_coef_re"].shape if query else b["coef_re"].shape
    pred = torch.complex(torch.randn(shape), torch.randn(shape)) * 1e-3
    B, E = b["exc_theta"].shape
    out = {"sigma_norm": torch.rand(b["sigma"].shape), "sigma": torch.rand(b["sigma"].shape),
           "F": torch.complex(b["F_re"], b["F_im"]),
           ("coeff_q" if query else "coeff"): pred}
    loss = compute_loss(out, b, {"sigma": 0.0, "F": 0.0, "sector": 0.0, "coef": 1.0})
    assert torch.isfinite(loss["coef"]) and torch.isfinite(loss["total"])
