"""AB-UPT batches (data.abupt): uniform anchors / queries, geometry points, supernodes and their radius graph, labels at
the anchors / queries, deterministic eval draws and the full-row coefficient-validation set."""
from __future__ import annotations

import shutil

import h5py
import numpy as np
import pytest
import torch

from rka_surrogate.data import (DEFAULT_DATA, RcsDataset, abupt_eval_rngs, abupt_sample, collate, radius_neighbours,
                                supernode_radius)
from rka_surrogate.features import FEATURE_NAMES, N_FEATURES

BASE = dict(token_budget=120, n_exc_per_item=8, max_coef_exc=2, fine_features=True, abupt=True, n_query=0,
            n_anchor=100, geo_points=300, geo_supernodes=50, geo_max_degree=8)
SAMPLE_KEYS = ("a_idx", "geo_idx", "sn_idx", "sn_nbr", "sn_nbr_mask")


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


def _check_graph(pos, sn, nbr, mask, r, K):
    """Radius graph rows: self first, within r, nearest first, and the K nearest of the points within r."""
    d_all = np.linalg.norm(pos[:, None, :] - pos[None, sn, :], axis=-1).T          # (S, G)
    for s in range(sn.size):
        m = mask[s]
        assert m[0] and nbr[s, 0] == sn[s]                                          # self included, first
        assert np.all(m[:m.sum()]) and not m[m.sum():].any()                       # valid entries are a prefix
        ids = nbr[s, m]
        assert np.unique(ids).size == ids.size
        d = d_all[s, ids]
        assert np.all(d <= r * (1 + 1e-6))
        assert np.all(np.diff(d) >= -1e-7)                                          # nearest first
        inside = np.flatnonzero(d_all[s] <= r * (1 - 1e-6))
        if inside.size <= K:
            assert set(inside) <= set(ids.tolist())                                 # complete below the degree cap
        else:
            assert ids.size == K and d.max() <= np.sort(d_all[s, inside])[K - 1] + 1e-7
        assert (nbr[s, ~m] == 0).all()


def test_default_keys():
    for k, v in dict(abupt=False, n_anchor=16384, geo_points=65536, geo_supernodes=16384, geo_radius="auto",
                     geo_max_degree=32, eval_seed=0).items():
        assert DEFAULT_DATA[k] == v, k


def test_abupt_train_item_shapes_and_labels(tiny_shard):
    ds = RcsDataset(tiny_shard, BASE, splits=["train"], seed=3)
    it = ds[0]
    N = it["rwg_tri_plus"].shape[0]
    assert N == 480
    a = it["a_idx"]
    assert a.shape == (100,) and a.dtype == np.int64 and np.unique(a).size == 100 and 0 <= a.min() and a.max() < N
    assert np.all(np.diff(a) > 0)
    g, sn = it["geo_idx"], it["sn_idx"]
    assert g.shape == (300,) and g.dtype == np.int64 and np.unique(g).size == 300 and g.max() < N
    assert sn.shape == (50,) and sn.dtype == np.int64 and np.unique(sn).size == 50 and sn.max() < 300
    assert it["sn_nbr"].shape == (50, 8) and it["sn_nbr"].dtype == np.int64 and it["sn_nbr"].max() < 300
    assert it["sn_nbr_mask"].shape == (50, 8) and it["sn_nbr_mask"].dtype == bool and it["sn_nbr_mask"][:, 0].all()
    assert it["rwg_feat"].shape == (N, N_FEATURES)
    for k in ("coef_re", "coef_im", "q_idx", "q_feat", "q_coef_re", "tok_coef_re"):
        assert k not in it, k
    kc = it["coef_mask"].shape[0]
    assert kc == 2 and it["coef_mask"].all()
    for k in ("a_coef_re", "a_coef_im"):
        assert it[k].shape == (kc, 100) and it[k].dtype == np.float32
    re, im = _h5_coef(ds, it)
    np.testing.assert_array_equal(it["a_coef_re"], re[:, a])
    np.testing.assert_array_equal(it["a_coef_im"], im[:, a])
    assert np.abs(it["a_coef_re"]).max() > 0
    # same draws as the non-abupt dataset's full rows (same seed -> same excitations; anchors drawn after them)
    ref = RcsDataset(tiny_shard, dict(BASE, abupt=False), splits=["train"], seed=3)[0]
    np.testing.assert_array_equal(it["exc_id"], ref["exc_id"])
    np.testing.assert_array_equal(it["a_coef_re"], ref["coef_re"][:, a])
    _check_graph(it["rwg_feat"][g, :3].astype(np.float64), sn, it["sn_nbr"], it["sn_nbr_mask"],
                 supernode_radius(it["rwg_feat"], 300), 8)


def test_anchors_resampled_in_train(tiny_shard):
    ds = RcsDataset(tiny_shard, BASE, splits=["train"], seed=0)
    draws = [ds[0] for _ in range(4)]
    for k in ("a_idx", "geo_idx", "sn_idx"):
        assert len({d[k].tobytes() for d in draws}) == 4, k
    # uniform: over many draws every RWG is an anchor about A / N of the time
    cnt = np.zeros(480)
    for _ in range(200):
        cnt[ds[1]["a_idx"]] += 1
    assert abs(cnt.mean() - 200 * 100 / 480) < 1e-9 and cnt.min() > 10 and cnt.max() < 80


def test_eval_deterministic_and_stable_across_instances(tiny_shard):
    a = RcsDataset(tiny_shard, BASE, splits=["train"], mode="eval", seed=1)
    b = RcsDataset(tiny_shard, BASE, splits=["train"], mode="eval", seed=7)
    for i in range(len(a)):
        x, y, z = a[i], a[i], b[i]
        for k in SAMPLE_KEYS:
            np.testing.assert_array_equal(x[k], y[k])
            np.testing.assert_array_equal(x[k], z[k])
        assert "q_idx" not in x and "a_coef_re" not in x and "coef_re" not in x and "rwg_feat" in x
    # other (design, frequency) and other eval_seed -> other draws; anchors and geometry are separate streams
    assert not np.array_equal(a[0]["a_idx"], a[1]["a_idx"])
    c = RcsDataset(tiny_shard, dict(BASE, eval_seed=5), splits=["train"], mode="eval")
    assert not np.array_equal(a[0]["a_idx"], c[0]["a_idx"])
    ra, rg = abupt_eval_rngs(0, a.designs[a.items[0][0]]["id"], a.items[0][1])
    s = abupt_sample(a.cache(a.items[0][0]).rwg_feat, ra, rg, n_anchor=100, geo_points=300, geo_supernodes=50,
                     geo_max_degree=8)
    for k in SAMPLE_KEYS:
        np.testing.assert_array_equal(s[k], a[0][k])


def test_queries_disjoint_and_labelled(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(BASE, n_query=150), splits=["train"], seed=2)
    it = ds[2]
    a, q = it["a_idx"], it["q_idx"]
    assert q.shape == (150,) and q.dtype == np.int64 and np.unique(q).size == 150 and np.all(np.diff(q) > 0)
    assert np.intersect1d(a, q).size == 0
    assert "q_feat" not in it and "tok_coef_re" not in it
    re, im = _h5_coef(ds, it)
    for k, src, ix in (("q_coef_re", re, q), ("q_coef_im", im, q), ("a_coef_re", re, a), ("a_coef_im", im, a)):
        assert it[k].shape == (2, ix.size) and it[k].dtype == np.float32
        np.testing.assert_array_equal(it[k], src[:, ix])
    # Q = min(n_query, N - A); no queries if every RWG is an anchor; never in eval mode
    it = RcsDataset(tiny_shard, dict(BASE, n_query=10_000), splits=["train"])[0]
    np.testing.assert_array_equal(np.sort(np.concatenate([it["a_idx"], it["q_idx"]])), np.arange(480))
    it = RcsDataset(tiny_shard, dict(BASE, n_query=100, n_anchor=10_000), splits=["train"])[0]
    assert it["a_idx"].size == 480 and "q_idx" not in it and "q_coef_re" not in it
    assert "q_idx" not in RcsDataset(tiny_shard, dict(BASE, n_query=100), splits=["train"], mode="eval")[0]


def test_coef_val_deterministic_full_rows(tiny_shard):
    kw = dict(splits=["train"], mode="train", with_coefficients=True, deterministic=True)
    a = RcsDataset(tiny_shard, dict(BASE, n_query=100), seed=0, **kw)
    b = RcsDataset(tiny_shard, dict(BASE, n_query=100), seed=9, **kw)
    ev = RcsDataset(tiny_shard, BASE, splits=["train"], mode="eval")
    for i in range(len(a)):
        x, y = a[i], b[i]
        for k in SAMPLE_KEYS:
            np.testing.assert_array_equal(x[k], y[k])
            np.testing.assert_array_equal(x[k], a[i][k])
            np.testing.assert_array_equal(x[k], ev[i][k])           # the same anchors as the val loader
        assert not any(k.startswith("a_coef") or k.startswith("q_") for k in x)
        kc = x["coef_mask"].shape[0]
        assert x["coef_re"].shape == (kc, 480) and x["coef_im"].shape == (kc, 480) and x["rwg_feat"].shape[0] == 480
        re, im = _h5_coef(a, x)
        np.testing.assert_array_equal(x["coef_re"], re)
        np.testing.assert_array_equal(x["coef_im"], im)
    bt = collate([a[0], a[1]])
    assert bt["coef_re"].shape == (2, 2, 480) and bt["coef_mask"].all() and "a_coef_re" not in bt
    assert bt["a_idx"].shape == (2, 100) and bt["a_mask"].all()


def test_collate_pads_different_sizes(tiny_shard):
    x = RcsDataset(tiny_shard, dict(BASE, n_query=120), splits=["train"], seed=0)[0]
    y = RcsDataset(tiny_shard, dict(BASE, n_query=40, n_anchor=60, geo_points=200, geo_supernodes=30, geo_max_degree=6),
                   splits=["train"], seed=1)[3]
    # make y look like a smaller design: N' = 400 RWGs (indices >= N' dropped), one current-labelled excitation
    n2 = 400
    y = dict(y)
    for k in [k for k in y if k.startswith("rwg_")] + ["interp_idx", "interp_w"]:
        y[k] = y[k][:n2]
    keep_a, keep_q = y["a_idx"] < n2, y["q_idx"] < n2
    y.update(a_idx=y["a_idx"][keep_a], q_idx=y["q_idx"][keep_q], coef_mask=y["coef_mask"][:1],
             a_coef_re=y["a_coef_re"][:1, keep_a], a_coef_im=y["a_coef_im"][:1, keep_a],
             q_coef_re=y["q_coef_re"][:1, keep_q], q_coef_im=y["q_coef_im"][:1, keep_q])
    A2, Q2 = y["a_idx"].size, y["q_idx"].size
    bt = collate([x, y])
    assert bt["rwg_feat"].shape == (2, 480, N_FEATURES) and bt["rwg_mask"][1, :n2].all() and not bt["rwg_mask"][1, n2:].any()
    assert (bt["rwg_feat"][1, n2:] == 0).all()
    for key, mkey, w, wy in (("a_idx", "a_mask", 100, A2), ("q_idx", "q_mask", 120, Q2), ("geo_idx", "geo_mask", 300, 200),
                             ("sn_idx", "sn_mask", 50, 30)):
        assert bt[key].shape == (2, w) and bt[key].dtype == torch.int64 and bt[mkey].dtype == torch.bool, key
        assert bt[mkey][0].all() and bt[mkey][1, :wy].all() and not bt[mkey][1, wy:].any(), key
        np.testing.assert_array_equal(bt[key][1, :wy].numpy(), y[key])
        assert (bt[key][1, wy:] == 0).all()
        np.testing.assert_array_equal(bt[key][0].numpy(), x[key])
    assert bt["sn_nbr"].shape == (2, 50, 8) and bt["sn_nbr_mask"].shape == (2, 50, 8)
    np.testing.assert_array_equal(bt["sn_nbr"][1, :30, :6].numpy(), y["sn_nbr"])
    np.testing.assert_array_equal(bt["sn_nbr_mask"][1, :30, :6].numpy(), y["sn_nbr_mask"])
    assert not bt["sn_nbr_mask"][1, 30:].any() and not bt["sn_nbr_mask"][1, :, 6:].any()
    for k, w in (("a_coef_re", 100), ("a_coef_im", 100), ("q_coef_re", 120), ("q_coef_im", 120)):
        assert bt[k].shape == (2, 2, w) and bt[k].dtype == torch.float32, k
    np.testing.assert_array_equal(bt["a_coef_re"][1, 0, :A2].numpy(), y["a_coef_re"][0])
    assert (bt["a_coef_re"][1, 1] == 0).all() and (bt["q_coef_im"][1, 0, Q2:] == 0).all()
    assert bt["coef_mask"].tolist() == [[True, True], [True, False]]
    assert "coef_re" not in bt and "q_feat" not in bt


def test_radius_and_graph_helpers():
    rng = np.random.default_rng(0)
    feat = np.zeros((1000, N_FEATURES), np.float32)
    assert FEATURE_NAMES[-1] == "sqrtSupport"
    feat[:, -1] = 0.01                                          # 1000 RWGs of normalised support area 1e-4 -> A = 0.1
    assert supernode_radius(feat, 1000) == pytest.approx(2.5 * np.sqrt(0.1 / 1000))
    assert supernode_radius(feat, 250, "auto") == pytest.approx(2.5 * np.sqrt(0.1 / 250))
    assert supernode_radius(feat, 250, 0.3) == 0.3
    with pytest.raises(ValueError):
        supernode_radius(feat, 250, 0.0)
    pos = rng.uniform(-1, 1, (2000, 3))
    sn = np.sort(rng.choice(2000, 200, replace=False))
    for r, K in ((0.2, 32), (0.35, 16), (1e-6, 4)):
        nbr, m = radius_neighbours(pos, sn, r, K)
        assert nbr.shape == (200, K) and nbr.dtype == np.int64 and m.dtype == bool
        _check_graph(pos, sn, nbr, m, r, K)
    assert radius_neighbours(pos, sn, 1e-6, 4)[1][:, 1:].sum() == 0         # isolated: self only
    # duplicate positions (ties at distance 0): the centre itself is still column 0
    dup = np.repeat(rng.uniform(-1, 1, (50, 3)), 6, axis=0)
    c = np.arange(0, 300, 7)
    nbr, m = radius_neighbours(dup, c, 0.01, 4)
    assert (nbr[:, 0] == c).all() and m.all()
    nbr, m = radius_neighbours(dup, c, 0.01, 1)
    assert (nbr[:, 0] == c).all() and m.all()


def test_abupt_needs_rwg_features(tiny_shard):
    ds = RcsDataset(tiny_shard, dict(BASE, fine_features=False), splits=["train"])
    with pytest.raises(ValueError, match="fine_features"):
        ds[0]


def test_bad_coefficient_rows_masked(tiny_shard, tmp_path):
    shard = tmp_path / "bad.h5"
    shutil.copy(tiny_shard, shard)
    with h5py.File(shard, "r+") as f:
        for g in f["designs"].values():
            g["coeff_re"][:, 0] = np.nan          # slot 0: NaN; slot 1: all zero
            g["coeff_re"][:, 1] = 0.0
            g["coeff_im"][:, 1] = 0.0
    cfg = dict(BASE, max_coef_exc=100, n_query=100)
    ds = RcsDataset(shard, cfg, splits=["train"], seed=0)
    cv = RcsDataset(shard, cfg, splits=["train"], seed=0, deterministic=True)
    for i in range(len(ds)):
        for it, keys in ((ds[i], ("a_coef_re", "a_coef_im", "q_coef_re", "q_coef_im")), (cv[i], ("coef_re", "coef_im"))):
            des = ds.designs[it["design"]]
            kc = it["coef_mask"].shape[0]
            slots = np.array([int(np.flatnonzero(des["coef_idx"] == e)[0]) for e in it["exc_id"][:kc]])
            np.testing.assert_array_equal(it["coef_mask"], slots >= 2)
            for k in keys:
                assert np.isfinite(it[k]).all() and (it[k][~it["coef_mask"]] == 0).all(), k
    # collate keeps the item's row mask (also on the full-row path)
    for d in (ds, cv):
        its = [d[0], d[1]]
        bt = collate(its)
        for j, it in enumerate(its):
            kc = it["coef_mask"].shape[0]
            np.testing.assert_array_equal(bt["coef_mask"][j, :kc].numpy(), it["coef_mask"])
            assert not bt["coef_mask"][j, kc:].any()


def test_workers_draw_different_anchors(tiny_shard):
    """Every DataLoader worker starts with a copy of the dataset rng; abupt reseeds it per worker."""
    ds = RcsDataset(tiny_shard, BASE, splits=["train"], seed=0)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, sampler=[0, 0, 0, 0], num_workers=2, collate_fn=collate)
    a = [b["a_idx"][0].numpy().tobytes() for b in dl]
    assert len(set(a)) == 4
    torch.manual_seed(0)
    a1 = [b["a_idx"][0].numpy().tobytes() for b in dl]
    torch.manual_seed(0)
    a2 = [b["a_idx"][0].numpy().tobytes() for b in dl]
    assert a1 == a2                                             # reproducible under a seeded main process


def test_non_abupt_items_unchanged(tiny_shard):
    for cfg in (dict(BASE, abupt=False), dict(BASE, abupt=False, query=True, n_query=100)):
        it = RcsDataset(tiny_shard, cfg, splits=["train"])[0]
        assert not any(k in it for k in SAMPLE_KEYS) and not any(k.startswith("a_coef") for k in it)
        bt = collate([it])
        assert not any(k in bt for k in ("a_idx", "a_mask", "geo_idx", "sn_nbr"))


def test_currents_solved_at_other_frequencies_are_not_drawn(tiny_shard, tmp_path):
    """Random angles per frequency: coeff_exc_index is the union, only the excitations solved at the item's frequency
    are current labels."""
    src = tiny_shard if isinstance(tiny_shard, str) else tiny_shard[0] if isinstance(tiny_shard, (list, tuple)) else str(tiny_shard)
    p = tmp_path / "per_freq.h5"
    shutil.copy(src, p)
    want = {}
    with h5py.File(p, "r+") as f:
        E = f.attrs["phi_deg"].size * len(f.attrs["polarizations"])
        for did, g in f["designs"].items():
            idx = np.asarray(g["coeff_exc_index"])
            nf = g["coeff_re"].shape[0]
            nit = np.full((nf, E), -1, np.int32)
            for i in range(nf):
                k = i % idx.size
                nit[i, idx[k]] = 5
                want[did, i] = int(idx[k])
                for j in set(range(idx.size)) - {k}:
                    g["coeff_re"][i, j] = np.nan
            if "n_iterations" in g:
                del g["n_iterations"]
            g.create_dataset("n_iterations", data=nit)
    ds = RcsDataset(str(p), dict(BASE, max_coef_exc=4), splits=["train"], mode="train", seed=0)
    for it in (ds[i] for i in range(len(ds))):
        assert it["coef_mask"].tolist() == [True]
        assert it["exc_id"][0] == want[ds.designs[it["design"]]["id"], it["freq_idx"]]


def test_cache_memory_budget(tiny_shard, tmp_path):
    """More designs than the budget: the least recently used one is dropped, the items stay the same."""
    kw = dict(splits=["train"], mode="train", deterministic=True, seed=0)
    full = RcsDataset(tiny_shard, BASE, **kw)
    small = RcsDataset(tiny_shard, dict(BASE, max_cache_gb=1e-9, cache_dir=str(tmp_path / "c")), **kw)
    assert len(full.designs) > 1 and len(full._caches) == len(full.designs)
    for i in range(len(full)):
        a, b = full[i], small[i]
        assert len(small._caches) == 1
        for k, v in a.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(v, b[k])


# ---------------------------------------------------------------------------------- compact training items, eval subset
def test_compact_item_gives_the_same_loss_and_gradient(tiny_shard):
    from rka_surrogate.inference import build_model
    from rka_surrogate.losses import compute_loss
    from rka_surrogate.rwg import RWG_KEYS
    cfg = dict(BASE, n_anchor=60, n_query=40, geo_points=90, geo_supernodes=30)
    full, small = (RcsDataset(tiny_shard, dict(cfg, compact=c), splits=["train"], seed=5)[0] for c in (False, True))
    n = small["rwg_tri_plus"].shape[0]
    assert n < full["rwg_tri_plus"].shape[0] and "tok_rwg" not in small and small["tris"].shape[0] < full["tris"].shape[0]
    ids = np.unique(np.concatenate([full["a_idx"], full["q_idx"], full["geo_idx"]]))
    assert n == ids.size
    np.testing.assert_array_equal(small["rwg_feat"], full["rwg_feat"][ids])
    for k in ("a_idx", "q_idx", "geo_idx"):
        np.testing.assert_array_equal(ids[small[k]], full[k])
    for k in RWG_KEYS:                                                # same points behind the new numbers
        a, b = small[f"rwg_{k}"], full[f"rwg_{k}"][ids]
        if k.startswith("tri_"):
            np.testing.assert_array_equal(small["verts"][small["tris"][a]], full["verts"][full["tris"][b]])
        else:
            np.testing.assert_array_equal(small["verts"][a], full["verts"][b])
    torch.manual_seed(0)
    m = build_model(dict(arch="abupt", dim=24, n_heads=2, n_blocks=2, geo_blocks=1, grad_checkpoint=False)).train()
    res = []
    for it in (full, small):
        b = collate([it])
        m.zero_grad()
        loss = compute_loss(m(b, mode="train"), b, {})["total"]
        loss.backward()
        res.append((loss.item(), torch.cat([p.grad.ravel() for p in m.parameters() if p.grad is not None])))
    assert res[0][0] == pytest.approx(res[1][0], rel=1e-6)
    torch.testing.assert_close(res[0][1], res[1][1], rtol=1e-4, atol=1e-7)


def test_compact_only_without_far_field_steps():
    from rka_surrogate.config import resolve_derived
    cfg = lambda **t: resolve_derived(dict(model=dict(arch="abupt"), data={}, train=t))["data"]["compact"]   # noqa: E731
    assert cfg() and cfg(ff_every=0) and not cfg(ff_every=5)


def test_eval_labelled_only(tiny_shard, tmp_path):
    p = str(tmp_path / "s.h5")
    shutil.copy(tiny_shard, p)
    with h5py.File(p, "r+") as f:
        for i, g in enumerate(f["designs"].values()):
            m = np.zeros((f.attrs["frequencies_hz"].size, f.attrs["theta_deg"].size * f.attrs["polarizations"].size), np.uint8)
            m[:, 1:4 + i % 2] = 1                                     # 3 or 4 labels
            g["label_mask"] = m
    split = ["train"]
    al = RcsDataset(p, BASE, splits=split, mode="eval", with_coefficients=False)
    ds = RcsDataset(p, dict(BASE, eval_labelled_only=True), splits=split, mode="eval", with_coefficients=False)
    assert len(ds) > 1
    for i in range(len(ds)):
        a, b = al[i], ds[i]
        assert b["exc_id"].size == max(int(x["mask"].sum(1).max()) for x in ds.designs)
        assert set(b["exc_id"][b["exc_mask"]]) == set(np.flatnonzero(a["exc_mask"]))
        np.testing.assert_array_equal(b["sigma"], a["sigma"][b["exc_id"]])
        np.testing.assert_array_equal(b["exc_phi"], a["exc_phi"][b["exc_id"]])
        np.testing.assert_array_equal(b["a_idx"], a["a_idx"])
