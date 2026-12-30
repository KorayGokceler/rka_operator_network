from __future__ import annotations

import numpy as np

from rka_surrogate.features import rwg_adjacency, rwg_features, knn_graph
from rka_surrogate.interp import build_interpolation, select_tokens
from rka_surrogate.rwg import build_rwg_topology
from rka_surrogate.tools.meshgen import icosphere, plate


def test_token_selection_and_interpolation_operator():
    v, t = icosphere(1.0, 3)
    rwg = build_rwg_topology(t)
    feat, g = rwg_features(v, t, rwg)
    for method in ("fps", "voxel"):
        ids = select_tokens(g["mid"], g["n_avg"], 200, method)
        assert 150 <= ids.size <= 200 and np.unique(ids).size == ids.size
        idx, w, mass, sp = build_interpolation(g["mid"], g["n_avg"], g["support"], ids, 4)
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
        assert abs(mass.sum() - g["support"].sum()) < 1e-3 * g["support"].sum() and (mass > 0).all()
        # a token reproduces itself exactly
        np.testing.assert_array_equal(idx[ids, 0], np.arange(ids.size))
        np.testing.assert_allclose(w[ids, 0], 1.0)
    # all tokens -> identity
    ids = select_tokens(g["mid"], g["n_avg"], 10 ** 6)
    assert ids.size == g["mid"].shape[0]


def test_features_and_graph():
    v, t = plate(1.0, 1.0, 6, 6)
    rwg = build_rwg_topology(t)
    feat, g = rwg_features(v, t, rwg)
    assert np.allclose(feat[:, 16], 1.0) and not g["sharp"].any() and np.allclose(g["dihedral"], 0)
    ei = rwg_adjacency(rwg, t.shape[0])
    n = rwg["tri_plus"].size
    assert ei.max() < n and (ei[0] != ei[1]).all()
    deg = np.bincount(ei[1], minlength=n)
    assert deg.max() <= 4 and deg.min() >= 2                  # each RWG touches two triangles with <= 2 other RWGs each
    assert knn_graph(np.random.rand(30, 3), 5).shape == (2, 150)
    # a folded sheet (cube corner) has sharp edges and a finite distance field
    vs = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    ts = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    f4, g4 = rwg_features(vs, ts, build_rwg_topology(ts))
    assert g4["sharp"].all()
