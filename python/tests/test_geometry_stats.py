import time

import numpy as np
import pytest

from rka_py.geometry import edge_length_for, estimate, mesh_stats
from rka_py.geometry.shapes import icosphere
from rka_py.geometry.topology import check_orientation, orient_consistent

C0 = 299792458.0


def tetra():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return v, t


def test_stats_tetrahedron():
    v, t = tetra()
    s = mesh_stats(v, t)
    assert s["n_vertices"] == 4 and s["n_triangles"] == 4 and s["n_edges"] == 6
    assert s["closed"] and s["n_boundary_edges"] == 0 and s["non_manifold_edges"] == 0
    assert s["min_edge_m"] == pytest.approx(1.0) and s["max_edge_m"] == pytest.approx(np.sqrt(2))
    assert s["mean_edge_m"] == pytest.approx((3 + 3 * np.sqrt(2)) / 6)
    assert s["bbox_min"] == [0.0, 0.0, 0.0] and s["bbox_max"] == [1.0, 1.0, 1.0]
    assert check_orientation(v, t)["outward"] is True


def test_stats_open_and_non_manifold():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    s = mesh_stats(v, np.array([[0, 1, 2], [1, 3, 2]]))
    assert s["n_edges"] == 1 and s["n_boundary_edges"] == 4 and not s["closed"]
    # three triangles sharing edge 0-1
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.0]])
    s = mesh_stats(v, np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]))
    assert s["non_manifold_edges"] == 1 and not s["closed"] and s["n_edges"] == 0
    s = mesh_stats(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    assert s["n_triangles"] == 0 and not s["closed"]


def test_orient_consistent_on_flipped_tetra():
    v, t = tetra()
    bad = t.copy()
    bad[1] = bad[1][[0, 2, 1]]
    assert not check_orientation(v, bad)["consistent"]
    assert check_orientation(v, orient_consistent(bad))["consistent"]


def test_stats_million_triangles_fast():
    v, t = icosphere(1.0, 224)  # 20 * 224^2 = 1,003,520 triangles
    assert t.shape[0] > 1_000_000
    t0 = time.perf_counter()
    s = mesh_stats(v, t)
    dt = time.perf_counter() - t0
    assert dt < 5.0, f"mesh_stats took {dt:.2f} s"
    assert s["closed"] and s["n_edges"] == 3 * t.shape[0] // 2
    assert v.shape[0] - s["n_edges"] + t.shape[0] == 2


def test_edge_length_for():
    assert edge_length_for(3e8) == pytest.approx(C0 / 3e8 / 10)
    assert edge_length_for(1e9, 20) == pytest.approx(C0 / 1e9 / 20)
    with pytest.raises(ValueError):
        edge_length_for(0.0)


def test_estimate_small_and_large():
    v, t = icosphere(1.0, 10)  # N = 1.5 * 2000 = 3000
    s = mesh_stats(v, t)
    f = C0 / (s["max_edge_m"] * 10)  # lambda = 10 * max edge
    e = estimate(v, t, f)
    assert e["n_unknowns"] == 3000 and e["recommended_method"] == "mom"
    assert e["wavelength_m"] == pytest.approx(C0 / f)
    assert e["max_edge_wavelengths"] == pytest.approx(0.1)
    assert e["mesh_ok"] and e["warnings"] == []
    assert e["estimated_memory_bytes"] >= 16 * 3000**2
    f2 = C0 / (s["max_edge_m"] * 4)  # lambda/4 edges: too coarse
    e2 = estimate(v, t, f2)
    assert not e2["mesh_ok"] and any("kaba" in w for w in e2["warnings"])
    # MLFMA regime
    v, t = icosphere(1.0, 100)  # 200k triangles, N = 300k
    e3 = estimate(v, t, 3e8)
    assert e3["n_unknowns"] == 300_000 and e3["recommended_method"] == "mlfma"
    assert 2000 * 300_000 <= e3["estimated_memory_bytes"] <= 4000 * 300_000 + 200 * 1024**2
    # open surface warning
    vo = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    eo = estimate(vo, np.array([[0, 1, 2], [1, 3, 2]]), 1e6)
    assert any("kapalı değil" in w for w in eo["warnings"])
