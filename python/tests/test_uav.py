"""Parametric UAV: closed mesh, published dimensions, random designs of the full parameter box."""
import numpy as np
import pytest

pytest.importorskip("gmsh")

from rka_py.geometry.uav import UAV_PARAMS, UavSpec, generic_uav, spec_from_params, uav_regions


def _closed(t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    return bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all())


def test_baseline_matches_published_dimensions():
    s = UavSpec()
    v, t = generic_uav(9e-3, s)
    assert _closed(t)
    assert s.wing_area == pytest.approx(0.35, rel=0.03)
    assert np.ptp(v[:, 0]) == pytest.approx(1.15, abs=5e-3)
    p = v[t]
    assert np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0      # outward normals
    assert set(np.unique(uav_regions(p.mean(axis=1), s))) == set(range(6))


def test_baseline_is_inside_the_parameter_box():
    s = UavSpec()
    for p in UAV_PARAMS:
        assert p.lo <= getattr(s, p.name) <= p.hi, p.name


@pytest.mark.parametrize("seed", range(4))
def test_random_designs_are_closed(seed):
    u = np.random.default_rng(seed).random(len(UAV_PARAMS))
    s = spec_from_params({p.name: p.lo + (p.hi - p.lo) * x for p, x in zip(UAV_PARAMS, u)})
    assert not s.problems()
    assert _closed(generic_uav(9e-3, s)[1])


def test_unbuildable_design_is_rejected():
    with pytest.raises(ValueError, match="boom"):
        generic_uav(9e-3, UavSpec(prop_d=0.30))
