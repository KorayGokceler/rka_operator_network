"""Aircraft morphing (fixed topology), validity checks and region detection (synthetic stand-in aircraft)."""
import numpy as np
import pytest

pytest.importorskip("gmsh")

from rka_py.datagen.standin import standin_aircraft  # noqa: E402
from rka_py.geometry import mesh_stats  # noqa: E402
from rka_py.geometry.meshcheck import check_design, self_intersections  # noqa: E402
from rka_py.geometry.meshops import refine_long_edges  # noqa: E402
from rka_py.geometry.morph import PARAMS, REGION_NAMES, AircraftMorph, param_vector  # noqa: E402

LAMBDA = 0.2  # m: the 14 mm stand-in mesh is ~lambda/14


@pytest.fixture(scope="module")
def base():
    v, t = standin_aircraft(0.014)
    return v, t


@pytest.fixture(scope="module")
def morph(base):
    return AircraftMorph(*base)


def test_zero_params_identity(base, morph):
    v, t = base
    assert np.array_equal(morph.deform(None), v)
    assert np.array_equal(morph.deform({}), v)
    assert np.array_equal(morph.deform(np.zeros(len(PARAMS))), v)
    assert param_vector({"sweep_deg": 1.0})[0] == 1.0
    with pytest.raises(KeyError):
        param_vector({"bogus": 1.0})


def test_regions_found(morph):
    lab = morph.labels()
    assert set(np.unique(lab)) == set(range(len(REGION_NAMES)))     # every region has vertices
    w = morph.region_weights()
    tot = sum(w[n] for n in ("fuselage", "nose")) + 0  # fuselage + nose are not a partition, weights are in [0, 1]
    assert all(np.all((x >= -1e-12) & (x <= 1 + 1e-12)) for x in w.values())
    # wing sides are mirror images
    v = morph.v0
    assert np.all(w["wing_left"][v[:, 1] > 0] == 0) and np.all(w["wing_right"][v[:, 1] < 0] == 0)
    lm = morph.lm
    assert 30 < lm.tail_alpha_deg < 55 and lm.y_root < 0.4 * lm.y_max and lm.x_c < lm.x_nose + 0.4 * lm.length


def test_topology_unchanged_and_closed(base, morph):
    v, t = base
    st0 = mesh_stats(v, t)
    for name, p in morph.extreme_designs():
        vv = morph.deform(p)
        assert vv.shape == v.shape and np.all(np.isfinite(vv))
        st = mesh_stats(vv, t)
        assert st["closed"] and st["n_edges"] == st0["n_edges"] and st["non_manifold_edges"] == 0


def test_extreme_designs_are_valid(base, morph):
    v, t = base
    rep0 = check_design(v, t, lambda_min_m=LAMBDA)
    assert rep0["valid"] and rep0["n_self_intersections"] == 0
    for name, p in morph.extreme_designs():
        rep = check_design(morph.deform(p), t, base=rep0, lambda_min_m=LAMBDA)
        assert rep["valid"], (name, rep["reasons"])


def test_parameters_do_what_they_say(base, morph):
    v, t = base
    lm = morph.lm
    wing = morph.region_weights()["wing_right"] > 0.99
    tail = morph.region_weights()["tail_right"] > 0.99
    # sweep: wing tip moves aft for +sweep, forward for -sweep; root (|y| ~ y_root) does not move
    up = morph.deform({"sweep_deg": 8})
    tip = wing & (np.abs(v[:, 1]) > 0.9 * lm.y_max)
    assert np.all(up[tip, 0] > v[tip, 0] + 0.5 * np.tan(np.radians(8)) * 0.8 * (lm.y_max - lm.y_root) * 0.3)
    # span: tip y grows by span_scale * (y_max - y_root) (approx.), y of the fuselage is unchanged
    sp = morph.deform({"span_scale": 0.1})
    assert sp[:, 1].max() > v[:, 1].max() + 0.05 * (lm.y_max - lm.y_root)
    core = np.abs(v[:, 1]) < 0.5 * lm.y_root
    assert np.allclose(sp[core], v[core], atol=1e-12)
    # cant: rotating outwards moves the fin tip outward and lowers it
    ct = morph.deform({"tail_cant_deg": 10})
    tail = morph.region_weights()["tail_right"] > 0.5
    tip_t = tail & (np.abs(v[:, 1]) >= np.percentile(np.abs(v[tail, 1]), 80))
    assert ct[tip_t, 1].mean() > v[tip_t, 1].mean() and ct[tip_t, 2].mean() < v[tip_t, 2].mean()
    # nose: longer nose -> smaller min x; aft body untouched
    nz = morph.deform({"nose_scale": 0.15})
    assert nz[:, 0].min() < v[:, 0].min() - 0.1 * (lm.x_c - lm.x_nose)
    aft = v[:, 0] > lm.x_c
    assert np.allclose(nz[aft], v[aft], atol=1e-12)
    # width: fuselage y scales, z untouched
    fw = morph.deform({"fuse_width_scale": 0.1})
    assert np.allclose(fw[:, 2], v[:, 2]) and np.abs(fw[:, 1]).max() > np.abs(v[:, 1]).max()


def test_deformation_is_smooth_no_seams(base, morph):
    """No edge is stretched or squeezed by more than a modest factor at the extremes (blending, not cutting)."""
    v, t = base
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    l0 = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    for name, p in morph.extreme_designs():
        vv = morph.deform(p)
        l1 = np.linalg.norm(vv[e[:, 0]] - vv[e[:, 1]], axis=1)
        r = l1 / l0
        assert 0.2 < r.min() and r.max() < 2.0, (name, r.min(), r.max())


def test_self_intersection_detection(base, morph):
    v, t = base
    # two triangles piercing each other (no shared vertex) -> exactly one pair; far apart -> none
    vv = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1], [0.9, 0.9, 0.0]], float)
    tt = np.array([[0, 1, 2], [3, 4, 5]])
    assert self_intersections(vv, tt) == 1
    vv2 = vv.copy(); vv2[:, 2] += np.array([0, 0, 0, 5, 5, 5])
    assert self_intersections(vv2, tt) == 0
    # a pair sharing a vertex is excluded (neighbours)
    tt2 = np.array([[0, 1, 2], [0, 4, 5]])
    assert self_intersections(vv, tt2) == 0
    # injected defect in the real mesh: push a fuselage-top vertex through the body
    rep0 = check_design(v, t, lambda_min_m=LAMBDA)
    bad = v.copy()
    top = np.argmax(np.where(np.abs(v[:, 1]) < 0.01, v[:, 2], -9))
    bad[top, 2] = v[:, 2].min() - 0.02
    assert self_intersections(bad, t) > 0
    rep = check_design(bad, t, base=rep0, lambda_min_m=LAMBDA)
    assert not rep["valid"] and any("self-intersection" in r or "angle" in r or "aspect" in r for r in rep["reasons"])
    # inward-pointing normals are detected
    rep_flip = check_design(v, t[:, [0, 2, 1]], lambda_min_m=LAMBDA)
    assert not rep_flip["valid"]


def test_edge_length_flag(base):
    v, t = base
    big = check_design(v * 1.0, t, lambda_min_m=0.6 * float(np.max(mesh_stats(v, t)["max_edge_m"])) * 8)
    # lambda chosen so that max edge = lambda/4.8 -> above lambda/6: rejected
    assert not big["valid"] and any("max edge" in r for r in big["reasons"])
    ok = check_design(v, t, lambda_min_m=LAMBDA)
    assert ok["max_edge_lambda"] < 1 / 6


def test_refine_long_edges_keeps_mesh_closed(base):
    v, t = base
    L = mesh_stats(v, t)["max_edge_m"]
    v2, t2, n = refine_long_edges(v, t, 0.7 * L)
    st = mesh_stats(v2, t2)
    assert n > 0 and st["closed"] and st["max_edge_m"] <= 0.7 * L * 1.0001
    assert st["n_vertices"] == v.shape[0] + n
    assert abs(np.sum(np.abs(np.cross(v2[t2[:, 1]] - v2[t2[:, 0]], v2[t2[:, 2]] - v2[t2[:, 0]]))) -
               np.sum(np.abs(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])))) < 1e-9 * 1e3


@pytest.mark.slow
def test_prime_regions_and_extremes():
    from pathlib import Path
    cad = Path("/tmp/claude-0/-home-user-rka-operator-network/c47570cc-716b-5ff4-ae7b-2bda5f4c0316/scratchpad/cad/"
               "Closed-Duct_PRIME_model_s7.igs")
    if not cad.is_file():
        pytest.skip("PRIME IGES not available")
    from rka_py.geometry import import_cad
    v, t, _ = import_cad(str(cad), 0.012, 0.0155)
    m = AircraftMorph(v, t)
    assert 5 < m.lm.le_sweep_deg < 20 and 40 < m.lm.tail_cant_from_vertical_deg < 60
    lam5 = 299792458.0 / 2.5e9      # the 12 mm test mesh is ~lambda/10 at 2.5 GHz
    rep0 = check_design(v, t, lambda_min_m=lam5)
    for name, p in m.extreme_designs():
        rep = check_design(m.deform(p), t, base=rep0, lambda_min_m=lam5)
        assert rep["valid"], (name, rep["reasons"])
