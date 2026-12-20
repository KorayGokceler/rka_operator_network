"""Generic frigate: procedural mesh, fixed-topology morph fields, validity, and the datagen wiring (ship1 profile)."""
import itertools
import json

import h5py
import numpy as np
import pytest

pytest.importorskip("gmsh")

from rka_py.datagen.profiles import PROFILES, get_profile  # noqa: E402
from rka_py.datagen.sampling import plan_designs  # noqa: E402
from rka_py.geometry import mesh_stats  # noqa: E402
from rka_py.geometry.families import kind_of, kind_of_params, make_morph, morph_for_params, params_of  # noqa: E402
from rka_py.geometry.meshcheck import check_design  # noqa: E402
from rka_py.geometry.morph import PARAM_NAMES, AircraftMorph  # noqa: E402
from rka_py.geometry.ship import (SHIP_PARAM_NAMES, SHIP_PARAMS, SHIP_REGION_NAMES, ShipMorph, ShipSpec,  # noqa: E402
                                  generic_ship)

EDGE = 1.0          # m: coarse test mesh (~17k unknowns)
LAMBDA = 10.0       # m: the coarse mesh is ~lambda/10


@pytest.fixture(scope="module")
def base():
    from rka_py.geometry.meshops import refine_long_edges
    v, t = generic_ship(EDGE)
    v, t, _ = refine_long_edges(v, t, 0.98 * LAMBDA / 9)          # as the ship1 base mesh (max edge lambda / 9)
    return v, t.astype(np.int32)


@pytest.fixture(scope="module")
def morph(base):
    return ShipMorph(*base)


def _signed_volume(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_mesh_closed_outward_symmetric(base):
    v, t = base
    st = mesh_stats(v, t)
    assert st["closed"] and st["n_boundary_edges"] == 0
    assert 12000 < st["n_edges"] < 25000
    assert _signed_volume(v, t) > 0                                   # outward normals
    lo, hi = v.min(0), v.max(0)
    sp = ShipSpec()
    assert abs(lo[0]) < 1e-6 and abs(hi[0] - sp.L) < 1e-6             # bow at x = 0, transom at x = L
    assert abs(lo[2]) < 1e-6                                          # waterline plate at z = 0
    assert abs(hi[2] - (sp.roof_z + sp.mast[5])) < 1e-6               # mast top
    assert abs(hi[1] + lo[1]) < 1e-6 and abs(hi[1] - sp.bd_max) < 0.05     # port / starboard symmetric extent


def test_scale_and_spec():
    v, t = generic_ship(0.03, ShipSpec(scale=0.01))
    assert abs(v[:, 0].max() - 1.0) < 1e-9 and mesh_stats(v, t)["closed"]


def test_zero_params_identity_and_regions(base, morph):
    v, t = base
    assert np.array_equal(morph.deform(None), v) and np.array_equal(morph.deform({}), v)
    assert np.array_equal(morph.deform(np.zeros(len(SHIP_PARAMS))), v)
    with pytest.raises(KeyError):
        morph.param_vector({"sweep_deg": 1.0})
    lab = morph.labels()
    assert set(np.unique(lab)) == set(range(len(SHIP_REGION_NAMES)))
    assert morph.region_names == SHIP_REGION_NAMES and morph.param_names == SHIP_PARAM_NAMES


def _side_at(v, x0, z0, tol=1.6):
    m = (np.abs(v[:, 0] - x0) < tol) & (np.abs(v[:, 2] - z0) < 0.6) & (v[:, 1] > 0)
    return np.flatnonzero(m)


def test_flare_moves_the_side_and_keeps_the_waterline(base, morph):
    v, _ = base
    sp = ShipSpec()
    x0 = 85.0                                                       # aft of the deckhouse, hull only
    H = float(sp.deck_height(x0))
    idx = _side_at(v, x0, H)
    edge = idx[np.argmax(v[idx, 1])]                                # deck edge vertex
    d = 6.0
    vd = morph.deform({"flare_deg": d})
    off = float(sp.deck_half_beam(v[edge, 0]) - sp.waterline_half_beam(v[edge, 0]))
    want = off * (np.tan(np.radians(sp.flare_deg + d)) / np.tan(np.radians(sp.flare_deg)) - 1.0)
    assert abs((vd[edge, 1] - v[edge, 1]) - want) < 0.02 * want
    wl = np.abs(v[:, 2]) < 1e-9
    assert np.allclose(vd[wl], v[wl])                               # waterline plate unchanged
    assert np.allclose(vd[:, [0, 2]], v[:, [0, 2]])                 # purely lateral


def test_freeboard_mast_beam_and_tilt(base, morph):
    v, _ = base
    sp = ShipSpec()
    top = np.argmax(v[:, 2])
    # freeboard: the deck aft rises by s H, the whole superstructure rides on it
    s = 0.1
    vd = morph.deform({"freeboard_scale": s})
    assert abs(vd[top, 2] - v[top, 2] - s * sp.house_deck_z) < 1e-9
    aft = (v[:, 0] > 90) & (np.abs(v[:, 2] - sp.h_deck) < 1e-6)
    assert np.allclose(vd[aft, 2], sp.h_deck * (1 + s))
    # mast height: the top rises by s * mast height, the roof stays
    vd = morph.deform({"mast_height_scale": 0.2})
    assert abs(vd[top, 2] - v[top, 2] - 0.2 * sp.mast[5]) < 1e-9
    roof = morph.house & (np.abs(v[:, 2] - sp.roof_z) < 1e-6) & ~morph.mast
    assert np.allclose(vd[roof], v[roof])
    # beam
    vd = morph.deform({"beam_scale": 0.05})
    assert np.allclose(vd[:, 1], 1.05 * v[:, 1]) and np.allclose(vd[:, [0, 2]], v[:, [0, 2]])
    # wall tilt: the roof edge moves inwards by tan(d) h, the deck footprint stays
    d = 5.0
    vd = morph.deform({"super_tilt_deg": d})
    edge = morph.house & (np.abs(v[:, 2] - sp.roof_z) < 1e-6) & (v[:, 1] > sp.house_half_width - 1.2)
    edge &= np.abs(v[:, 0] - 56.0) < 10
    assert edge.any()
    dy = v[edge, 1] - vd[edge, 1]
    assert np.allclose(dy, np.tan(np.radians(d)) * sp.house_height, rtol=0.03)
    deck = np.abs(v[:, 2] - sp.house_deck_z) < 1e-6
    assert np.allclose(vd[deck], v[deck])


def test_every_corner_of_the_box_is_valid(base, morph):
    v, t = base
    rep0 = check_design(v, t, lambda_min_m=LAMBDA)
    assert rep0["valid"], rep0["reasons"]
    for signs in itertools.product([0, 1], repeat=len(SHIP_PARAMS)):
        par = {p.name: (p.hi if s else p.lo) for p, s in zip(SHIP_PARAMS, signs)}
        rep = check_design(morph.deform(par), t, base=rep0, lambda_min_m=LAMBDA)
        assert rep["valid"], (par, rep["reasons"])


def test_families_registry(base):
    v, t = base
    assert kind_of("generic-frigate-v1") == "ship" and kind_of("austin-prime-closed-duct") == "aircraft"
    assert kind_of(None) == "aircraft"
    assert kind_of_params(SHIP_PARAM_NAMES) == "ship" and kind_of_params(PARAM_NAMES) == "aircraft"
    assert kind_of_params(["x"]) is None
    assert isinstance(make_morph("generic-frigate-v1", v, t), ShipMorph)
    assert isinstance(morph_for_params(list(SHIP_PARAM_NAMES), v, t), ShipMorph)
    assert params_of("generic-frigate-v1") == SHIP_PARAMS
    with pytest.raises(KeyError):
        morph_for_params(["x"], v, t)
    assert AircraftMorph.param_names == PARAM_NAMES


def test_ship1_profile_and_plan():
    p = PROFILES["ship1"]
    assert p.base_geometry == "generic-frigate-v1" and kind_of(p.base_geometry) == "ship"
    assert p.n_freq == 9 and p.frequencies_hz[0] == 56e6 and abs(p.frequencies_hz[-1] - 84e6) < 1
    assert abs(p.mesh_edge_m - 299792458.0 / 84e6 / 10) < 1e-3          # lambda/10 of the top frequency
    assert p.theta_deg == 85.0 and p.n_exc == 362 and p.coeff_every == 20 and p.coeff_rotate
    m = plan_designs(p, 6, 2, 2, 1, seed=3)
    assert m["param_names"] == list(SHIP_PARAM_NAMES)
    assert m["param_lo"] == [s.lo for s in SHIP_PARAMS] and len(m["designs"]) == 11
    offs = {d.get("coeff_offset") for d in m["designs"] if d["split"] in ("train", "val")}
    assert len(offs) > 1                                              # rotated current subsets


def test_end_to_end_tiny_ship_run(tmp_path):
    """Plan + run two tiny ship designs (3 MHz, coarse mesh, MoM) into a shard with the ship parameters."""
    from rka_py.datagen import cli
    from rka_py.datagen.shard import ShardSet

    import os
    from pathlib import Path
    solver = os.environ.get("RKA_SOLVER_PATH")
    if not solver or not Path(solver).is_file():
        pytest.skip("RKA_SOLVER_PATH not set")
    v, t = generic_ship(8.0)
    base = tmp_path / "base.npz"
    np.savez(base, v=v, t=t.astype(np.int32), info=json.dumps({"n_unknowns": int(mesh_stats(v, t)["n_edges"])}))
    prof = get_profile("ship1", name="tinyship", frequencies_hz=[3e6], mesh_edge_m=8.0, method="mom",
                       solver={"type": "direct"}, mlfma={}, phi_step=90.0, coeff_every=1, coeff_rotate=False,
                       freq_jitter=0.0, threads=2, retries=0)
    pj = tmp_path / "profile.json"
    pj.write_text(json.dumps(prof.to_dict()))
    man = tmp_path / "man.json"
    common = ["--profile", str(pj), "--base-mesh", str(base)]
    assert cli.main(["plan", *common, "--out", str(man), "--n-train", "2", "--n-val", "0", "--n-test", "0",
                     "--n-ood", "0"]) == 0
    shard = tmp_path / "s0.h5"
    assert cli.main(["run", *common, "--manifest", str(man), "--out", str(shard), "--threads", "2"]) == 0
    with h5py.File(shard, "r") as f:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f.attrs["param_names"]]
        assert names == list(SHIP_PARAM_NAMES) and str(f.attrs["base_geometry"]) == "generic-frigate-v1"
    with ShardSet([shard]) as ss:
        md = ss.read_design("d000001", with_coeff=True)
        assert md.status == "ok" and md.mask.all() and np.isfinite(md.sigma).all() and (md.sigma > 0).all()
        params = json.loads(man.read_text())["designs"][1]["params"]
        assert np.allclose(md.vertices, ShipMorph(v, t).deform(np.array(params)))


def test_committed_ship_manifest_matches_the_spec():
    from pathlib import Path

    from rka_py.datagen.profiles import Profile
    from rka_py.datagen.sampling import read_manifest
    m = read_manifest(Path(__file__).resolve().parents[2] / "cluster/truba/manifests/ship1_v1.json")
    assert Profile.from_dict(m["profile"]).to_dict() == PROFILES["ship1"].to_dict()
    assert m["param_names"] == list(SHIP_PARAM_NAMES)
    cnt = {s: sum(d["split"] == s for d in m["designs"]) for s in ("train", "val", "test", "ood")}
    assert cnt == {"train": 120, "val": 12, "test": 12, "ood": 6}
    lo, hi = np.array(m["param_lo"]), np.array(m["param_hi"])
    for d in m["designs"]:
        x = np.array(d["params"])
        assert np.all((x >= lo) & (x <= hi)) == (d["split"] != "ood")
        if d["split"] in ("train", "val"):
            assert 0 <= d["coeff_offset"] < 20 and len(d["frequencies_hz"]) == 9
        else:
            assert "frequencies_hz" not in d
