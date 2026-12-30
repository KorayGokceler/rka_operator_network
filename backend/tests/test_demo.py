"""/api/demo: families of a (synthetic) aircraft shard, base mesh recovery, morph and surrogate prediction.

The shard holds a coarse stand-in aircraft (gmsh) morphed with rka_py.geometry.morph; the model is a randomly
initialised tiny RcsOperator saved like a training run (config.json + best-*.ckpt) whose data.shards names the shard.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app.main import create_app
from backend.tests.conftest import make_settings

sys.path.append(str(Path(__file__).resolve().parents[2] / "surrogate"))
torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")

PHI_STEP = 30.0
FREQS = [2.5e9, 3.0e9]


def _write_shard(path: Path, n_designs: int = 6):
    from rka_py.datagen.profiles import get_profile
    from rka_py.datagen.shard import DesignRecord, ShardWriter
    from rka_py.datagen.standin import standin_aircraft
    from rka_py.geometry.morph import PARAMS, AircraftMorph
    from rka_surrogate.rwg import build_rwg_topology

    v0, t = standin_aircraft(0.02)
    rwg = build_rwg_topology(t)
    morph = AircraftMorph(v0, t)
    prof = get_profile("pilot", name="tiny", frequencies_hz=FREQS, phi_step=PHI_STEP, mesh_edge_m=0.02, threads=1,
                       coeff_every=2, retries=0)
    n, nf, na, npol = rwg["tri_plus"].size, prof.n_freq, prof.n_phi, prof.n_pol
    rng = np.random.default_rng(0)
    lo, hi = np.array([p.lo for p in PARAMS]), np.array([p.hi for p in PARAMS])
    cidx = prof.coeff_excitations()
    coeffs = {}
    with ShardWriter(path, prof) as w:
        for i in range(n_designs):
            p = rng.uniform(lo, hi) * (0.5 if i else 0.2)
            coeff = rng.normal(size=(nf, cidx.size, n)) + 1j * rng.normal(size=(nf, cidx.size, n))
            coeffs[f"d{i:06d}"] = (p, coeff)
            shape = (nf, na, npol, 2)
            m = np.ones((nf, na * npol), np.uint8)
            w.write_design(DesignRecord(
                f"d{i:06d}", p, "train" if i < n_designs - 1 else "test", "ok", n_unknowns=n, solver_method="mom",
                mesh_quality={"valid": True}, vertices=morph.deform(p), triangles=t, rwg=rwg,
                sigma=rng.uniform(1e-4, 1e-2, shape).astype(np.float32), ff_re=rng.normal(size=shape).astype(np.float32),
                ff_im=rng.normal(size=shape).astype(np.float32), mask=m, t_exc=np.full(m.shape, 0.01, np.float32),
                setup_seconds=np.full(nf, 1.0, np.float32), solve_seconds=np.full(nf, 2.0),
                max_rel_residual=np.full(nf, 1e-4), n_iterations=np.full(m.shape, 1, np.int32), coeff_exc_index=cidx,
                coeff_loader=lambda fi, e, c=coeff: c[fi, int(np.where(cidx == e)[0][0])]))
    return v0, t, rwg, coeffs, cidx


def _write_run(run: Path, shard_glob: str) -> str:
    from rka_surrogate.model import RcsOperator
    cfg = {
        "data": {"shards": shard_glob, "token_budget": 96, "token_method": "auto", "interp_k": 4, "knn": 8,
                 "sharp_deg": 30.0, "anchors": None, "fine_features": False},
        "model": {"dim": 16, "n_blocks": 1, "n_heads": 2, "rff_dim": 8, "head_dim": 16, "head_layers": 1,
                  "cond_dim": 8, "backbone": "anchor", "n_anchors": 32, "exc_chunk": 8},
    }
    torch.manual_seed(0)
    model = RcsOperator(**cfg["model"])
    for p in model.parameters():                 # not zero-initialised: the head output must depend on the input
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               run / "best-epoch=0-val_loss=1.0000.ckpt")
    return str(run.resolve())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    shards = root / "shards"
    v0, t, rwg, coeffs, cidx = _write_shard(shards / "tiny.h5")
    _write_run(root / "models" / "tinyrun" / "s0", str(shards / "*.h5"))
    (root / "models" / "otherrun").mkdir(parents=True)
    _write_run(root / "models" / "otherrun" / "s0", str(root / "elsewhere" / "*.h5"))
    return dict(root=root, v0=v0, t=t, rwg=rwg, coeffs=coeffs, cidx=cidx, run=str((root / "models" / "tinyrun" / "s0").resolve()),
                other=str((root / "models" / "otherrun" / "s0").resolve()))


@pytest.fixture
def client(world, tmp_path):
    s = make_settings(tmp_path, dataset_dirs=[world["root"] / "shards"], model_dirs=[world["root"] / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        yield c


def _family(client) -> dict:
    r = client.get("/api/demo/families")
    assert r.status_code == 200, r.text
    fams = r.json()["families"]
    assert len(fams) == 1
    return fams[0]


def _mesh(client, fam) -> tuple[np.ndarray, np.ndarray]:
    r = client.get(fam["base_mesh"])
    assert r.status_code == 200
    b = r.content
    nv, nt = np.frombuffer(b[:8], "<u4")
    v = np.frombuffer(b, "<f4", count=3 * nv, offset=8).reshape(-1, 3)
    t = np.frombuffer(b, "<u4", count=3 * nt, offset=8 + 12 * nv).reshape(-1, 3)
    return v, t


def test_families_listing(client, world):
    from rka_py.geometry.morph import PARAMS
    fam = _family(client)
    assert [p["name"] for p in fam["params"]] == [p.name for p in PARAMS]
    for spec, p in zip(fam["params"], PARAMS):
        assert spec["lo"] == pytest.approx(p.lo) and spec["hi"] == pytest.approx(p.hi) and spec["default"] == 0.0
        assert spec["unit"] == p.unit
    assert fam["frequencies_hz"] == FREQS
    assert fam["phi_deg"][0] == 0.0 and fam["phi_deg"][1] == PHI_STEP and fam["polarizations"] == ["theta", "phi"]
    assert fam["n_designs"] == 6 and fam["n_triangles"] == world["t"].shape[0]
    assert [m["path"] for m in fam["models"]] == [world["run"]] and fam["models"][0]["match"] == "exact"
    assert world["other"] in [m["path"] for m in fam["other_models"]]


def test_base_mesh_and_zero_morph_is_base(client, world):
    fam = _family(client)
    v, t = _mesh(client, fam)
    np.testing.assert_array_equal(t, world["t"])
    # the base mesh is recovered from the designs (the shard does not store it)
    np.testing.assert_allclose(v, world["v0"], atol=1e-6)
    r = client.post("/api/demo/morph", json={"family": fam["id"], "params": {p["name"]: 0.0 for p in fam["params"]}})
    assert r.status_code == 200, r.text
    meta, arr = dm.unpack(r.content)
    np.testing.assert_array_equal(arr["vertices"].reshape(-1, 3), v)
    assert meta["n_triangles"] == t.shape[0]
    # a design's parameters give that design's vertices
    did, (p, _) = next(iter(world["coeffs"].items()))
    r = client.post("/api/demo/morph", json={"family": fam["id"], "params": dict(zip(meta["params"], p.tolist()))})
    import h5py
    with h5py.File(world["root"] / "shards" / "tiny.h5") as f:
        vd = f["designs"][did]["vertices"][()]
    np.testing.assert_allclose(dm.unpack(r.content)[1]["vertices"].reshape(-1, 3), vd, atol=1e-6)
    # out-of-range parameters are clamped to the family's box
    r = client.post("/api/demo/morph", json={"family": fam["id"], "params": {"sweep_deg": 99.0}})
    assert dm.unpack(r.content)[0]["params"]["sweep_deg"] == pytest.approx(fam["params"][0]["hi"])


def test_predict_with_model(client, world):
    fam = _family(client)
    nt = world["t"].shape[0]
    params = {"sweep_deg": 4.0, "span_scale": -0.05, "tail_cant_deg": 3.0, "nose_scale": 0.1, "fuse_width_scale": 0.02}
    w = client.post("/api/demo/warmup", json={"family": fam["id"], "model": world["run"]})
    assert w.status_code == 200, w.text
    assert w.json()["model"]["n_tokens"] == 96
    body = {"family": fam["id"], "model": world["run"], "params": params, "frequency_hz": FREQS[1], "phi_deg": 45.0,
            "pol": "phi", "want_rcs": True, "reference": True}
    r = client.post("/api/demo/predict", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/octet-stream"
    meta, arr = dm.unpack(r.content)
    assert arr["vertices"].size == 3 * world["v0"].shape[0]
    cur = arr["current"].astype(np.float64)
    assert cur.size == nt and np.all(np.isfinite(cur)) and cur.max() == pytest.approx(1.0, abs=1e-3)
    assert meta["current"]["max"] > 0 and meta["current"]["phi_deg"] == 45.0 and meta["pol"] == "phi"
    rcs = meta["rcs"]
    assert len(rcs["phi_deg"]) == len(fam["phi_deg"]) == len(rcs["co_dbsm"]) == len(rcs["cross_dbsm"])
    assert all(x is not None for x in rcs["co_dbsm"])
    t = meta["timings"]
    assert t["encode_cached"] is False and t["total_ms"] > 0 and "head_ms" in t and "morph_ms" in t
    ref = meta["reference"]
    assert ref["design"] in world["coeffs"] and ref["distance"] >= 0 and len(ref["rcs"]["co_dbsm"]) == len(fam["phi_deg"])
    assert ref["current"]["pol"] == "phi" and arr["ref_current"].size == nt
    # the reference current is the stored coefficient of the nearest stored excitation of that polarisation
    p, coeff = world["coeffs"][ref["design"]]
    npol = 2
    e = int(round(ref["current"]["phi_deg"] / PHI_STEP)) * npol + 1
    slot = int(np.flatnonzero(world["cidx"] == e)[0])
    import h5py
    with h5py.File(world["root"] / "shards" / "tiny.h5") as f:
        vd = f["designs"][ref["design"]]["vertices"][()]
    mag = dm.current_magnitude(coeff[1, slot], vd, world["t"], world["rwg"])
    np.testing.assert_allclose(arr["ref_current"].astype(np.float64) * ref["current"]["max"], mag, rtol=2e-3, atol=1e-3 * mag.max())

    # off the dataset design: no difference map
    assert meta["diff"] == {"available": False, "reason": "geometry"}

    # only the incidence angle changes -> the trunk embedding is reused, and no σ cut / vertices were asked for
    r2 = client.post("/api/demo/predict", json=dict(body, phi_deg=90.0, want_rcs=False, want_vertices=False, reference=False))
    meta2, arr2 = dm.unpack(r2.content)
    assert meta2["timings"]["encode_cached"] is True and meta2["rcs"] is None and "vertices" not in arr2
    assert not np.allclose(arr2["current"].astype(np.float64), cur)
    # the σ value at φ is the same with or without the cut
    r3 = client.post("/api/demo/predict", json=dict(body, phi_deg=fam["phi_deg"][2], reference=False))
    meta3 = dm.unpack(r3.content)[0]
    assert meta3["rcs"]["at_phi_dbsm"] == pytest.approx(meta3["rcs"]["co_dbsm"][2], abs=0.05)


def test_predict_current_difference_on_the_dataset_design(client, world):
    """On a dataset design, at a stored current's φ and frequency: |J_model - J_ref| per triangle and its errors."""
    import h5py
    fam = _family(client)
    did = "d000001"
    p, _ = world["coeffs"][did]
    e = int(next(x for x in world["cidx"] if x % 2 == 1))            # a stored φ-polarisation current
    phi = (e // 2) * PHI_STEP
    body = {"family": fam["id"], "model": world["run"], "params": dict(zip([q["name"] for q in fam["params"]], map(float, p))),
            "frequency_hz": FREQS[1], "phi_deg": phi, "pol": "phi", "want_rcs": False, "reference": True}
    r = client.post("/api/demo/predict", json=body)
    assert r.status_code == 200, r.text
    meta, arr = dm.unpack(r.content)
    ref, diff = meta["reference"], meta["diff"]
    assert ref["design"] == did and ref["current"]["phi_deg"] == phi
    assert diff["available"] is True and diff["reason"] is None and diff["phi_deg"] == phi and diff["max"] > 0
    nt = world["t"].shape[0]
    d = arr["diff_current"].astype(np.float64) * diff["max"]
    jp = arr["current"].astype(np.float64) * meta["current"]["max"]
    jr = arr["ref_current"].astype(np.float64) * ref["current"]["max"]
    assert d.size == nt
    # |ΔJ| >= ||J_model| - |J_ref|| per triangle (up to the f16 transport)
    tol = 2e-3 * max(d.max(), jp.max(), jr.max())
    assert np.all(d + tol >= np.abs(jp - jr))
    # the surface relative error is the area-weighted L2 ratio of these maps (on the design's own mesh)
    with h5py.File(world["root"] / "shards" / "tiny.h5") as f:
        vd = f["designs"][did]["vertices"][()]
    tv = vd[world["t"]]
    area = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    assert diff["rel_l2"] == pytest.approx(np.sqrt((area * d**2).sum() / (area * jr**2).sum()), rel=1e-2)
    assert np.isfinite(diff["coef_rel_l2"]) and diff["coef_rel_l2"] > 0
    # another frequency than the stored solution's -> no map, and the reason
    r2 = client.post("/api/demo/predict", json=dict(body, frequency_hz=FREQS[1] * 1.01))
    meta2, arr2 = dm.unpack(r2.content)
    assert meta2["diff"] == {"available": False, "reason": "frequency"} and "diff_current" not in arr2
    # without a model: no difference at all
    r3 = client.post("/api/demo/predict", json=dict(body, model=None))
    assert dm.unpack(r3.content)[0]["diff"] is None


def test_current_difference_identity_and_scale():
    from rka_py.datagen.standin import standin_aircraft
    from rka_surrogate.rwg import build_rwg_topology
    v, t = standin_aircraft(0.03)
    rwg = build_rwg_topology(t)
    c = np.random.default_rng(1).normal(size=rwg["tri_plus"].size) * (1 + 1j)
    mag, rel, crel = dm.current_difference(c, v, c, v, t, rwg)
    assert np.allclose(mag, 0) and rel == 0 and crel == 0
    mag, rel, crel = dm.current_difference(1.1 * c, v, c, v, t, rwg)
    assert rel == pytest.approx(0.1) and crel == pytest.approx(0.1)
    np.testing.assert_allclose(mag, 0.1 * dm.current_magnitude(c, v, t, rwg), rtol=1e-9, atol=1e-12)


def test_benchmark_cold_all_excitations(client, world):
    fam = _family(client)
    body = {"family": fam["id"], "model": world["run"], "params": {"sweep_deg": 2.0}, "frequency_hz": FREQS[0], "repeats": 2}
    r = client.post("/api/demo/benchmark", json=body)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["n_exc"] == 2 * len(fam["phi_deg"]) and b["repeats"] == 2 and len(b["runs"]) == 2
    assert b["device"] == "cpu" and "gpu_ms" not in b["median"]
    for run in b["runs"]:
        assert run["solve_ms"] >= run["features_ms"] + run["encode_ms"] > 0
    assert b["per_exc_ms"] == pytest.approx(b["median"]["solve_ms"] / b["n_exc"], abs=1e-3)
    # the benchmark leaves the caches cold: the next request encodes again
    r2 = client.post("/api/demo/predict", json={"family": fam["id"], "model": world["run"], "params": {"sweep_deg": 2.0},
                                                "frequency_hz": FREQS[0], "phi_deg": 0.0, "want_rcs": False})
    t = dm.unpack(r2.content)[0]["timings"]
    assert t["encode_cached"] is False and t["features_cached"] is False and t["n_exc"] == 1 and t["solve_ms"] > 0
    assert client.post("/api/demo/benchmark", json=dict(body, model=None)).status_code == 422


def test_predict_without_model_and_errors(client, world):
    fam = _family(client)
    r = client.post("/api/demo/predict", json={"family": fam["id"], "params": {}, "frequency_hz": FREQS[0],
                                                "phi_deg": 0.0, "pol": "theta", "reference": True})
    assert r.status_code == 200, r.text
    meta, arr = dm.unpack(r.content)
    assert meta["current"] is None and meta["rcs"] is None and "vertices" in arr and meta["reference"]["design"]
    assert client.post("/api/demo/morph", json={"family": "nope", "params": {}}).status_code == 404
    assert client.post("/api/demo/morph", json={"family": fam["id"], "params": {"wing": 1}}).status_code == 422
    bad = client.post("/api/demo/predict", json={"family": fam["id"], "model": "/etc", "frequency_hz": 1e9, "phi_deg": 0})
    assert bad.status_code == 403
    assert client.post("/api/demo/predict", json={"family": fam["id"], "frequency_hz": 1e3, "phi_deg": 0}).status_code == 422


def test_pack_roundtrip():
    a = np.arange(7, dtype=np.float32)
    b = np.linspace(0, 1, 5).astype(np.float16)
    meta, arr = dm.unpack(dm.pack({"x": [1, None]}, [("a", a), ("b", b)]))
    assert meta["x"] == [1, None] and all(d["offset"] % 4 == 0 for d in meta["arrays"])
    np.testing.assert_array_equal(arr["a"], a)
    np.testing.assert_array_equal(arr["b"], b)


MINI = Path(os.environ.get("RKA_DEMO_MINI_SHARD", "/nonexistent"))
MINI_RUN = Path(os.environ.get("RKA_DEMO_MINI_RUN", "/nonexistent"))


@pytest.mark.skipif(not (MINI.is_file() and (MINI_RUN / "config.json").is_file()),
                    reason="set RKA_DEMO_MINI_SHARD / RKA_DEMO_MINI_RUN to a real shard and its trained run")
def test_predict_real_mini_run(tmp_path):
    """Trained run on its own data: the σ cut of a test design is close to the stored solution."""
    s = make_settings(tmp_path, dataset_dirs=[MINI.parent], model_dirs=[MINI_RUN.parent])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        fam = next(f for f in c.get("/api/demo/families").json()["families"] if f["n_unknowns"] > 0)
        assert str(MINI_RUN.resolve()) in [m["path"] for m in fam["models"]]
        import h5py
        with h5py.File(MINI) as f:
            did = next(d for d, g in f["designs"].items() if g.attrs.get("split") in ("test", b"test"))
            p = f["designs"][did].attrs["params"]
        r = c.post("/api/demo/predict", json={"family": fam["id"], "model": str(MINI_RUN), "frequency_hz": fam["frequencies_hz"][1],
                                              "params": dict(zip([q["name"] for q in fam["params"]], map(float, p))),
                                              "phi_deg": 0.0, "pol": "theta", "reference": True})
        meta, _ = dm.unpack(r.content)
        assert meta["reference"]["design"] == did and meta["reference"]["distance"] < 1e-9
        co, ref = np.array(meta["rcs"]["co_dbsm"]), np.array(meta["reference"]["rcs"]["co_dbsm"])
        assert np.sqrt(np.mean((co - ref) ** 2)) < 4.0


def test_model_match_dataset_json_survives_missing_shards(tmp_path):
    """A run trained on a local copy that is gone (Colab restart) still matches its family via dataset.json."""
    fam = dm.Family(id="abc123def456", name="x", family="famzz", profile="profzz", files=[str(tmp_path / "a.h5")], meta=None)
    cfg = {"data": {"shards": str(tmp_path / "gone" / "*.h5")}}
    assert dm.model_match(cfg, fam, {}, str(tmp_path)) is None
    (tmp_path / "dataset.json").write_text(json.dumps({"family_keys": ["abc123def456"]}))
    assert dm.model_match(cfg, fam, {}, str(tmp_path)) == "family"
    assert dm.model_match(cfg, fam, {}) is None


def test_ship_family_is_listed_and_morphs(tmp_path):
    """A generic-frigate shard (ship parameters) is a demo family: specs, recovered base mesh, morph of a design."""
    from rka_py.datagen.profiles import get_profile
    from rka_py.datagen.shard import DesignRecord, ShardWriter
    from rka_py.geometry.ship import SHIP_PARAM_NAMES, SHIP_PARAMS, ShipMorph, generic_ship
    from rka_surrogate.rwg import build_rwg_topology

    v0, t = generic_ship(8.0)
    rwg = build_rwg_topology(t)
    morph = ShipMorph(v0, t)
    prof = get_profile("ship1", name="tinyship", frequencies_hz=[3e6], phi_step=90.0, mesh_edge_m=8.0, threads=1,
                       coeff_every=2, coeff_rotate=False, freq_jitter=0.0, retries=0)
    n, nf, na, npol = rwg["tri_plus"].size, prof.n_freq, prof.n_phi, prof.n_pol
    rng = np.random.default_rng(1)
    lo, hi = np.array([p.lo for p in SHIP_PARAMS]), np.array([p.hi for p in SHIP_PARAMS])
    cidx = prof.coeff_excitations()
    shard = tmp_path / "shards" / "ship.h5"
    designs = {}
    with ShardWriter(shard, prof) as w:
        for i in range(4):
            p = rng.uniform(lo, hi) * (0.5 if i else 0.2)
            coeff = rng.normal(size=(nf, cidx.size, n)) + 1j * rng.normal(size=(nf, cidx.size, n))
            shape = (nf, na, npol, 2)
            m = np.ones((nf, na * npol), np.uint8)
            vd = morph.deform(p)
            designs[f"d{i:06d}"] = (p, vd)
            w.write_design(DesignRecord(
                f"d{i:06d}", p, "train", "ok", n_unknowns=n, solver_method="mom", mesh_quality={"valid": True},
                vertices=vd, triangles=t, rwg=rwg, sigma=rng.uniform(1e-1, 1e2, shape).astype(np.float32),
                ff_re=rng.normal(size=shape).astype(np.float32), ff_im=rng.normal(size=shape).astype(np.float32),
                mask=m, t_exc=np.full(m.shape, 0.01, np.float32), setup_seconds=np.full(nf, 1.0, np.float32),
                solve_seconds=np.full(nf, 2.0), max_rel_residual=np.full(nf, 1e-4),
                n_iterations=np.full(m.shape, 1, np.int32), coeff_exc_index=cidx,
                coeff_loader=lambda fi, e, c=coeff: c[fi, int(np.where(cidx == e)[0][0])]))
    s = make_settings(tmp_path / "app", dataset_dirs=[tmp_path / "shards"], model_dirs=[tmp_path / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        fam = _family(c)
        assert [p["name"] for p in fam["params"]] == [p.name for p in SHIP_PARAMS]
        assert fam["params"][0]["unit"] == "deg" and fam["theta_deg"] == [85.0]
        v, tt = _mesh(c, fam)
        np.testing.assert_array_equal(tt, t)
        np.testing.assert_allclose(v, v0, atol=1e-4)                     # base recovered from the designs
        did, (p, vd) = next(iter(designs.items()))
        r = c.post("/api/demo/morph", json={"family": fam["id"], "params": dict(zip(SHIP_PARAM_NAMES, p.tolist()))})
        assert r.status_code == 200, r.text
        np.testing.assert_allclose(dm.unpack(r.content)[1]["vertices"].reshape(-1, 3), vd, atol=1e-4)

