"""/api/demo with model.arch=abupt (AbuptOperator, docs/arsiv/SURROGATE_RESEARCH.md 4f) and the validation-example list of
the demo page ("Doğrulama örneği aç").

The abupt demo path: seeded anchors / geometry inputs on every item, forward in the model's full mode, and per
(design, params, frequency) the results of model.encode and model.decode_queries memoised across the excitation
chunks and requests. `FakeAbupt` (surrogate/tests/test_infer_abupt.py: the AbuptOperator API, dependent on the anchors
and the geometry inputs) runs the memo tests without the model package; the real-model case skips until
rka_surrogate.abupt exists.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from backend.tests.test_demo import FREQS, _write_shard

torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")

ROOT = Path(__file__).resolve().parents[2]
DATA = {"token_budget": 96, "token_method": "auto", "interp_k": 4, "knn": 8, "sharp_deg": 30.0, "anchors": None,
        "fine_features": False, "n_anchor": 64, "geo_points": 200, "geo_supernodes": 50, "geo_max_degree": 8}


def _fake_cls():
    spec = importlib.util.spec_from_file_location("_infer_abupt_fake", ROOT / "surrogate" / "tests" / "test_infer_abupt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FakeAbupt


FakeAbupt = _fake_cls()


def _save_run(run: Path, cfg: dict, model) -> str:
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               run / "best-epoch=0-val_loss=1.0000.ckpt")
    return str(run.resolve())


def _real_model(mc: dict):
    try:
        from rka_surrogate.abupt import AbuptOperator  # noqa: F401
    except ImportError:
        return None
    from rka_surrogate.inference import build_model
    torch.manual_seed(0)
    m = build_model(mc)
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    return m


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("demoab")
    shards = root / "shards"
    shard = shards / "tiny.h5"
    _write_shard(shard, n_designs=6)
    with h5py.File(shard, "r+") as f:                      # one design stored with split "val"
        f["designs"]["d000002"].attrs["split"] = "val"
    glob_ = str(shards / "*.h5")
    runs = {"fake": _save_run(root / "models" / "fake", {"data": dict(DATA, shards=glob_, val_fraction=0.5),
                                                         "model": {"arch": "abupt", "dim": 8}}, FakeAbupt())}
    mc = {"arch": "abupt", "dim": 16, "n_heads": 2, "n_blocks": 2, "cond_dim": 8, "head_dim": 16, "head_layers": 1,
          "query_chunk": 50}
    real = _real_model(mc)
    if real is not None:
        runs["real"] = _save_run(root / "models" / "real", {"data": dict(DATA, shards=glob_), "model": mc}, real)
    runs["elsewhere"] = _save_run(root / "models" / "elsewhere",
                                  {"data": dict(DATA, shards=str(root / "gone" / "*.h5"), val_fraction=0.5),
                                   "model": {"arch": "abupt", "dim": 8}}, FakeAbupt())
    return dict(root=root, runs=runs, shard=str(shard.resolve()))


@pytest.fixture
def client(world, tmp_path, monkeypatch):
    import rka_surrogate.inference as inf
    real_build = inf.build_model
    monkeypatch.setattr(inf, "build_model",
                        lambda mc: FakeAbupt(**mc) if (mc.get("arch") == "abupt" and mc.get("dim") == 8) else real_build(mc))
    s = make_settings(tmp_path, dataset_dirs=[world["root"] / "shards"], model_dirs=[world["root"] / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        yield c


def _family(client) -> dict:
    fams = client.get("/api/demo/families").json()["families"]
    assert len(fams) == 1
    return fams[0]


def _run(world, kind):
    if kind not in world["runs"]:
        pytest.skip("AbuptOperator not in this tree yet (model package)")
    return world["runs"][kind]


@pytest.mark.parametrize("kind", ["fake", "real"])
def test_predict_abupt(client, world, kind):
    run = _run(world, kind)
    fam = _family(client)
    listed = {m["path"]: m for m in fam["models"]}
    assert listed[run]["arch"] == "abupt"
    body = {"family": fam["id"], "model": run, "params": {"sweep_deg": 3.0, "nose_scale": 0.05},
            "frequency_hz": FREQS[1], "phi_deg": 30.0, "pol": "theta", "want_rcs": True, "reference": False}
    r = client.post("/api/demo/predict", json=body)
    assert r.status_code == 200, r.text
    meta, arr = dm.unpack(r.content)
    assert meta["model"]["arch"] == "abupt" and meta["model"]["decoder"] == "abupt"
    cur = arr["current"].astype(np.float64)
    assert cur.size == fam["n_triangles"] and np.all(np.isfinite(cur)) and meta["current"]["max"] > 0
    assert all(x is not None for x in meta["rcs"]["co_dbsm"] + meta["rcs"]["cross_dbsm"])
    assert meta["timings"]["encode_cached"] is False
    (svc,) = dm._SERVICES.values()
    pred = svc._predictors[run]
    assert pred.abupt and pred.n_anchors is None and pred.dcfg["abupt"] is True
    it = next(iter(pred._items.values()))
    n = it["rwg_tri_plus"].size
    assert it["rwg_feat"].shape[0] == n
    assert it["a_idx"].size == min(64, n) and it["geo_idx"].size == min(200, n) and it["sn_nbr"].shape[1] == 8
    assert np.all(it["sn_nbr"][:, 0] == it["sn_idx"])
    # another incidence angle: encode / query decoding re-used
    r2 = client.post("/api/demo/predict", json=dict(body, phi_deg=90.0, want_rcs=False, want_vertices=False))
    meta2, arr2 = dm.unpack(r2.content)
    assert meta2["timings"]["encode_cached"] is True
    assert np.all(np.isfinite(arr2["current"].astype(np.float64)))
    # another morph keeps the anchor RWGs (seeded by the family), its radius graph follows the morphed midpoints
    client.post("/api/demo/predict", json=dict(body, params={"sweep_deg": -5.0}, want_rcs=False))
    its = list(pred._items.values())
    assert np.array_equal(its[0]["a_idx"], its[-1]["a_idx"])
    assert not np.array_equal(its[0]["rwg_feat"], its[-1]["rwg_feat"])


@pytest.mark.parametrize("kind", ["fake", "real"])
def test_memoised_encode_and_decode_match_fresh(client, world, kind, monkeypatch):
    """Memoised encode + decode_queries across the excitation chunks and requests: the σ cut and the current equal
    one un-memoised forward over all excitations."""
    run = _run(world, kind)
    fam = _family(client)
    monkeypatch.setattr(dm, "EXC_CHUNK_CPU", 2)                                      # several forward passes per cut
    body = {"family": fam["id"], "model": run, "params": {"sweep_deg": 2.0, "nose_scale": 0.02},
            "frequency_hz": FREQS[1], "phi_deg": 45.0, "pol": "phi", "want_rcs": True, "reference": False}
    meta_a, arr_a = dm.unpack(client.post("/api/demo/predict", json=body).content)
    (svc,) = dm._SERVICES.values()
    pred = svc._predictors[run]
    if kind == "fake":
        assert pred.model.calls == {"encode": 1, "decode": 1}                       # once for all chunks
    meta_b, arr_b = dm.unpack(client.post("/api/demo/predict", json=body).content)   # fully cached
    assert meta_b["timings"]["encode_cached"] is True
    if kind == "fake":
        assert pred.model.calls == {"encode": 1, "decode": 1}
    assert "encode" not in pred.model.__dict__ and "decode_queries" not in pred.model.__dict__   # patches removed
    # reference: one plain forward of the model over all excitations of the same batch, nothing memoised
    pred._h = None
    monkeypatch.setattr(dm, "EXC_CHUNK_CPU", 100000)
    meta_c, arr_c = dm.unpack(client.post("/api/demo/predict", json=body).content)
    assert meta_c["timings"]["encode_cached"] is False
    for meta, arr in ((meta_a, arr_a), (meta_b, arr_b)):
        np.testing.assert_allclose(arr["current"], arr_c["current"], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(meta["rcs"]["co_dbsm"], meta_c["rcs"]["co_dbsm"], atol=1e-3)
        np.testing.assert_allclose(meta["rcs"]["cross_dbsm"], meta_c["rcs"]["cross_dbsm"], atol=1e-3)
    # a new frequency is a new (design, params, frequency) key: encoded afresh
    meta_d, _ = dm.unpack(client.post("/api/demo/predict", json=dict(body, frequency_hz=FREQS[0], want_rcs=False)).content)
    assert meta_d["timings"]["encode_cached"] is False


# ----------------------------------------------------------------------------------------------- validation examples
def test_design_split_matches_the_surrogate_rule():
    from rka_surrogate.data import design_split
    ids = [f"d{i:06d}" for i in range(500)] + ["x", "abc-12"]
    for vf in (0.0, 0.1, 0.5):
        for sp in ("train", "val", "test"):
            assert [dm.design_split(i, sp, vf) for i in ids] == [design_split(i, sp, vf) for i in ids]


def test_val_examples_endpoint(client, world):
    fam = _family(client)
    run = world["runs"]["fake"]
    r = client.get(f"/api/demo/families/{fam['id']}/val", params={"model": run})
    assert r.status_code == 200, r.text
    js = r.json()
    assert js["source"] == "run" and js["val_fraction"] == 0.5 and js["val_splits"] == ["val"]
    with h5py.File(world["shard"]) as f:
        stored = {d: str(f["designs"][d].attrs["split"]) for d in f["designs"]}
        params = {d: np.asarray(f["designs"][d].attrs["params"], np.float64) for d in f["designs"]}
    want = sorted(d for d, sp in stored.items() if dm.design_split(d, sp, 0.5) == "val")
    assert "d000002" in want and "d000005" not in want                   # stored val counts; test never does
    assert [e["design"] for e in js["examples"]] == want
    for e in js["examples"]:
        assert e["split"] == "val" and e["stored_split"] == stored[e["design"]]
        assert e["frequencies_hz"] == pytest.approx(FREQS)
        assert [e["params"][p["name"]] for p in fam["params"]] == pytest.approx(params[e["design"]].tolist())
    # the model is opened on such an example: the reference is that very design at distance 0
    e = js["examples"][0]
    body = {"family": fam["id"], "model": run, "params": e["params"], "frequency_hz": e["frequencies_hz"][1],
            "phi_deg": 30.0, "pol": "theta", "want_rcs": False, "reference": True}
    meta, _ = dm.unpack(client.post("/api/demo/predict", json=body).content)
    assert meta["reference"]["design"] == e["design"] and meta["reference"]["distance"] < 1e-6
    assert meta["reference"]["frequency_hz"] == pytest.approx(e["frequencies_hz"][1])


def test_val_examples_without_model_or_shards(client, world, tmp_path):
    fam = _family(client)
    js = client.get(f"/api/demo/families/{fam['id']}/val").json()           # no model: stored "val" designs only
    assert js["source"] == "family" and [e["design"] for e in js["examples"]] == ["d000002"]
    # the run's shards are gone (another machine): the family's files with the run's val_fraction
    js2 = client.get(f"/api/demo/families/{fam['id']}/val", params={"model": world["runs"]["elsewhere"]}).json()
    js1 = client.get(f"/api/demo/families/{fam['id']}/val", params={"model": world["runs"]["fake"]}).json()
    assert js2["source"] == "family" and js2["examples"] == js1["examples"]
    assert client.get(f"/api/demo/families/{fam['id']}/val", params={"model": str(tmp_path)}).status_code == 403
    assert client.get("/api/demo/families/nope/val").status_code == 404


def test_val_examples_freq_indices(world):
    fam = dm.Family(id="f", name="f", family="", profile="", files=[world["shard"]],
                    meta=dm.read_shard_meta(world["shard"]),
                    designs=[{"id": "d000002", "file": world["shard"], "split": "val", "params": [0.0] * 8,
                              "freqs": [1.0, 2.0]}])
    js = dm.val_examples(fam, {"data": {"freq_indices": [1]}})
    assert js["examples"][0]["frequencies_hz"] == [2.0]
    assert dm.val_examples(fam, {"data": {"val_splits": ["test"]}})["examples"] == []
