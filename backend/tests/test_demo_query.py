"""/api/demo with decoders that evaluate a learned part at every RWG: xattn and the AB-UPT query decoder
(model.decoder=query, docs/arsiv/SURROGATE_RESEARCH.md 4e). The stored run config says data.fine_features=false: the demo must
still build rwg_feat of all RWGs (inference_data_cfg) and decode all RWGs; currents and the σ cut must be finite.
The query case skips while RcsOperator does not accept decoder="query" (parallel model package)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from backend.tests.test_demo import FREQS, _write_shard

torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")

DECODERS = ("xattn", "query")


def _write_run(run: Path, shard_glob: str, decoder: str) -> bool:
    from rka_surrogate.model import RcsOperator
    cfg = {
        "data": {"shards": shard_glob, "token_budget": 96, "token_method": "auto", "interp_k": 4, "knn": 8,
                 "sharp_deg": 30.0, "anchors": None, "fine_features": False},
        "model": {"dim": 16, "n_blocks": 1, "n_heads": 2, "rff_dim": 8, "head_dim": 16, "head_layers": 1,
                  "cond_dim": 8, "backbone": "anchor", "n_anchors": 32, "exc_chunk": 8, "decoder": decoder},
    }
    torch.manual_seed(0)
    try:
        model = RcsOperator(**cfg["model"])
    except ValueError:
        return False
    for p in model.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               run / "best-epoch=0-val_loss=1.0000.ckpt")
    return True


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("demoq")
    shards = root / "shards"
    v0, t, rwg, coeffs, cidx = _write_shard(shards / "tiny.h5", n_designs=3)
    runs = {}
    for dec in DECODERS:
        run = root / "models" / f"run_{dec}"
        if _write_run(run, str(shards / "*.h5"), dec):
            runs[dec] = str(run.resolve())
    return dict(root=root, t=t, runs=runs)


@pytest.fixture
def client(world, tmp_path):
    s = make_settings(tmp_path, dataset_dirs=[world["root"] / "shards"], model_dirs=[world["root"] / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        yield c


@pytest.mark.parametrize("dec", DECODERS)
def test_predict_fine_decoders(client, world, dec):
    if dec not in world["runs"]:
        pytest.skip(f"RcsOperator does not accept decoder={dec!r} yet")
    run = world["runs"][dec]
    fams = client.get("/api/demo/families").json()["families"]
    assert len(fams) == 1
    fam = fams[0]
    listed = {m["path"]: m for m in fam["models"]}
    assert listed[run]["decoder"] == dec
    nt = world["t"].shape[0]
    body = {"family": fam["id"], "model": run, "params": {"sweep_deg": 3.0, "nose_scale": 0.05},
            "frequency_hz": FREQS[1], "phi_deg": 30.0, "pol": "theta", "want_rcs": True, "reference": False}
    r = client.post("/api/demo/predict", json=body)
    assert r.status_code == 200, r.text
    meta, arr = dm.unpack(r.content)
    assert meta["model"]["decoder"] == dec
    cur = arr["current"].astype(np.float64)
    assert cur.size == nt and np.all(np.isfinite(cur)) and meta["current"]["max"] > 0
    assert np.isfinite(meta["current"]["max"])
    rcs = meta["rcs"]
    assert len(rcs["co_dbsm"]) == len(fam["phi_deg"]) and all(x is not None for x in rcs["co_dbsm"] + rcs["cross_dbsm"])
    assert meta["timings"]["encode_cached"] is False
    # the per-design features (incl. rwg_feat of all RWGs) were built with the fine path
    (svc,) = dm._SERVICES.values()
    pred = svc._predictors[run]
    plan = pred.plans[fam["id"]]
    assert plan.fine
    it = next(iter(pred._items.values()))
    assert it["rwg_feat"].shape[0] == it["rwg_tri_plus"].size
    assert it["tok_rwg"].dtype == np.int64 and it["tok_rwg"].shape == (it["tok_feat"].shape[0],)
    assert not any(k.startswith("q_") for k in it)
    # another incidence angle: trunk embedding re-used, a different finite current
    r2 = client.post("/api/demo/predict", json=dict(body, phi_deg=90.0, want_rcs=False, want_vertices=False))
    meta2, arr2 = dm.unpack(r2.content)
    assert meta2["timings"]["encode_cached"] is True
    cur2 = arr2["current"].astype(np.float64)
    assert np.all(np.isfinite(cur2)) and not np.allclose(cur2, cur)


@pytest.mark.parametrize("dec", DECODERS)
def test_memoised_trunk_matches_fresh(client, world, dec, monkeypatch):
    """The demo memoises the trunk (and, for decoder=query, the per-design query decoding) across excitation chunks
    and requests: the σ cut and the current must equal one un-memoised forward over all excitations."""
    if dec not in world["runs"]:
        pytest.skip(f"RcsOperator does not accept decoder={dec!r} yet")
    run = world["runs"][dec]
    fam = client.get("/api/demo/families").json()["families"][0]
    monkeypatch.setattr(dm, "EXC_CHUNK_CPU", 2)                                      # several forward passes per cut
    assert len(fam["phi_deg"]) > 2
    body = {"family": fam["id"], "model": run, "params": {"sweep_deg": 2.0, "nose_scale": 0.02},
            "frequency_hz": FREQS[1], "phi_deg": 45.0, "pol": "phi", "want_rcs": True, "reference": False}
    meta_a, arr_a = dm.unpack(client.post("/api/demo/predict", json=body).content)
    meta_b, arr_b = dm.unpack(client.post("/api/demo/predict", json=body).content)   # fully cached
    assert meta_b["timings"]["encode_cached"] is True
    (svc,) = dm._SERVICES.values()
    svc._predictors[run]._h = None
    monkeypatch.setattr(dm, "EXC_CHUNK_CPU", 100000)                                 # one pass, nothing re-used
    meta_c, arr_c = dm.unpack(client.post("/api/demo/predict", json=body).content)
    for meta, arr in ((meta_a, arr_a), (meta_b, arr_b)):
        np.testing.assert_allclose(arr["current"], arr_c["current"], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(meta["rcs"]["co_dbsm"], meta_c["rcs"]["co_dbsm"], atol=1e-3)
        np.testing.assert_allclose(meta["rcs"]["cross_dbsm"], meta_c["rcs"]["cross_dbsm"], atol=1e-3)
