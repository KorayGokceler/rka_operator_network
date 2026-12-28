"""/api/demo confidence: background calibration on the validation designs, the assessment of a prediction, staleness,
ensemble / anchor-draw spreads, and that none of it disturbs the shown prediction."""
from __future__ import annotations

import json
import shutil
import time

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from backend.tests.test_demo import FREQS, _write_run, _write_shard
from backend.tests.test_demo_abupt import DATA, FakeAbupt, _save_run

torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")

N_VAL = 10


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("democonf")
    shard = root / "shards" / "tiny.h5"
    _write_shard(shard, n_designs=14)
    with h5py.File(shard, "r+") as f:
        for i in range(14):
            f["designs"][f"d{i:06d}"].attrs["split"] = "val" if i < N_VAL else "train"
    glob_ = str(root / "shards" / "*.h5")
    models = root / "models"
    _write_run(models / "single", glob_)
    for i in range(2):
        _write_run(models / "ens" / f"m{i}", glob_)
        ck = next((models / "ens" / f"m{i}").glob("*.ckpt"))
        d = torch.load(ck, weights_only=False)
        g = torch.Generator().manual_seed(i)
        d["state_dict"] = {k: v + 0.02 * i * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                           for k, v in d["state_dict"].items()}
        torch.save(d, ck)
    _save_run(models / "abupt", {"data": dict(DATA, shards=glob_), "model": {"arch": "abupt", "dim": 8}}, FakeAbupt())
    return dict(root=root, shard=shard, models=models)


@pytest.fixture
def client(world, tmp_path, monkeypatch):
    import rka_surrogate.inference as inf
    real = inf.build_model
    monkeypatch.setattr(inf, "build_model", lambda mc: FakeAbupt(**mc) if mc.get("arch") == "abupt" else real(mc))
    shutil.copytree(world["models"], tmp_path / "models")
    s = make_settings(tmp_path, dataset_dirs=[world["root"] / "shards"], model_dirs=[tmp_path / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        c.models = (tmp_path / "models").resolve()
        c.fid = c.get("/api/demo/families").json()["families"][0]["id"]
        yield c


def _status(client, run):
    r = client.get(f"/api/demo/families/{client.fid}/confidence", params={"model": str(run)})
    assert r.status_code == 200, r.text
    return r.json()


def _calibrate(client, run, timeout=100):
    r = client.post("/api/demo/confidence/calibrate", json={"family": client.fid, "model": str(run)})
    assert r.status_code == 202, r.text
    t0 = time.time()
    while (s := _status(client, run))["job"]["status"] == "running":
        assert time.time() - t0 < timeout
        time.sleep(0.05)
    return s


def _body(client, run, **kw):
    return {**{"family": client.fid, "model": str(run), "params": {"sweep_deg": 1.0}, "frequency_hz": FREQS[1],
               "phi_deg": 30.0, "pol": "theta"}, **kw}


def _confidence(client, run, **kw):
    r = client.post("/api/demo/confidence", json=_body(client, run, **kw))
    assert r.status_code == 200, r.text
    return r.json()


def _predict(client, run, **kw):
    r = client.post("/api/demo/predict", json=_body(client, run, want_rcs=True, want_vertices=False, **kw))
    assert r.status_code == 200
    return dm.unpack(r.content)


@pytest.mark.parametrize("name,spread", [("single", ("none", 1)), ("ens/m0", ("members", 2)), ("abupt", ("anchor_draws", 4))])
def test_calibrate_then_assess(client, name, spread):
    run = client.models / name
    s = _status(client, run)
    assert s["status"] == "none" and s["n_val_designs"] == N_VAL and s["min_designs"] == 5 and s["job"] is None
    un = _confidence(client, run)
    assert un["status"] == "none" and un["confidence"] is None               # never an uncalibrated number
    before, arr0 = _predict(client, run)

    s = _calibrate(client, run)
    assert s["job"]["status"] == "done" and s["job"]["done"] == s["job"]["total"] == N_VAL * len(FREQS)
    assert s["status"] == "ok" and s["info"]["n_designs"] == N_VAL
    assert (s["info"]["spread"]["kind"], s["info"]["spread"]["n"]) == spread
    assert s["info"]["cross_check"]["n_designs"] == N_VAL
    assert (run / "confidence.json").is_file()

    out = _confidence(client, run)
    c = out["confidence"]
    assert out["status"] == "ok" and out["phi_deg"] == 30.0 and out["pol"] == "theta"
    assert c["phi_deg"] == before["rcs"]["phi_deg"] and len(c["band_db"]) == len(c["phi_deg"])
    assert all(b > 0 for b in c["band_db"]) and c["rms_bound_db"] > 0 and c["current"]["rel_err_bound"] > 0
    assert 0 <= c["score"] <= N_VAL / (N_VAL + 1) + 1e-3 and c["n_designs"] == N_VAL
    # the shown prediction is the same as before the samples were drawn
    after, arr1 = _predict(client, run)
    np.testing.assert_allclose(after["rcs"]["co_dbsm"], before["rcs"]["co_dbsm"], atol=1e-3)
    np.testing.assert_allclose(arr1["current"], arr0["current"], rtol=1e-3, atol=1e-5)


def test_calibration_uses_the_shown_prediction_and_the_stored_label(client, world, monkeypatch):
    from rka_surrogate import confidence as cf
    run = client.models / "abupt"
    got = {}
    fit = cf.Calibration.fit.__func__

    def spy(cls, curves, *a, **kw):
        got["curves"] = curves
        return fit(cls, curves, *a, **kw)
    monkeypatch.setattr(cf.Calibration, "fit", classmethod(spy))
    assert _calibrate(client, run)["status"] == "ok"
    c = next(c for c in got["curves"] if c.design == "d000003" and c.freq_hz == FREQS[1] and c.pol == 1)
    with h5py.File(world["shard"]) as f:
        names = [str(x) for x in f.attrs["param_names"].astype(str)]
        g = f["designs"]["d000003"]
        params = dict(zip(names, map(float, g.attrs["params"])))
        lab = 10 * np.log10(np.asarray(g["sigma_m2"][1])[:, 1, 1])
    np.testing.assert_allclose(c.label_db, lab, atol=1e-4)
    meta, _ = _predict(client, run, params=params, pol="phi")
    np.testing.assert_allclose(c.pred_db, np.maximum(meta["rcs"]["co_dbsm"], -120), atol=2e-3)
    assert c.dist > 0 and len(c.currents) == 3 and all(s.spread > 0 for s in c.currents)
    # relative error of a current = coef_rel_l2 of the comparison view on the same design
    body = _body(client, run, params=params, pol="phi", reference=True, want_rcs=False, phi_deg=c.currents[0].phi_deg)
    m, _ = dm.unpack(client.post("/api/demo/predict", json=body).content)
    hit = [s for s in c.currents if m["diff"]["available"] and abs(s.phi_deg - m["diff"]["phi_deg"]) < 1e-6]
    assert hit and hit[0].rel_err == pytest.approx(m["diff"]["coef_rel_l2"], rel=1e-3)


def test_moving_phi_reuses_the_cut_samples(client):
    run = client.models / "abupt"
    _calibrate(client, run)
    a = _confidence(client, run)["confidence"]
    (svc,) = dm._SERVICES.values()
    pred = svc._predictors[str(run)]
    n = []
    orig = pred.predict
    pred.predict = lambda *x, **k: (n.append(len(x[4])), orig(*x, **k))[1]
    b = _confidence(client, run, phi_deg=90.0)["confidence"]
    assert n == [1, 1, 1, 1]                                                  # the current at φ only, four draws
    assert b["band_db"] == a["band_db"] and b["score"] == a["score"] and b["current"]["phi_deg"] == 90.0


def test_a_dropped_request_goes_on_where_it_stopped(client):
    run = client.models / "abupt"
    _calibrate(client, run)
    (svc,) = dm._SERVICES.values()
    full = svc.confidence(client.fid, str(run), {"sweep_deg": 2.0}, FREQS[0], 30.0, "theta")["confidence"]
    pred = svc._predictors[str(run)]
    pred._sigma_samples.clear()
    calls = iter([False, True])
    with pytest.raises(dm.Cancelled):
        svc.confidence(client.fid, str(run), {"sweep_deg": 2.0}, FREQS[0], 30.0, "theta", lambda: next(calls))
    assert [len(x) for x in pred._sigma_samples.values()] == [2]
    assert svc.confidence(client.fid, str(run), {"sweep_deg": 2.0}, FREQS[0], 30.0, "theta")["confidence"] == full


def test_outside_the_calibrated_range(client):
    run = client.models / "single"
    _calibrate(client, run)
    spec = client.get("/api/demo/families").json()["families"][0]["params"]
    corner = _confidence(client, run, params={p["name"]: p["hi"] for p in spec})["confidence"]
    assert corner["outside"] == ["shape"] and corner["level"] == "outside" and corner["dist"] > corner["max_dist"]
    f = _confidence(client, run, frequency_hz=4e9)["confidence"]
    assert "frequency" in f["outside"]


def test_new_weights_make_the_calibration_stale(client):
    run = client.models / "single"
    _calibrate(client, run)
    ck = next(run.glob("*.ckpt"))
    d = torch.load(ck, weights_only=False)
    k = next(k for k, v in d["state_dict"].items() if v.is_floating_point())
    d["state_dict"][k] = d["state_dict"][k] + 1.0
    torch.save(d, ck)
    assert _status(client, run)["status"] == "stale"
    assert _confidence(client, run)["confidence"] is None


def test_a_calibration_is_not_used_for_another_family_or_when_broken(client):
    run = client.models / "single"
    _calibrate(client, run)
    p = run / "confidence.json"
    d = json.loads(p.read_text())
    d["info"]["family"] = "other"
    p.write_text(json.dumps(d))
    assert _status(client, run)["status"] == "none"
    p.write_text("{")
    assert _status(client, run)["status"] == "none"


def test_read_only_run_folder_falls_back_to_the_cache(client, monkeypatch):
    from rka_surrogate import confidence as cf
    run = client.models / "single"
    save = cf.Calibration.save

    def ro(self, path):
        if str(path).startswith(str(run)):
            raise PermissionError("read-only")
        return save(self, path)
    monkeypatch.setattr(cf.Calibration, "save", ro)
    assert _calibrate(client, run)["status"] == "ok"
    assert not (run / "confidence.json").exists() and _confidence(client, run)["status"] == "ok"


def test_status_never_says_done_without_the_result(client, monkeypatch):
    """The calibration ends while the status request is being answered."""
    run = client.models / "single"
    jobs = client.app.state.demo_calibrations = {(client.fid, str(run)): {"status": "running", "done": 1, "total": 2, "error": None}}
    real = dm.DemoService.confidence_status

    def ends_meanwhile(self, fid, r):
        out = real(self, fid, r)
        jobs[(fid, r)]["status"] = "done"
        return out
    monkeypatch.setattr(dm.DemoService, "confidence_status", ends_meanwhile)
    s = _status(client, run)
    assert s["status"] == "none" and s["job"]["status"] == "running"          # so the page asks again
    assert _status(client, run)["job"]["status"] == "done"


def test_too_few_validation_designs(client, monkeypatch):
    run = client.models / "single"
    real = dm.val_examples
    monkeypatch.setattr(dm, "val_examples", lambda *a, **k: (lambda r: {**r, "examples": r["examples"][:3]})(real(*a, **k)))
    s = _calibrate(client, run)
    assert s["job"]["status"] == "failed" and "en az 5" in s["job"]["error"] and "bulunan: 3" in s["job"]["error"]
    assert s["status"] == "none" and s["n_val_designs"] == 3


def test_requests_are_checked(client, tmp_path):
    bad = str(tmp_path)
    assert client.post("/api/demo/confidence", json=_body(client, bad)).status_code == 403
    assert client.post("/api/demo/confidence/calibrate", json={"family": client.fid, "model": bad}).status_code == 403
    assert client.get(f"/api/demo/families/{client.fid}/confidence", params={"model": bad}).status_code == 403
    run = str(client.models / "single")
    assert client.get("/api/demo/families/nope/confidence", params={"model": run}).status_code == 404
