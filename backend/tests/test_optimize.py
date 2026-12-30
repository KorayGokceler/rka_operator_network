"""/api/optimize on both kinds of design family, and the solver check of its result (mock solver)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app import optimize as op
from backend.app.main import create_app
from backend.tests import test_demo as td
from backend.tests import test_demo_uav as tu
from backend.tests.conftest import make_settings

torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("opt")
    td._write_shard(root / "shards" / "tiny.h5")
    tu._write_uav(root / "shards" / "uav.h5")
    return {"root": root, "settings": make_settings(root / "app", dataset_dirs=[root / "shards"], model_dirs=[root / "models"]),
            "morph": td._write_run(root / "models" / "tiny", str(root / "shards" / "tiny.h5")),
            "uav": tu._save_run(root / "models" / "uav", {"data": dict(tu.DATA, shards=str(root / "shards" / "uav.h5")), "model": dict(tu.ABUPT)})}


@pytest.fixture(scope="module")
def client(world):
    dm._SERVICES.clear()
    with TestClient(create_app(world["settings"])) as c:
        yield c
    dm._SERVICES.clear()


@pytest.fixture(scope="module")
def fams(client):
    return {f["kind"]: f for f in client.get("/api/demo/families").json()["families"]}


def _body(fam, **kw):
    ps = fam["params"][:3]
    return {"family": fam["id"], "model": fam["models"][0]["path"], "variables": [{k: p[k] for k in ("name", "lo", "hi")} for p in ps],
            "frequencies_hz": fam["frequencies_hz"][:2], "polarizations": ["theta", "phi"], "phi_from": 0, "phi_to": 60, "phi_step": 30,
            "population": 6, "generations": 3, "patience": 0, "max_coverage": None, **kw}


def _finish(client, rid, timeout=100.0):
    t0 = time.monotonic()
    while (r := client.get(f"/api/optimize/runs/{rid}").json())["state"] == "running":
        assert time.monotonic() - t0 < timeout, r
        time.sleep(0.05)
    return r


def _start(client, body):
    r = client.post("/api/optimize/runs", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_morph_family_search_and_solver_check(client, world, fams):
    fam = fams["morph"]
    body = _body(fam, name="deneme", min_volume_ratio=0.9)
    rid = _start(client, body)
    assert client.post("/api/optimize/runs", json=body).status_code == 409         # one at a time
    r = _finish(client, rid)
    assert r["state"] == "done", r["error"]
    assert r["generation"] == 3 and r["evaluated"] == r["total"] == 6 + 2 * 4 and len(r["history"]) == 3
    best = [h["best_dbsm"] for h in r["history"]]
    assert best == sorted(best, reverse=True) and r["best"]["value_dbsm"] <= r["base"]["value_dbsm"] + 1e-9
    fixed = [p["name"] for p in fam["params"][3:]]
    for t in r["top"]:
        assert t["volume"] >= 0.9 * r["base"]["volume"] * (1 - 1e-6)
        assert all(t["params"][n] == 0.0 for n in fixed)                            # not a variable: stays as it was
    # the number shown is the statistic of the live page's own curves
    svc = dm.get_service(world["settings"])
    c = np.array(r["best"]["curves"])
    assert c.shape == (2, 2, 3) and r["phi_deg"] == [0, 30, 60]
    assert op.statistic_dbsm(10 ** (c / 10), "mean") == pytest.approx(r["best"]["value_dbsm"], abs=2e-3)
    meta, _ = dm.unpack(svc.predict(fam["id"], fam["models"][0]["path"], r["best"]["params"], td.FREQS[1], 30.0, "phi"))
    i = meta["rcs"]["phi_deg"].index(30.0)
    assert meta["rcs"]["co_dbsm"][i] == pytest.approx(c[1, 1, 1], abs=2e-2)
    assert len(svc.predictor(fam["models"][0]["path"])._items) <= 1                 # the search leaves nothing behind

    # solver check of the start design and the best one
    n = r["best"]["n"]
    v = client.post(f"/api/optimize/runs/{rid}/verify", json={"designs": [0, n]})
    assert v.status_code == 200, v.text
    t0 = time.monotonic()
    while True:
        vs = client.get(f"/api/optimize/runs/{rid}").json()["verifications"]
        if all(x["state"] == "completed" for x in vs):
            break
        assert time.monotonic() - t0 < 60 and not any(x["state"] == "failed" for x in vs), vs
        time.sleep(0.1)
    assert [x["n"] for x in vs] == [0, n] and all(len(x["jobs"]) == 2 for x in vs)
    for x in vs:
        assert np.array(x["curves"]).shape == (2, 2, 3) and x["model_dbsm"] is not None
        rcs = client.get(f"/api/jobs/{x['jobs'][0]}/results/rcs", params={"tx": "phi", "rx": "phi"}).json()
        assert rcs["sigma_dbsm"] == pytest.approx(x["curves"][0][1], abs=1e-2)
    again = client.post(f"/api/optimize/runs/{rid}/verify", json={"designs": [n]}).json()
    assert len(again["verifications"]) == 2                                          # not solved twice
    # a restart keeps the run; one that was running is marked as stopped
    data = json.loads((op.get_optimizer(world["settings"]).get(rid).folder / "run.json").read_text())
    assert data["state"] == "done"
    data.update(state="running")
    folder = world["root"] / "other" / "optimizations" / rid
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(data))
    o = op.Optimizer(world["root"] / "other").get(rid)
    assert (o.data["state"], o.data["reason"]) == ("stopped", "restart")
    assert client.delete(f"/api/optimize/runs/{rid}").status_code == 200
    assert client.get(f"/api/optimize/runs/{rid}").status_code == 404


def test_remeshed_family_target_and_stop(client, fams):
    fam = fams["remesh"]
    span = next(p for p in fam["params"] if p["name"] == "span")
    body = _body(fam, variables=[{k: span[k] for k in ("name", "lo", "hi")}], goal="target", target_dbsm=0.0, statistic="max",
                 population=4, generations=2, frequencies_hz=fam["frequencies_hz"], polarizations=["theta"])
    r = _finish(client, _start(client, body))
    assert r["state"] == "done", r["error"]
    assert r["best"]["score"] == pytest.approx(abs(r["best"]["value_dbsm"]))
    assert {t["params"]["camera_d"] for t in r["top"]} == {r["base"]["params"]["camera_d"]}
    # stop: ends soon and keeps what it has
    rid = _start(client, dict(body, population=40, generations=50))
    while client.get(f"/api/optimize/runs/{rid}").json()["evaluated"] < 2:
        time.sleep(0.05)
    t0 = time.monotonic()
    client.post(f"/api/optimize/runs/{rid}/stop")
    r = _finish(client, rid, 20)
    assert (r["state"], r["reason"]) == ("stopped", "user") and r["best"] and time.monotonic() - t0 < 10
    client.delete(f"/api/optimize/runs/{rid}")


def test_requests_that_make_no_sense(client, fams):
    fam = fams["morph"]
    p = fam["params"][0]
    for bad in ({"goal": "target"}, {"variables": [{"name": "nope", "lo": 0, "hi": 1}]}, {"phi_from": 50, "phi_to": 10}, {"phi_to": 500},
                {"variables": [{"name": p["name"], "lo": p["lo"] * 3, "hi": p["hi"]}]}, {"frequencies_hz": [1e12]},
                {"variables": [{"name": p["name"], "lo": 1, "hi": 1}]}, {"population": 400, "generations": 500}):
        r = client.post("/api/optimize/runs", json=_body(fam, **bad))
        if r.status_code == 200:                      # found out when the angles are laid out
            r = _finish(client, r.json()["id"])
            assert r["state"] == "failed" and r["error"], bad
        else:
            assert r.status_code == 422, (bad, r.text)
    assert client.post("/api/optimize/runs", json=_body(fam, model="/etc")).status_code == 403


def test_coverage_keeps_the_search_near_the_training_designs(client, world, fams):
    svc = dm.get_service(world["settings"])
    fam = svc.families[fams["morph"]["id"]]
    c = op.Coverage(fam)
    train = [d for d in fam.designs if d["split"] != "test"]
    assert c(np.array(train[0]["params"])) == pytest.approx(0.0, abs=1e-12)
    assert c(fam.meta.hi) > 1.5
    body = _body(fams["morph"], max_coverage=1.0, population=8, variables=[{k: p[k] for k in ("name", "lo", "hi")} for p in fams["morph"]["params"]])
    r = _finish(client, _start(client, body))
    assert r["state"] == "done", r["error"]
    assert all(t["coverage"] <= 1.0 for t in r["top"])
