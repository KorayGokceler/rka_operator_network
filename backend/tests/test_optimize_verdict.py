"""The verdict of a checked design: predicted against solved, the limit, and what identifies the search."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from backend.app import optimize as op
from backend.tests.test_optimize import _body, _finish, _start, client, fams, world  # noqa: F401  (fixtures)
from rka_py.geometry.shapes import icosphere


def test_verdict_takes_the_request_limit_then_the_model_card():
    assert op.verdict(-10.0, -12.0, None, None) == {"difference_db": 2.0, "limit_db": None, "limit_source": None, "agrees": None}
    assert op.verdict(-10.0, -12.0, None, 2.5)["agrees"] is True and op.verdict(-10.0, -12.0, None, 2.5)["limit_source"] == "model_card"
    assert op.verdict(-10.0, -12.0, 1.0, 2.5)["agrees"] is False
    assert op.verdict(None, -12.0, 1.0, None)["agrees"] is None


def test_subdivision_halves_the_edges_of_the_same_surface():
    v, t = icosphere(0.5, 1)
    v2, t2 = op.subdivide(v, t)
    assert t2.shape[0] == 4 * t.shape[0] and v2.shape[0] == v.shape[0] + 3 * t.shape[0] // 2
    area = lambda v, t: np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum() / 2
    edge = lambda v, t: max(np.linalg.norm(v[t[:, i]] - v[t[:, (i + 1) % 3]], axis=1).max() for i in range(3))
    assert area(v2, t2) == pytest.approx(area(v, t)) and edge(v2, t2) == pytest.approx(edge(v, t) / 2)


def _verified(client, rid, body):  # noqa: F811  (client is the imported fixture)
    r = client.post(f"/api/optimize/runs/{rid}/verify", json=body)
    assert r.status_code == 200, r.text
    t0 = time.monotonic()
    while True:
        vs = client.get(f"/api/optimize/runs/{rid}").json()["verifications"]
        if all(x["state"] == "completed" and x.get("refined", {}).get("state", "completed") == "completed" for x in vs):
            return vs
        assert time.monotonic() - t0 < 90, vs
        time.sleep(0.1)


def test_a_wrong_prediction_does_not_agree(client, world, fams):  # noqa: F811
    fam = fams["morph"]
    # the stand-in solver knows nothing of the model: its values differ by far more than this limit
    r = _finish(client, _start(client, _body(fam, limit_db=1e-6, generations=2, population=4,
                                             frequencies_hz=fam["frequencies_hz"][:1], polarizations=["theta"])))
    assert r["state"] == "done" and r["model_accuracy"] is None
    assert len(r["model_sha256"]) == 64 and len(r["dataset_sha256"]) == 64
    n = r["best"]["n"]
    vs = _verified(client, r["id"], {"designs": [0, n], "refine": True})
    for v in vs:
        assert v["agrees"] is False and v["limit_source"] == "request"
        assert v["difference_db"] == pytest.approx(v["model_dbsm"] - v["solver_dbsm"])
    best = next(v for v in vs if v["n"] == n)
    assert best["refined"]["change_db"] == pytest.approx(best["refined"]["solver_dbsm"] - best["solver_dbsm"])
    assert "refined" not in next(v for v in vs if v["n"] == 0)
    stored = json.loads((op.get_optimizer(world["settings"]).get(r["id"]).folder / "run.json").read_text())
    assert stored["solver_version"].endswith("-mock") and stored["model_sha256"] == r["model_sha256"]
    assert stored["verifications"][0]["agrees"] is False


def test_without_a_limit_there_is_no_verdict(client, fams):  # noqa: F811
    fam = fams["morph"]
    r = _finish(client, _start(client, _body(fam, generations=2, population=4, frequencies_hz=fam["frequencies_hz"][:1],
                                             polarizations=["theta"])))
    (v,) = _verified(client, r["id"], {"designs": [0]})
    assert v["agrees"] is None and v["limit_db"] is None and v["difference_db"] is not None
