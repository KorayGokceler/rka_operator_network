"""A model prediction outside the trained range is refused unless asked for, and stays marked."""
from __future__ import annotations

from backend.app import demo as dm

from .test_demo import FREQS, _family, client, world  # noqa: F401  (fixtures: a tiny data set and run)


def test_outside_is_refused_then_marked(client, world):  # noqa: F811
    fam = _family(client)
    body = {"family": fam["id"], "model": world["run"], "params": {}, "frequency_hz": 1.5 * FREQS[1], "phi_deg": 0.0,
            "want_rcs": False}
    r = client.post("/api/demo/predict", json=body)
    assert r.status_code == 422 and "eğitildiği aralığın dışında" in r.json()["detail"]
    r = client.post("/api/demo/predict", json=dict(body, allow_extrapolation=True))
    assert r.status_code == 200, r.text
    d = dm.unpack(r.content)[0]["domain"]
    assert d["status"] == "outside" and d["reasons"][0]["code"] == "frequency" and d["accuracy"] is None
    inside = dm.unpack(client.post("/api/demo/predict", json=dict(body, frequency_hz=FREQS[1])).content)[0]["domain"]
    assert inside["status"] != "outside"
    far = dict(body, frequency_hz=FREQS[1], params={"sweep_deg": 99.0})
    assert client.post("/api/demo/predict", json=far).status_code == 422
