"""Applicability domain of the surrogate (backend/app/demo_domain.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from backend.app.demo_domain import accuracy, domain, refusal


def _family():
    lo, hi = np.array([0.0, -1.0]), np.array([10.0, 1.0])
    designs = [{"params": np.array([a, b]), "split": "train"} for a in np.linspace(0, 10, 5) for b in np.linspace(-1, 1, 5)]
    meta = SimpleNamespace(param_names=["sweep_deg", "span_scale"], lo=lo, hi=hi, freqs=np.array([1e9, 2e9]))
    return SimpleNamespace(meta=meta, designs=designs)


def _ask(params, f, run=None):
    fam = _family()
    vec = np.clip([params.get("sweep_deg", 5.0), params.get("span_scale", 0.0)], fam.meta.lo, fam.meta.hi)
    return domain(fam, params, f, run, vec)


def test_inside_the_band_and_box():
    d = _ask({"sweep_deg": 5.0}, 2e9)
    assert d["status"] == "inside" and d["reasons"] == [] and d["accuracy"] is None and d["ensemble_spread_db"] is None


def test_one_and_a_half_times_the_upper_frequency_is_outside():
    d = _ask({}, 3e9)
    assert d["status"] == "outside" and [r["code"] for r in d["reasons"]] == ["frequency"]
    assert "3 GHz (eğitim 1–2 GHz)" in refusal(d)
    assert _ask({}, 2.06e9)["status"] == "edge"


def test_a_parameter_outside_its_box():
    d = _ask({"sweep_deg": 12.0}, 1.5e9)
    assert d["status"] == "outside"
    assert d["reasons"][0]["code"] == "parameter" and d["reasons"][0]["name"] == "sweep_deg"
    assert "sweep_deg = 12" in refusal(d)


def test_card_gives_limits_and_measured_accuracy(tmp_path):
    card = {"domain": {"frequency_hz": [1e9, 1.2e9]}, "metrics": {"test": {"rms_db": 1.5, "n_designs": 8}}}
    (tmp_path / "MODEL_CARD.json").write_text(json.dumps(card))
    d = _ask({}, 2e9, str(tmp_path))
    assert d["status"] == "outside" and d["accuracy"]["rms_db"] == 1.5 and d["frequency_hz"] == [1e9, 1.2e9]
    assert accuracy({"metrics": {"test": "not measured"}}) is None and accuracy(None) is None
