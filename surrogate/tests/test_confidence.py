"""Conformal confidence (rka_surrogate.confidence): weights and quantiles by hand, coverage over repeated synthetic
studies, monotone scale, domain check, storage, and the collection of predictions from real (untrained) runs."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rka_surrogate import confidence as cf
from rka_surrogate.confidence import Calibration, CurrentSample, Curve, ErrorModel, HierarchicalConformal, ScaleModel

PHI = np.arange(0.0, 181.0, 5.0)


def make_curves(n_designs, seed=0, spread=True, noise=1.0, dist=None, freqs=(2e9, 3e9), prefix="d"):
    """Synthetic study: every design has its own error level (shared by all of its curves and angles), errors grow in
    the nulls; the spread follows the true local error scale up to a factor."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_designs):
        level = noise * math.exp(0.5 * rng.normal())
        d = float(rng.uniform(0.1, 0.4)) if dist is None else dist
        for f in freqs:
            for p in (0, 1):
                lab = -20 + 12 * np.cos(np.deg2rad(PHI) * rng.uniform(3, 9) + rng.uniform(0, 6)) + rng.normal(size=PHI.size)
                s = level * np.exp(0.06 * (lab.max() - lab))
                cur = [CurrentSample(float(a), float(0.1 * level * abs(rng.normal(1, 0.2))), 0.05 * level) for a in (30, 90, 150)]
                out.append(Curve(f"{prefix}{i}", f, p, PHI, lab + s * rng.normal(size=PHI.size),
                                 0.4 * s * np.exp(0.2 * rng.normal(size=PHI.size)) if spread else None, lab, None, d, cur))
    return out


# ------------------------------------------------------------------------------------------------ conformal layer
def test_hierarchical_weights_and_quantiles_by_hand():
    # K = 3 designs with 1, 2 and 4 scores: weights 1/4, 1/8, 1/16; 1/4 of the mass is at infinity
    s = np.array([5.0, 1.0, 9.0, 2.0, 3.0, 4.0, 6.0])
    h = HierarchicalConformal.fit(s, ["a", "b", "b", "c", "c", "c", "c"])
    assert h.scores.tolist() == [1, 2, 3, 4, 5, 6, 9]
    np.testing.assert_allclose(h.cum, np.cumsum([1 / 8, 1 / 16, 1 / 16, 1 / 16, 1 / 4, 1 / 16, 1 / 8]))
    assert h.quantile(0.125) == 1 and h.quantile(0.126) == 2 and h.quantile(0.75) == 9
    assert h.quantile(0.76) == math.inf                                    # three designs cannot support 76 %
    np.testing.assert_allclose(h.prob([0.5, 1.0, 5.0, 100.0]), [0, 1 / 8, 9 / 16, 3 / 4])


def test_one_score_per_design_is_ordinary_split_conformal():
    s = np.random.default_rng(0).exponential(size=19)
    h = HierarchicalConformal.fit(s, np.arange(19))
    assert h.quantile(0.9) == np.sort(s)[17]                               # ceil(0.9 * 20) = 18th smallest
    assert h.quantile(0.95) == s.max() and h.quantile(0.951) == math.inf


def test_thinned_scores_are_conservative():
    rng = np.random.default_rng(1)
    s, g = rng.exponential(size=20000), np.repeat(np.arange(40), 500)
    h = HierarchicalConformal.fit(s, g)
    assert h.scores.size <= cf.MAX_SCORES
    full = np.sort(s)
    for lv in (0.5, 0.8, 0.9):
        exact = full[int(np.searchsorted(np.arange(1, s.size + 1) / (41 * 500), lv - 1e-12))]
        assert exact <= h.quantile(lv) <= exact * 1.02
    t = np.linspace(0, 6, 50)
    exact = np.searchsorted(full, t, side="right") / (41 * 500)
    assert np.all(h.prob(t) <= exact + 1e-9) and np.all(h.prob(t) >= exact - 2e-3)


def test_angles_are_not_independent_samples():
    """Few designs with strongly correlated scores: pooling all angles as if independent undercovers new designs, the
    design-weighted quantile does not (mean over many repetitions of the study)."""
    rng = np.random.default_rng(2)
    cov = {"grouped": [], "pooled": []}
    for _ in range(1500):
        lev = np.exp(0.8 * rng.normal(size=10))                            # 9 calibration designs + 1 new one
        s = lev[:, None] * np.abs(rng.normal(size=(10, 60)))
        h = HierarchicalConformal.fit(s[:9].ravel(), np.repeat(np.arange(9), 60))
        cov["grouped"].append(np.mean(s[9] <= h.quantile(0.9)))
        cov["pooled"].append(np.mean(s[9] <= np.quantile(s[:9], 0.9)))
    assert 0.9 <= np.mean(cov["grouped"])                                  # theorem: 0.9 <= coverage <= 0.9 + 2 / 10
    assert np.mean(cov["pooled"]) < 0.89


# ------------------------------------------------------------------------------------------------ local scale
def test_scale_model_recovers_the_error_scale():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4000, 2))
    m = ScaleModel.fit(X, np.exp(0.7 * X[:, 0] + 0.3) * np.abs(rng.normal(size=4000)), np.full(4000, 0.05), [True, False])
    r = m.log_u(X) - 0.7 * X[:, 0]
    assert r.std() < 0.06


def test_spread_and_distance_never_lower_the_scale():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1000, 2))
    m = ScaleModel.fit(X, np.exp(-X[:, 0] + X[:, 1]), np.full(1000, 0.05), [True, True])     # feature 0 is misleading
    assert m.coef[0] == pytest.approx(0, abs=1e-8) and m.coef[1] > 0.5
    far = m.log_u(np.array([[0, X[:, 1].max()], [0, X[:, 1].max() + 3]]))
    assert far[1] > far[0] + 1                                                                # keeps growing outside
    free = ScaleModel.fit(X, np.exp(X[:, 1]), np.full(1000, 0.05), [False, False])
    a, b = free.log_u(np.array([[0, X[:, 1].max()], [0, X[:, 1].max() + 3]]))
    assert a == pytest.approx(b)                                                              # clipped otherwise


def test_constant_feature_is_ignored():
    X = np.stack([np.full(50, 21.7), np.linspace(0, 1, 50)], 1)
    m = ScaleModel.fit(X, np.exp(X[:, 1]), np.ones(50), [False, False])
    assert np.isfinite(m.log_u(X)).all()
    assert m.log_u([[30.0, 0.5]]) == pytest.approx(m.log_u([[21.7, 0.5]]))
    assert ScaleModel.from_dict(json.loads(json.dumps(m.to_dict()))).log_u(X) == pytest.approx(m.log_u(X))


# ------------------------------------------------------------------------------------------------ whole calibration
@pytest.mark.parametrize("n_designs,spread", [(10, True), (25, True), (25, False)])
def test_coverage_on_new_designs(n_designs, spread):
    """Repeated studies: error bars, curve bound, current bound and the score itself hold on designs never seen."""
    r = []
    for k in range(25):
        cal = Calibration.fit(make_curves(n_designs, seed=k, spread=spread))
        r.append(cf.evaluate(cal, make_curves(20, seed=1000 + k, spread=spread, prefix="t")))
    for key in ("coverage_point", "coverage_curve", "coverage_current"):
        c = np.mean([x[key] for x in r])
        assert 0.875 <= c <= 0.9 + 2 / (n_designs + 1) + 0.02, (key, c)      # cross-fitted scale: small slack
    for i, t in enumerate(cf.TOLERANCES_DB):
        p = np.mean([x["reliability"][i]["predicted"] for x in r])
        o = np.mean([x["reliability"][i]["observed"] for x in r])
        # the missing mass 1 / (K + 1) is never claimed: predicted <= observed up to the simulation noise
        assert o - 1.5 / (n_designs + 1) - 0.04 <= p <= o + 0.04, (t, p, o)


def test_confident_predictions_have_smaller_errors_and_raw_spread_is_not_enough():
    cal = Calibration.fit(make_curves(30, seed=5))
    r = cf.evaluate(cal, make_curves(60, seed=6))
    assert r["spearman_curve"] > 0.6 and r["spearman_point"] > 0.4
    assert r["rms_db_confident_half"] < 0.7 * r["rms_db"]
    assert r["raw_spread_coverage"] < 0.6 < 0.85 < r["coverage_point"]
    flat = ErrorModel.fit(np.zeros((30 * 4 * PHI.size, 1)), np.concatenate([c.errors() for c in make_curves(30, seed=5)]),
                          np.repeat([f"d{i}" for i in range(30)], 4 * PHI.size), [False])
    assert r["median_halfwidth_db"] < 0.8 * flat.bound(np.zeros((1, 1)), 0.9)[0]


def test_cross_check_needs_no_extra_designs():
    r = cf.cross_check(make_curves(40, seed=12))
    assert r["level"] == 0.9 and r["n_designs"] == 40 and 0.82 <= r["coverage_point"] <= 0.99
    assert cf.cross_check(make_curves(10))["level"] == 0.8 and cf.cross_check(make_curves(9)) is None


def test_assess_is_consistent_and_json_ready():
    curves = make_curves(20, seed=7)
    cal = Calibration.fit(curves)
    a = cal.assess(curves[0], current_phi=90.0, current_spread=0.05)
    json.dumps(a, allow_nan=False)
    p = [x[1] for x in a["prob_within"]]
    assert p == sorted(p) and all(0 <= x <= 20 / 21 + 1e-4 for x in p)
    assert a["score"] == dict(a["prob_within"])[a["tol_db"]] and a["level"] == cf.score_level(a["score"])
    assert a["band_level"] == 0.9 and len(a["band_db"]) == PHI.size and min(a["band_db"]) > 0
    assert a["current"]["rel_err_bound"] > 0 and a["n_designs"] == 20 and a["outside"] == []
    # more spread = less confidence, wider bars, larger bounds
    c = curves[0]
    worse = cal.assess(Curve(c.design, c.freq_hz, c.pol, c.phi_deg, c.pred_db, 5 * c.spread_db, dist=c.dist), 90.0, 0.5)
    assert worse["score"] < a["score"] and worse["rms_bound_db"] > a["rms_bound_db"]
    assert np.all(np.array(worse["band_db"]) > np.array(a["band_db"]))
    assert worse["current"]["rel_err_bound"] > a["current"]["rel_err_bound"]


def test_domain_check():
    curves = make_curves(15, seed=8)
    cal = Calibration.fit(curves)
    c = curves[0]

    def q(**kw):
        return cal.assess(Curve(**{**dict(design="q", freq_hz=c.freq_hz, pol=0, phi_deg=PHI, pred_db=c.pred_db,
                                          spread_db=c.spread_db, dist=c.dist), **kw}))
    assert q()["outside"] == []
    far = q(dist=cal.info["max_dist"] * 1.5)
    assert far["outside"] == ["shape"] and far["level"] == "outside"
    assert q(freq_hz=2.02e9)["outside"] == [] and q(freq_hz=2.5e9)["outside"] == ["frequency"]
    assert q(freq_hz=6e9, dist=9.0)["outside"] == ["shape", "frequency"]
    # no shape parameters: no shape check, everything else works
    free = Calibration.fit(make_curves(15, seed=8, dist=float("nan")))
    assert free.info["max_dist"] is None and free.assess(make_curves(1, dist=float("nan"))[0])["outside"] == []


def test_small_calibration_sets():
    with pytest.raises(ValueError, match="en az 5"):
        Calibration.fit(make_curves(4))
    a = Calibration.fit(make_curves(5)).assess(make_curves(1, seed=9)[0], 90.0, 0.05)
    assert a["band_level"] == 0.8 and all(b is not None for b in a["band_db"]) and a["rms_bound_db"] is not None
    assert Calibration.fit(make_curves(9)).band_level == 0.9
    assert max(x[1] for x in a["prob_within"]) <= 5 / 6 + 1e-4             # five designs never give 90 % confidence


def test_unlabelled_and_low_entries_are_ignored():
    c = make_curves(1)[0]
    lab = c.label_db.copy()
    lab[:3], lab[3] = np.nan, -95.0
    mask = np.ones(PHI.size, bool)
    mask[4] = False
    d = Curve("x", 2e9, 0, PHI, c.pred_db, c.spread_db, lab, mask)
    assert d.valid().sum() == PHI.size - 5 and d.errors().size == PHI.size - 5 and np.isfinite(d.rms())
    empty = Curve("y", 2e9, 0, PHI, c.pred_db, c.spread_db, np.full(PHI.size, np.nan))
    assert Calibration.fit(make_curves(6) + [empty]).info["n_designs"] == 6


def test_deep_null_prediction_stays_finite():
    curves = make_curves(8)
    cal = Calibration.fit(curves)
    p = curves[0].pred_db.copy()
    p[5] = -300.0                                                          # sigma = 0 -> 1e-30 floor of the backend
    a = cal.assess(Curve("q", 2e9, 0, PHI, p, curves[0].spread_db, dist=0.2))
    assert np.isfinite(np.array(a["band_db"], float)).all()


def test_store_and_load(tmp_path):
    curves = make_curves(12, seed=11)
    cal = Calibration.fit(curves, {"fingerprint": "abc"})
    p = cal.save(tmp_path / "confidence.json")
    back = Calibration.load(p)
    assert back.info == json.loads(json.dumps(cal.info)) and back.info["fingerprint"] == "abc"
    a, b = (x.assess(curves[3], 30.0, 0.04) for x in (cal, back))
    np.testing.assert_allclose(a["band_db"], b["band_db"], rtol=1e-4)
    assert a["level"] == b["level"] and a["score"] == pytest.approx(b["score"], abs=1e-3)
    (tmp_path / "old.json").write_text(json.dumps({"format": "rka-confidence", "version": 0}))
    with pytest.raises(ValueError):
        Calibration.load(tmp_path / "old.json")


def test_spread_must_match_the_calibration():
    cal = Calibration.fit(make_curves(8))
    with pytest.raises(ValueError, match="spread"):
        cal.assess(make_curves(1, spread=False)[0])
    with pytest.raises(ValueError, match="spread"):
        Calibration.fit(make_curves(8) + make_curves(8, spread=False, prefix="z"))


# ------------------------------------------------------------------------------------------------ helpers
def test_train_distance():
    tr = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 10.0]])
    assert cf.train_distance([0, 0], tr, [0, 0], [1, 10], k=3) == pytest.approx(2 / 3)
    assert cf.train_distance([0, 0], tr, [0, 0], [1, 10], k=1) == 0
    assert math.isnan(cf.train_distance([], np.zeros((0, 0)), [], []))


def test_members_and_spread_source(tmp_path):
    for m in ("m0", "m1", "m2"):
        (tmp_path / "ens" / m).mkdir(parents=True)
    (tmp_path / "single").mkdir()
    names = lambda r: [p.rsplit("/", 1)[1] for p in cf.run_members(str(r))]                     # noqa: E731
    assert names(tmp_path / "ens") == ["m0", "m1", "m2"]
    assert names(tmp_path / "ens" / "m1") == ["m1", "m0", "m2"]                                  # the chosen one first
    assert names(tmp_path / "single") == ["single"]
    assert cf.spread_source(["a", "b"], True)["kind"] == "members"
    assert cf.spread_source(["a"], True) == {"kind": "anchor_draws", "n": 4}
    assert cf.spread_source(["a"], False)["kind"] == "none"


def test_spreads_and_excitation_choice():
    assert cf.spread_db([np.ones(3)]) is None and cf.current_spread(np.ones((1, 4))) is None
    np.testing.assert_allclose(cf.spread_db([np.array([1.0]), np.array([10.0])]), [5.0])
    assert cf.current_spread(np.array([[1.0, 0.0], [1.0, 0.0]])) == 0
    pol = np.tile([0, 1], 20)
    c = np.arange(0, 40, 3)
    e = cf.pick_excitations(c, pol, 1, 4)
    assert e.size == 4 and np.all(pol[e] == 1) and set(e) <= set(c)


# ------------------------------------------------------------------------------------------------ real runs
RCS = {"dim": 16, "n_blocks": 1, "n_heads": 2, "rff_dim": 8, "head_dim": 16, "head_layers": 1, "cond_dim": 8}
ABUPT = {"arch": "abupt", "dim": 16, "n_heads": 2, "n_blocks": 2, "cond_dim": 8, "head_dim": 16, "head_layers": 1}


@pytest.fixture(scope="module")
def shard(solver_bin, tmp_path_factory):
    from rka_surrogate.tools.synthetic import make_synthetic_shard
    d = tmp_path_factory.mktemp("cshard")
    splits = ["train"] * 3 + ["val"] * 6 + ["test"] * 2
    make_synthetic_shard(d / "s.h5", solver_bin, d / "w", n_designs=len(splits), freqs_hz=(0.9e9,), coeff_every=3,
                         splits=splits, subdivisions=1)
    return str(d / "s.h5")


def _save(run, shard, mc, seed):
    import torch

    from rka_surrogate.inference import build_model
    cfg = {"data": {"shards": shard, "token_budget": None, "train_splits": ["train"], "n_anchor": 40, "geo_points": 80,
                    "geo_supernodes": 20, "geo_max_degree": 8}, "model": mc}
    torch.manual_seed(seed)
    m = build_model(mc)
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    run.mkdir(parents=True)
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": v for k, v in m.state_dict().items()}},
               run / "last.ckpt")
    return run


@pytest.mark.parametrize("kind", ["single", "ensemble", "abupt"])
def test_calibrate_a_run_end_to_end(kind, shard, tmp_path):
    mc = ABUPT if kind == "abupt" else RCS
    run = tmp_path / "run"
    for i in range(2 if kind == "ensemble" else 1):
        _save(run / f"m{i}" if kind == "ensemble" else run, shard, mc, i)
    info = cf.main(["--run", str(run), "--eval-splits", "test", "--draws", "3"])
    first = run / "m0" if kind == "ensemble" else run
    cal = Calibration.load(first / cf.FILE_NAME)
    want = {"single": ("none", 1), "ensemble": ("members", 2), "abupt": ("anchor_draws", 3)}[kind]
    assert (cal.info["spread"]["kind"], cal.info["spread"]["n"]) == want
    assert cal.info["has_spread"] is (kind != "single")
    assert cal.info["n_designs"] == 6 and cal.info["n_curves"] == 12 and cal.current is not None
    assert len(cal.info["train_params"]) == 3 and cal.info["max_dist"] > 0
    assert cal.info["fingerprint"] == cf.fingerprint(cf.run_members(str(run)))
    chk = info["check"]["test"]
    assert chk["n_designs"] == 2 and 0 <= chk["coverage_point"] <= 1

    # the collected curve is the prediction of the run against the stored label
    from rka_surrogate.data import RcsDataset
    from rka_surrogate.inference import Ensemble, inference_data_cfg
    data, _ = cf.collect_run(str(run), ["test"], draws=3)
    ens = Ensemble([str(first)])
    ds = RcsDataset(shard, inference_data_cfg(ens.cfg), splits=["test"], mode="eval", with_coefficients=False)
    pred = ens.predict(ds)
    c = data["test"][1]
    e = np.flatnonzero(ds.exc_pol == c.pol)
    np.testing.assert_allclose(c.pred_db, 10 * np.log10(pred["sigma"][0, e, c.pol]), atol=1e-3)
    np.testing.assert_allclose(c.label_db, 10 * np.log10(ds.designs[0]["sigma"][0][e, c.pol]), atol=1e-6)
    assert (c.spread_db is None) if kind == "single" else np.all(c.spread_db > 0)
    assert c.currents and all(np.isfinite(s.rel_err) and (s.spread is None) == (kind == "single") for s in c.currents)


def test_calibration_and_check_splits_must_differ(tmp_path):
    with pytest.raises(SystemExit):
        cf.main(["--run", str(tmp_path), "--calib-splits", "val", "--eval-splits", "val"])
