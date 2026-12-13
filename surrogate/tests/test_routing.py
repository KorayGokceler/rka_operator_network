"""Routing (hybrid MLFMA + surrogate): blocks, remaining-error accounting, signals, error head, curves, policy, CLI."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rka_surrogate import routing


def synthetic_currents(rng, scale, E, n_models=3, N=16, every=4):
    """Stored-coefficient excitations every `every`-th excitation; member currents = truth + noise ~ scale."""
    n = scale.shape[0]
    cexc = np.tile(np.arange(0, E, every), (n, 1))
    kc = cexc.shape[1]
    T = rng.normal(size=(n, kc, N)) + 1j * rng.normal(size=(n, kc, N))
    s = 0.1 * scale[:, 0, 0][:, None, None]
    mean = T + s * (rng.normal(size=T.shape) + 1j * rng.normal(size=T.shape))
    I = np.stack([mean + 0.7 * s * (rng.normal(size=T.shape) + 1j * rng.normal(size=T.shape)) for _ in range(n_models)])
    out = dict(coef_exc=cexc, coef_norm=np.linalg.norm(T, axis=-1), coef_pnorm=np.linalg.norm(I, axis=-1).transpose(1, 2, 0),
               coef_pair=np.linalg.norm(I[:, None] - I[None], axis=-1).transpose(2, 3, 0, 1))
    return out, np.linalg.norm(I - T[None], axis=-1), I, T


def synthetic_preds(seed=0, n_designs=(24, 8, 8), nf=2, na=19, noise_scale=2.0, currents=True):
    """Flat prediction dump like routing.predict_splits: 3 members whose spread is proportional to the true error."""
    rng = np.random.default_rng(seed)
    phi = np.repeat(np.linspace(0, 180, na), 2)
    pol = np.tile([0, 1], na)
    E = phi.size
    P = {"phi": phi, "theta": np.full(E, 90.0), "pol": pol, "models": np.array(["a", "b", "c"]),
         "splits": np.array(["train", "val", "test"])}
    for sp, nd in zip(("train", "val", "test"), n_designs):
        n = nd * nf
        params = rng.normal(size=(nd, 3))
        lab = rng.normal(0, 10, size=(n, E, 2)) - 20
        # heteroscedastic error: large for some designs / angles (known scale -> spread signal is informative)
        scale = 0.2 + noise_scale * rng.random((n, 1, 1)) * (1 + np.cos(np.deg2rad(phi))[None, :, None] ** 2)
        mean = lab + scale * rng.normal(size=lab.shape)
        for m in ("a", "b", "c"):
            P[f"{sp}/pred_db/{m}"] = (mean + 0.7 * scale * rng.normal(size=lab.shape)).astype(np.float32)
        P[f"{sp}/label_db"] = lab.astype(np.float32)
        P[f"{sp}/mask"] = np.ones((n, E), bool)
        P[f"{sp}/cost"] = np.full((n, E), 0.5) + 0.1 * rng.random((n, E))
        P[f"{sp}/setup"] = np.full(n, 3.0)
        P[f"{sp}/design"] = np.repeat(np.arange(nd), nf)
        P[f"{sp}/design_id"] = np.array([f"d{i}" for i in np.repeat(np.arange(nd), nf)])
        P[f"{sp}/freq_idx"] = np.tile(np.arange(nf), nd)
        P[f"{sp}/params"] = np.repeat(params, nf, 0)
        if currents:
            c, err, _, _ = synthetic_currents(rng, scale, E)
            P.update({f"{sp}/{k}": v for k, v in c.items()})
            for mi, m in enumerate(("a", "b", "c")):
                P[f"{sp}/coef_err/{m}"] = err[mi]
    return P


def test_current_norm_identities():
    rng = np.random.default_rng(3)
    c, err, I, T = synthetic_currents(rng, np.full((4, 1, 1), 2.0), 40)
    v = dict(c, models=["a", "b", "c"], coef_err={"a": err[0], "b": err[1], "c": err[2]})
    mean = I.mean(0)
    direct = np.linalg.norm(mean - T, axis=-1) / np.linalg.norm(T, axis=-1)
    assert np.allclose(routing.current_group_error(v, ["a", "b", "c"]), direct)
    assert np.allclose(routing.current_group_error(v, ["b"]), err[1] / np.linalg.norm(T, axis=-1))
    spread = np.sqrt(np.mean(np.linalg.norm(I - mean[None], axis=-1) ** 2, 0)) / np.linalg.norm(mean, axis=-1)
    assert np.allclose(routing.current_spread(v, ["a", "b", "c"]), spread)
    dev = np.linalg.norm(I[0] - I[1:].mean(0), axis=-1) / np.linalg.norm(I[0], axis=-1)
    assert np.allclose(routing.current_deviation(v, ["a"], ["b", "c"]), dev)


def test_make_blocks_partition():
    phi = np.repeat(np.arange(0, 182, 2.0), 2)
    pol = np.tile([0, 1], 91)
    bi, be, bp, bphi = routing.make_blocks(phi, pol, 3, "block", 10.0)
    assert len(bi) == 3 * 2 * 19                     # 91 angles -> 19 bins of 10 deg, 2 pols, 3 items
    for i in range(3):
        allx = np.sort(np.concatenate([e for j, e in zip(bi, be) if j == i]))
        assert np.array_equal(allx, np.arange(182))    # every excitation in exactly one block
    assert all(np.all(pol[e] == p) for e, p in zip(be, bp))
    bi, be, bp, _ = routing.make_blocks(phi, pol, 3, "item")
    assert len(bi) == 3 and be[0].size == 182 and bp[0] == -1


def test_remaining_metrics_and_costs():
    P = synthetic_preds()
    v = routing.split_view(P, "test")
    bs = routing.BlockSet(v, "a", "block", 20.0, setup_cost=True)
    none = bs.remaining(np.zeros(len(bs), bool))
    lab = routing.copol(v["label_db"], v["pol"])
    ref = np.sqrt(np.mean((routing.copol(v["pred_db"]["a"], v["pol"]) - lab) ** 2))
    assert none["rms_db"] == pytest.approx(ref, rel=1e-5) and none["cost_frac"] == 0.0
    allr = bs.remaining(np.ones(len(bs), bool))
    assert allr["rms_db"] == 0.0 and allr["p95_db"] == 0.0 and allr["cost_frac"] == pytest.approx(1.0)
    # SSE is additive over blocks
    assert bs.sse.sum() == pytest.approx(((routing.copol(v["pred_db"]["a"], v["pol"]) - lab) ** 2).sum(), rel=1e-5)
    # setup is paid once per item: routing two blocks of the same item costs setup + their solves
    j = np.flatnonzero(bs.bi == 0)[:2]
    r = np.zeros(len(bs), bool)
    r[j] = True
    assert bs.routed_cost(r) == pytest.approx(bs.cost[j].sum() + 3.0)


def test_curves_oracle_beats_signal_beats_random():
    P = synthetic_preds()
    v = routing.split_view(P, "test")
    bs = routing.BlockSet(v, "a", "block", 20.0)
    sig = routing.block_signal(bs, routing.spread_signal(v, ["a", "b", "c"]))
    assert routing.spearman(sig, bs.rms) > 0.5
    m = bs.remaining(np.arange(len(bs)) % 2 == 0)
    assert m["rms_kept_db"] > m["rms_db"] and m["cur_kept_mean"] > m["cur_mean"]
    fr = [0.0, 0.2, 0.5, 1.0]
    oc = routing.selective_curve(bs, routing.oracle_order(bs), fr)
    sc = routing.selective_curve(bs, routing.order_by_score(bs, sig), fr)
    rc = routing.random_curve(bs, fr, n_rep=10)
    assert oc[0]["rms_db"] == pytest.approx(sc[0]["rms_db"]) and oc[-1]["rms_db"] == 0.0
    assert oc[1]["rms_db"] <= sc[1]["rms_db"] < rc[1]["rms_db"]
    assert all(c["cost_frac"] <= f + 1e-9 for c, f in zip(sc, fr))
    tg = {"rms_db": 2.0, "p95_db": 5.0}
    t_or = routing.min_cost_for_target(bs, routing.oracle_order(bs), tg)
    t_sc = routing.min_cost_for_target(bs, routing.order_by_score(bs, sig), tg)
    assert 0 < t_or <= t_sc <= 1.0


def test_current_blocks_and_remaining():
    P = synthetic_preds()
    v = routing.split_view(P, "test")
    bs = routing.BlockSet(v, ["a"], "block", 20.0)
    assert bs.has_currents and bs.ccount.sum() == bs.cvalid.sum()
    rel = 100 * P["test/coef_err/a"] / P["test/coef_norm"]
    m0 = bs.remaining(np.zeros(len(bs), bool))
    assert m0["cur_mean"] == pytest.approx(rel.mean()) and m0["cur_median"] == pytest.approx(np.median(rel))
    assert bs.remaining(np.ones(len(bs), bool))["cur_mean"] == 0.0
    # every stored excitation lies in the block that contains its excitation index
    i, k = 3, 2
    j = bs.cblock[i, k]
    assert bs.bi[j] == i and P["test/coef_exc"][i, k] in bs.be[j]


def test_error_head_and_threshold_policy():
    P = synthetic_preds()
    tg = {"current": {"m12": {"cur_mean": 12.0}, "k8": {"cur_kept_mean": 8.0, "cur_kept_p90": 14.0}},
          "sigma": {"s": {"rms_db": 1.5, "p95_db": 4.0}}}
    out = routing.run_routing(P, ["a"], {"ens": ["a", "b", "c"]}, "block", 20.0, eval_splits=("test",), targets=tg,
                              verbose=False, heads=[dict(kind="ridge", alpha=1.0), dict(kind="mlp", hidden=8, steps=100)])
    assert list(out["families"]) == ["current", "sigma"]
    for fam, sig in (("sigma", "std_ens"), ("current", "cstd_ens")):
        fr = out["families"][fam]
        t = fr["splits"]["test"]
        assert t["spearman"]["head"] > 0.4 and t["spearman"][sig] > 0.4, (fam, t["spearman"])
        first = next(iter(tg[fam]))
        assert t["min_route"][first]["oracle"]["cost_frac"] <= t["min_route"][first]["head"]["cost_frac"] <= 1.0
        p = fr["threshold_policy"][first]["head_cal"]
        assert routing.meets(p["val"], tg[fam][first])   # tau is calibrated to meet the target on val
        assert 0 < p["test"]["cost_frac"] < 1
    k8 = out["families"]["current"]["splits"]["test"]["min_route"]["k8"]
    for sig in ("oracle", "head"):
        assert routing.meets(k8[sig], tg["current"]["k8"]) or k8[sig]["block_frac"] == 1.0
    assert k8["oracle"]["block_frac"] <= k8["random"]["block_frac"]
    json.dumps(out, default=float)


def test_param_distance_leave_one_out():
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    d_in = routing.param_distance(ref, ref, k=1)
    assert np.all(d_in > 0)                                   # a training design does not match itself
    d_far = routing.param_distance(np.array([[10.0, 10.0]]), ref, k=1)
    assert d_far[0] > d_in.max()


def test_cli_evaluate(tmp_path):
    P = synthetic_preds()
    pz = tmp_path / "p.npz"
    np.savez(pz, **P)
    out = tmp_path / "r.json"
    res = routing.main(["evaluate", "--preds", str(pz), "--primary", "a", "--ensemble", "ens=a,b,c", "seed=b,c",
                        "--granularity", "item", "block", "--block-deg", "20", "--eval-splits", "test",
                        "--target", "current:m12:cur_mean=12", "sigma:s:rms_db=1.5,p95_db=4", "--mlp-steps", "0", "--out", str(out),
                        "--plot-dir", str(tmp_path / "png")])
    assert [r["granularity"] for r in res] == ["item", "block"]
    js = json.load(open(out))
    sp = js[1]["families"]["sigma"]["splits"]["test"]["spearman"]
    assert "dev_ens" in sp and "std_seed" in sp and "cdev_ens" in sp
    assert "cur_mean" in js[0]["families"]["current"]["splits"]["test"]["base"]
    assert (tmp_path / "png" / "routing_block20.png").stat().st_size > 1000
