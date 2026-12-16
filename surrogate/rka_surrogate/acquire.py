"""Active learning: rank candidate (design, frequency, excitation-block) items by predicted uncertainty per unit cost.

    python -m rka_surrogate.acquire --runs training_logs/ens --pool-shards "pool/*.h5" --split pool \\
        --block-angles 10 --budget-seconds 36000 --out selection.json

Uncertainty = std (dB, co-polar) over the members of a deep ensemble (run dir with m0, m1, ...) and/or `--mc-samples`
MC-dropout draws. Cost of an item = sum of the estimated per-excitation solve seconds: known costs
(`solve_seconds_per_exc`) where the pool design was already simulated, otherwise a log-log fit
t ~ a N^p f^q over the pool designs that have costs (median fallback). Excitations that already have labels are never
selected. Output JSON: {"items": [{design, shard, frequency_index, frequency_hz, excitations: [...], uncertainty_db,
est_cost_s, score}], "total_cost_s": ...}, sorted by score = uncertainty / cost, cut at the budget (or top-k).
"""
from __future__ import annotations

import argparse
import json
from typing import Optional

import numpy as np

from .config import to_plain
from .data import RcsDataset
from .inference import Ensemble


def fit_cost_model(ds: RcsDataset):
    """Returns f(design_idx, freq_idx) -> estimated seconds per excitation."""
    xs, ys = [], []
    for d, des in enumerate(ds.designs):
        c = des["cost"]
        if c is None or des["n_unknowns"] <= 0:
            continue
        for f in range(c.shape[0]):
            v = np.nanmedian(c[f])
            if np.isfinite(v) and v > 0:
                xs.append([1.0, np.log(des["n_unknowns"]), np.log(des["freqs"][f])])
                ys.append(np.log(v))
    if len(ys) >= 4 and np.ptp(np.array(xs)[:, 1]) > 0:
        coef, *_ = np.linalg.lstsq(np.array(xs), np.array(ys), rcond=None)
        return lambda d, f: float(np.exp(coef @ [1.0, np.log(max(ds.designs[d]["n_unknowns"], 1)), np.log(ds.designs[d]["freqs"][f])]))
    med = float(np.exp(np.median(ys))) if ys else 1.0
    return lambda d, f: med


def acquire(ens: Ensemble, ds: RcsDataset, block_angles: int = 10, budget_seconds: Optional[float] = None,
            top_k: Optional[int] = None) -> dict:
    if not ens.can_estimate_uncertainty:
        raise ValueError("uncertainty needs an ensemble (train.ensemble > 1) or --mc-samples with model.dropout > 0")
    pred = ens.predict(ds)
    cost_fn = fit_cost_model(ds)
    npol = len(ds.info.pols)
    items = []
    for i, (d, f) in enumerate(ds.items):
        des = ds.designs[d]
        known = des["cost"][f] if des["cost"] is not None else None
        na = des["mask"].shape[1] // npol
        for a0 in range(0, na, block_angles):
            ang = np.arange(a0, min(na, a0 + block_angles))
            exc = (ang[:, None] * npol + np.arange(npol)[None, :]).ravel()
            todo = exc[~des["mask"][f][exc]]
            if todo.size == 0:
                continue
            u = float(pred["unc_db"][i][todo].mean())
            c_each = cost_fn(d, f)
            cost = float(sum(known[e] if (known is not None and np.isfinite(known[e])) else c_each for e in todo))
            items.append(dict(design=des["id"], shard=des["path"], frequency_index=int(f), frequency_hz=float(des["freqs"][f]),
                              excitations=[int(e) for e in todo], uncertainty_db=u, est_cost_s=cost, score=u / max(cost, 1e-9)))
    items.sort(key=lambda r: -r["score"])
    sel, tot = [], 0.0
    for it in items:
        if top_k is not None and len(sel) >= top_k:
            break
        if budget_seconds is not None and tot + it["est_cost_s"] > budget_seconds:
            continue
        sel.append(it)
        tot += it["est_cost_s"]
    return dict(items=sel, total_cost_s=tot, n_candidates=len(items), block_angles=block_angles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pool-shards", required=True)
    ap.add_argument("--split", nargs="*", default=["train", "val", "test", "ood", "pool"], help="designs of these splits are candidates")
    ap.add_argument("--block-angles", type=int, default=10)
    ap.add_argument("--budget-seconds", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--mc-samples", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ens = Ensemble(a.runs, a.device, a.mc_samples)
    dcfg = to_plain(ens.cfg["data"])
    dcfg.update(label_fraction=dcfg.get("label_fraction", 1.0), preload=True)
    ds = RcsDataset(a.pool_shards, dcfg, splits=a.split, mode="eval", with_coefficients=False, allow_unlabeled=True)
    res = acquire(ens, ds, a.block_angles, a.budget_seconds, a.top_k)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[acquire] {len(res['items'])} of {res['n_candidates']} candidate blocks selected, est. {res['total_cost_s']:.0f} s")


if __name__ == "__main__":
    main()
