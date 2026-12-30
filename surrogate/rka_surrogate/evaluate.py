"""Evaluation and cost accounting.

    python -m rka_surrogate.evaluate --runs training_logs/frac20 training_logs/frac50 training_logs/frac100 \\
        --shards "data/*.h5" --test-splits test --out report.json
    python -m rka_surrogate.evaluate --baseline gp --shards "data/*.h5" ...          # phase-2 baselines, same metrics

The TEST designs are fully simulated ground truth; their cost is NOT part of the spent budget. For every run (an
operator trained with some label_fraction, or a deep ensemble = run dir with m0, m1, ... sub-dirs):

    accuracy : sigma RMS dB error above the Austin -80 dBsm threshold (co-polar), relative L2 error of the linear
               co-polar sigma curve (mean / median over the curves), nose-sector mean error, Spearman of
               the sector means across designs (per frequency and polarisation)
    T_full   : cost of simulating the WHOLE study (train + val + test designs, all excitations, all frequencies)
    T_sim    : cost of the labels actually used (train labels at label_fraction + the fully labelled val designs)
    T_train  : training wall time (run_meta.json),   T_infer : feature building + forward pass for the test designs
    speed-up = T_full / (T_sim + T_train + T_infer),   budget fraction = T_sim / T_full

Per-excitation solver seconds come from `solve_seconds_per_exc` (or solve_seconds / (Na*Np)); NaN -> costs unknown.
model.arch=abupt: seeded anchors per (design, frequency), all RWGs decoded; `--anchor-draws k` averages the far field
over k anchor draws (AB-UPT App. C.5.3 iv) and reports the spread over the draws (anchor_unc_db_mean, App. A.4).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional

import numpy as np

from .card import file_info
from .config import load_config
from .data import RcsDataset
from .inference import Ensemble, inference_data_cfg, member_dirs
from .metrics import sigma_metrics
from .train import find_checkpoint


def total_costs(shards, splits) -> float:
    ds = RcsDataset(shards, dict(preload=False), splits=splits, mode="none", allow_unlabeled=True)
    return sum(float(np.nansum(d["cost"])) for d in ds.designs if d["cost"] is not None)


def evaluate_predictions(ds: RcsDataset, pred: dict, thresh_dbsm: float = -80.0, sector_deg: float = 30.0,
                         nose=(90.0, 180.0)) -> dict:
    """Metrics of a prediction dict (Ensemble.predict / baselines) against the labels of the (eval-mode) dataset."""
    label = np.stack([ds.designs[d]["sigma"][f] for d, f in ds.items])
    mask = np.stack([ds.designs[d]["mask"][f] for d, f in ds.items])
    kw = dict(thresh_dbsm=thresh_dbsm, sector_deg=sector_deg, nose_theta_deg=nose[0], nose_phi_deg=nose[1])
    m = sigma_metrics(pred["sigma"], label, mask, pred["theta"], pred["phi"], pred["pol"], group=pred["freq_idx"], **kw)
    m.update(error_spread(pred, label, mask, thresh_dbsm))
    fx = np.unique(pred["freq_idx"])
    m["per_frequency"] = {int(f): {k: v for k, v in sigma_metrics(
        pred["sigma"][pred["freq_idx"] == f], label[pred["freq_idx"] == f], mask[pred["freq_idx"] == f],
        pred["theta"][pred["freq_idx"] == f], pred["phi"][pred["freq_idx"] == f], pred["pol"][pred["freq_idx"] == f],
        group=None, **kw).items() if k != "n_entries"} for f in fx}
    if "unc_db" in pred and np.any(pred["unc_db"] > 0):
        err = np.abs(10 * np.log10(np.maximum(pred["sigma"], 1e-12)) - 10 * np.log10(np.maximum(label, 1e-12)))
        pol = pred["pol"]
        cop = np.take_along_axis(err, pol[..., None].astype(int), -1)[..., 0]
        sel = mask & (np.take_along_axis(10 * np.log10(np.maximum(label, 1e-12)), pol[..., None].astype(int), -1)[..., 0] > thresh_dbsm)
        if sel.sum() > 5 and np.std(pred["unc_db"][sel]) > 0:
            from scipy.stats import spearmanr
            m["uncertainty_error_spearman"] = float(spearmanr(pred["unc_db"][sel], cop[sel]).statistic)
    return m


def error_spread(pred: dict, label: np.ndarray, mask: np.ndarray, thresh_dbsm: float) -> dict:
    """Spread of the co-polar error behind rms_db: 95th percentile, largest single error, worst item (design and
    frequency) by RMS. NaN where nothing is above the threshold."""
    db = lambda x: 10 * np.log10(np.maximum(x, 1e-12))
    pol = np.broadcast_to(np.asarray(pred["pol"]), mask.shape)[..., None].astype(int)
    d_label = np.take_along_axis(db(np.asarray(label, float)), pol, -1)[..., 0]
    err = np.abs(np.take_along_axis(db(np.asarray(pred["sigma"], float)), pol, -1)[..., 0] - d_label)
    sel = mask & (d_label > thresh_dbsm)
    if not sel.any():
        return {"abs_err_db_p95": float("nan"), "abs_err_db_max": float("nan"), "rms_db_worst_item": float("nan")}
    worst = max(float(np.sqrt(np.mean(err[i][sel[i]] ** 2))) for i in np.flatnonzero(sel.any(1)))
    return {"abs_err_db_p95": float(np.percentile(err[sel], 95)), "abs_err_db_max": float(err[sel].max()), "rms_db_worst_item": worst}


def cost_report(run_meta: Optional[dict], t_full: float, t_val: float, t_infer: float) -> dict:
    if not run_meta or not np.isfinite(t_full) or t_full <= 0:
        return {}
    t_sim = run_meta.get("label_seconds_spent", float("nan")) + t_val
    t_train = run_meta.get("train_seconds", float("nan"))
    total = t_sim + t_train + t_infer
    return dict(T_full_s=t_full, T_sim_s=t_sim, T_train_s=t_train, T_infer_s=t_infer, budget_fraction=t_sim / t_full,
                speedup=t_full / total if total > 0 else float("nan"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run dirs / checkpoints (deep ensemble = dir with m0, m1, ...)")
    ap.add_argument("--baseline", choices=["gp", "mlp"], default=None)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--train-splits", nargs="*", default=["train"])
    ap.add_argument("--val-splits", nargs="*", default=["val"])
    ap.add_argument("--test-splits", nargs="*", default=["test"])
    ap.add_argument("--label-fraction", type=float, default=1.0, help="baselines: fraction of labelled angle blocks")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mc-samples", type=int, default=0)
    ap.add_argument("--anchor-draws", type=int, default=1, help="model.arch=abupt: anchor draws averaged per prediction")
    ap.add_argument("--thresh-dbsm", type=float, default=-80.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    try:
        t_full = total_costs(args.shards, args.train_splits + args.val_splits + args.test_splits)
        t_val = total_costs(args.shards, args.val_splits)
    except (ValueError, FileNotFoundError):
        t_full, t_val = float("nan"), 0.0
    results = []
    jobs = [(r, None) for r in args.runs] + ([("baseline-" + args.baseline, args.baseline)] if args.baseline else [])
    for name, base in jobs:
        t0 = time.perf_counter()
        meta = None
        if base is None:
            ens = Ensemble([name], args.device, args.mc_samples, anchor_draws=args.anchor_draws)
            dcfg = inference_data_cfg(ens.cfg)          # xattn / query / abupt: rwg_feat of all RWGs, no train queries
            dcfg.update(label_fraction=1.0, shards=args.shards)
            meta_path = os.path.join(member_dirs(name)[0], "run_meta.json")
            meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else None
            if meta and len(member_dirs(name)) > 1:     # ensemble: members train sequentially on the same labels
                meta = dict(meta, train_seconds=sum(json.load(open(os.path.join(d, "run_meta.json")))["train_seconds"]
                                                    for d in member_dirs(name) if os.path.isfile(os.path.join(d, "run_meta.json"))))
            test = RcsDataset(args.shards, dcfg, splits=args.test_splits, mode="eval", with_coefficients=False)
            t_feat = time.perf_counter() - t0
            pred = ens.predict(test)
            frac = float(meta["label_fraction"]) if meta else float("nan")
        else:
            from .baselines import GPBaseline, MLPBaseline
            dcfg = dict(label_fraction=args.label_fraction, preload=False)
            train = RcsDataset(args.shards, dcfg, splits=args.train_splits, mode="none")
            t_fit0 = time.perf_counter()
            model = (GPBaseline() if base == "gp" else MLPBaseline()).fit(train)
            fit_s = time.perf_counter() - t_fit0
            spent, _ = train.label_cost()
            meta = dict(label_seconds_spent=spent, train_seconds=fit_s, label_fraction=args.label_fraction)
            test = RcsDataset(args.shards, dict(preload=False), splits=args.test_splits, mode="eval", with_coefficients=False)
            t_feat = time.perf_counter() - t0 - fit_s
            pred = model.predict(test)
            frac = args.label_fraction
        m = evaluate_predictions(test, pred, args.thresh_dbsm)
        if "unc_anchor_db" in pred:
            sel = pred["mask"].astype(bool)
            m["anchor_unc_db_mean"] = float(pred["unc_anchor_db"][sel].mean()) if sel.any() else float("nan")
        if base is None and len(member_dirs(name)) == 1:       # which weights these numbers belong to
            m["checkpoint_sha256"] = file_info(find_checkpoint(name))["sha256"]
        m.update(run=name, splits=list(args.test_splits), label_fraction=frac, n_test_items=len(test.items), n_test_designs=len(test.designs),
                 **cost_report(meta, t_full, t_val, t_feat + pred["seconds"]))
        results.append(m)
    results.sort(key=lambda r: (np.nan_to_num(r.get("budget_fraction", r["label_fraction"]), nan=9.0)))
    hdr = (f"{'run':34s} {'label frac':>10s} {'budget':>8s} {'rms dB':>8s} {'rel L2':>8s} {'rel med':>8s} {'sector dB':>9s} "
           f"{'spearman':>9s} {'speed-up':>9s}")
    print(hdr)
    for r in results:
        print(f"{os.path.basename(r['run'].rstrip('/')):34s} {r['label_fraction']:10.2f} {r.get('budget_fraction', float('nan')):8.3f} "
              f"{r['rms_db']:8.2f} {r['rel_l2']:8.3f} {r['rel_l2_median']:8.3f} {r['sector_err_db']:9.2f} {r['spearman']:9.3f} "
              f"{r.get('speedup', float('nan')):9.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=float)
    return results


if __name__ == "__main__":
    main()
