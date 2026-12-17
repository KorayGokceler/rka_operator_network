"""Surface-current accuracy: relative L2 error of the predicted RWG coefficients (the primary metric).

For every (design, frequency) of an eval-mode dataset, the excitations whose solver coefficients are stored in the shard
(`coeff_exc_index`, docs/contracts/surrogate_dataset.md) are predicted with `RcsOperator.predict_coefficients` (the
very coefficients that feed the far field, i.e. after token -> RWG decoding and phase restoration) and compared with
the solver's:

    e = ||I_pred - I_true||_2 / ||I_true||_2        (per excitation, over the N RWG coefficients, complex)

Reported over all such excitations of a split: mean, median, 90th percentile, and the pooled value
sqrt(sum ||dI||^2 / sum ||I||^2); per frequency the mean. An ensemble is evaluated on its mean coefficients;
model.arch=abupt: all N RWGs decoded as queries from seeded anchors, optionally averaged over `anchor_draws` draws.

    python -m rka_surrogate.current_metrics --runs sweeps/minibench/anchor_T256_long/s0 --shards "data/*.h5"
    python -m rka_surrogate.current_metrics --sweep-dir sweeps/minibench --shards "data/*.h5" --update-results
    (then `python -m rka_surrogate.sweep ... --summary-only` rebuilds results.md with the current columns)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Optional, Sequence

import numpy as np

CURRENT_KEYS = ("coef_rel_l2", "coef_rel_l2_median", "coef_rel_l2_p90", "coef_rel_l2_pooled")


def current_errors(models, ds, device: str = "cpu", max_exc_per_item: Optional[int] = None,
                   chunk_exc: int = 8, anchor_draws: int = 1) -> dict:
    """Relative L2 coefficient errors of `models` (one model or a list = ensemble mean) on the eval-mode dataset `ds`.
    Returns {coef_rel_l2, coef_rel_l2_median, coef_rel_l2_p90, coef_rel_l2_pooled, per_frequency: {f_hz: mean},
    n_exc, errors: per-excitation list of (design id, freq_idx, excitation index, error)} (fractions, not %)."""
    import torch
    from .data import collate, to_device
    from .inference import predict_coefficients, strip_query_keys
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    errs, num2, den2 = [], 0.0, 0.0
    per_f: dict[float, list[float]] = {}
    rows = []
    for i, (d, f) in enumerate(ds.items):
        des = ds.designs[d]
        cidx = np.asarray(des["coef_idx"], np.int64)
        if cidx.size == 0:
            continue
        valid = np.asarray(des["mask"][f], bool)
        slots = np.flatnonzero(valid[cidx])
        if max_exc_per_item is not None:
            slots = slots[np.linspace(0, slots.size - 1, min(slots.size, max_exc_per_item)).round().astype(int)] \
                if slots.size else slots
        if slots.size == 0:
            continue
        exc = cidx[slots]
        b = to_device(strip_query_keys(collate([ds[i]])), device)
        sel = torch.as_tensor(exc, device=b["exc_theta"].device)
        for k in ("exc_theta", "exc_phi", "exc_pol"):
            b[k] = b[k][:, sel]
        pred = None
        with torch.no_grad():
            for m in models:
                p = predict_coefficients(m, b, ds.cfg, anchor_draws, chunk_exc, [des["id"]])[0].numpy().astype(np.complex128)
                pred = p if pred is None else pred + p
        pred /= len(models)
        g = ds._file(des["path"])["designs"][des["id"]]
        n = pred.shape[1]
        freq = float(des["freqs"][f])
        for j, s in enumerate(slots):
            t = np.asarray(g["coeff_re"][f, int(s)], np.float64) + 1j * np.asarray(g["coeff_im"][f, int(s)], np.float64)
            t = t[:n]
            if not np.all(np.isfinite(t)):
                continue
            nt = float(np.linalg.norm(t))
            if nt == 0.0:
                continue
            nd = float(np.linalg.norm(pred[j, : t.size] - t))
            e = nd / nt
            errs.append(e)
            num2 += nd * nd
            den2 += nt * nt
            per_f.setdefault(freq, []).append(e)
            rows.append((str(des["id"]), int(f), int(exc[j]), e))
    if not errs:
        return {k: float("nan") for k in CURRENT_KEYS} | {"per_frequency": {}, "n_exc": 0, "errors": []}
    a = np.asarray(errs)
    return dict(coef_rel_l2=float(a.mean()), coef_rel_l2_median=float(np.median(a)),
                coef_rel_l2_p90=float(np.quantile(a, 0.9)), coef_rel_l2_pooled=float(np.sqrt(num2 / den2)),
                per_frequency={f"{k:.6g}": float(np.mean(v)) for k, v in sorted(per_f.items())}, n_exc=int(a.size),
                errors=rows)


def evaluate_run_currents(run_dir: str | Sequence[str], shards, splits=("val", "test", "ood"), device: str = "cpu",
                          max_exc_per_item: Optional[int] = None, anchor_draws: int = 1) -> dict:
    """{split: current_errors(...) without the per-excitation list} for a run directory (or several = ensemble)."""
    from .data import RcsDataset
    from .inference import Ensemble, inference_data_cfg
    runs = [run_dir] if isinstance(run_dir, str) else list(run_dir)
    ens = Ensemble(runs, device, 0)
    for m in ens.models:
        m.eval()
    dcfg = inference_data_cfg(ens.cfg)             # xattn / query / abupt: rwg_feat of all RWGs, no train queries
    dcfg.update(label_fraction=1.0, shards=shards)
    out = {}
    for sp in splits:
        try:
            ds = RcsDataset(shards, dcfg, splits=[sp], mode="eval", with_coefficients=False)
        except ValueError:
            continue
        r = current_errors(ens.models, ds, device, max_exc_per_item, anchor_draws=anchor_draws)
        r.pop("errors")
        out[sp] = r
    return out


def _runs_of(sweep_dir: str) -> list[str]:
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(sweep_dir, "*", "s*", "config.json"))
                  if glob.glob(os.path.join(os.path.dirname(p), "*.ckpt")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run directories (each evaluated on its own)")
    ap.add_argument("--sweep-dir", default=None, help="evaluate every <variant>/s<seed> run of a sweep output dir")
    ap.add_argument("--only", nargs="*", default=None, help="with --sweep-dir: only these variants")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--splits", nargs="*", default=["val", "test", "ood"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-exc-per-item", type=int, default=None, help="subsample the stored excitations (speed)")
    ap.add_argument("--anchor-draws", type=int, default=1, help="model.arch=abupt: anchor draws averaged per item")
    ap.add_argument("--update-results", action="store_true",
                    help="write the metrics into each run's result.json (sweep --summary-only then shows them)")
    ap.add_argument("--out", default=None, help="JSON file with all results")
    a = ap.parse_args(argv)
    runs = list(a.runs)
    if a.sweep_dir:
        runs += [r for r in _runs_of(a.sweep_dir)
                 if a.only is None or os.path.basename(os.path.dirname(r)) in a.only]
    if not runs:
        raise SystemExit("no runs (give --runs or --sweep-dir)")
    allres = {}
    hdr = f"{'run':34s}" + "".join(f" | {sp:>5s} mean  med   p90" for sp in a.splits)
    print(hdr + "\n" + "-" * len(hdr), flush=True)
    for r in runs:
        name = "/".join(os.path.normpath(r).split(os.sep)[-2:])
        res = evaluate_run_currents(r, a.shards, a.splits, a.device, a.max_exc_per_item, a.anchor_draws)
        allres[name] = res
        cells = "".join(
            f" | {100 * res[sp]['coef_rel_l2']:9.1f} {100 * res[sp]['coef_rel_l2_median']:5.1f} "
            f"{100 * res[sp]['coef_rel_l2_p90']:5.1f}" if sp in res else f" | {'–':>21s}" for sp in a.splits)
        print(f"{name:34s}{cells}", flush=True)
        if a.update_results:
            p = os.path.join(r, "result.json")
            if os.path.isfile(p):
                js = json.load(open(p))
                for sp, v in res.items():
                    js.setdefault("splits", {}).setdefault(sp, {}).update(
                        {k: v[k] for k in CURRENT_KEYS}, coef_rel_l2_per_frequency=v["per_frequency"])
                with open(p, "w") as fh:
                    json.dump(js, fh, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(allres, fh, indent=1)
    print("(relative L2 error of the RWG coefficients, %; mean / median / 90th percentile over the stored excitations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
