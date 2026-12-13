"""Diagnostic report of trained runs: metrics, error breakdown, worst items and sigma-vs-phi plots in one directory
that can be sent back from a cluster / Colab job and read without the data.

    python -m rka_surrogate.report --run sweeps/arch_v1/galerkin/s0 [--run sweeps/arch_v1/anchor/s0 ...] \\
        --shards "data/*.h5" --splits test ood --out reports/arch_v1 [--device cpu] [--max-designs 6]

A run is anything `inference.Ensemble` loads (run dir with best-*.ckpt / last.ckpt, a .ckpt file, or a deep-ensemble dir
with m0, m1, ...). For every run and split present in the shards (missing splits are skipped):

    metrics    : rms_db / rms_db_all / sector_err_db / spearman / per-frequency rms (evaluate.evaluate_predictions)
    breakdown  : co-polar dB error |dBsm(pred) - dBsm(label)| over the labelled entries with label > thresh_dbsm, binned by
                 tx polarisation, phi sector (phi = 180 deg is nose-on for the PRIME aircraft) and label level relative to
                 the maximum of its pattern (same item and tx polarisation): 0..-10 dB = main lobes, below -30 dB = nulls
    worst      : the items (design, frequency) with the largest co-polar RMS error

Output (<out>/):
    report.md               tables per run and split, a side-by-side comparison when several runs are given, plot links
    report.json             the same numbers (NaN -> null)
    plots/<split>_<k>_<design>.png   sigma (dBsm) vs phi, label vs every run, one row per frequency, one column per pol
    plots/hist_<run>.png    histogram of the signed co-polar dB error per split
Unlabelled excitations (exc_mask / NaN in sigma_m2) are excluded everywhere and drawn as gaps in the label curves.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from typing import Optional, Sequence

import numpy as np

from .config import to_plain
from .data import RcsDataset
from .evaluate import evaluate_predictions
from .metrics import dbsm

PHI_BIN_DEG = 30.0
LEVEL_BINS = ((0.0, -10.0), (-10.0, -20.0), (-20.0, -30.0), (-30.0, -50.0), (-50.0, -math.inf))
METRIC_KEYS = ("rms_db", "rms_db_all", "sector_err_db", "spearman", "n_entries")
N_WORST = 5
# categorical slots 1-8 (fixed order, one per run); the label is drawn in the text ink
RUN_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
LABEL_COLOR = "#191919"
GRID_COLOR = "#e6e6e6"


# ------------------------------------------------------------------------------------------------ error analysis
def copolar(sigma: np.ndarray, pol: np.ndarray) -> np.ndarray:
    """(n, E, 2) sigma -> (n, E) dBsm of the receive polarisation equal to the tx polarisation."""
    return np.take_along_axis(dbsm(sigma), np.asarray(pol)[..., None].astype(int), -1)[..., 0]


def wrap_phi(phi_deg) -> np.ndarray:
    """Angles -> [0, 360)."""
    return np.mod(np.asarray(phi_deg, dtype=np.float64), 360.0)


def phi_bin_index(phi_deg, width: float = PHI_BIN_DEG) -> np.ndarray:
    """Sector index floor(phi / width) of phi in [0, 360); phi = 180 exactly (nose-on) joins the sector below it so
    that the half-plane sweep 0..180 is covered by 180 / width sectors."""
    p = wrap_phi(phi_deg)
    idx = np.floor(p / width + 1e-9).astype(int)
    if (180.0 / width).is_integer():
        idx[np.isclose(p, 180.0)] = int(180.0 / width) - 1
    return idx


def _err_stats(e: np.ndarray) -> dict:
    """Signed errors (pred - label, dB) -> n, rms, mean |e|, median |e|, p90 |e|, bias."""
    if e.size == 0:
        return dict(n=0, rms_db=float("nan"), mae_db=float("nan"), median_db=float("nan"), p90_db=float("nan"),
                    bias_db=float("nan"))
    a = np.abs(e)
    return dict(n=int(e.size), rms_db=float(np.sqrt(np.mean(e ** 2))), mae_db=float(a.mean()), median_db=float(np.median(a)),
                p90_db=float(np.percentile(a, 90)), bias_db=float(e.mean()))


def error_breakdown(pred_sigma, label_sigma, mask, phi, pol, thresh_dbsm: float = -80.0, pol_names=("theta", "phi"),
                    item_names: Optional[Sequence[str]] = None, n_worst: int = N_WORST, nose_phi_deg: float = 180.0) -> dict:
    """Co-polar dB error broken down by tx polarisation, phi sector and label level relative to the pattern maximum.

    pred_sigma, label_sigma (n, E, 2) m^2; mask (n, E) labelled excitations; phi, pol (n, E) or (E,).
    Valid entries: mask & finite label & co-polar label dBsm > thresh_dbsm. Every valid entry falls in exactly one bin
    of each breakdown (the last level bin is open-ended). Returns dict(n_valid, overall, polarization, phi, level,
    worst, errors) where errors is the flat array of signed errors (not JSON-serialised by the report)."""
    pred_sigma, label_sigma = np.asarray(pred_sigma, np.float64), np.asarray(label_sigma, np.float64)
    n, E, _ = label_sigma.shape
    mask = np.broadcast_to(np.asarray(mask, bool), (n, E))
    pol = np.broadcast_to(np.asarray(pol).astype(int), (n, E))
    phi = np.broadcast_to(np.asarray(phi, np.float64), (n, E))
    lab = copolar(np.nan_to_num(label_sigma, nan=0.0), pol)
    finite = np.isfinite(np.take_along_axis(label_sigma, pol[..., None], -1)[..., 0])
    prd = copolar(np.nan_to_num(pred_sigma, nan=0.0), pol)
    valid = mask & finite & (lab > thresh_dbsm)
    err = prd - lab

    # level relative to the maximum of the pattern (item, tx pol) over its labelled entries
    rel = np.full((n, E), np.nan)
    for p in np.unique(pol):
        sel = (pol == p) & mask & finite
        peak = np.where(sel, lab, -np.inf).max(1, keepdims=True)
        rel = np.where(sel, lab - peak, rel)

    out = dict(n_valid=int(valid.sum()), overall=_err_stats(err[valid]), polarization=[], phi=[], level=[], worst=[])
    for p in range(len(pol_names)):
        s = valid & (pol == p)
        if s.any():
            out["polarization"].append(dict(bin=str(pol_names[p]), **_err_stats(err[s])))
    pb = phi_bin_index(phi)
    nose_b, tail_b = phi_bin_index([nose_phi_deg, nose_phi_deg + 180.0])
    for b in np.unique(pb[valid]):
        lo, hi = b * PHI_BIN_DEG, (b + 1) * PHI_BIN_DEG
        tag = " (nose-on)" if b == nose_b else (" (tail-on)" if b == tail_b else "")
        out["phi"].append(dict(bin=f"{lo:g}-{hi:g}{tag}", **_err_stats(err[valid & (pb == b)])))
    for hi, lo in LEVEL_BINS:            # (upper, lower] in dB below the peak; 0 dB (the peak) joins the first bin
        s = valid & (rel <= hi) & (rel > lo) if hi < 0 else valid & (rel > lo)
        name = f"{hi:g}..{lo:g} dB" if np.isfinite(lo) else f"below {hi:g} dB"
        out["level"].append(dict(bin=name, **_err_stats(err[s])))
    rms_item = np.array([np.sqrt(np.mean(err[i][valid[i]] ** 2)) if valid[i].any() else -np.inf for i in range(n)])
    for i in np.argsort(-rms_item)[:n_worst]:
        if not np.isfinite(rms_item[i]):
            break
        e = err[i][valid[i]]
        out["worst"].append(dict(item=int(i), name=item_names[i] if item_names is not None else str(i),
                                 rms_db=float(rms_item[i]), max_abs_db=float(np.abs(e).max()), bias_db=float(e.mean()),
                                 n=int(e.size)))
    out["errors"] = err[valid]
    return out


# ------------------------------------------------------------------------------------------------ runs
def run_name(run: str) -> str:
    """Short name: the base name, prefixed by its parent for sweep layouts (<variant>/s<seed>, <run>/m<k>)."""
    parts = os.path.normpath(os.path.abspath(run)).split(os.sep)
    if parts[-1].endswith(".ckpt"):
        parts = parts[:-1]
    return "/".join(parts[-2:]) if re.fullmatch(r"[sm]\d+", parts[-1]) and len(parts) > 1 else parts[-1]


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _item_name(ds: RcsDataset, d: int, f: int) -> str:
    des = ds.designs[d]
    return f"{des['id']} @ {des['info'].freqs[f] / 1e9:.3g} GHz"


def _key(ds: RcsDataset, d: int, f: int) -> tuple:
    des = ds.designs[d]
    return (os.path.abspath(des["path"]), des["id"], int(f))


def evaluate_split(ens, ds: RcsDataset, thresh_dbsm: float, nose) -> dict:
    """Predict one split with one run; metrics + breakdown + per-item co-polar curves (for the plots)."""
    t0 = time.perf_counter()
    pred = ens.predict(ds)
    dt = time.perf_counter() - t0
    m = evaluate_predictions(ds, pred, thresh_dbsm, nose=nose)
    label = np.stack([ds.designs[d]["sigma"][f] for d, f in ds.items])
    mask = np.stack([ds.designs[d]["mask"][f] for d, f in ds.items])
    names = [_item_name(ds, d, f) for d, f in ds.items]
    br = error_breakdown(pred["sigma"], label, mask, pred["phi"], pred["pol"], thresh_dbsm, ds.info.pols, names,
                         nose_phi_deg=nose[1])
    metrics = {k: (float(m[k]) if k in m else float("nan")) for k in METRIC_KEYS}
    if "uncertainty_error_spearman" in m:
        metrics["uncertainty_error_spearman"] = float(m["uncertainty_error_spearman"])
    per_f = {f"{ds.info.freqs[int(f)] / 1e9:.4g} GHz": float(v["rms_db"]) for f, v in m.get("per_frequency", {}).items()}
    curves = {_key(ds, d, f): copolar(pred["sigma"][i], pred["pol"][i]) for i, (d, f) in enumerate(ds.items)}
    return dict(metrics=metrics, per_frequency_rms_db=per_f, breakdown=br, curves=curves,
                n_items=len(ds.items), n_designs=len(ds.designs),
                infer_ms_per_exc=1e3 * dt / max(1, int(np.prod(pred["sigma"].shape[:2]))))


# ------------------------------------------------------------------------------------------------ plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_design(path: str, ds: RcsDataset, d: int, runs: list[tuple[str, dict]], thresh_dbsm: float, nose) -> str:
    """sigma (dBsm) vs phi of design d: rows = frequencies, columns = tx polarisations (co-polar receive); the label
    (gaps where unlabelled) and the prediction of every run. With several theta values the cut nearest nose theta is drawn."""
    plt = _plt()
    des = ds.designs[d]
    freqs = list(des["freq_idx"])
    pols = sorted(np.unique(ds.exc_pol).tolist())
    th_u = np.unique(ds.exc_theta)
    th = th_u[np.argmin(np.abs(th_u - nose[0]))]
    fig, axes = plt.subplots(len(freqs), len(pols), figsize=(5.2 * len(pols), 2.9 * len(freqs)), squeeze=False,
                             sharex=True)
    ylo, yhi = np.inf, -np.inf
    for r, f in enumerate(freqs):
        lab_all = copolar(des["sigma"][f], ds.exc_pol)
        for c, p in enumerate(pols):
            ax = axes[r, c]
            sel = np.flatnonzero((ds.exc_pol == p) & np.isclose(ds.exc_theta, th))
            sel = sel[np.argsort(ds.exc_phi[sel])]
            ph = ds.exc_phi[sel]
            lab = np.where(des["mask"][f][sel], lab_all[sel], np.nan)
            ax.plot(ph, lab, color=LABEL_COLOR, linewidth=2.0, marker="o", markersize=3, label="label", zorder=3)
            shown = [lab]
            for k, (name, res) in enumerate(runs):
                cur = res.get("curves", {}).get(_key(ds, d, f))
                if cur is not None:
                    ax.plot(ph, cur[sel], color=RUN_COLORS[k % len(RUN_COLORS)], linewidth=1.5, label=name, zorder=2,
                            linestyle=("-", "--", "-.", ":")[k % 4])        # overlapping runs stay distinguishable
                    shown.append(cur[sel])
            v = np.concatenate(shown)
            v = v[np.isfinite(v)]
            if v.size:
                ylo, yhi = min(ylo, v.min()), max(yhi, v.max())
            ax.axhline(thresh_dbsm, color="#999999", linewidth=0.8, linestyle=":")
            if ph.size and ph.min() <= nose[1] <= ph.max():
                ax.axvline(nose[1], color="#999999", linewidth=0.8, linestyle="--")
            _style(ax)
            ax.set_title(f"{des['info'].freqs[f] / 1e9:.4g} GHz, tx {ds.info.pols[p]} (co-pol)", fontsize=9)
            if c == 0:
                ax.set_ylabel("sigma (dBsm)")
            if r == len(freqs) - 1:
                ax.set_xlabel(f"phi (deg), theta = {th:g} deg; dashed = nose-on")
    if np.isfinite(ylo):        # the curves, not the threshold line, set the range; the threshold shows when reached
        lo = max(ylo, thresh_dbsm) - 3.0
        for ax in axes.ravel():
            ax.set_ylim(lo, yhi + 3.0)
    h, lbl = axes[0, 0].get_legend_handles_labels()
    height = fig.get_figheight()
    fig.suptitle(f"{des['split']} design {des['id']}", fontsize=11)
    fig.legend(h, lbl, loc="lower center", ncol=min(len(lbl), 5), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.45 / height, 1, 1.0))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_histogram(path: str, name: str, errors_by_split: dict) -> str:
    """Histogram of the signed co-polar dB error (pred - label) of one run, one outline per split."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    allv = np.concatenate([e for e in errors_by_split.values() if e.size] or [np.zeros(1)])
    lim = max(1.0, float(np.percentile(np.abs(allv), 99.5)))
    bins = np.linspace(-lim, lim, 61)
    for k, (sp, e) in enumerate(errors_by_split.items()):
        if e.size:
            ax.hist(np.clip(e, -lim, lim), bins=bins, histtype="step", linewidth=2.0, color=RUN_COLORS[k % len(RUN_COLORS)],
                    label=f"{sp} (n={e.size}, rms {np.sqrt(np.mean(e ** 2)):.2f} dB)")
    ax.axvline(0.0, color=LABEL_COLOR, linewidth=0.8)
    _style(ax)
    ax.set_xlabel("co-polar error dBsm(pred) - dBsm(label) (dB, clipped at the 99.5th percentile)")
    ax.set_ylabel("entries")
    ax.set_title(f"{name}: co-polar dB error", fontsize=10)
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------------ markdown
def _f(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return str(x) if isinstance(x, (int, np.integer)) else f"{x:.{nd}f}"


def _table(hdr: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _bin_table(rows: list[dict], first: str) -> str:
    return _table([first, "n", "RMS dB", "mean abs dB", "median abs dB", "p90 abs dB", "bias dB"],
                  [[r["bin"], r["n"], _f(r["rms_db"]), _f(r["mae_db"]), _f(r["median_db"]), _f(r["p90_db"]), _f(r["bias_db"])]
                   for r in rows])


def _run_header(r: dict) -> str:
    m = r["model"]
    meta = r.get("meta") or {}
    bits = [f"checkpoint `{r['checkpoint']}`", f"{r['n_members']} member(s)", f"{r['n_params'] / 1e6:.2f} M parameters"]
    bits += [f"{k} {m[k]}" for k in ("backbone", "dim", "n_blocks") if k in m]
    if "train_seconds" in meta:
        bits.append(f"trained {meta['train_seconds'] / 3600:.2f} h")
    if "label_fraction" in meta:
        bits.append(f"label fraction {meta['label_fraction']}")
    return ", ".join(bits)


def render_markdown(rep: dict) -> str:
    out = ["# Surrogate diagnostic report\n\n",
           f"Shards `{rep['shards']}`, splits {', '.join(rep['splits_requested'])}; generated {rep['created']}.\n\n",
           f"Errors are co-polar dBsm(pred) - dBsm(label) over labelled excitations with label > {rep['thresh_dbsm']:g} dBsm. "
           f"Nose-on is theta = {rep['nose'][0]:g}, phi = {rep['nose'][1]:g} deg. Level bins are relative to the maximum of "
           f"each pattern (item, tx pol): 0..-10 dB are the lobes, below -30 dB the nulls.\n\n"]
    if rep["skipped_splits"]:
        out.append(f"Skipped (not in the shards): {', '.join(rep['skipped_splits'])}.\n\n")
    runs = rep["runs"]
    if len(runs) > 1:
        splits = rep["splits_evaluated"]
        hdr = ["run", "params (M)"]
        for sp in splits:
            hdr += [f"{sp} RMS dB", f"{sp} sector dB", f"{sp} Spearman"]
        rows = []
        for r in runs:
            row = [r["name"], f"{r['n_params'] / 1e6:.2f}"]
            for sp in splits:
                mm = r["splits"].get(sp, {}).get("metrics", {})
                row += [_f(mm.get("rms_db")), _f(mm.get("sector_err_db")), _f(mm.get("spearman"), 3)]
            rows.append(row)
        out.append("## Comparison\n\n" + _table(hdr, rows))
        for sp in splits:
            out.append(f"\n### {sp}: co-polar RMS dB per bin\n\n")
            for kind, title in (("polarization", "tx pol"), ("phi", "phi sector (deg)"), ("level", "level below peak")):
                bins = list(dict.fromkeys(b["bin"] for r in runs for b in r["splits"].get(sp, {}).get("breakdown", {}).get(kind, [])))
                rows = []
                for b in bins:
                    cells = [b]
                    for r in runs:
                        hit = [x for x in r["splits"].get(sp, {}).get("breakdown", {}).get(kind, []) if x["bin"] == b]
                        cells.append(_f(hit[0]["rms_db"]) if hit else "–")
                    rows.append(cells)
                out.append(_table([title] + [r["name"] for r in runs], rows) + "\n")
    for r in runs:
        out.append(f"\n## Run `{r['name']}`\n\n{_run_header(r)}.\n")
        if r.get("histogram"):
            out.append(f"\n![co-polar error histogram]({r['histogram']})\n")
        for sp, s in r["splits"].items():
            mm, br = s["metrics"], s["breakdown"]
            out.append(f"\n### {r['name']} / {sp}\n\n{s['n_designs']} designs, {s['n_items']} items, "
                       f"{br['n_valid']} valid co-polar entries, {_f(s['infer_ms_per_exc'], 3)} ms per excitation.\n\n")
            out.append(_table(["RMS dB (co-pol)", "RMS dB (both)", "sector dB", "Spearman", "MAE dB", "p90 dB", "bias dB"],
                              [[_f(mm["rms_db"]), _f(mm["rms_db_all"]), _f(mm["sector_err_db"]), _f(mm["spearman"], 3),
                                _f(br["overall"]["mae_db"]), _f(br["overall"]["p90_db"]), _f(br["overall"]["bias_db"])]]))
            if s["per_frequency_rms_db"]:
                out.append("\nPer frequency:\n\n" + _table(["frequency", "RMS dB"],
                                                             [[k, _f(v)] for k, v in s["per_frequency_rms_db"].items()]))
            out.append("\nBy tx polarisation:\n\n" + _bin_table(br["polarization"], "tx pol"))
            out.append("\nBy phi sector:\n\n" + _bin_table(br["phi"], "phi (deg)"))
            out.append("\nBy label level relative to the pattern maximum:\n\n" + _bin_table(br["level"], "level"))
            out.append(f"\nWorst {len(br['worst'])} items:\n\n" + _table(
                ["item", "RMS dB", "max abs dB", "bias dB", "n"],
                [[w["name"], _f(w["rms_db"]), _f(w["max_abs_db"]), _f(w["bias_db"]), w["n"]] for w in br["worst"]]))
    if rep["plots"]:
        out.append("\n## sigma vs phi\n\nLabel in black (gaps = unlabelled), one colour per run; dotted line = threshold.\n")
        for sp, paths in rep["plots"].items():
            out.append(f"\n### {sp}\n\n" + "\n".join(f"![{os.path.basename(p)}]({p})" for p in paths) + "\n")
    return "".join(out)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------------------------------------ driver
def build_report(runs: Sequence[str], shards: str, splits: Sequence[str], out: str, device: str = "cpu",
                 max_designs: int = 6, thresh_dbsm: Optional[float] = None) -> dict:
    """Evaluate every run on every split present in the shards and write report.md / report.json / plots under out."""
    from .inference import Ensemble, member_dirs
    from .train import find_checkpoint
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    names: list[str] = []
    for r in runs:
        n = run_name(r)
        names.append(n if n not in names else f"{n}#{len(names)}")
    results, datasets, skipped = [], {}, []
    thresh, nose = thresh_dbsm, None
    for run, name in zip(runs, names):
        ens = Ensemble([run], device, 0)
        cfg = ens.cfg
        if thresh is None:
            thresh = float(cfg.get("metrics", {}).get("thresh_dbsm", -80.0))
        if nose is None:
            lc = cfg.get("loss", {})
            nose = (float(lc.get("nose_theta_deg", 90.0)), float(lc.get("nose_phi_deg", 180.0)))
        dcfg = to_plain(cfg["data"])
        dcfg.update(label_fraction=1.0, shards=shards)
        mdir = member_dirs(run)[0]
        ckpt = os.path.relpath(find_checkpoint(mdir), run if os.path.isdir(run) else os.path.dirname(run))
        res = dict(name=name, run_dir=os.path.abspath(run), checkpoint=ckpt,
                   n_members=len(ens.models), n_params=int(sum(p.numel() for p in ens.models[0].parameters())),
                   model={k: v for k, v in cfg["model"].items() if isinstance(v, (int, float, str, bool))},
                   meta=_read_json(os.path.join(mdir, "run_meta.json")), splits={})
        for sp in splits:
            if sp in skipped:
                continue
            try:
                ds = RcsDataset(shards, dcfg, splits=[sp], mode="eval", with_coefficients=False)
            except ValueError:
                print(f"[report] split {sp}: no designs in the shards, skipped", flush=True)
                skipped.append(sp)
                continue
            print(f"[report] {name} / {sp}: {len(ds.items)} items", flush=True)
            res["splits"][sp] = evaluate_split(ens, ds, thresh, nose)
            datasets.setdefault(sp, ds)
        hist = os.path.join("plots", f"hist_{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}.png")
        plot_histogram(os.path.join(out, hist), name, {sp: s["breakdown"]["errors"] for sp, s in res["splits"].items()})
        res["histogram"] = hist
        results.append(res)
        del ens

    plots: dict[str, list[str]] = {}
    for sp, ds in datasets.items():
        for k in range(min(max_designs, len(ds.designs))):
            fn = os.path.join("plots", f"{sp}_{k:02d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', ds.designs[k]['id'])}.png")
            plot_design(os.path.join(out, fn), ds, k, [(r["name"], r["splits"].get(sp, {})) for r in results], thresh, nose)
            plots.setdefault(sp, []).append(fn)

    for r in results:
        for s in r["splits"].values():
            s.pop("curves")
            s["breakdown"].pop("errors")
    rep = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), shards=shards, splits_requested=list(splits),
               splits_evaluated=[sp for sp in splits if sp in datasets], skipped_splits=skipped,
               thresh_dbsm=thresh if thresh is not None else -80.0, nose=list(nose or (90.0, 180.0)), runs=results, plots=plots)
    if len(results) > 1:
        rep["comparison"] = [dict(run=r["name"], **{f"{sp}/{k}": r["splits"].get(sp, {}).get("metrics", {}).get(k)
                                                    for sp in rep["splits_evaluated"] for k in METRIC_KEYS}) for r in results]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(render_markdown(rep))
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(_jsonable(rep), f, indent=1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="run dir / checkpoint (repeat for several runs)")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--splits", nargs="*", default=["test", "ood"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-designs", type=int, default=6, help="designs per split with a sigma-vs-phi figure")
    ap.add_argument("--thresh-dbsm", type=float, default=None, help="default: metrics.thresh_dbsm of the first run")
    args = ap.parse_args(argv)
    rep = build_report(args.run, args.shards, args.splits, args.out, args.device, args.max_designs, args.thresh_dbsm)
    print(f"[report] {os.path.join(args.out, 'report.md')} ({len(rep['runs'])} run(s), splits {rep['splits_evaluated']})")
    return rep


if __name__ == "__main__":
    main()
