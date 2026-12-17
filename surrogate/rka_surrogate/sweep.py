"""Architecture sweep: train every variant of a sweep file (x seeds) on the same data and budget, evaluate on the
val / test / ood splits, and write one comparison table. Restartable: a finished run (result.json) is skipped, an
interrupted one resumes from its last.ckpt (Colab disconnects, TRUBA time limits).

    python -m rka_surrogate.sweep --sweep surrogate/configs/sweeps/arch_v1.yaml --shards "data/*.h5" \\
        --out sweeps/arch_v1 [--only galerkin anchor] [--seeds 0 1] [--override train.max_steps=500] [--list]

Sweep file:
    name: arch_v1
    base: configs/base.yaml            # relative to the sweep file (optional; default = the package base.yaml)
    common: {train.max_steps: 20000, ...}          # dotted overrides for every variant
    seeds: [0]
    variants:
      galerkin: {}                                  # dotted overrides of this variant
      anchor:   {model.backbone: anchor}

Output: <out>/<variant>/s<seed>/ (checkpoints, run_meta.json, result.json), <out>/results.json (every run) and
<out>/results.md (mean +- std over seeds per variant, sorted by the val sigma RMS error). The run with the best val
error is the one to scale up; test and ood are reported, never used for selection.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from .config import load_config, parse_overrides, resolve_derived, to_plain

METRIC_KEYS = ("rms_db", "rms_db_all", "sector_err_db", "spearman")
# surface-current accuracy (primary metric): relative L2 error of the RWG coefficients, current_metrics.py
CURRENT_COLS = ("coef_rel_l2", "coef_rel_l2_median")


def load_sweep(path: str, extra: dict | None = None) -> dict:
    import yaml
    p = Path(path)
    sw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(sw.get("variants"), dict) or not sw["variants"]:
        raise ValueError(f"{path}: 'variants' must be a non-empty mapping")
    base = sw.get("base")
    sw["base"] = str((p.parent / base).resolve()) if base else None
    sw["common"] = dict(sw.get("common") or {}, **(extra or {}))
    sw.setdefault("seeds", [0])
    sw.setdefault("name", p.stem)
    return sw


def variant_config(sw: dict, name: str, shards: str, run_dir: str):
    ov = dict(sw["common"])
    ov.update(sw["variants"][name] or {})
    ov["data.shards"] = shards
    cfg = load_config(sw["base"], ov)
    cfg["log_dir"], cfg["exp_name"] = os.path.dirname(run_dir), os.path.basename(run_dir)
    return cfg


def count_parameters(cfg: dict) -> int:
    from .inference import count_parameters as count_model
    return count_model(to_plain(cfg)["model"])


def save_untrained(cfg: dict, seed: int, run_dir: str) -> str:
    """train.max_steps = 0: store the initial model as last.ckpt (the PO baseline row of the table)."""
    import torch
    from .inference import build_model
    torch.manual_seed(seed)
    plain = resolve_derived(to_plain(cfg))
    model = build_model(plain["model"])
    path = os.path.join(run_dir, "last.ckpt")
    torch.save({"hyper_parameters": {"cfg": plain}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}}, path)
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump({"train_seconds": 0.0, "label_fraction": plain["data"].get("label_fraction", 1.0)}, f)
    return path


def _last_ckpt(run_dir: str):
    p = os.path.join(run_dir, "last.ckpt")
    return p if os.path.isfile(p) else None


def evaluate_run(run_dir: str, shards: str, splits, device: str, thresh_dbsm: float, nose, currents: bool = True) -> dict:
    """Metrics of a trained run on each split that exists in the shards (+ inference seconds per excitation)."""
    from .data import RcsDataset
    from .evaluate import evaluate_predictions
    from .inference import Ensemble
    from .inference import inference_data_cfg
    ens = Ensemble([run_dir], device, 0)
    dcfg = inference_data_cfg(ens.cfg)             # xattn / query / abupt: rwg_feat of all RWGs, no train queries
    dcfg.update(label_fraction=1.0, shards=shards)
    out = {}
    for sp in splits:
        try:
            ds = RcsDataset(shards, dcfg, splits=[sp], mode="eval", with_coefficients=False)
        except ValueError:
            continue                                                 # split not present in these shards
        t0 = time.perf_counter()
        pred = ens.predict(ds)
        dt = time.perf_counter() - t0
        m = evaluate_predictions(ds, pred, thresh_dbsm, nose=nose)
        n_exc = int(np.prod(pred["sigma"].shape[:2]))
        out[sp] = {k: (float(m[k]) if k in m else float("nan")) for k in METRIC_KEYS}
        out[sp].update(per_frequency_rms_db={str(f): float(v["rms_db"]) for f, v in m.get("per_frequency", {}).items()},
                       n_items=len(ds.items), infer_ms_per_exc=1e3 * dt / max(1, n_exc))
        if currents:
            from .current_metrics import CURRENT_KEYS, current_errors
            c = current_errors(ens.models, ds, device)
            out[sp].update({k: c[k] for k in CURRENT_KEYS}, coef_rel_l2_per_frequency=c["per_frequency"])
    return out


def run_one(sw: dict, name: str, seed: int, args) -> dict:
    run_dir = os.path.join(args.out, name, f"s{seed}")
    res_path = os.path.join(run_dir, "result.json")
    if os.path.isfile(res_path):
        print(f"[sweep] {name}/s{seed}: done, skipping", flush=True)
        return json.load(open(res_path))
    cfg = variant_config(sw, name, args.shards, run_dir)
    cfg["seed"] = seed
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(to_plain(cfg), f, indent=1)
    n_par = count_parameters(cfg)
    print(f"[sweep] {name}/s{seed}: {n_par / 1e6:.2f} M parameters -> {run_dir}", flush=True)
    import torch
    from .train import train_one
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if int(cfg["train"].get("max_steps", -1)) == 0:      # untrained reference (zero-initialised head = PO baseline)
        save_untrained(cfg, seed, run_dir)
    else:
        train_one(cfg, seed, run_dir, resume=_last_ckpt(run_dir))
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else float("nan")
    meta_p = os.path.join(run_dir, "run_meta.json")
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    lc = cfg["loss"]
    ev = {} if args.skip_eval else evaluate_run(
        run_dir, args.shards, args.splits, args.device, float(cfg.get("metrics", {}).get("thresh_dbsm", -80.0)),
        (float(lc.get("nose_theta_deg", 90.0)), float(lc.get("nose_phi_deg", 180.0))), currents=not args.no_currents)
    res = dict(variant=name, seed=seed, run_dir=run_dir, n_params=n_par, train_wall_s=wall,
               train_seconds=meta.get("train_seconds", wall), peak_gpu_gb=peak, overrides=sw["variants"][name] or {},
               splits=ev)
    with open(res_path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


def _ms(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std()) if v.size > 1 else 0.0


def summarize(results: list[dict], splits) -> tuple[list[dict], str]:
    rows = []
    for name in dict.fromkeys(r["variant"] for r in results):
        rs = [r for r in results if r["variant"] == name]
        row = dict(variant=name, n_seeds=len(rs), n_params=rs[0]["n_params"],
                   train_h=_ms([r["train_seconds"] / 3600 for r in rs])[0], peak_gpu_gb=_ms([r["peak_gpu_gb"] for r in rs])[0])
        for sp in splits:
            for k in METRIC_KEYS + CURRENT_COLS + ("infer_ms_per_exc",):
                row[f"{sp}/{k}"] = _ms([r["splits"].get(sp, {}).get(k, float("nan")) for r in rs])
        rows.append(row)
    # sorted by the current error (primary metric) when every run has it, else by sigma RMS dB
    key = next((f"{sp}/coef_rel_l2" for sp in splits if all(np.isfinite(r[f"{sp}/coef_rel_l2"][0]) for r in rows)), None) \
        or next((f"{sp}/rms_db" for sp in splits if any(np.isfinite(r[f"{sp}/rms_db"][0]) for r in rows)), None)
    if key:
        rows.sort(key=lambda r: (not np.isfinite(r[key][0]), r[key][0]))
    f = lambda m: "–" if not np.isfinite(m[0]) else (f"{m[0]:.2f}" if m[1] == 0 or not np.isfinite(m[1]) else f"{m[0]:.2f} ± {m[1]:.2f}")  # noqa: E731
    shown = [sp for sp in splits if any(np.isfinite(r[f"{sp}/rms_db"][0]) for r in rows)]
    hdr = ["variant", "seeds", "params (M)", "train (h)", "GPU (GB)"]
    pct = lambda m: "–" if not np.isfinite(m[0]) else (f"{100 * m[0]:.1f}" if m[1] == 0 or not np.isfinite(m[1])  # noqa: E731
                                                      else f"{100 * m[0]:.1f} ± {100 * m[1]:.1f}")
    for sp in shown:
        hdr += [f"{sp} current relL2 %", f"{sp} current median %", f"{sp} RMS dB", f"{sp} sector dB", f"{sp} Spearman"]
    hdr += ["infer ms/exc"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = [r["variant"], str(r["n_seeds"]), f"{r['n_params'] / 1e6:.2f}", f"{r['train_h']:.2f}",
                 "–" if not np.isfinite(r["peak_gpu_gb"]) else f"{r['peak_gpu_gb']:.1f}"]
        for sp in shown:
            cells += [pct(r[f"{sp}/coef_rel_l2"]), pct(r[f"{sp}/coef_rel_l2_median"]), f(r[f"{sp}/rms_db"]),
                      f(r[f"{sp}/sector_err_db"]), f(r[f"{sp}/spearman"])]
        cells.append(f(r[f"{shown[0]}/infer_ms_per_exc"]) if shown else "–")
        lines.append("| " + " | ".join(cells) + " |")
    note = (f"\nSorted by {key} (lower is better). current relL2 = relative L2 error of the RWG coefficients "
            f"||I_pred - I_true|| / ||I_true|| over the stored-coefficient excitations (mean / median, %). "
            f"Checkpoint selection uses val only; test/ood are for reporting.\n" if key else "")
    return rows, "\n".join(lines) + "\n" + note


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--shards", default=None, help="shard glob (required unless --list)")
    ap.add_argument("--out", default=None, help="output dir (default sweeps/<sweep name>)")
    ap.add_argument("--only", nargs="*", default=None, help="run only these variants")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--override", nargs="*", default=[], help="extra dotted overrides for every variant")
    ap.add_argument("--splits", nargs="*", default=["val", "test", "ood"])
    ap.add_argument("--device", default="cuda" if _cuda() else "cpu")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--no-currents", action="store_true", help="skip the surface-current (coefficient) metrics")
    ap.add_argument("--list", action="store_true", help="print the variants with their parameter counts and exit")
    ap.add_argument("--names", action="store_true", help="print the variant names (one line, space separated) and exit")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild results.md/json from the finished runs")
    args = ap.parse_args(argv)
    sw = load_sweep(args.sweep, parse_overrides(args.override))
    names = list(sw["variants"]) if not args.only else args.only
    bad = [n for n in names if n not in sw["variants"]]
    if bad:
        raise SystemExit(f"unknown variants {bad}; available: {list(sw['variants'])}")
    if args.names:
        print(" ".join(names))
        return []
    if args.list:
        for n in names:
            cfg = variant_config(sw, n, args.shards or "unused", os.path.join("x", n))
            print(f"{n:28s} {count_parameters(cfg) / 1e6:6.2f} M   {sw['variants'][n] or {}}")
        return []
    args.out = args.out or os.path.join("sweeps", sw["name"])
    os.makedirs(args.out, exist_ok=True)
    if not args.summary_only:
        if not args.shards:
            raise SystemExit("--shards is required")
        seeds = args.seeds if args.seeds is not None else list(sw["seeds"])
        for n in names:
            for s in seeds:
                run_one(sw, n, int(s), args)
    results = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.out, "*", "s*", "result.json")))]
    rows, md = summarize(results, args.splits)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(f"# Sweep {sw['name']}\n\n{md}")
    print(md, flush=True)
    return results


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:          # noqa: BLE001
        return False


if __name__ == "__main__":
    main()
