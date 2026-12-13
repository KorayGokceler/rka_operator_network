"""Evaluation of the hybrid MLFMA + model mode: k excitations of every (design, frequency) are SOLVED (their stored RWG
coefficients are the context of a context model, model.context = true), the model predicts the others. The metrics are
computed on the predicted (non-context) excitations only, so an unconditioned model evaluated at the same k is the
fair reference (it simply ignores the context).

    python -m rka_surrogate.context_eval --runs ctx=runs/ctx/last.ckpt base=runs/base/last.ckpt \\
        --shards "data/*.h5" --splits val test --ks 0 2 4 8 --out context.json

Per (run, split, k): sigma RMS dB (co-polar, Austin threshold), sector error, Spearman (as evaluate.py) and the relative
L2 error ||I_pred - I|| / ||I|| of the RWG coefficients on the stored-coefficient excitations that are not context
(mean and median over excitations). Context set: data.context_eval_ids (k evenly spread stored excitations).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch

from .config import to_plain
from .data import RcsDataset, collate, to_device
from .inference import load_model
from .metrics import sigma_metrics


@torch.no_grad()
def evaluate_context(model, cfg: dict, shards, split: str, k: int, device: str = "cpu", coefficients: bool = True,
                     design_ids: Optional[Sequence[str]] = None, cache_dir: Optional[str] = None,
                     thresh_dbsm: float = -80.0) -> dict:
    dcfg = to_plain(cfg["data"])
    dcfg.update(label_fraction=1.0, shards=shards, ctx_eval=int(k), ctx_max=0)
    if design_ids is not None:
        dcfg["design_ids"] = list(design_ids)
    if cache_dir is not None:
        dcfg["cache_dir"] = cache_dir
    ds = RcsDataset(shards, dcfg, splits=[split], mode="eval", with_coefficients=False)
    model.eval()
    preds, labels, masks, th, ph, po, grp, rel = [], [], [], [], [], [], [], []
    t0 = time.perf_counter()
    for i in range(len(ds)):
        it = ds[i]
        b = to_device(collate([it]), device)
        out = model(b, return_coefficients=False)
        preds.append(out["sigma"].float().cpu().numpy()[0])
        labels.append(it["sigma"])
        masks.append(b["exc_mask"].cpu().numpy()[0])
        th.append(it["exc_theta"]), ph.append(it["exc_phi"]), po.append(it["exc_pol"]), grp.append(it["freq_idx"])
        if coefficients:
            d, f = ds.items[i]
            des = ds.designs[d]
            ids = np.setdiff1d(np.intersect1d(des["coef_idx"], np.flatnonzero(des["mask"][f])), it.get("ctx_id", []))
            if ids.size:
                sub = dict(b, exc_theta=b["exc_theta"][:, ids], exc_phi=b["exc_phi"][:, ids], exc_pol=b["exc_pol"][:, ids])
                pc = model.predict_coefficients(sub).numpy()[0]                         # (Kc, N)
                cre, cim = ds.read_coefficients(d, f, ids)
                tr = cre + 1j * cim
                rel += list(np.linalg.norm(pc - tr, axis=1) / np.maximum(np.linalg.norm(tr, axis=1), 1e-30))
    m = sigma_metrics(np.stack(preds), np.stack(labels), np.stack(masks), np.stack(th), np.stack(ph), np.stack(po),
                      group=np.asarray(grp), thresh_dbsm=thresh_dbsm,
                      sector_deg=cfg["loss"].get("sector_deg", 30.0), nose_theta_deg=cfg["loss"].get("nose_theta_deg", 90.0),
                      nose_phi_deg=cfg["loss"].get("nose_phi_deg", 180.0))
    m.update(k=int(k), split=split, n_items=len(ds), seconds=time.perf_counter() - t0,
             coef_rel_mean=float(np.mean(rel)) if rel else float("nan"),
             coef_rel_median=float(np.median(rel)) if rel else float("nan"), n_coef=len(rel))
    return m


def run_context_eval(runs: dict, shards, splits=("val", "test"), ks=(0, 2, 4, 8), device="cpu", coefficients=True,
                     design_ids=None, cache_dir=None) -> list[dict]:
    rows = []
    for name, path in runs.items():
        model, cfg = load_model(path, device)
        for sp in splits:
            for k in ks:
                try:
                    m = evaluate_context(model, cfg, shards, sp, k, device, coefficients, design_ids, cache_dir)
                except ValueError:
                    continue                                         # split not in the shards
                m["run"] = name
                rows.append(m)
                print(f"[context_eval] {name:20s} {sp:5s} k={k:2d}  rms {m['rms_db']:.3f} dB  sector {m['sector_err_db']:.3f}"
                      f"  coef rel {m['coef_rel_mean']:.3f} (median {m['coef_rel_median']:.3f})  {m['seconds']:.0f} s", flush=True)
    return rows


def table(rows: list[dict]) -> str:
    lines = ["| run | split | k (solved) | RMS dB | sector dB | Spearman | coef rel err (mean / median) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['split']} | {r['k']} | {r['rms_db']:.3f} | {r['sector_err_db']:.3f} | {r['spearman']:.3f} | "
                     f"{r['coef_rel_mean']:.3f} / {r['coef_rel_median']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=checkpoint-or-run-dir (or just a path)")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--ks", nargs="*", type=int, default=[0, 2, 4, 8])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-coefficients", action="store_true")
    ap.add_argument("--design-ids", nargs="*", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None, help="JSON output (a .md table is written next to it)")
    args = ap.parse_args(argv)
    runs = dict((r.split("=", 1) if "=" in r else (os.path.basename(r.rstrip("/")), r)) for r in args.runs)
    rows = run_context_eval(runs, args.shards, args.splits, args.ks, args.device, not args.no_coefficients,
                            args.design_ids, args.cache_dir)
    md = table(rows)
    print(md)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1, default=float)
        with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
            f.write(md)
    return rows


if __name__ == "__main__":
    main()
