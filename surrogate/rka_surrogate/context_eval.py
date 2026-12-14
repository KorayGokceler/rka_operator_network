"""Evaluation of the hybrid MLFMA + model mode: k excitations of every (design, frequency) are SOLVED (their stored RWG
coefficients are the context of a context model, model.context = true), the model predicts the others. The metrics are
computed on the predicted (non-context) excitations only, so an unconditioned model evaluated at the same k is the
fair reference (it simply ignores the context).

    python -m rka_surrogate.context_eval --runs ctx=runs/ctx/last.ckpt base=runs/base/last.ckpt \\
        --shards "data/*.h5" --splits val test --ks 0 2 4 8 --out context.json

Per (run, split, k): the PRIMARY metric, the surface-current error = relative L2 error ||I_pred - I|| / ||I|| of the RWG
coefficients per excitation on the stored-coefficient excitations that are not context (mean and median over
excitations, %), then sigma RMS dB (co-polar, Austin threshold), sector error, Spearman (as evaluate.py).
Context set: data.context_eval_ids (k evenly spread stored excitations).

--transfer nearest span adds, for every run, non-learned hybrid references (sigma from the exact far field of the
corrected coefficients):
  <run>+nearest : model coefficients + the phase-extracted residual (solved - predicted) of the nearest context
                  excitation of the same polarisation;
  <run>+span    : linearity of Z I = V: V_i ~ sum_c a_ic V_c (ridge LS on the RWG excitation vectors), then
                  I_i = model_i + sum_c a_ic (I_c - model_c);
  <run>+span_only: the same fit without the model, I_i = sum_c a_ic I_c (what the solved excitations alone give).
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
from .farfield import far_field
from .inference import load_model
from .metrics import sigma_metrics
from .physics import incident_vectors
from .rwg import RWG_KEYS, rwg_quadrature


def _transfer_item(model, b, ds, d, f, ctx_ids, mode: str = "nearest", ridge: float = 1e-3):
    """Non-learned use of the solved contexts for one (design, frequency): returns (sigma (E,2) numpy, coefficients (E,N)).
    mode "nearest": add the envelope residual of the nearest same-polarisation context. mode "span" (linearity of the
    MoM system Z I = V): fit the target's excitation vector by the contexts', V_i ~ sum_c a_ic V_c (ridge least squares,
    V_n = nu_n . e exp(-j k khat . c_n) at the RWG midpoints), then I_i = model_i + sum_c a_ic (I_c - model_c): exact
    if V_i is in the span and the model is linear; the model only has to supply the out-of-span part. mode "span_only":
    the same fit without the model (I_i = sum_c a_ic I_c), i.e. what the solved excitations alone give."""
    pc = model.predict_coefficients(b)[0].to(torch.complex128)                    # (E, N) all excitations
    if mode == "span_only":                                   # no model prior: I_i = sum_c a_ic I_c (pure subspace)
        pc = torch.zeros_like(pc)
    dtype = torch.float64
    rwg = {key: b[f"rwg_{key}"].long() for key in RWG_KEYS}
    quad = rwg_quadrature(b["verts"].double(), b["tris"].long(), rwg, b["rwg_mask"], model.cfg["rule_points"], dtype=dtype)
    k = model.wavenumber(b).double()
    th, ph = torch.deg2rad(b["exc_theta"][0].double()), torch.deg2rad(b["exc_phi"][0].double())
    kh, _ = incident_vectors(th, ph, b["exc_pol"][0])
    ph_e = torch.exp(1j * k[0] * (quad.mid[0].double() @ kh.T)).T                   # (E, N): envelope = I * ph_e
    ctx_ids = torch.as_tensor(np.asarray(ctx_ids, dtype=np.int64))
    if len(ctx_ids):
        cre, cim = ds.read_coefficients(d, f, ctx_ids.numpy())
        resid = torch.from_numpy(cre + 1j * cim).to(torch.complex128) - pc[ctx_ids]   # (C, N) raw coefficients
        if mode == "nearest":
            res = resid * ph_e[ctx_ids]                                               # envelopes
            cosang = kh @ kh[ctx_ids].T                                               # (E, C)
            same = b["exc_pol"][0][:, None] == b["exc_pol"][0][ctx_ids][None, :]
            score = torch.where(same, cosang, cosang - 10.0)                           # prefer the same polarisation
            near = score.argmax(1)
            pc = pc + res[near] / ph_e
        elif mode in ("span", "span_only"):
            _, ee = incident_vectors(th, ph, b["exc_pol"][0])
            nv = quad.nu[0].double()
            V = (nv @ ee.T).T.to(torch.complex128) / ph_e                             # (E, N): nu . e exp(-jk khat.c)
            Vc = V[ctx_ids]                                                            # (C, N)
            G = Vc.conj() @ Vc.T                                                       # (C, C)
            G = G + ridge * torch.trace(G).real / len(ctx_ids) * torch.eye(len(ctx_ids), dtype=G.dtype)
            A = torch.linalg.solve(G, Vc.conj() @ V.T).T                               # (E, C)
            pc = pc + A @ resid
        else:
            raise ValueError(f"unknown transfer mode {mode!r}")
    F = far_field(pc[None], quad, k, th[None], ph[None])[0]
    return (4.0 * np.pi * (F.real ** 2 + F.imag ** 2)).numpy(), pc


@torch.no_grad()
def evaluate_context(model, cfg: dict, shards, split: str, k: int, device: str = "cpu", coefficients: bool = True,
                     design_ids: Optional[Sequence[str]] = None, cache_dir: Optional[str] = None,
                     thresh_dbsm: float = -80.0, transfer=False) -> dict:
    """transfer: False (the model) | "nearest" | "span" (non-learned use of the contexts, _transfer_item)."""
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
        d, f = ds.items[i]
        if transfer:
            sig, pc_all = _transfer_item(model, b, ds, d, f, it.get("ctx_id", np.zeros(0, np.int64)),
                                         "nearest" if transfer is True else transfer)
            preds.append(sig)
        else:
            out = model(b, return_coefficients=False)
            preds.append(out["sigma"].float().cpu().numpy()[0])
        labels.append(it["sigma"])
        masks.append(b["exc_mask"].cpu().numpy()[0])
        th.append(it["exc_theta"]), ph.append(it["exc_phi"]), po.append(it["exc_pol"]), grp.append(it["freq_idx"])
        if coefficients:
            des = ds.designs[d]
            ids = np.setdiff1d(np.intersect1d(des["coef_idx"], np.flatnonzero(des["mask"][f])), it.get("ctx_id", []))
            if ids.size:
                if transfer:
                    pc = pc_all[ids].numpy()
                else:
                    sub = dict(b, exc_theta=b["exc_theta"][:, ids], exc_phi=b["exc_phi"][:, ids], exc_pol=b["exc_pol"][:, ids])
                    pc = model.predict_coefficients(sub).numpy()[0]                     # (Kc, N)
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
                     design_ids=None, cache_dir=None, transfer=(), model_rows: bool = True) -> list[dict]:
    """transfer: modes of the non-learned references to add per run ("nearest", "span"; True = both)."""
    modes = ["nearest", "span", "span_only"] if transfer is True else list(transfer or [])
    rows = []
    for name, path in runs.items():
        model, cfg = load_model(path, device)
        for tr in ([False] if model_rows else []) + modes:
            for sp in splits:
                for k in ks:
                    if tr and k == 0:
                        continue                                     # transfer at k = 0 == the model itself
                    try:
                        m = evaluate_context(model, cfg, shards, sp, k, device, coefficients, design_ids, cache_dir,
                                             transfer=tr)
                    except ValueError:
                        continue                                     # split not in the shards
                    m["run"] = name + (f"+{tr}" if tr else "")
                    rows.append(m)
                    print(f"[context_eval] {m['run']:24s} {sp:5s} k={k:2d}  current rel-L2 {100 * m['coef_rel_mean']:.1f} % "
                          f"(median {100 * m['coef_rel_median']:.1f} %)  sigma rms {m['rms_db']:.3f} dB  "
                          f"sector {m['sector_err_db']:.3f}  {m['seconds']:.0f} s", flush=True)
    return rows


def table(rows: list[dict]) -> str:
    lines = ["| run | split | k (solved) | current rel-L2 mean % | median % | sigma RMS dB | sector dB | Spearman |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['split']} | {r['k']} | {100 * r['coef_rel_mean']:.1f} | {100 * r['coef_rel_median']:.1f} | "
                     f"{r['rms_db']:.3f} | {r['sector_err_db']:.3f} | {r['spearman']:.3f} |")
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
    ap.add_argument("--transfer", nargs="*", default=[], choices=["nearest", "span", "span_only"],
                    help="also the non-learned references: nearest-context residual transfer / span (linearity) correction")
    ap.add_argument("--references-only", action="store_true", help="with --transfer: skip the plain model rows")
    ap.add_argument("--out", default=None, help="JSON output (a .md table is written next to it)")
    args = ap.parse_args(argv)
    runs = dict((r.split("=", 1) if "=" in r else (os.path.basename(r.rstrip("/")), r)) for r in args.runs)
    rows = run_context_eval(runs, args.shards, args.splits, args.ks, args.device, not args.no_coefficients,
                            args.design_ids, args.cache_dir, args.transfer, not args.references_only)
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
