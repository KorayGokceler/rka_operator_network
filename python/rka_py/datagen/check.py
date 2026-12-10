"""Sanity check of generated shards: solver convergence, timing, label coverage, RCS ranges, and σ(φ) plots.

    python -m rka_py.datagen.check shards/*.h5 [--out check_plots/] [--threads 20]

Per design: labelled frequencies/excitations, GMRES iterations (min/mean/max), seconds per excitation, setup time,
max relative residual, σ range (dBsm) of the co-polarised VV (σθθ) and HH (σφφ) labels, NaN / non-positive labels,
stored RWG coefficients. Then a cost summary (core-hours per design-frequency, extrapolation to the whole manifest)
and, with --out, one PNG per labelled frequency with σ_VV(φ) and σ_HH(φ) of every design.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from .shard import ShardSet


def _db(x: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def _root_attrs(path: str) -> dict:
    with h5py.File(path, "r") as f:
        a = dict(f.attrs)
    out = {}
    for k in ("frequencies_hz", "theta_deg", "phi_deg", "polarizations", "family"):
        if k in a:
            v = a[k]
            out[k] = [x.decode() if isinstance(x, bytes) else x for x in v] if k == "polarizations" else np.asarray(v)
    return out


def check(paths: list[str], out: str | None = None, threads: int = 20, n_manifest: int | None = None) -> dict:
    meta = _root_attrs(paths[0])
    freqs = np.asarray(meta.get("frequencies_hz", []), dtype=float)
    phi = np.asarray(meta.get("phi_deg", []), dtype=float)
    pols = meta.get("polarizations", ["theta", "phi"])
    rows, problems = [], []
    per_df_core_h = []
    curves: dict[int, list] = {}
    with ShardSet(paths) as ss:
        for did in ss.design_ids():
            md = ss.read_design(did, with_coeff=False)
            if md.status != "ok":
                problems.append(f"{did}: status {md.status}")
                rows.append({"id": did, "status": md.status})
                continue
            Nf, Na, Np, _ = md.sigma.shape
            mask = md.mask.astype(bool).reshape(Nf, Na, Np)
            fl = np.where(mask.any(axis=(1, 2)))[0]
            for fi in fl:
                m = mask[fi]
                it = md.n_iterations[fi].reshape(Na, Np)[m]
                te = md.t_exc[fi].reshape(Na, Np)[m]
                vv = md.sigma[fi, :, 0, 0] if Np > 0 else None
                hh = md.sigma[fi, :, 1, 1] if Np > 1 else None
                lab = md.sigma[fi][np.broadcast_to(m[..., None], md.sigma[fi].shape)]
                bad = int(np.sum(~np.isfinite(lab)) + np.sum(lab <= 0))
                res = float(md.max_rel_residual[fi]) if md.max_rel_residual is not None else float("nan")
                core_h = float(np.nansum(te) + (md.setup_seconds[fi] if np.isfinite(md.setup_seconds[fi]) else 0)) \
                    * threads / 3600.0
                full_core_h = core_h * (Na * Np) / max(int(m.sum()), 1)
                per_df_core_h.append(full_core_h)
                r = {"id": did, "split": md.split, "N": md.n_unknowns, "f_GHz": round(freqs[fi] / 1e9, 4) if freqs.size else fi,
                     "n_exc": int(m.sum()), "it_min": int(it.min()), "it_mean": round(float(it.mean()), 1),
                     "it_max": int(it.max()), "s_per_exc": round(float(np.nanmean(te)), 2),
                     "setup_s": round(float(md.setup_seconds[fi]), 1), "max_residual": res,
                     "VV_dBsm": [round(float(np.nanmin(_db(vv))), 1), round(float(np.nanmax(_db(vv))), 1)] if vv is not None else None,
                     "HH_dBsm": [round(float(np.nanmin(_db(hh))), 1), round(float(np.nanmax(_db(hh))), 1)] if hh is not None else None,
                     "bad_labels": bad, "n_coeff_exc": int(md.coeff_exc_index.size), "core_h_full_freq": round(full_core_h, 2)}
                rows.append(r)
                if bad:
                    problems.append(f"{did} f{fi}: {bad} NaN/non-positive labelled σ values")
                if np.isfinite(res) and res > 1.5e-3:
                    problems.append(f"{did} f{fi}: max residual {res:.2e} > tolerance")
                if it.max() >= 900:
                    problems.append(f"{did} f{fi}: an excitation hit ~max_iter ({it.max()} iterations)")
                if vv is not None and np.nanmax(_db(vv)) > 10:
                    problems.append(f"{did} f{fi}: σ_VV up to {np.nanmax(_db(vv)):.1f} dBsm (implausibly large for a 23 cm model)")
                curves.setdefault(int(fi), []).append((did, vv, hh))
    summary = {"designs": len({r['id'] for r in rows}), "rows": rows, "problems": problems}
    if per_df_core_h:
        mean_df = float(np.mean(per_df_core_h))
        summary["core_h_per_design_frequency"] = round(mean_df, 2)
        if n_manifest and freqs.size:
            total = mean_df * n_manifest * freqs.size
            summary["extrapolated_total_core_h"] = round(total, 0)
            summary["extrapolated_days_on_160_cores"] = round(total / 160 / 24, 2)
    if out and curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(out).mkdir(parents=True, exist_ok=True)
        for fi, cs in curves.items():
            fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
            for did, vv, hh in cs:
                if vv is not None:
                    ax[0].plot(phi, _db(vv), lw=1, label=did)
                if hh is not None:
                    ax[1].plot(phi, _db(hh), lw=1, label=did)
            ftxt = f"{freqs[fi] / 1e9:.3f} GHz" if freqs.size else f"f{fi}"
            ax[0].set(title=f"VV (σθθ), {ftxt}", ylabel="RKA (dBsm)")
            ax[1].set(title=f"HH (σφφ), {ftxt}", ylabel="RKA (dBsm)", xlabel="φ (°)  [θ = 90°; PRIME: φ = 180° burun, φ = 0° kuyruk yönü]")
            for a in ax:
                a.grid(alpha=0.3)
                a.legend(fontsize=7, ncol=4)
            fig.tight_layout()
            fig.savefig(Path(out) / f"sigma_f{fi}.png", dpi=110)
            plt.close(fig)
        summary["plots"] = sorted(str(p) for p in Path(out).glob("sigma_f*.png"))
    return summary


def _fmt(s: dict) -> str:
    lines = [f"designs: {s['designs']}"]
    hdr = ("id", "split", "N", "f_GHz", "n_exc", "it_min", "it_mean", "it_max", "s_per_exc", "setup_s",
           "max_residual", "VV_dBsm", "HH_dBsm", "bad_labels", "n_coeff_exc", "core_h_full_freq")
    lines.append("  ".join(hdr))
    for r in s["rows"]:
        lines.append("  ".join(str(r.get(h, "")) if not isinstance(r.get(h), float) or h != "max_residual"
                               else f"{r[h]:.1e}" for h in hdr))
    if "core_h_per_design_frequency" in s:
        lines.append(f"core-hours per design and frequency (all excitations): {s['core_h_per_design_frequency']}")
    if "extrapolated_total_core_h" in s:
        lines.append(f"extrapolated full dataset: {s['extrapolated_total_core_h']:.0f} core-h "
                     f"≈ {s['extrapolated_days_on_160_cores']} days on 160 cores")
    lines.append("problems: " + ("none" if not s["problems"] else ""))
    lines += [f"  - {p}" for p in s["problems"]]
    if s.get("plots"):
        lines.append("plots: " + ", ".join(s["plots"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", default=None, help="directory for the σ(φ) PNGs")
    ap.add_argument("--threads", type=int, default=20, help="cores per solver process (for core-hours)")
    ap.add_argument("--n-designs", type=int, default=240, help="designs of the full manifest (extrapolation)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    s = check(a.shards, a.out, a.threads, a.n_designs)
    print(json.dumps(s, indent=1, default=float) if a.json else _fmt(s))
    return 1 if s["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
