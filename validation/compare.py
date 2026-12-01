#!/usr/bin/env python3
"""Compare a solver result file (result.h5) with an analytic / tabulated reference.

Reads the HDF5 layout of docs/contracts/result_hdf5.md directly with h5py.

References
----------
``mie``    PEC sphere, needs ``--radius``.
``po``     flat PEC plate in z=0 (monostatic or bistatic), needs ``--plate LX LY``.
``csv``    table ``angle_deg, sigma_dbsm`` (monostatic angle axis = phi if the sweep varies phi
           else theta), optional extra column ``pol`` ("theta_theta", ...) - see ``--reference-csv``.

Metrics are dB differences  10*log10(sigma_solver / sigma_ref)  evaluated where the reference is
within ``--dynamic-range`` dB of its peak (nulls are dominated by noise and excluded).

Examples::

    python validation/compare.py result.h5 --reference mie --radius 1.0 --out plots/
    python validation/compare.py result.h5 --reference po --plate 0.5 0.5 --tol-db 1.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import rka_py  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from rka_py.analytic import mie_pec_rcs, po_plate_bistatic, rcs_to_dbsm  # noqa: E402

RX = ("theta", "phi")


# ---------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------
def load_result(path: str) -> dict:
    """Read the parts of result.h5 needed for validation."""
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") not in ("rka-result", b"rka-result"):
            raise ValueError(f"{path}: not an rka-result file")
        meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["meta"].attrs.items()}
        pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f["excitations/polarizations"][...]]
        res = {
            "meta": meta,
            "frequency_hz": float(meta["frequency_hz"]),
            "mode": str(meta["mode"]),
            "theta_deg": f["excitations/theta_deg"][...],
            "phi_deg": f["excitations/phi_deg"][...],
            "polarizations": pols,
            "sigma_m2": f["rcs/sigma_m2"][...],
        }
        if "rcs/far_field_re" in f:
            res["far_field"] = f["rcs/far_field_re"][...] + 1j * f["rcs/far_field_im"][...]
        if "rcs/obs_theta_deg" in f:
            res["obs_theta_deg"] = f["rcs/obs_theta_deg"][...]
            res["obs_phi_deg"] = f["rcs/obs_phi_deg"][...]
    return res


# ---------------------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------------------
def mie_reference(res: dict, radius_m: float) -> np.ndarray:
    """Mie sigma with the same shape as ``res['sigma_m2']``."""
    f = res["frequency_hz"]
    sig = np.zeros_like(res["sigma_m2"])
    for ia, (ti, pi_) in enumerate(zip(res["theta_deg"], res["phi_deg"])):
        for ip, pol in enumerate(res["polarizations"]):
            if res["mode"] == "bistatic":
                r = mie_pec_rcs(radius_m, f, ti, pi_, pol, res["obs_theta_deg"], res["obs_phi_deg"])
                sig[ia, ip, :, 0], sig[ia, ip, :, 1] = r["sigma_theta"], r["sigma_phi"]
            else:
                r = mie_pec_rcs(radius_m, f, ti, pi_, pol, ti, pi_)
                sig[ia, ip, 0], sig[ia, ip, 1] = float(r["sigma_theta"]), float(r["sigma_phi"])
    return sig


def po_reference(res: dict, length_x: float, length_y: float) -> np.ndarray:
    """PO sigma of a rectangular plate (z = 0 plane) with the shape of ``res['sigma_m2']``."""
    f = res["frequency_hz"]
    sig = np.zeros_like(res["sigma_m2"])
    for ia, (ti, pi_) in enumerate(zip(res["theta_deg"], res["phi_deg"])):
        for ip, pol in enumerate(res["polarizations"]):
            if res["mode"] == "bistatic":
                ot, op = res["obs_theta_deg"], res["obs_phi_deg"]
            else:
                ot, op = ti, pi_
            r = po_plate_bistatic(length_x, length_y, f, ti, pi_, ot, op)
            for irx, rx in enumerate(RX):
                v = r[f"sigma_{rx}_{pol}"]
                if res["mode"] == "bistatic":
                    sig[ia, ip, :, irx] = v
                else:
                    sig[ia, ip, irx] = float(v)
    return sig


def csv_reference(res: dict, csv_path: str) -> np.ndarray:
    """Reference from a CSV with header ``angle_deg,sigma_dbsm[,pol]`` (monostatic only).

    ``pol`` is ``theta_theta`` / ``phi_phi`` / ... (rx_tx); rows without ``pol`` apply to
    the co-polarized components.  Values are linearly interpolated onto the solver angles; the
    angle axis is the varying incidence angle (phi if it varies, else theta).
    """
    if res["mode"] != "monostatic":
        raise ValueError("CSV references are supported for monostatic results only")
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    data = np.atleast_1d(data)
    cols = data.dtype.names
    ang = np.asarray(data["angle_deg"], dtype=float)
    db = np.asarray(data["sigma_dbsm"], dtype=float)
    poln = np.asarray(data["pol"]) if "pol" in cols else np.array([""] * ang.size)
    axis = res["phi_deg"] if np.ptp(res["phi_deg"]) > np.ptp(res["theta_deg"]) else res["theta_deg"]
    sig = np.full_like(res["sigma_m2"], np.nan)
    for ip, tx in enumerate(res["polarizations"]):
        for irx, rx in enumerate(RX):
            key = f"{rx}_{tx}"
            sel = poln == key
            if not sel.any() and rx == tx:
                sel = poln == ""
            if not sel.any():
                continue
            o = np.argsort(ang[sel])
            sig[:, ip, irx] = 10.0 ** (np.interp(axis, ang[sel][o], db[sel][o]) / 10.0)
    return sig


# ---------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------
def _series(
    res: dict, sigma: np.ndarray, ia: int | None, ip: int, irx: int, cut: float | None = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """(x axis, sigma, axis label) of one polarization combination.

    Bistatic results may contain several observation cuts; ``cut`` selects the value of the
    non-varying observation angle (default: the first one).
    """
    if res["mode"] == "bistatic":
        ot, op = res["obs_theta_deg"], res["obs_phi_deg"]
        vary_theta = np.ptp(ot) >= np.ptp(op)
        x, other = (ot, op) if vary_theta else (op, ot)
        sel = np.isclose(other, other[0] if cut is None else cut)
        label = "observation theta [deg]" if vary_theta else "observation phi [deg]"
        return x[sel], sigma[ia or 0, ip, :, irx][sel], label
    if np.ptp(res["phi_deg"]) > np.ptp(res["theta_deg"]):
        return res["phi_deg"], sigma[:, ip, irx], "incidence phi [deg]"
    return res["theta_deg"], sigma[:, ip, irx], "incidence theta [deg]"


def compute_errors(
    res: dict, ref: np.ndarray, dynamic_range_db: float = 40.0, include_cross: bool = False
) -> dict:
    """dB error statistics per (rx, tx) combination.

    Returns ``{"series": {"theta_theta": {...}}, "rms_db": ..., "max_abs_db": ...}`` where the
    overall numbers are taken over all co-polarized series (and cross-pol if requested).
    Only points with reference within ``dynamic_range_db`` of the global reference peak (over all
    polarizations) are used, so numerically-zero cross-polar terms are skipped.
    """
    sig = res["sigma_m2"]
    fin = ref[np.isfinite(ref)]
    peak_db = float(rcs_to_dbsm(fin.max())) if fin.size and fin.max() > 0 else 0.0
    out: dict = {"series": {}}
    all_err: list[np.ndarray] = []
    for ip, tx in enumerate(res["polarizations"]):
        for irx, rx in enumerate(RX):
            co = rx == tx
            if res["mode"] == "bistatic":
                s, r = sig[:, ip, :, irx].ravel(), ref[:, ip, :, irx].ravel()
            else:
                s, r = sig[:, ip, irx], ref[:, ip, irx]
            valid = np.isfinite(r) & (r > 0)
            if not valid.any():
                continue
            if not (valid & (rcs_to_dbsm(np.where(valid, r, 1.0)) >= peak_db - dynamic_range_db)).any():
                continue
            rdb = rcs_to_dbsm(np.where(valid, r, 1.0))
            sdb = rcs_to_dbsm(s)
            mask = valid & (rdb >= peak_db - dynamic_range_db)
            err = (sdb - rdb)[mask]
            key = f"{rx}_{tx}"
            out["series"][key] = {
                "co_pol": co, "n_points": int(mask.sum()),
                "rms_db": float(np.sqrt(np.mean(err**2))) if err.size else float("nan"),
                "mean_db": float(np.mean(err)) if err.size else float("nan"),
                "max_abs_db": float(np.max(np.abs(err))) if err.size else float("nan"),
            }
            if co or include_cross:
                all_err.append(err)
    e = np.concatenate(all_err) if all_err else np.array([np.nan])
    out["rms_db"] = float(np.sqrt(np.mean(e**2)))
    out["max_abs_db"] = float(np.max(np.abs(e)))
    out["n_points"] = int(e.size)
    return out


# ---------------------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------------------
def plot_comparison(
    res: dict, ref: np.ndarray, errors: dict, out_png: str, title: str = "", ref_label: str = "reference",
    incidence_index: int = 0, include_cross: bool = False, cut: float | None = None,
) -> str:
    """Overlay solver and reference RCS [dBsm] plus the dB difference; saves a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combos = [
        (ip, irx) for ip, tx in enumerate(res["polarizations"]) for irx, rx in enumerate(RX)
        if rx == tx or include_cross
    ]
    fig, axes = plt.subplots(
        2, len(combos), figsize=(5.2 * len(combos), 6.2), squeeze=False,
        gridspec_kw={"height_ratios": [3, 1.3]}, sharex="col",
    )
    for col, (ip, irx) in enumerate(combos):
        tx, rx = res["polarizations"][ip], RX[irx]
        x, s, xl = _series(res, res["sigma_m2"], incidence_index, ip, irx, cut)
        _, r, _ = _series(res, ref, incidence_index, ip, irx, cut)
        sdb, rdb = rcs_to_dbsm(s), rcs_to_dbsm(np.where(np.isfinite(r), r, 0.0))
        ax, ad = axes[0, col], axes[1, col]
        ax.plot(x, rdb, "-", color="#1f77b4", lw=1.8, label=ref_label)
        ax.plot(x, sdb, "--", color="#d62728", lw=1.4, label="rka_solve")
        lo = max(float(np.min(np.minimum(rdb, sdb))), float(np.max(rdb)) - 80.0)
        ax.set_ylim(lo - 2.0, float(max(np.max(rdb), np.max(sdb))) + 2.0)
        ax.set_ylabel("RCS [dBsm]")
        ax.set_title(f"sigma_{rx}{tx}  (rx={rx}, tx={tx})")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        ad.plot(x, sdb - rdb, "-", color="#2ca02c", lw=1.0)
        ad.axhline(0, color="k", lw=0.5)
        ad.set_ylabel("error [dB]")
        ad.set_xlabel(xl)
        ad.set_ylim(-5, 5)
        ad.grid(alpha=0.3)
        st = errors["series"].get(f"{rx}_{tx}")
        if st:
            ad.text(0.02, 0.8, f"rms {st['rms_db']:.2f} dB, max {st['max_abs_db']:.2f} dB",
                    transform=ad.transAxes, fontsize=8)
    fig.suptitle(
        title or f"f = {res['frequency_hz'] / 1e9:.4f} GHz, {res['mode']}  "
        f"(rms {errors['rms_db']:.2f} dB, max {errors['max_abs_db']:.2f} dB)"
    )
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return str(out_png)


def compare(
    result_path: str,
    reference: str = "mie",
    radius_m: float | None = None,
    plate: tuple[float, float] | None = None,
    csv_path: str | None = None,
    out_png: str | None = None,
    dynamic_range_db: float = 40.0,
    include_cross: bool = False,
) -> dict:
    """Load ``result_path``, build the reference, compute errors and (optionally) the plot."""
    res = load_result(result_path)
    if reference == "mie":
        if radius_m is None:
            raise ValueError("--radius is required for the Mie reference")
        ref, label = mie_reference(res, radius_m), "Mie"
    elif reference == "po":
        if plate is None:
            raise ValueError("--plate LX LY is required for the PO reference")
        ref, label = po_reference(res, *plate), "PO"
    elif reference == "csv":
        if csv_path is None:
            raise ValueError("--reference-csv is required")
        ref, label = csv_reference(res, csv_path), Path(csv_path).stem
    else:
        raise ValueError(f"unknown reference '{reference}'")
    err = compute_errors(res, ref, dynamic_range_db, include_cross)
    err["reference"] = reference
    err["result"] = result_path
    if out_png:
        err["plot"] = plot_comparison(res, ref, err, out_png, ref_label=label, include_cross=include_cross)
    return err


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("result", help="result.h5")
    ap.add_argument("--reference", choices=["mie", "po", "csv"], default="mie")
    ap.add_argument("--radius", type=float, help="sphere radius [m] (mie)")
    ap.add_argument("--plate", type=float, nargs=2, metavar=("LX", "LY"), help="plate sides [m] (po)")
    ap.add_argument("--reference-csv")
    ap.add_argument("--out", default=None, help="output PNG (or directory) for the comparison plot")
    ap.add_argument("--dynamic-range", type=float, default=40.0)
    ap.add_argument("--include-cross", action="store_true")
    ap.add_argument("--tol-db", type=float, default=0.5, help="pass criterion on the rms dB error")
    a = ap.parse_args(argv)
    out = a.out
    if out and not out.lower().endswith(".png"):
        out = str(Path(out) / (Path(a.result).stem + "_vs_" + a.reference + ".png"))
    r = compare(a.result, a.reference, a.radius, tuple(a.plate) if a.plate else None,
                a.reference_csv, out, a.dynamic_range, a.include_cross)
    for k, v in r["series"].items():
        print(f"{k:14s} n={v['n_points']:5d} rms={v['rms_db']:.3f} dB  mean={v['mean_db']:+.3f}  "
              f"max={v['max_abs_db']:.3f}{'' if v['co_pol'] else '  (cross-pol)'}")
    print(f"overall rms {r['rms_db']:.3f} dB, max {r['max_abs_db']:.3f} dB over {r['n_points']} points"
          + (f"; plot: {r['plot']}" if "plot" in r else ""))
    ok = r["rms_db"] <= a.tol_db
    print("PASS" if ok else "FAIL", f"(tolerance {a.tol_db} dB rms)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
