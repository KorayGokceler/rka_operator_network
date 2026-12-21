"""Evaluation metrics (numpy): sigma RMS dB error above the Austin -80 dBsm threshold, relative L2 error of the
linear sigma curve, nose-sector mean error, Spearman rank correlation of sector means across designs."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

DB_FLOOR = -120.0


def dbsm(sigma) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(sigma, dtype=np.float64), 10.0 ** (DB_FLOOR / 10.0)))


def sector_flags(theta_deg, phi_deg, nose_theta_deg=90.0, nose_phi_deg=180.0, sector_deg=30.0) -> np.ndarray:
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    nt, np_ = math.radians(nose_theta_deg), math.radians(nose_phi_deg)
    cosd = np.sin(th) * math.sin(nt) * np.cos(ph - np_) + np.cos(th) * math.cos(nt)
    return cosd >= math.cos(math.radians(sector_deg)) - 1e-12


def sigma_metrics(pred, label, mask, theta_deg, phi_deg, pol, group=None, thresh_dbsm=-80.0, sector_deg=30.0,
                  nose_theta_deg=90.0, nose_phi_deg=180.0) -> dict:
    """pred, label: sigma in m^2, (n_items, E, 2); mask (n_items, E) labelled excitations; theta/phi/pol (E,) (or
    (n_items, E)); group (n_items,) ids of items that are compared for the rank correlation (e.g. same frequency).

    rms_db        : RMS of dBsm(pred) - dBsm(label) over co-polar entries with label > thresh_dbsm (Austin metric)
    rms_db_all    : same over both receive polarisations
    rel_l2        : relative L2 error ||sigma_pred - sigma_label|| / ||sigma_label|| of the LINEAR co-polar sigma over
                    the labelled angles of each (item, tx polarisation) curve, averaged over the curves (no threshold:
                    energy weighted, so the lobes dominate and the nulls do not); rel_l2_median: median over the curves
    sector_err_db : mean |dB(mean sigma_pred) - dB(mean sigma_label)| over the nose sector, per (item, tx polarisation)
    spearman      : mean over (group, tx polarisation) of the rank correlation of the sector means across items
    """
    pred, label = np.asarray(pred, dtype=np.float64), np.asarray(label, dtype=np.float64)
    n, E, _ = label.shape
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), (n, E))
    pol = np.broadcast_to(np.asarray(pol), (n, E))
    theta = np.broadcast_to(np.asarray(theta_deg), (n, E))
    phi = np.broadcast_to(np.asarray(phi_deg), (n, E))
    dp, dl = dbsm(pred), dbsm(label)
    err = dp - dl
    ok_all = mask[..., None] & (dl > thresh_dbsm)
    cop = np.zeros((n, E, 2), dtype=bool)
    np.put_along_axis(cop, pol[..., None].astype(int), True, axis=-1)
    out = {"rms_db": float("nan"), "rms_db_all": float("nan"), "rel_l2": float("nan"), "rel_l2_median": float("nan"),
           "sector_err_db": float("nan"), "spearman": float("nan"), "n_entries": int((ok_all & cop).sum())}
    if (ok_all & cop).any():
        out["rms_db"] = float(np.sqrt(np.mean(err[ok_all & cop] ** 2)))
    if ok_all.any():
        out["rms_db_all"] = float(np.sqrt(np.mean(err[ok_all] ** 2)))
    sp_cop = np.take_along_axis(pred, pol[..., None].astype(int), -1)[..., 0]
    sl_cop = np.take_along_axis(label, pol[..., None].astype(int), -1)[..., 0]
    rel = []
    for p in (0, 1):
        s = mask & (pol == p)
        for i in np.flatnonzero(s.any(1)):
            ref = np.linalg.norm(sl_cop[i, s[i]])
            if ref > 0:
                rel.append(np.linalg.norm(sp_cop[i, s[i]] - sl_cop[i, s[i]]) / ref)
    if rel:
        out["rel_l2"], out["rel_l2_median"] = float(np.mean(rel)), float(np.median(rel))
    sec = sector_flags(theta, phi, nose_theta_deg, nose_phi_deg, sector_deg) & mask
    errs, sm_p, sm_l = [], np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    for p in (0, 1):
        s = sec & (pol == p)
        cnt = s.sum(1)
        for i in np.flatnonzero(cnt > 0):
            idx = np.flatnonzero(s[i])
            mp = pred[i, idx, p].mean()
            ml = label[i, idx, p].mean()
            sm_p[i, p], sm_l[i, p] = dbsm(mp), dbsm(ml)
    both = np.isfinite(sm_p) & np.isfinite(sm_l)
    if both.any():
        out["sector_err_db"] = float(np.abs(sm_p - sm_l)[both].mean())
        grp = np.zeros(n, dtype=int) if group is None else np.asarray(group)
        rs = []
        for g in np.unique(grp):
            for p in (0, 1):
                sel = (grp == g) & both[:, p]
                if sel.sum() >= 3 and np.ptp(sm_l[sel, p]) > 0:
                    r = spearmanr(sm_p[sel, p], sm_l[sel, p]).statistic
                    if np.isfinite(r):
                        rs.append(r)
        if rs:
            out["spearman"] = float(np.mean(rs))
    return out
