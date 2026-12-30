"""Analytic reference (Mie) routes: /api/reference/*"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from rka_py.io import sigma_to_dbsm

router = APIRouter(prefix="/api/reference", tags=["reference"])
C0 = 299_792_458.0
MAX_POINTS = 100_000
# work of one request: the series has about ka terms, each at every angle / frequency (time and memory grow with both)
MAX_KA = 2000.0
MAX_ANGLE_TERMS = 20_000_000
MAX_SWEEP_TERMS = 10_000_000


def _analytic() -> Any:
    try:
        from rka_py import analytic
        return analytic
    except ImportError as exc:
        raise HTTPException(503, f"Analitik modül (rka_py.analytic) yüklenemedi: {exc}") from exc


def _check_ka(ka: float) -> None:
    if not ka <= MAX_KA:
        raise HTTPException(422, f"ka = {ka:.4g} çok büyük: Mie referansı ka ≤ {MAX_KA:g} için hesaplanır")


def _clean(a: Any) -> list[float]:
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).tolist()


@router.get("/mie")
def mie(radius_m: float = Query(..., gt=0.0), frequency_hz: float = Query(..., gt=0.0),
        mode: Literal["monostatic", "bistatic"] = "monostatic", phi_deg: float = 0.0,
        theta_start: float = 0.0, theta_stop: float = 180.0,
        theta_step: float = Query(1.0, gt=0.0)) -> dict[str, Any]:
    an = _analytic()
    ka = 2 * np.pi * frequency_hz / C0 * radius_m
    _check_ka(ka)
    try:
        if mode == "monostatic":
            s = float(np.asarray(an.mie_pec_monostatic(radius_m, frequency_hz)))
            return {"sigma_m2": s, "sigma_dbsm": float(sigma_to_dbsm(s)), "ka": ka}
        if theta_stop < theta_start:
            raise HTTPException(422, "theta_stop, theta_start değerinden küçük olamaz")
        n = int(np.floor((theta_stop - theta_start) / theta_step + 1e-9)) + 1
        if n > MAX_POINTS:
            raise HTTPException(422, f"Çok fazla açı noktası ({n}); en fazla {MAX_POINTS}")
        if n * (ka + 50) > MAX_ANGLE_TERMS:
            raise HTTPException(422, f"Bu ka için çok fazla açı noktası ({n}); açı adımını büyütün")
        theta = theta_start + theta_step * np.arange(n)
        r = an.mie_pec_bistatic(radius_m, frequency_hz, theta, np.full_like(theta, phi_deg))
    except HTTPException:
        raise
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise HTTPException(422, f"Mie hesaplanamadı: {exc}") from exc
    out: dict[str, Any] = {"theta_deg": _clean(theta), "phi_deg": phi_deg, "ka": ka}
    for key in ("theta_theta", "phi_theta", "theta_phi", "phi_phi"):
        out[f"sigma_{key}_dbsm"] = _clean(sigma_to_dbsm(r[f"sigma_{key}"]))
    return out


@router.get("/mie/sweep")
def mie_sweep(radius_m: float = Query(..., gt=0.0), f_start: float = Query(..., gt=0.0),
              f_stop: float = Query(..., gt=0.0), n: int = Query(400, ge=2, le=20000)) -> dict[str, Any]:
    an = _analytic()
    if f_stop <= f_start:
        raise HTTPException(422, "f_stop, f_start değerinden büyük olmalı")
    f = np.linspace(f_start, f_stop, n)
    ka = 2 * np.pi * f / C0 * radius_m
    _check_ka(float(ka[-1]))
    if float(np.sum(ka + 50)) > MAX_SWEEP_TERMS:
        raise HTTPException(422, f"Bu ka aralığında çok fazla frekans noktası ({n}); azaltın")
    try:
        s = np.asarray(an.mie_pec_monostatic(radius_m, f), dtype=np.float64)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise HTTPException(422, f"Mie hesaplanamadı: {exc}") from exc
    return {"frequency_hz": f.tolist(), "ka": ka.tolist(),
            "sigma_m2": _clean(s), "sigma_dbsm": _clean(sigma_to_dbsm(s))}
