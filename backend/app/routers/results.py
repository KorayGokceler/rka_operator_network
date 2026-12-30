"""Result routes: /api/jobs/{id}/results/*"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from rka_py.io import ResultFile, sigma_to_dbsm

from ..results_checks import file_warnings
from ..state import get_state

router = APIRouter(prefix="/api/jobs", tags=["results"])
Pol = Literal["theta", "phi"]
RX_INDEX = {"theta": 0, "phi": 1}


def _open(request: Request, jid: str) -> ResultFile:
    st = get_state(request)
    job = st.store.jobs.get(jid)
    if job is None:
        raise HTTPException(404, f"İş bulunamadı: {jid}")
    if job["status"] != "completed":
        raise HTTPException(409, f"İş henüz tamamlanmadı (durum: {job['status']})")
    path = st.store.job_dir(jid) / "result.h5"
    if not path.is_file():
        raise HTTPException(404, "Sonuç dosyası bulunamadı")
    try:
        return ResultFile(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(500, f"Sonuç dosyası okunamadı: {exc}") from exc


def _clean(a: np.ndarray) -> list[float]:
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).tolist()


def _clean_display(a: np.ndarray, digits: int = 5) -> list[float]:
    """Like _clean, rounded to ~``digits`` significant digits of the largest |value| (colour maps / arrows need no
    more): the JSON of a 66k-RWG design's currents shrinks ~2-3x, which matters behind the Colab proxy."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    m = float(np.abs(a).max()) if a.size else 0.0
    if m > 0:
        a = np.round(a, max(0, digits - 1 - int(np.floor(np.log10(m)))))
    return a.tolist()


def _tx_index(rf: ResultFile, tx: str) -> int:
    pols = rf.polarizations
    if tx not in pols:
        raise HTTPException(422, f"Bu sonuçta '{tx}' ile uyarım yok (mevcut polarizasyonlar: {', '.join(pols)})")
    return pols.index(tx)


def _n_unique(a: np.ndarray) -> int:
    return int(np.unique(np.round(a, 6)).size)


def _fmt_avail(values: np.ndarray) -> str:
    return ", ".join(f"{u:g}" for u in np.unique(np.round(values, 9))[:20])


def _mono_select(rf: ResultFile, phi: Optional[float], theta: Optional[float] = None
                 ) -> tuple[np.ndarray, Optional[float], Optional[float]]:
    """Indices of the incidence angles of a monostatic result to return, plus the cut values applied.

    * ``phi`` given   -> φ-cut (all θ at that φ)
    * ``theta`` given -> θ-cut (all φ at that θ)
    * both given      -> the single sample (θ, φ)
    * none given      -> if θ has a single value and φ varies (azimuth sweep) all samples (φ sweep);
                         otherwise the φ-cut at the first φ in the file (backward compatible).
    Returns ``(indices, phi_applied, theta_applied)``; a value is ``None`` when it did not restrict the set.
    """
    thetas, phis = rf.theta_deg, rf.phi_deg
    if phi is None and theta is None:
        if _n_unique(thetas) <= 1 and _n_unique(phis) > 1:
            return np.arange(phis.size), None, float(thetas[0])
        phi = float(phis[0])
    sel = np.ones(phis.size, dtype=bool)
    if phi is not None:
        sel &= np.abs(phis - float(phi)) < 1e-6
        if not sel.any():
            raise HTTPException(422, f"excitation_phi_deg={float(phi):g} için sonuç yok "
                                     f"(mevcut φ değerleri: {_fmt_avail(phis)})")
    if theta is not None:
        sel &= np.abs(thetas - float(theta)) < 1e-6
        if not sel.any():
            raise HTTPException(422, f"excitation_theta_deg={float(theta):g} için sonuç yok "
                                     f"(mevcut θ değerleri: {_fmt_avail(thetas)})")
    return (np.where(sel)[0], None if phi is None else float(phi), None if theta is None else float(theta))


def _unconverged(rf: ResultFile) -> np.ndarray:
    """(Na, Np) True where the excitation did not reach the tolerance."""
    status = rf.convergence_status()
    shape = (rf.n_angles, len(rf.polarizations))
    if status is None or status[0].size != shape[0] * shape[1]:
        return np.zeros(shape, dtype=bool)
    return ~status[0].reshape(shape)


def _bistatic_view(rf: ResultFile, incidence_index: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if not 0 <= incidence_index < rf.n_angles:
        raise HTTPException(422, f"incidence_index 0..{rf.n_angles - 1} aralığında olmalı")
    obs = rf.obs_angles()
    if obs is None:
        raise HTTPException(500, "Bistatik sonuç dosyasında gözlem açıları yok")
    inc = {"theta_deg": float(rf.theta_deg[incidence_index]), "phi_deg": float(rf.phi_deg[incidence_index])}
    return obs[0], obs[1], inc


@router.get("/{jid}/results/rcs")
def rcs(jid: str, request: Request, tx: Pol = "theta", rx: Pol = "theta",
        excitation_phi_deg: Optional[float] = None, excitation_theta_deg: Optional[float] = None,
        incidence_index: int = Query(0, ge=0)) -> dict[str, Any]:
    with _open(request, jid) as rf:
        itx = _tx_index(rf, tx)
        irx = RX_INDEX[rx]
        sigma = rf.sigma_m2()
        bad = _unconverged(rf)
        if rf.mode == "monostatic":
            sel, phi_cut, theta_cut = _mono_select(rf, excitation_phi_deg, excitation_theta_deg)
            s = sigma[sel, itx, irx]
            return {"mode": "monostatic", "frequency_hz": rf.frequency_hz, "tx": tx, "rx": rx,
                    "excitation_phi_deg": phi_cut, "excitation_theta_deg": theta_cut,
                    "theta_deg": _clean(rf.theta_deg[sel]), "phi_deg": _clean(rf.phi_deg[sel]),
                    "sigma_m2": _clean(s), "sigma_dbsm": _clean(sigma_to_dbsm(s)),
                    "unconverged": np.flatnonzero(bad[sel, itx]).tolist()}
        o_th, o_ph, inc = _bistatic_view(rf, incidence_index)
        s = sigma[incidence_index, itx, :, irx]
        return {"mode": "bistatic", "frequency_hz": rf.frequency_hz, "incidence": inc,
                "incidence_index": incidence_index, "n_incidences": rf.n_angles, "tx": tx, "rx": rx,
                "theta_deg": _clean(o_th), "phi_deg": _clean(o_ph),
                "sigma_m2": _clean(s), "sigma_dbsm": _clean(sigma_to_dbsm(s)),
                # one excitation gives the whole bistatic curve
                "unconverged": list(range(s.size)) if bad[incidence_index, itx] else []}


@router.get("/{jid}/results/rcs/all")
def rcs_all(jid: str, request: Request, excitation_phi_deg: Optional[float] = None,
            excitation_theta_deg: Optional[float] = None, incidence_index: int = Query(0, ge=0)) -> dict[str, Any]:
    """All polarization combinations; series key is ``<rx>_<tx>`` (sigma_pq, p = receive, q = transmit)."""
    with _open(request, jid) as rf:
        sigma = rf.sigma_m2()
        pols = rf.polarizations
        bad = _unconverged(rf)
        series: dict[str, Any] = {}
        if rf.mode == "monostatic":
            sel, phi_cut, theta_cut = _mono_select(rf, excitation_phi_deg, excitation_theta_deg)
            head: dict[str, Any] = {"mode": "monostatic", "frequency_hz": rf.frequency_hz,
                                    "excitation_phi_deg": phi_cut, "excitation_theta_deg": theta_cut,
                                    "theta_deg": _clean(rf.theta_deg[sel]), "phi_deg": _clean(rf.phi_deg[sel])}
            for itx, tx in enumerate(pols):
                for rx, irx in RX_INDEX.items():
                    s = sigma[sel, itx, irx]
                    series[f"{rx}_{tx}"] = {"tx": tx, "rx": rx, "sigma_m2": _clean(s),
                                            "sigma_dbsm": _clean(sigma_to_dbsm(s)),
                                            "unconverged": np.flatnonzero(bad[sel, itx]).tolist()}
        else:
            o_th, o_ph, inc = _bistatic_view(rf, incidence_index)
            head = {"mode": "bistatic", "frequency_hz": rf.frequency_hz, "incidence": inc,
                    "incidence_index": incidence_index, "n_incidences": rf.n_angles,
                    "theta_deg": _clean(o_th), "phi_deg": _clean(o_ph)}
            for itx, tx in enumerate(pols):
                for rx, irx in RX_INDEX.items():
                    s = sigma[incidence_index, itx, :, irx]
                    series[f"{rx}_{tx}"] = {"tx": tx, "rx": rx, "sigma_m2": _clean(s),
                                            "sigma_dbsm": _clean(sigma_to_dbsm(s)),
                                            "unconverged": list(range(s.size)) if bad[incidence_index, itx] else []}
        head["series"] = series
        return head


@router.get("/{jid}/results/currents")
def currents(jid: str, request: Request, excitation: Optional[int] = Query(None, ge=0),
             vectors: bool = False) -> dict[str, Any]:
    with _open(request, jid) as rf:
        avail = rf.available_currents()
        if not avail:
            raise HTTPException(404, "Bu işte yüzey akımı kaydedilmedi (outputs.save_currents = none)")
        e = avail[0] if excitation is None else excitation
        if e not in avail:
            raise HTTPException(404, f"Uyarım {e} için akım kaydedilmedi (mevcut: {avail[:20]}"
                                     f"{'...' if len(avail) > 20 else ''})")
        mag = rf.current_magnitude(e)
        out: dict[str, Any] = {"excitation": e, "available": avail, "info": rf.excitation_info(e),
                               "n_triangles": int(mag.size), "magnitude": _clean_display(mag),
                               "min": float(mag.min()) if mag.size else 0.0,
                               "max": float(mag.max()) if mag.size else 0.0}
        if vectors:
            re, im = rf.current_vectors(e)
            out["real"] = _clean_display(re.ravel())
            out["imag"] = _clean_display(im.ravel())
        return out


@router.get("/{jid}/results/convergence")
def convergence(jid: str, request: Request, excitation: Optional[int] = Query(None, ge=0)) -> dict[str, Any]:
    with _open(request, jid) as rf:
        if excitation is not None and excitation >= rf.n_excitations:
            raise HTTPException(422, f"excitation 0..{rf.n_excitations - 1} aralığında olmalı")
        items = rf.convergence(None if excitation is None else [excitation])
        return {"excitations": items}


@router.get("/{jid}/results/checks")
def checks(jid: str, request: Request) -> dict[str, Any]:
    """Warnings and origin of the result (docs/contracts/result_hdf5.md); a value of the origin that the file does not
    hold is null."""
    with _open(request, jid) as rf:
        return {"warnings": file_warnings(rf), "provenance": rf.provenance()}


@router.get("/{jid}/results/download")
def download(jid: str, request: Request) -> FileResponse:
    rf = _open(request, jid)
    rf.close()
    return FileResponse(Path(rf.path), media_type="application/x-hdf5", filename=f"{jid}.h5")
