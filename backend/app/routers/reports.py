"""PDF reports (backend/app/report.py): /api/reports/*

POST /api/reports/jobs                  {"jobs": [id, ...], ...}  one completed job, or 2 to 4 side by side
POST /api/reports/optimizations/{rid}   a design search that has ended

Both answer with the PDF. Common fields: ``lang`` ("tr" | "en"), ``organisation``, ``logo`` (a JPEG, base64),
``geometry`` (false: no picture and no dimensions, for confidential geometry).
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from datetime import datetime, timezone
from typing import Any, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from .. import demo as dm
from .. import demo_uav as du
from .. import optimize as op
from .. import report as rp
from ..demo_domain import domain
from ..pdf import jpeg_size
from ..results_checks import result_warnings
from ..state import AppState, get_state
from .demo import _err, _families_or_refresh

log = logging.getLogger("rka.report")
router = APIRouter(prefix="/api/reports", tags=["reports"])
PDF = {200: {"content": {"application/pdf": {}}, "description": "The report"}}


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lang: Literal["tr", "en"] = "tr"
    organisation: str = Field("", max_length=120)
    logo: Optional[str] = Field(None, max_length=2_000_000)
    geometry: bool = True


class JobsReport(ReportRequest):
    jobs: list[str] = Field(min_length=1, max_length=rp.MAX_COMPARED)
    title: str = Field("", max_length=120)                       # of a comparison; a single job has its own name


class SearchReport(ReportRequest):
    labels: dict[str, str] = Field(default_factory=dict, max_length=200)       # parameter name -> name in the language


def _options(st: AppState, body: ReportRequest) -> rp.Options:
    logo = None
    if body.logo:
        try:
            logo = base64.b64decode(body.logo, validate=True)
            jpeg_size(logo)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(422, "Logo bir JPEG görüntüsü olmalı") from exc
    return rp.Options(body.lang, datetime.now(timezone.utc), st.settings.version, body.organisation.strip(), logo, body.geometry)


def _answer(pdf: bytes, ident: str) -> Response:
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="crest-studio-rapor-{ident}.pdf"'})


@router.post("/jobs", response_class=Response, responses=PDF)
async def jobs_report(body: JobsReport, request: Request) -> Response:
    st = get_state(request)
    o = _options(st, body)
    if len(set(body.jobs)) != len(body.jobs):
        raise HTTPException(422, "Bir iş iki kez seçilmiş")
    found = []
    for jid in body.jobs:
        job = st.store.jobs.get(jid)
        if job is None:
            raise HTTPException(404, f"İş bulunamadı: {jid}")
        path = st.store.job_dir(jid) / "result.h5"
        if job["status"] != "completed" or not path.is_file():
            raise HTTPException(409, "Rapor yalnız tamamlanmış işler için var")
        found.append((job, path))
    try:
        if len(found) == 1:
            pdf = await asyncio.to_thread(rp.job_report, *found[0], o)
        else:
            pdf = await asyncio.to_thread(rp.comparison_report, found, o, body.title.strip())
    except (OSError, KeyError, ValueError, IndexError) as exc:
        log.exception("rapor yazılamadı")
        raise HTTPException(500, f"Rapor yazılamadı ({type(exc).__name__})") from exc
    return _answer(pdf, found[0][0]["id"] if len(found) == 1 else "karsilastirma")


def _worst(fam: dm.Family, design: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    """The domain of a design over the frequencies of the search: the worst state, every reason once."""
    vec = np.array([design["params"][n] for n in fam.meta.param_names])
    all_ = [domain(fam, design["params"], f, req["model"], vec) for f in req["frequencies_hz"]]
    order = ("inside", "edge", "outside")
    out = dict(max(all_, key=lambda d: order.index(d["status"])))
    out["reasons"] = [r for i, d in enumerate(all_) for r in d["reasons"] if r["code"] == "frequency" or not i]
    return out


def _search(st: AppState, rid: str, geometry: bool) -> rp.Search:
    opt = op.get_optimizer(st.settings)
    run = opt.get(rid)
    if run.data["state"] == "running":
        raise dm.DemoError("Arama sürüyor; rapor bitince alınabilir", 409)
    if not run.data["base"]:
        raise dm.DemoError("Bu aramanın sonucu yok; rapor yazılamaz", 409)
    view = opt.view(run)
    view["verifications"] = op.verification_view(run, st.store.jobs, st.store.job_dir)
    checks = []
    for v in view["verifications"]:
        for jid in [*v["jobs"], *(v.get("refined") or {}).get("jobs", [])]:
            path = st.store.job_dir(jid) / "result.h5"
            if (st.store.jobs.get(jid) or {}).get("status") == "completed" and path.is_file():
                checks += [(v["n"], w) for w in result_warnings(path)]
    out = rp.Search(view, [], False, {}, checks, {})
    fid = view["request"]["family"]
    try:
        svc = _families_or_refresh(st, fid)
        fam = svc.families.get(fid)
    except dm.DemoError:
        fam = None
    if fam is None:
        return out
    out.absolute = fam.kind == "remesh"
    out.params = du.specs(fam) if out.absolute else fam.specs()
    designs = {0: view["base"], **{t["n"]: t for t in view["top"]}}
    out.domains = {n: _worst(fam, d, view["request"]) for n, d in designs.items()}
    if geometry:
        main = rp.main_design(view)
        try:
            out.shapes = {n: op.design_mesh(svc, fid, np.array([designs[n]["params"][k] for k in fam.meta.param_names]))
                          for n in (0, main) if n is not None}
        except (dm.DemoError, dm.Cancelled, OSError, ValueError) as exc:
            log.warning("raporun geometri görüntüsü çizilemedi: %s", exc)
    return out


@router.post("/optimizations/{rid}", response_class=Response, responses=PDF)
async def search_report(rid: str, body: SearchReport, request: Request) -> Response:
    st = get_state(request)
    o = _options(st, body)
    labels = {k: v[:120] for k, v in body.labels.items()}
    try:
        search = await asyncio.to_thread(_search, st, rid, body.geometry)
    except dm.DemoError as exc:
        raise _err(exc) from exc
    try:
        pdf = await asyncio.to_thread(rp.search_report, search, o, labels)
    except (KeyError, ValueError, IndexError) as exc:
        log.exception("rapor yazılamadı")
        raise HTTPException(500, f"Rapor yazılamadı ({type(exc).__name__})") from exc
    return _answer(pdf, rid)
