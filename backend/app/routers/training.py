"""Training routes: /api/training/* — surrogate training from the web UI ("Model eğitimi")."""
from __future__ import annotations

import asyncio
import glob
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .. import autotune as at
from .. import datasets as ds
from .. import train_config as tcfg
from ..catalog import get_catalog
from ..h5safe import check_untrusted_h5
from ..state import get_state
from ..training import TrainingManager

router = APIRouter(prefix="/api/training", tags=["training"])

_LOCK = threading.Lock()


def manager(request: Request) -> TrainingManager:
    app = request.app
    with _LOCK:
        m = getattr(app.state, "training", None)
        if m is None:
            m = app.state.training = TrainingManager(get_state(request).settings)
        return m


def probes(request: Request) -> at.ProbeManager:
    app = request.app
    with _LOCK:
        p = getattr(app.state, "training_probes", None)
        if p is None:
            p = app.state.training_probes = at.ProbeManager(get_state(request).settings)
        return p


# ------------------------------------------------------------------------------------------------ helpers
def _hardware(request: Request) -> dict[str, Any]:
    return at.detect_hardware(get_state(request).settings)


def _device(dev: Optional[str], hw: dict[str, Any]) -> str:
    d = (dev or "auto").lower()
    if d in ("cuda", "gpu"):
        return "gpu"
    if d == "cpu":
        return "cpu"
    return hw["default_device"]


def _resolve_shards(request: Request, items: list[str]) -> list[str]:
    st = get_state(request).settings
    cat = get_catalog(st)
    out: list[str] = []
    for it in items:
        p = Path(it).expanduser()
        if not ds.inside(p, st.dataset_dirs):
            raise HTTPException(403, f"Veri seti klasörlerinin dışında: {it}")
        if p.is_dir():
            under = [f["path"] for f in cat.files if ds.inside(Path(f["path"]), [p])]
            under = under or sorted(glob.glob(str(p / "*.h5")) + glob.glob(str(p / "*.hdf5")))
            if not under:
                raise HTTPException(422, f"Klasörde veri seti dosyası yok: {it}")
            out += [u for u in under if u not in out]
        elif p.is_file():
            rp = str(p.resolve())
            if rp not in out:
                out.append(rp)
        else:
            raise HTTPException(404, f"Dosya bulunamadı: {it}")
    if not out:
        raise HTTPException(422, "En az bir veri seti seçin.")
    for f in out:                        # the training process reads them
        if at.is_slow_fs(Path(f)):       # thousands of small reads over the network (minutes): the training process checks its
            continue                     # local copy instead (train_worker.stage)
        try:
            check_untrusted_h5(f)
        except OSError as exc:
            raise HTTPException(422, str(exc)) from exc
    return out


def _rows(request: Request, shards: list[str]) -> dict[str, list[dict[str, Any]]]:
    cat = get_catalog(get_state(request).settings)
    out = {}
    for s in shards:
        rows = cat.rows_of(s)
        if rows is None:
            try:
                with ds.Shards([s]) as sh:
                    rows = sh.describe()
            except Exception:  # noqa: BLE001 - not readable yet: counts unknown
                rows = []
        out[s] = rows
    return out


def _errors(errs: list[str]) -> HTTPException:
    return HTTPException(422, "Ayarlar geçersiz — " + "; ".join(errs[:12]) + (" …" if len(errs) > 12 else ""))


def _init_from(request: Request, value: str) -> str:
    """train.init_from as an absolute path. Only a .ckpt file or a training folder inside the model folders is taken
    (a relative value is read from the first model folder)."""
    m = manager(request)
    roots = m.roots
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = m.root / p
    try:
        p = p.resolve()
        if p.is_dir():
            ckpts = [*p.glob("best-*.ckpt"), *p.glob("last.ckpt")]
        else:
            ckpts = [p] if p.is_file() and p.suffix == ".ckpt" else []
        ok = bool(ckpts) and all(ds.inside(c, roots) for c in [p, *ckpts])
    except (OSError, ValueError):
        ok = False
    if not ok:
        raise _errors(["train.init_from: model klasörlerindeki bir .ckpt dosyası ya da eğitim klasörü olmalı"])
    return str(p)


def _prepare(request: Request, preset: str, variant: Optional[str], device: str, shards: list[str],
             config: Optional[dict[str, Any]], held_out: Optional[list[int]]) -> tuple[dict, dict, dict, dict]:
    """(validated config, baseline, dataset facts, staging plan) of a start / probe request."""
    try:
        baseline = tcfg.preset_config(preset, device, variant)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    cfg, errs = tcfg.validate(config if config is not None else baseline)
    if errs:
        raise _errors(errs)
    missing = [s for s in ("model", "data", "train") if not isinstance(cfg.get(s), dict)]
    if missing:
        raise _errors([f"{s}: ayar bölümü eksik" for s in missing])
    facts = at.dataset_facts(_rows(request, shards))
    if facts["n_designs"] and not any(facts["splits"].get(s, 0) for s in cfg["data"].get("train_splits") or ["train"]):
        raise HTTPException(422, "Seçilen dosyalarda eğitim (train) bölümünde tasarım yok.")
    if held_out:
        nf = facts.get("n_freq")
        if not nf:
            raise HTTPException(422, "Frekans sayısı bilinmiyor: ayrı tutulacak frekans seçilemez.")
        held = sorted(set(int(i) for i in held_out))
        if any(i < 0 or i >= nf for i in held):
            raise HTTPException(422, f"Ayrı tutulan frekans indisi 0..{nf - 1} aralığında olmalı.")
        keep = [i for i in range(nf) if i not in held]
        if not keep:
            raise HTTPException(422, "Tüm frekanslar eğitimden çıkarılamaz.")
        cfg["data"]["train_freq_indices"] = keep
    plan = at.staging_plan(shards, get_state(request).settings)
    cfg["data"]["shards"] = [f["dst"] for f in plan["files"]]
    if cfg.get("train", {}).get("init_from"):
        cfg["train"]["init_from"] = _init_from(request, str(cfg["train"]["init_from"]))
    cd = cfg["data"].get("cache_dir")
    if cd and Path(str(cd)).is_absolute():
        st = get_state(request).settings
        if not ds.inside(Path(str(cd)), [at.cache_dir(st), Path(st.data_dir)]):
            raise _errors([f"data.cache_dir: uygulamanın önbellek ya da veri klasörünün içinde olmalı ({at.cache_dir(st)})"])
    if not cd or not Path(str(cd)).is_absolute() or at.is_slow_fs(Path(str(cd))):
        cfg["data"]["cache_dir"] = str(at.cache_dir(get_state(request).settings))
    return cfg, baseline, facts, plan


# ------------------------------------------------------------------------------------------------ options / config
@router.get("/options")
def options(request: Request) -> dict[str, Any]:
    st = get_state(request).settings
    m = manager(request)
    hw = _hardware(request)
    cat = get_catalog(st)
    cat.ensure()
    files = []
    for f in cat.files:
        facts = at.dataset_facts({f["path"]: cat.designs.get(f["path"], [])})
        folder = str(Path(f["name"]).parent)
        files.append({**f, "folder": "" if folder == "." else folder, "splits": facts["splits"],
                      "n_rwg": facts["n_rwg_max"], "frequencies_hz": facts["frequencies_hz"],
                      "n_current_excitations": facts["n_current_excitations"],
                      "on_drive": at.is_slow_fs(Path(f["path"]))})
    warnings = []
    if not hw["gpus"]:
        warnings.append("Bu bilgisayarda kullanılabilir bir GPU yok. Eğitim CPU ile yürür ve çok daha uzun sürer.")
    if not st.model_dirs:
        warnings.append(f"Model klasörü tanımlı değil: eğitimler {m.root} altına yazılır ve model listesinde görünmez.")
    return {"presets": tcfg.presets(), "config_files": tcfg.config_files(), "hardware": hw, "files": files,
            "dataset_roots": [str(r) for r in st.dataset_dirs], "model_root": str(m.root),
            "model_root_listed": bool(st.model_dirs), "max_active": m.max_active, "warnings": warnings,
            "catalog": cat.status(), "section_titles": tcfg.SECTION_TITLES}


@router.get("/config")
def preset_config(request: Request, preset: str = Query("hizli"), variant: Optional[str] = None,
                  device: Optional[str] = None) -> dict[str, Any]:
    dev = _device(device, _hardware(request))
    try:
        cfg = tcfg.preset_config(preset, dev, variant)
        base, _ = tcfg.preset_overrides(preset, dev, variant)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"preset": preset, "variant": variant, "device": dev, "base_file": base, "config": cfg,
            "flat": tcfg.flatten(cfg), "schema": tcfg.schema(cfg), "section_titles": tcfg.SECTION_TITLES}


class ModelSizeRequest(BaseModel):
    model: dict[str, Any]


@router.post("/model-size")
async def model_size(body: ModelSizeRequest) -> dict[str, Any]:
    cfg, errs = tcfg.validate({"model": body.model})
    if errs:
        return {"n_params": None, "weights_bytes": None, "train_state_bytes": None, "error": "; ".join(errs[:6])}
    return await asyncio.to_thread(tcfg.model_size, tcfg.resolve_model(cfg["model"]))


class ShardsRequest(BaseModel):
    shards: list[str] = Field(min_length=1, max_length=2000)


@router.post("/staging")
def staging(body: ShardsRequest, request: Request) -> dict[str, Any]:
    shards = _resolve_shards(request, body.shards)
    plan = at.staging_plan(shards, get_state(request).settings)
    plan["dataset"] = at.dataset_facts(_rows(request, shards))
    return plan


# ------------------------------------------------------------------------------------------------ autotune
class AutotuneRequest(BaseModel):
    shards: list[str] = Field(min_length=1, max_length=2000)
    preset: str = "hizli"
    variant: Optional[str] = None
    device: Optional[str] = "auto"
    config: Optional[dict[str, Any]] = None
    held_out_freqs: Optional[list[int]] = None
    time_budget_h: Optional[float] = None
    probe: bool = False
    profile: bool = False           # with probe: also the GPU time per operator of one step (result.profile)
    probe_id: Optional[str] = None  # re-tune (e.g. a new time budget) with the result of an earlier probe


def _with_fit(tuned: dict[str, Any], fitted: dict[str, Any], reasons: dict[str, str]) -> dict[str, Any]:
    """Add the values fitted to the data set; a value set by the hardware tuning wins."""
    return {**tuned, "values": {**fitted, **tuned["values"]}, "reasons": {**reasons, **tuned["reasons"]}}


@router.post("/autotune")
async def autotune(body: AutotuneRequest, request: Request) -> dict[str, Any]:
    st = get_state(request).settings
    hw = _hardware(request)
    dev = _device(body.device, hw)
    shards = await asyncio.to_thread(_resolve_shards, request, body.shards)     # a file on Drive opens slowly
    cfg, _, facts, plan = await asyncio.to_thread(_prepare, request, body.preset, body.variant, dev, shards,
                                                  body.config, body.held_out_freqs)
    budget_s = (at.round_budget_hours(body.time_budget_h) or 0) * 3600 or None
    fitted, reasons = {}, {}
    if body.preset == "onerilen":
        cfg, fitted, reasons = tcfg.fit_to_data(cfg, tcfg.preset_config(body.preset, dev, body.variant), facts, hw)
    size = await asyncio.to_thread(tcfg.model_size, tcfg.resolve_model(cfg["model"]))
    if not body.probe:
        earlier = probes(request).get(body.probe_id) if body.probe_id else None
        result = earlier["result"] if earlier and earlier["status"] == "done" else None
        if result and result.get("device") != dev:
            result = None
        tuned = at.tune(tcfg.flatten(cfg), hw, facts, dev, st, budget_s, result, size["n_params"])
        return {"status": "done", "tuned": _with_fit(tuned, fitted, reasons), "staging": plan}
    m = manager(request)
    if m.active_ui_runs():
        raise HTTPException(409, "Bir eğitim çalışırken donanım denemesi yapılamaz (ölçüm yanlış olur).")
    # the probe reads a few designs: from the local copy when it is up to date, else from the original file
    probe_cfg = tcfg.unflatten(tcfg.flatten(cfg))
    probe_cfg["data"]["shards"] = [f["dst"] if f["staged"] and not f["copy"] else f["src"] for f in plan["files"]]
    thr = at.train_threads(hw["cpu_count"])[0]
    try:
        pid_ = probes(request).start({"config": probe_cfg, "device": dev, "threads": thr, "max_designs": 4,
                                      "time_budget_s": budget_s, "profile": body.profile, "preset": body.preset, "variant": body.variant,
                                      "cfg_flat": tcfg.flatten(cfg), "hardware": hw, "dataset": facts,
                                      "fitted": fitted, "fit_reasons": reasons, "n_params": size["n_params"]})
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"status": "running", "probe_id": pid_, "staging": plan}


@router.get("/autotune/{probe_id}")
def autotune_status(probe_id: str, request: Request) -> dict[str, Any]:
    pm = probes(request)
    r = pm.get(probe_id)
    if r is None:
        raise HTTPException(404, "Deneme bulunamadı")
    if r["status"] == "done":
        from ..storage import read_json
        req = read_json(pm.root / probe_id / "request.json") or {}
        tuned = at.tune(req.get("cfg_flat") or {}, req.get("hardware") or _hardware(request), req.get("dataset") or {},
                        req.get("device") or "cpu", get_state(request).settings, req.get("time_budget_s"),
                        r["result"], req.get("n_params"))
        r["tuned"] = _with_fit(tuned, req.get("fitted") or {}, req.get("fit_reasons") or {})
    return r


@router.delete("/autotune/{probe_id}")
def autotune_cancel(probe_id: str, request: Request) -> dict[str, Any]:
    probes(request).cancel(probe_id)
    return {"ok": True}


# ------------------------------------------------------------------------------------------------ runs
class StartRequest(BaseModel):
    name: Optional[str] = None
    preset: str = "hizli"
    variant: Optional[str] = None
    device: Optional[str] = "auto"
    shards: list[str] = Field(min_length=1, max_length=2000)
    config: Optional[dict[str, Any]] = None
    held_out_freqs: Optional[list[int]] = None
    autotune: Optional[dict[str, Any]] = None
    threads: Optional[int] = Field(default=None, ge=1, le=1024)
    time_budget_h: Optional[float] = None
    eval_currents: bool = True
    eval_max_exc: Optional[int] = Field(default=16, ge=0, le=100000)
    copied_from: Optional[str] = None
    target: str = Field(default="local", max_length=32)         # id of GET /api/targets


@router.get("/runs")
def list_runs(request: Request) -> dict[str, Any]:
    m = manager(request)
    return {"runs": m.list_runs(), "model_root": str(m.root), "max_active": m.max_active}


@router.post("/runs")
async def start_run(body: StartRequest, request: Request) -> dict[str, Any]:
    target = get_state(request).manager.targets.get(body.target)
    if target is None:
        raise HTTPException(422, f"Hedef tanımlı değil: {body.target}")
    if "train" not in target.kinds:
        raise HTTPException(422, "Bu hedefte eğitim henüz çalıştırılamıyor; yalnızca çözüm gönderilebilir.")
    hw = _hardware(request)
    dev = _device(body.device, hw)
    if dev == "gpu" and not hw["gpus"]:
        raise HTTPException(422, "GPU bulunamadı: cihaz olarak CPU seçin.")
    shards = await asyncio.to_thread(_resolve_shards, request, body.shards)     # a file on Drive opens slowly
    cfg, baseline, facts, plan = await asyncio.to_thread(_prepare, request, body.preset, body.variant, dev, shards,
                                                         body.config, body.held_out_freqs)
    if not plan["ok"]:
        raise HTTPException(507, plan["message"])
    m = manager(request)
    autotune_rec = None
    if body.autotune:
        autotune_rec = dict(body.autotune, hardware=hw, dataset=facts)
    threads = body.threads or ((body.autotune or {}).get("runtime") or {}).get("threads")
    budget_s = (at.round_budget_hours(body.time_budget_h) or 0) * 3600 or None
    try:
        return await asyncio.to_thread(
            m.start, name=body.name or "", preset=body.preset, variant=body.variant, device=dev, shards=shards,
            config=cfg, baseline=baseline, staging=plan, autotune=autotune_rec, threads=threads,
            eval_currents=body.eval_currents, eval_max_exc=body.eval_max_exc, time_budget_s=budget_s,
            copied_from=body.copied_from)
    except FileExistsError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _run_or_404(m: TrainingManager, rid: str) -> Path:
    p = m.path_of(rid)
    if p is None:
        raise HTTPException(404, "Eğitim bulunamadı")
    return p


@router.get("/runs/{rid}")
def get_run(rid: str, request: Request) -> dict[str, Any]:
    m = manager(request)
    return m.summary(rid, _run_or_404(m, rid))


@router.get("/runs/{rid}/metrics")
def run_metrics(rid: str, request: Request, max_points: int = Query(1500, ge=10, le=20000)) -> dict[str, Any]:
    r = manager(request).metrics(rid, max_points)
    if r is None:
        raise HTTPException(404, "Eğitim bulunamadı")
    return r


@router.get("/runs/{rid}/log")
def run_log(rid: str, request: Request, lines: int = Query(200, ge=1, le=2000)) -> dict[str, Any]:
    r = manager(request).log_tail(rid, lines)
    if r is None:
        raise HTTPException(404, "Eğitim bulunamadı")
    return r


@router.get("/runs/{rid}/config")
def run_config(rid: str, request: Request) -> dict[str, Any]:
    r = manager(request).run_config(rid)
    if r is None:
        raise HTTPException(404, "Eğitim bulunamadı")
    return r


@router.post("/runs/{rid}/stop")
def stop_run(rid: str, request: Request) -> dict[str, Any]:
    m = manager(request)
    try:
        return m.stop(rid)
    except KeyError as exc:
        raise HTTPException(404, "Eğitim bulunamadı") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc


@router.post("/resume_interrupted")
def resume_interrupted(request: Request) -> dict[str, Any]:
    """Continue the newest run if its machine or process went away (the notebook asks this by itself)."""
    st = get_state(request)
    try:
        return manager(request).resume_interrupted(bool(at.detect_hardware(st.settings)["gpus"]))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


class ResumeRequest(BaseModel):
    max_steps: Optional[int] = Field(default=None, ge=1, le=10 ** 9)


@router.post("/runs/{rid}/resume")
def resume_run(rid: str, request: Request, body: Optional[ResumeRequest] = None) -> dict[str, Any]:
    m = manager(request)
    try:
        return m.resume(rid, (body.max_steps if body else None))
    except KeyError as exc:
        raise HTTPException(404, "Eğitim bulunamadı") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
