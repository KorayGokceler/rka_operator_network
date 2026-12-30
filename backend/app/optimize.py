"""Automatic design search: a genetic algorithm (genetic.py) over the parameters of a design family, with the trained
model as the judge. The best designs are then handed to the full-wave solver (``verify``): model and solver side by side, with a verdict
(``agrees``) against the accepted difference of the request, else against the test error of the model card; without
either there is no verdict.

A search tends to end where the model is wrong in its favour. Three things work against that: designs far from the
training designs are left out (``max_coverage``), the objective is a statistic over angles, polarisations and frequencies
instead of one point, and several different designs are offered for the check, not only the first one.

A run is a folder ``<data_dir>/optimizations/<id>`` with ``run.json`` (request, history, all evaluated designs). One run
at a time; the search continues while the page is closed and stops with the server (then it is marked interrupted and
what was found stays).

Both kinds of family work: one base mesh that is morphed, and families that are meshed anew for every design (the mesh
processes run in parallel ahead of the model).
"""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
import shutil
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import demo as dm
from . import demo_uav as du
from .demo_domain import accuracy, model_card
from .genetic import Genetic, NoDesign, elite_size
from .storage import jsonable, read_json, write_json_atomic

log = logging.getLogger("rka.optimize")

MAX_EVALUATIONS = 20_000
DIFFERENT = 0.1                # share of a variable's range that makes two designs different
TOP = 12                       # designs returned with a run
CONVERGED_SPREAD = 0.004       # of the ranges
APART_VIOLATION = 10.0         # a design whose parts do not touch: worse than any volume violation


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    lo: float
    hi: float

    @model_validator(mode="after")
    def _order(self) -> "Variable":
        if not (np.isfinite(self.lo) and np.isfinite(self.hi) and self.hi > self.lo):
            raise ValueError(f"{self.name}: alt sınır üst sınırdan küçük olmalı")
        return self


class OptimizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    name: str = Field("", max_length=120)
    family: str
    model: str
    base: dict[str, float] = Field(default_factory=dict)       # start design; the other parameters keep these values
    variables: list[Variable] = Field(min_length=1, max_length=64)
    frequencies_hz: list[float] = Field(min_length=1, max_length=8)
    polarizations: list[Literal["theta", "phi"]] = Field(min_length=1, max_length=2)
    phi_from: float
    phi_to: float
    phi_step: float = Field(2.0, ge=0.1, le=90)
    statistic: Literal["mean", "max", "p90"] = "mean"
    goal: Literal["min", "max", "target"] = "min"
    target_dbsm: Optional[float] = Field(None, ge=-120, le=120)
    min_volume_ratio: Optional[float] = Field(None, gt=0, le=2)
    max_coverage: Optional[float] = Field(1.25, gt=0, le=100)  # see Coverage; None: anywhere inside the bounds
    population: int = Field(16, ge=4, le=400)
    generations: int = Field(25, ge=1, le=500)
    patience: int = Field(8, ge=0, le=100)                     # stop after so many generations without progress; 0: off
    seed: int = Field(0, ge=0, le=2 ** 31 - 1)
    # accepted |model - solver| of a checked design (dB); None: the test error of the model card, else no verdict
    limit_db: Optional[float] = Field(None, gt=0, le=60)

    @model_validator(mode="after")
    def _check(self) -> "OptimizeRequest":
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("bir parametre iki kez seçilmiş")
        if self.phi_to < self.phi_from:
            raise ValueError("açı aralığının sonu başından küçük")
        if self.goal == "target" and self.target_dbsm is None:
            raise ValueError("hedef RCS değerini girin")
        if self.population * self.generations > MAX_EVALUATIONS:
            raise ValueError(f"en fazla {MAX_EVALUATIONS} tasarım hesaplanabilir")
        return self


# ----------------------------------------------------------------------------------------------- objective
def statistic_dbsm(sigma: np.ndarray, how: str) -> float:
    """One number (dBsm) for the co-polar RCS (m^2) over all angles, polarisations and frequencies."""
    s = np.asarray(sigma, np.float64).ravel()
    if not s.size or not np.all(np.isfinite(s)):
        return float("nan")
    x = s.mean() if how == "mean" else s.max() if how == "max" else np.percentile(s, 90)
    return float(dm.dbsm(np.array([x]))[0])


def score_of(value_dbsm: float, goal: str, target: Optional[float]) -> float:
    if not np.isfinite(value_dbsm):
        return float("inf")
    return value_dbsm if goal == "min" else -value_dbsm if goal == "max" else abs(value_dbsm - float(target or 0.0))


def volume(v: np.ndarray, t: np.ndarray) -> float:
    a, b, c = (np.asarray(v, np.float64)[t[:, i]] for i in range(3))
    return abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6.0


# ----------------------------------------------------------------------------------------------- verdict and identifiers
def verdict(predicted: Optional[float], solved: Optional[float], request_limit: Optional[float],
            card_limit: Optional[float]) -> dict[str, Any]:
    """Prediction against solver: the difference (model - solver), the limit it is held against and where that comes
    from, and ``agrees`` (None without a limit or a value)."""
    diff = None if predicted is None or solved is None else float(predicted) - float(solved)
    limit, source = (request_limit, "request") if request_limit else (card_limit, "model_card") if card_limit else (None, None)
    return {"difference_db": diff, "limit_db": limit, "limit_source": source,
            "agrees": None if diff is None or limit is None else bool(abs(diff) <= limit)}


_HASHES: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path) -> str:
    st = os.stat(path)
    key = (str(path), st.st_size, st.st_mtime_ns)
    h = _HASHES.get(key)
    if h is None:
        d = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                d.update(chunk)
        h = _HASHES[key] = d.hexdigest()
    return h


def identifiers(model_run: str, data_files: list[str]) -> dict[str, Any]:
    """Which model and which data a search used: SHA-256 of the checkpoint, and of the data set files (one hash over
    their names and hashes). None where a file cannot be read."""
    model = data = None
    try:
        dm._surrogate_path()
        from rka_surrogate.train import find_checkpoint
        model = file_sha256(find_checkpoint(model_run))
    except Exception as exc:  # noqa: BLE001 - the search itself does not depend on it
        log.warning("model özeti alınamadı: %s", exc)
    try:
        parts = [f"{Path(p).name}:{file_sha256(p)}" for p in sorted(data_files)]
        data = hashlib.sha256("\n".join(parts).encode()).hexdigest() if parts else None
    except OSError as exc:
        log.warning("veri seti özeti alınamadı: %s", exc)
    return {"model_sha256": model, "dataset_sha256": data}


def subdivide(v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle into four at its edge midpoints: the same faceted surface with half the edge length."""
    v, t = np.asarray(v, np.float64), np.asarray(t, np.int64)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    unique, index = np.unique(edges, axis=0, return_inverse=True)
    mid = v.shape[0] + index.reshape(3, -1).T          # (Nt, 3): midpoints of edges 01, 12, 20
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
    tri = np.concatenate([np.stack(x, axis=1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return np.concatenate([v, 0.5 * (v[unique[:, 0]] + v[unique[:, 1]])]), tri.astype(np.int32)


# ----------------------------------------------------------------------------------------------- evaluation
class Geometry:
    """A design ready for the model: its volume and whatever the family kind needs."""
    __slots__ = ("vec", "volume", "error", "v", "item", "design")

    def __init__(self, vec: np.ndarray):
        self.vec, self.volume, self.error = vec, float("nan"), None
        self.v = self.item = self.design = None


class Evaluator:
    """Geometry (in threads, ahead of the model) and model prediction of one family. ``close`` ends the mesh processes."""

    def __init__(self, svc: dm.DemoService, req: OptimizeRequest, cancelled: Callable[[], bool]):
        self.svc, self.req, self.cancelled = svc, req, cancelled
        self.remesh = svc.families[req.family].kind == "remesh"
        self.fam = svc.families[req.family] if self.remesh else svc.family(req.family)
        self.pred = svc.predictor(req.model)
        cores = os.cpu_count() or 1
        self.workers = max(1, min(6, cores // 2)) if self.remesh else 2
        self._mesh = [du.MeshWorker(f"optimize{i}", nice=5) for i in range(self.workers)] if self.remesh else []
        self.uav = du.get_uav(svc) if self.remesh else None
        if not self.remesh:
            self.pred.plan(self.fam)                       # once, before the threads need it
        self.pool = ThreadPoolExecutor(self.workers, "optimize")
        m = self.fam.meta
        phi = np.unique(np.round(m.phi, 9))
        n = int(np.floor((req.phi_to - req.phi_from) / req.phi_step + 1e-9)) + 1
        self.phi = np.round(req.phi_from + req.phi_step * np.arange(n), 6)
        if self.phi.min() < phi.min() - 1e-6 or self.phi.max() > phi.max() + 1e-6:
            raise dm.DemoError(f"açı aralığı {phi.min():g}° ile {phi.max():g}° arasında olmalı")
        self.exc = [(svc.exc_angles(self.fam, float(p))[0], float(p), 0 if pol == "theta" else 1)
                    for pol in req.polarizations for p in self.phi]

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        for w in self._mesh:
            w.stop()

    # -- geometry (thread pool)
    def _geometry(self, vec: np.ndarray) -> Geometry:
        g = Geometry(vec)
        if self.cancelled():
            raise dm.Cancelled()
        if not self.remesh:
            g.v = self.fam.morph.deform(vec)
            g.volume = volume(g.v, self.fam.tri)
            it = self.pred.plan(self.fam).build(g.v)
            if self.pred.abupt:
                it.update(dm.abupt_item(it["rwg_feat"], self.pred.dcfg, self.fam.id))
            g.item = it
            return g
        w = self._worker()
        try:
            head, v, tri = w.call(self.uav._request(self.fam, "mesh", vec), self.cancelled)
        except dm.DemoError as exc:                        # took too long or crashed: this design is out, not the search
            g.error = str(exc)
            return g
        finally:
            w.lock.release()
        if not head["ok"]:
            g.error = du.APART if head.get("kind") == "apart" else du.NO_MESH
            return g
        from rka_surrogate.rwg import build_rwg_topology
        rwg = build_rwg_topology(tri)
        g.volume = volume(v, tri)
        g.design = du.Design(self.uav.design_key(self.fam.id, vec), self.fam.id, vec, None, v, tri, rwg)
        g.item = du.model_item(v, tri, rwg, self.pred.dcfg, self.pred.abupt, "design")
        return g

    def _worker(self) -> du.MeshWorker:
        while True:
            for w in self._mesh:
                if w.lock.acquire(blocking=False):
                    return w
            if self.cancelled():
                raise dm.Cancelled()
            time.sleep(0.02)

    # -- model (one thread)
    def _sigma(self, g: Geometry) -> np.ndarray:
        """Co-polar RCS (n_freq, n_pol, n_phi) in m^2."""
        out = []
        for f in self.req.frequencies_hz:
            if self.remesh:
                fi = self.uav._frequency(self.fam, None, f)
                item = g.item
                if self.pred.abupt and fi:
                    from rka_surrogate.inference import abupt_item_keys
                    item = dict(item, abupt=abupt_item_keys(item["rwg_feat"], self.pred.dcfg, "design", fi, 0))
                st = du.ModelState(self.pred, g.design, f, fi)
                st.prepare(item, lambda *_: None, self._check)
                size = 16 if self.pred.device.startswith("cuda") else 4
                s = np.concatenate([st.waves(self.exc[a:a + size], False)[1] for a in range(0, len(self.exc), size)])
            else:
                with self.pred.lock:
                    key = (self.fam.id, tuple(np.round(g.vec, 12)))
                    self.pred._items[key] = g.item
                    try:
                        s = self.pred.predict(self.fam, g.vec, g.v, f, self.exc, {}, self.cancelled)["sigma"]
                    finally:
                        self.pred._items.pop(key, None)
            s = s[np.arange(len(self.exc)), [e[2] for e in self.exc]]
            out.append(s.reshape(len(self.req.polarizations), -1))
        return np.array(out)

    def _check(self) -> None:
        if self.cancelled():
            raise dm.Cancelled()

    def evaluate(self, X: np.ndarray, min_volume: Optional[float]) -> Iterator[dict[str, Any]]:
        """One result per row of X, in order. Designs that break the volume limit are not given to the model."""
        ahead: deque[Future] = deque()
        rows = iter(X)

        def fill() -> None:                      # a few geometries ahead of the model, not all: a large one is ~0.5 GB
            while len(ahead) < self.workers + 1:
                x = next(rows, None)
                if x is None:
                    return
                ahead.append(self.pool.submit(self._geometry, np.asarray(x, float)))
        fill()
        while ahead:
            f = ahead.popleft()
            while not f.done():
                self._check()
                time.sleep(0.005)
            g = f.result()
            fill()
            r: dict[str, Any] = {"vec": g.vec, "volume": g.volume, "value": float("nan"), "violation": 0.0, "sigma": None}
            if g.error:
                r["violation"] = APART_VIOLATION
            elif min_volume is not None and g.volume < min_volume * (1 - 1e-9):
                r["violation"] = 1.0 - g.volume / min_volume
            if not r["violation"]:
                r["sigma"] = self._sigma(g)
                r["value"] = statistic_dbsm(r["sigma"], self.req.statistic)
            yield r


def valid_design(fam: dm.Family) -> Callable[[np.ndarray], bool]:
    """Cheap test of the family's own rules (parts that collide), before anything is meshed."""
    if fam.kind != "remesh":
        return lambda v: True
    from rka_py.geometry.uav import spec_from_params
    names = fam.meta.param_names
    return lambda v: not spec_from_params(dict(zip(names, v))).problems()


class Coverage:
    """How far a design is from the training designs, against the distance the training designs have from each other."""

    def __init__(self, fam: dm.Family):
        m = fam.meta
        self.span = np.where(m.hi > m.lo, m.hi - m.lo, 1.0)
        P = np.array([d["params"] for d in fam.designs if d.get("split") != "test"] or [d["params"] for d in fam.designs],
                     np.float64)
        self.P = (P / self.span) if P.size else np.zeros((0, m.lo.size))
        self.typical = float("nan")
        if len(self.P) > 2:
            d = np.sqrt(((self.P[:, None] - self.P[None]) ** 2).sum(2))
            np.fill_diagonal(d, np.inf)
            self.typical = float(np.percentile(d.min(1), 95))

    def __call__(self, vec: np.ndarray) -> Optional[float]:
        """<= 1: as close to a training design as those are to each other."""
        if not np.isfinite(self.typical) or self.typical <= 0:
            return None
        return float(np.sqrt(((self.P - vec / self.span) ** 2).sum(1)).min() / self.typical)


# ----------------------------------------------------------------------------------------------- runs
class Run:
    def __init__(self, folder: Path, data: dict[str, Any]):
        self.folder, self.data = folder, data
        self.stop = threading.Event()
        self.ended = threading.Event()           # its thread will not write any more
        self.lock = threading.Lock()

    def save(self) -> None:
        with self.lock:
            write_json_atomic(self.folder / "run.json", jsonable(self.data))


def distinct(designs: list[dict[str, Any]], variables: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The best allowed designs that really differ: some variable is DIFFERENT of its range away from every better one.
    A converged search ends in many copies of one shape; checking those with the solver would tell nothing new."""
    ok = sorted((x for x in designs if not x["violation"] and x["value_dbsm"] is not None), key=lambda x: x["score"])
    if not ok:
        return []
    width = np.array([max(v["hi"] - v["lo"], 1e-300) for v in variables])
    P = np.array([[x["params"][v["name"]] for v in variables] for x in ok]) / width
    top: list[int] = []
    for i in range(len(ok)):
        if not top or np.abs(P[top] - P[i]).max(1).min() > DIFFERENT:
            top.append(i)
            if len(top) >= count:
                break
    return [ok[i] for i in top]


class Optimizer:
    """The runs of one data folder."""

    def __init__(self, root: Path):
        self.root = Path(root) / "optimizations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.runs: dict[str, Run] = {}
        self.thread: Optional[threading.Thread] = None
        for d in sorted(self.root.iterdir()):
            data = read_json(d / "run.json") if d.is_dir() else None
            if isinstance(data, dict) and data.get("id") == d.name:
                r = self.runs[d.name] = Run(d, data)
                if data["state"] == "running":
                    data.update(state="stopped", reason="restart")
                    r.save()

    def get(self, rid: str) -> Run:
        r = self.runs.get(rid)
        if r is None:
            raise dm.DemoError("Bu arama bulunamadı", 404)
        return r

    def active(self) -> Optional[Run]:
        return next((r for r in self.runs.values() if r.data["state"] == "running"), None)

    def close(self) -> None:
        for r in self.runs.values():
            r.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=10)

    # -- start
    def start(self, svc: dm.DemoService, req: OptimizeRequest) -> dict[str, Any]:
        fam = svc.families.get(req.family)
        if fam is None:
            raise dm.DemoError(f"aile bulunamadı: {req.family}", 404)
        m = fam.meta
        if not dm.model_match(svc.run_config(req.model), fam, svc._fam_of_file, req.model):
            raise dm.DemoError("Bu model başka bir veri setiyle eğitildi")
        index = {n: i for i, n in enumerate(m.param_names)}
        unknown = [n for n in [*req.base, *(v.name for v in req.variables)] if n not in index]
        if unknown:
            raise dm.DemoError(f"bilinmeyen parametre: {', '.join(sorted(set(unknown)))}")
        for v in req.variables:
            i = index[v.name]
            tol = 1e-6 * (m.hi[i] - m.lo[i])
            if v.lo < m.lo[i] - tol or v.hi > m.hi[i] + tol:
                raise dm.DemoError(f"{v.name}: sınırlar eğitim aralığının ({m.lo[i]:g} … {m.hi[i]:g}) dışında")
        for f in req.frequencies_hz:
            if not (m.freqs.min() * 0.95 <= f <= m.freqs.max() * 1.05):
                raise dm.DemoError(f"frekans modelin eğitildiği aralığın dışında: {f / 1e9:g} GHz")
        base = du.get_uav(svc).vector(fam, req.base) if fam.kind == "remesh" else fam.clamp(req.base)
        if fam.kind == "remesh":
            du.get_uav(svc)._problems(fam, base)
        with self.lock:
            if self.active() is not None:
                raise dm.DemoError("Bir arama sürüyor; önce onu durdurun", 409)
            rid = f"o_{secrets.token_hex(3)}"
            while rid in self.runs:
                rid = f"o_{secrets.token_hex(3)}"
            folder = self.root / rid
            folder.mkdir()
            run = Run(folder, {
                "id": rid, "name": req.name.strip(), "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "state": "running", "reason": None, "error": None, "stage": "model", "request": req.model_dump(),
                "family_name": fam.name, "param_names": list(m.param_names), "generation": 0,
                "evaluated": 0, "rejected": 0, "seconds": 0.0, "phi_deg": [], "base": None, "best": None, "history": [],
                "designs": [], "verifications": [], "solver_version": None,
                "model_accuracy": accuracy(model_card(req.model)), "model_sha256": None, "dataset_sha256": None})
            run.save()
            self.runs[rid] = run
            self.thread = threading.Thread(target=self._run, args=(run, svc, fam, req, base), name=f"optimize-{rid}", daemon=True)
            self.thread.start()
        return self.view(run)

    def _run(self, run: Run, svc: dm.DemoService, fam: dm.Family, req: OptimizeRequest, base: np.ndarray) -> None:
        d, t0, ev = run.data, time.perf_counter(), None
        end: dict[str, Any]
        try:
            ev = Evaluator(svc, req, run.stop.is_set)
            fam = ev.fam
            d.update(identifiers(req.model, list(fam.files)))
            index = [list(fam.meta.param_names).index(v.name) for v in req.variables]
            lo, hi = np.array([v.lo for v in req.variables]), np.array([v.hi for v in req.variables])
            covered = Coverage(fam)
            names = fam.meta.param_names
            ok = valid_design(fam)

            def full(x: np.ndarray) -> np.ndarray:
                v = base.copy()
                v[index] = x
                return v

            def record(r: dict[str, Any], gen: int) -> dict[str, Any]:
                c = covered(r["vec"])
                return {"n": d["evaluated"], "generation": gen, "params": dict(zip(names, map(float, r["vec"]))),
                        "value_dbsm": r["value"] if np.isfinite(r["value"]) else None, "violation": round(r["violation"], 6),
                        "score": score_of(r["value"], req.goal, req.target_dbsm), "volume": r["volume"],
                        "coverage": None if c is None else round(c, 3),
                        "curves": None if r["sigma"] is None else np.round(dm.dbsm(r["sigma"]), 3).tolist()}

            d["phi_deg"] = ev.phi.tolist()
            d["stage"] = "search"
            b = next(ev.evaluate(base[None], None))
            if b["violation"]:
                raise dm.DemoError("Başlangıç tasarımının ağı kurulamadı; başka bir başlangıç seçin")
            d["base"] = record(b, 0)
            d["seconds"] = time.perf_counter() - t0
            run.save()
            vmin = req.min_volume_ratio * b["volume"] if req.min_volume_ratio else None
            limit = req.max_coverage

            def valid(x: np.ndarray) -> bool:
                v = full(x)
                if limit is not None:
                    c = covered(v)
                    if c is not None and c > limit:
                        return False
                return ok(v)

            ga = Genetic(lo, hi, req.population, req.seed, start=[base[index]], valid=valid)
            stale, last = 0, float("inf")
            for gen in range(1, req.generations + 1):
                X = ga.ask()
                scores, viol, rows = [], [], []
                for r in ev.evaluate(np.array([full(x) for x in X]), vmin):
                    d["evaluated"] += 1
                    e = record(r, gen)
                    if e["violation"]:
                        d["rejected"] += 1
                    scores.append(e["score"])
                    viol.append(e["violation"])
                    rows.append(e)
                    with run.lock:
                        if not e["violation"] and np.isfinite(e["score"]) and (d["best"] is None or e["score"] < d["best"]["score"]):
                            d["best"] = e
                        d["designs"].append({k: x for k, x in e.items() if k != "curves"})
                        d["seconds"] = time.perf_counter() - t0
                    self._keep_curves(run, e)
                ga.tell(X, scores, viol)
                good = [r["value_dbsm"] for r in rows if not r["violation"] and r["value_dbsm"] is not None]
                with run.lock:
                    d["generation"] = gen
                    d["history"].append({"generation": gen, "evaluated": d["evaluated"],
                                         "best_dbsm": d["best"]["value_dbsm"] if d["best"] else None,
                                         "median_dbsm": float(np.median(good)) if good else None,
                                         "spread": round(ga.spread, 5)})
                run.save()
                best = d["best"]["score"] if d["best"] else float("inf")
                stale, last = (0, best) if best < last - 0.01 else (stale + 1, last)
                if req.patience and stale >= req.patience or ga.spread < CONVERGED_SPREAD:
                    d["reason"] = "converged"
                    break
            end = {"state": "done"}
        except dm.Cancelled:
            end = {"state": "stopped", "reason": "user"}
        except dm.DemoError as exc:
            end = {"state": "failed", "error": str(exc)}
        except NoDesign:
            end = {"state": "failed", "error": "Bu sınırlar içinde uygun tasarım bulunamadı; sınırları genişletin"}
        except Exception as exc:  # noqa: BLE001
            log.exception("arama durdu")
            oom = "out of memory" in str(exc).lower()
            end = {"state": "failed", "error": "Ekran kartının belleği yetmedi" if oom else f"Arama beklenmedik biçimde durdu: {exc}"}
        if ev is not None:
            ev.close()
        with run.lock:
            d.update(end, seconds=time.perf_counter() - t0, stage=None)
        run.save()
        run.ended.set()

    @staticmethod
    def _keep_curves(run: Run, e: dict[str, Any]) -> None:
        """RCS curves of the best designs only (the page compares them); the file stays small."""
        if e["curves"] is None or e["violation"]:
            return
        with run.lock:
            c = run.data.setdefault("curves", {})
            c[str(e["n"])] = e["curves"]
            if len(c) > 3 * TOP:
                keep = distinct([x for x in run.data["designs"] if str(x["n"]) in c], run.data["request"]["variables"], 2 * TOP)
                run.data["curves"] = {str(x["n"]): c[str(x["n"])] for x in keep}

    # -- read
    def view(self, run: Run, full: bool = True) -> dict[str, Any]:
        with run.lock:
            d = run.data
            total = d["request"]["population"] + (d["request"]["generations"] - 1) * (
                d["request"]["population"] - elite_size(d["request"]["population"]))
            out = {k: x for k, x in d.items() if k not in ("designs", "curves", "history")}
            out["total"] = total
            rate = d["seconds"] / d["evaluated"] if d["evaluated"] else None
            out["seconds_left"] = rate * max(0, total - d["evaluated"]) if rate and d["state"] == "running" else None
            if full:
                top = [dict(x, curves=d.get("curves", {}).get(str(x["n"]))) for x in distinct(d["designs"], d["request"]["variables"], TOP)]
                out["top"] = top
                out["history"] = list(d["history"])
                out["points"] = [[x["n"], x["value_dbsm"], x["generation"]] for x in d["designs"]
                                 if x["value_dbsm"] is not None and not x["violation"]]
            return jsonable(out)

    def list(self) -> list[dict[str, Any]]:
        return [self.view(r, full=False) for r in sorted(self.runs.values(), key=lambda r: r.data["created_at"], reverse=True)]

    def stop(self, rid: str) -> dict[str, Any]:
        r = self.get(rid)
        r.stop.set()
        return self.view(r)

    def delete(self, rid: str) -> None:
        r = self.get(rid)
        if r.data["state"] == "running":
            raise dm.DemoError("Süren arama silinemez; önce durdurun", 409)
        if r.data["state"] != "running" and self.thread is not None and self.thread.name == f"optimize-{rid}":
            r.ended.wait(10)
        with self.lock:
            self.runs.pop(rid, None)
            shutil.rmtree(r.folder, ignore_errors=True)

    def design(self, rid: str, n: int) -> dict[str, Any]:
        """An evaluated design; n = 0 is the start design."""
        r = self.get(rid)
        with r.lock:
            if n == 0 and r.data["base"]:
                return dict(r.data["base"])
            for x in r.data["designs"]:
                if x["n"] == n:
                    return dict(x)
        raise dm.DemoError("Bu tasarım bulunamadı", 404)


_OPT: dict[str, Optimizer] = {}
_OLOCK = threading.Lock()


def get_optimizer(settings: Any) -> Optimizer:
    key = str(Path(settings.data_dir).resolve())
    with _OLOCK:
        if key not in _OPT:
            _OPT[key] = Optimizer(settings.data_dir)
        return _OPT[key]


def close_optimizer(settings: Any) -> None:
    with _OLOCK:
        o = _OPT.pop(str(Path(settings.data_dir).resolve()), None)
    if o is not None:
        o.close()


def design_mesh(svc: dm.DemoService, fid: str, vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh of a design as the model saw it: what the solver gets for the check."""
    fam = svc.families[fid]
    if fam.kind != "remesh":
        fam = svc.family(fid)
        return fam.morph.deform(vec), fam.tri
    uav = du.get_uav(svc)
    with uav.meshes.lock:
        head, v, tri = uav.meshes.call(uav._request(fam, "mesh", vec))
    if not head["ok"]:
        raise dm.DemoError(du.NO_MESH)
    return v.astype(np.float64), tri


# ----------------------------------------------------------------------------------------------- check with the solver
def solver_value(path: Path, pols: list[str], phi: np.ndarray) -> np.ndarray:
    """Co-polar RCS (n_pol, n_phi) of a monostatic azimuth sweep, at the angles ``phi``."""
    from rka_py.io import ResultFile
    with ResultFile(path) as rf:
        s, have = np.asarray(rf.sigma_m2()), np.asarray(rf.phi_deg, float)
        tx = [str(x) for x in rf.polarizations]
        at = [int(np.argmin(np.abs(have - p))) for p in phi]
        if max(abs(have[i] - p) for i, p in zip(at, phi)) > 1e-3:
            raise dm.DemoError("çözücü sonucunun açıları aramadakilerle aynı değil")
        return np.array([s[at, tx.index(p), 0 if p == "theta" else 1] for p in pols])


def _solved(run: Run, job_ids: list[str], job_dir: Callable[[str], Path]) -> tuple[float, list, dict[str, Any]]:
    """Objective value and curves of finished solver jobs, and what they say about themselves."""
    from rka_py.io import ResultFile
    d, req = run.data, run.data["request"]
    paths = [job_dir(j) / "result.h5" for j in job_ids]
    s = np.array([solver_value(p, req["polarizations"], np.asarray(d["phi_deg"])) for p in paths])
    info: dict[str, Any] = {"not_converged": 0}
    for p in paths:
        with ResultFile(p) as rf:
            status = rf.convergence_status()
            info["not_converged"] += 0 if status is None else int((~status[0]).sum())
            info.update(solver_version=rf.solver_version, n_unknowns=rf.meta.get("n_unknowns"))
    return statistic_dbsm(s, req["statistic"]), np.round(dm.dbsm(s), 3).tolist(), info


def _jobs_state(jobs: dict[str, dict[str, Any]], ids: list[str]) -> tuple[str, float, Optional[str]]:
    js = [jobs.get(j) for j in ids]
    states = ["deleted" if j is None else j["status"] for j in js]
    bad = next((s for s in states if s in ("failed", "cancelled", "deleted")), None)
    state = bad or ("completed" if all(s == "completed" for s in states) else "running" if "running" in states
                    or "completed" in states else "queued")
    frac = float(np.mean([1.0 if j and j["status"] == "completed" else (j or {}).get("progress", {}).get("fraction") or 0.0
                          for j in js]))
    return state, frac, next((j["error"] for j in js if j and j.get("error")), None)


def verification_view(run: Run, jobs: dict[str, dict[str, Any]], job_dir: Callable[[str], Path]) -> list[dict[str, Any]]:
    """The checked designs: state of their solver jobs and, when done, model and solver by the same measure with the
    verdict. A design whose solve did not converge gets no "agrees"."""
    d, req, out, new = run.data, run.data["request"], [], False
    card_limit = (d.get("model_accuracy") or {}).get("rms_db")
    for v in d["verifications"]:
        if "solver_dbsm" not in v:
            state, frac, error = _jobs_state(jobs, v["jobs"])
            if state != "completed":
                out.append(dict(v, state=state, fraction=frac, error=error))
                continue
            v["solver_dbsm"], v["curves"], info = _solved(run, v["jobs"], job_dir)
            v.update(verdict(v["model_dbsm"], v["solver_dbsm"], req.get("limit_db"), card_limit))
            v["not_converged"] = info["not_converged"]
            if info["not_converged"]:
                v["agrees"] = None
            v["n_unknowns"] = info.get("n_unknowns")
            d["solver_version"] = info.get("solver_version")
            new = True
        ref = v.get("refined")
        if ref and "solver_dbsm" not in ref:
            state, frac, error = _jobs_state(jobs, ref["jobs"])
            ref.update(state=state, fraction=frac, error=error)
            if state == "completed":
                ref["solver_dbsm"], _, info = _solved(run, ref["jobs"], job_dir)
                ref.update(change_db=ref["solver_dbsm"] - v["solver_dbsm"], n_unknowns=info.get("n_unknowns"),
                           not_converged=info["not_converged"])
                new = True
        out.append(dict(v, state="completed", fraction=1.0, error=None))
    if new:
        run.save()
    return out
