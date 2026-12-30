"""Solve one design: morph -> mesh file -> ``rka_solve`` per frequency -> arrays.

Resumability is per solver run (one frequency x one excitation group = one result file in the work directory,
plus a ``.json`` sidecar written last): a re-run skips finished runs, so a killed large-N design continues at
the frequency where it stopped.  Failures are recorded (``status = "failed"`` + reason) instead of raised;
a design that ran out of the wall-time budget is ``pending`` (nothing is written to the shard, work files stay).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..geometry import write_obj
from ..geometry.meshcheck import check_design
from ..geometry.families import is_remeshed, make_morph
from ..io.results import ResultFile
from . import CPUS
from .profiles import C0, Profile
from .shard import DesignRecord

__all__ = ["DesignRunner", "plan_solver_runs", "SolverRun", "RunOutcome", "solver_path"]


def solver_path(explicit: str | None = None) -> str:
    p = explicit or os.environ.get("RKA_SOLVER_PATH") or shutil.which("rka_solve")
    if not p or not Path(p).is_file():
        raise FileNotFoundError("rka_solve not found: set RKA_SOLVER_PATH or put it on PATH")
    return str(p)


def _solver_of(ddir: Path, sources: dict) -> dict[str, str]:
    """Solver version written by the runs of a design, for the data sheet; nothing if there is no result left."""
    for name, _ in sources.values():
        with ResultFile(ddir / name) as rf:
            return {"solver_version": rf.solver_version} if rf.solver_version else {}
    return {}


@dataclass
class SolverRun:
    """One ``rka_solve`` invocation: phi list x polarization list (Cartesian product)."""
    phi_idx: list[int]                  # global phi (angle) indices, ascending
    pol_idx: list[int]                  # global polarization indices, ascending

    def global_excitations(self, n_pol: int) -> list[int]:
        return [ip_ * n_pol + jp for ip_ in self.phi_idx for jp in self.pol_idx]


def plan_solver_runs(excitations: list[int], n_pol: int, method: str, max_phi: int = 0) -> list[SolverRun]:
    """Group the requested global excitations into solver runs.

    ``mom`` (direct LU): ONE run covering the phi x polarization hull - extra excitations are almost free
    (the factorisation is shared) and are stored as labelled too.  ``mlfma``/iterative: runs with EXACT
    Cartesian blocks (phi indices grouped by the set of requested polarizations; at most 2^n_pol - 1 runs), so
    no GMRES solve is wasted.  ``max_phi`` > 0 cuts them into runs of at most that many angles: every finished
    run is kept, so a long sweep survives short wall times (each run costs one more solver setup).
    """
    es = sorted(set(int(e) for e in excitations))
    if not es:
        return []
    by_phi: dict[int, set[int]] = {}
    for e in es:
        by_phi.setdefault(e // n_pol, set()).add(e % n_pol)
    if method == "mom":
        phis = sorted(by_phi)
        pols = sorted({p for s in by_phi.values() for p in s})
        return [SolverRun(phis, pols)]
    groups: dict[tuple[int, ...], list[int]] = {}
    for ip_, s in by_phi.items():
        groups.setdefault(tuple(sorted(s)), []).append(ip_)
    out = []
    for k, v in sorted(groups.items()):
        v, n = sorted(v), max_phi if max_phi > 0 else len(v)
        out += [SolverRun(v[i:i + n], list(k)) for i in range(0, len(v), n)]
    return out


class RunTimeout(Exception):
    def __init__(self, msg: str, budget: bool):
        super().__init__(msg)
        self.budget = budget            # True: the global wall-time budget ended it (design stays pending)


class SolverFailure(Exception):
    pass


@dataclass
class RunOutcome:
    status: str                         # "ok" | "failed" | "pending"
    record: Optional[DesignRecord] = None
    reason: str = ""
    wall_seconds: float = 0.0
    runs_done: int = 0
    runs_skipped: int = 0               # finished earlier (resume)


@dataclass
class _Acc:
    sigma: np.ndarray
    ff_re: np.ndarray
    ff_im: np.ndarray
    mask: np.ndarray
    t_exc: np.ndarray
    nit: np.ndarray
    setup: np.ndarray
    wall: np.ndarray
    resid: np.ndarray
    peak: float = 0.0
    sources: dict[tuple[int, int], tuple[str, int]] = field(default_factory=dict)


def remesh_report(v: np.ndarray, t: np.ndarray, profile: Profile, intersections: bool = True) -> dict[str, Any]:
    """Validity report of a design that was meshed from scratch."""
    rep = check_design(v, t, lambda_min_m=profile.lambda_min_m, intersections=intersections)
    if rep["min_angle_deg"] < 0.05:
        rep["valid"] = False
        rep["reasons"].append(f"degenerate triangle ({rep['min_angle_deg']:.3f} deg)")
    return rep


def ready_mesh(design_id: str, params: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """The mesh made beforehand by ``python -m rka_py.datagen meshes`` (folder RKA_MESH_DIR), if it belongs to these parameters."""
    f = Path(os.environ.get("RKA_MESH_DIR") or ".") / f"{design_id}.npz"
    if not os.environ.get("RKA_MESH_DIR") or not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as d:
        if not np.array_equal(d["params"], params):
            return None
        return d["v"].astype(np.float64), d["t"], json.loads(str(d["report"]))


class DesignRunner:
    """Runs designs of one profile against a base mesh (``None`` for a family whose designs are meshed one by one)."""

    def __init__(self, profile: Profile, base_vertices: Optional[np.ndarray], triangles: Optional[np.ndarray], work_dir: str | Path,
                 *, solver: str | None = None, threads: int | None = None, keep_work: bool = False,
                 log: Callable[[str], Any] = print, validate_geometry: bool = True,
                 morph: Any = None, extra_solver_args: list[str] | None = None):
        self.profile = profile
        self.remesh = is_remeshed(profile.base_geometry) if morph is None else bool(getattr(morph, "remesh", False))
        self.v0 = None if self.remesh else np.asarray(base_vertices, dtype=np.float64)
        self.tri = None if self.remesh else np.asarray(triangles, dtype=np.int32)
        self.work = Path(work_dir)
        self.solver = solver_path(solver)
        self.threads = int(threads or profile.threads)
        self.keep_work = keep_work
        self.log = log
        self.validate_geometry = validate_geometry
        if morph is None and self.remesh:
            from ..geometry.uav import uav_mesher
            morph = uav_mesher(profile)
        self.morph = morph or make_morph(profile.base_geometry, self.v0, self.tri)
        self.extra_args = extra_solver_args or []
        self._base_report: Optional[dict[str, Any]] = None
        self._last_run_s: Optional[float] = None
        self._last_run_exc = 1

    # -- geometry --------------------------------------------------------------
    def base_report(self) -> dict[str, Any]:
        if self._base_report is None:
            self._base_report = check_design(self.v0, self.tri, lambda_min_m=self.profile.lambda_min_m)
        return self._base_report

    def morph_design(self, params: dict[str, float] | np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        v = self.morph.deform(params)
        rep = check_design(v, self.tri, base=self.base_report() if self.validate_geometry else None,
                           lambda_min_m=self.profile.lambda_min_m, intersections=self.validate_geometry)
        return v, rep

    def _mesh_design(self, pv: np.ndarray, ddir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """(vertices, triangles, report) of one design; a remeshed design is kept in ``mesh.npz`` so that a resumed design
        continues on exactly the mesh its finished solver runs used."""
        if not self.remesh:
            v, rep = self.morph_design(pv)
            return v, self.tri, rep
        cache = ddir / "mesh.npz"
        if cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as d:
                    if np.array_equal(d["params"], pv):
                        return d["v"], d["t"], json.loads(str(d["report"]))
            except Exception:  # noqa: BLE001 - cut off while being written: mesh again
                pass
        ready = ready_mesh(ddir.name, pv)
        if ready is not None:
            v, t, rep = ready
        else:
            v, t = self.morph.mesh(pv)
            rep = remesh_report(v, t, self.profile, self.validate_geometry)
        for old in ddir.glob("f*"):                                       # solver runs of another mesh
            old.unlink()
        (ddir / "mesh.obj").unlink(missing_ok=True)
        tmp = ddir / "mesh.tmp.npz"
        np.savez(tmp, v=v, t=t, params=pv, report=json.dumps(rep, default=float))
        tmp.replace(cache)
        return v, t, rep

    # -- solver job ----------------------------------------------------------------
    def _job(self, mesh_file: Path, fi: int, run: SolverRun) -> dict[str, Any]:
        p = self.profile
        phis = [float(p.phi_deg[i]) for i in run.phi_idx]
        pols = [p.polarizations[j] for j in run.pol_idx]
        n_pol_l = len(pols)
        coeff_local = []
        coeff_set = set(int(e) for e in p.coeff_excitations())
        for ia, i in enumerate(run.phi_idx):
            for ip_, j in enumerate(run.pol_idx):
                if i * p.n_pol + j in coeff_set:
                    coeff_local.append(ia * n_pol_l + ip_)
        job: dict[str, Any] = {
            "mesh": {"file": str(mesh_file), "scale": 1.0},
            "frequency_hz": float(p.frequencies_hz[fi]),
            "formulation": dict(p.formulation),
            "method": p.method,
            "solver": dict(p.solver),
            "excitation": {"mode": "monostatic", "theta_deg": float(p.theta_deg), "phi_deg": phis,
                           "polarizations": pols},
            "outputs": {"save_currents": "none", "save_coefficients": coeff_local if coeff_local else False,
                        "save_rwg": bool(p.save_rwg)},
        }
        if p.method == "mlfma" and p.mlfma:
            job["mlfma"] = dict(p.mlfma)
        return job

    def _execute(self, job: dict[str, Any], name: str, ddir: Path, timeout: float, budget_bound: bool) -> dict[str, Any]:
        job_path, tmp_out, log_path = ddir / f"{name}.job.json", ddir / f"{name}.tmp.h5", ddir / f"{name}.log"
        # live progress for status.sh: one JSON line per finished excitation (+ mesh/setup/done), flushed at once
        progress_path = ddir / f"{name}.progress.jsonl"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(self.threads)
        cmd = [self.solver, "--config", str(job_path), "--output", str(tmp_out), "--threads", str(self.threads),
               *self.extra_args]
        events: list[dict[str, Any]] = []
        killed = threading.Event()
        t0 = time.monotonic()
        if CPUS:                                 # gmsh's libgomp (OMP_PROC_BIND set) has bound this thread to ONE core; a child
            os.sched_setaffinity(0, CPUS)        # inherits that and would run all its threads there
        with open(log_path, "w", encoding="utf-8") as lf, open(progress_path, "w", encoding="utf-8") as pf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=lf, env=env, text=True, bufsize=1)
            timer = threading.Timer(max(timeout, 1.0), lambda: (killed.set(), proc.kill()))
            timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("event") in ("iteration", "progress"):
                        continue
                    events.append(ev)
                    if ev.get("event") in ("mesh", "setup", "excitation_done", "done", "error"):
                        rec = {k: ev[k] for k in ("event", "excitation", "n_excitations", "iterations", "residual",
                                                  "seconds", "n_unknowns", "method", "message") if k in ev}
                        rec["t"] = round(time.monotonic() - t0, 1)
                        pf.write(json.dumps(rec) + "\n")
                        pf.flush()
                rc = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
        wall = time.monotonic() - t0
        if killed.is_set():
            tmp_out.unlink(missing_ok=True)
            raise RunTimeout(f"solver run {name} killed after {wall:.0f} s", budget_bound)
        err = next((e.get("message", "") for e in events if e.get("event") == "error"), "")
        if rc != 0 or not any(e.get("event") == "done" for e in events) or not tmp_out.is_file():
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8")[-400:]
            except OSError:
                pass
            raise SolverFailure(f"rka_solve exit {rc}: {err or tail}".strip())
        events_small = [e for e in events if e.get("event") in ("excitation_done", "setup", "mesh", "done")]
        return {"events": events_small, "wall": wall}

    # -- parse one run ---------------------------------------------------------------
    def _parse_run(self, h5: Path, fi: int, run: SolverRun, events: list[dict[str, Any]], wall: float) -> dict[str, Any]:
        p = self.profile
        with ResultFile(h5) as rf:
            sig = rf.sigma_m2()
            ff = rf.far_field()
            meta = rf.meta
            its = rf.iterations()
            resid = [float(rf.residuals(e)[-1]) if rf.residuals(e).size else float("nan")
                     for e in range(rf.n_excitations)]
            v_s, t_s = rf.mesh()
            rwg = rf.rwg() if rf.has_rwg else None
            avail = rf.available_coefficients()
            phi_l = rf.phi_deg
            pol_l = rf.polarizations
        # local -> global excitation
        pol_g = [p.polarizations.index(x) for x in pol_l]
        phi_g = [int(np.argmin(np.abs(p.phi_deg - x))) for x in phi_l]
        n_pol_l = len(pol_l)
        per_exc = {int(e["excitation"]): float(e["seconds"]) for e in events if e.get("event") == "excitation_done"}
        rows = []
        for e_l in range(len(phi_l) * n_pol_l):
            ia, ip_ = divmod(e_l, n_pol_l)
            rows.append({"local": e_l, "phi": phi_g[ia], "pol": pol_g[ip_], "global": phi_g[ia] * p.n_pol + pol_g[ip_],
                         "sigma": sig[ia, ip_].tolist(), "ff_re": ff[ia, ip_].real.tolist(),
                         "ff_im": ff[ia, ip_].imag.tolist(), "seconds": per_exc.get(e_l, float("nan")),
                         "iterations": int(its[e_l]), "residual": resid[e_l]})
        total = float(meta.get("total_seconds", wall))
        exc_sum = float(np.nansum([r["seconds"] for r in rows]))
        info = {"frequency_index": fi, "frequency_hz": float(meta["frequency_hz"]), "n_unknowns": int(meta["n_unknowns"]),
                "method": str(meta["method"]), "formulation": str(meta.get("formulation", "")),
                "total_seconds": total, "solve_seconds": float(meta.get("solve_seconds", float("nan"))),
                "exc_seconds": exc_sum, "setup_seconds": max(total - exc_sum, 0.0), "wall_seconds": wall,
                "peak_memory_bytes": int(meta.get("peak_memory_bytes", 0)), "rows": rows,
                "coeff_available": [int(a) for a in avail], "has_rwg": rwg is not None,
                "result": h5.name}
        return {"info": info, "vertices": v_s, "triangles": t_s, "rwg": rwg}

    # -- main ----------------------------------------------------------------------
    def run_design(self, design_id: str, params: dict[str, float] | np.ndarray, split: str,
                   label_map: dict[int, list[int]], deadline: float | None = None, round_index: int = 0,
                   profile: Profile | None = None) -> RunOutcome:
        """Simulate ``label_map`` = {frequency_index: global excitation indices} of one design.

        ``deadline``: ``time.monotonic()`` value after which no further solver run is started / allowed to
        continue (the design is then ``pending`` and resumes later).  ``profile``: this design's own profile
        (sampling.design_profile: its frequencies / coefficient offset); default the runner's profile.
        """
        if profile is None or profile is self.profile:
            return self._run_design(design_id, params, split, label_map, deadline, round_index)
        base = self.profile
        self.profile = profile
        try:
            return self._run_design(design_id, params, split, label_map, deadline, round_index, base)
        finally:
            self.profile = base

    def _run_design(self, design_id: str, params: dict[str, float] | np.ndarray, split: str,
                    label_map: dict[int, list[int]], deadline: float | None, round_index: int,
                    base: Profile | None = None) -> RunOutcome:
        p = self.profile
        # what differs from the shard's (base) profile is part of the run key and stored with the design
        own: dict[str, Any] = {}
        if base is not None and list(p.frequencies_hz) != list(base.frequencies_hz):
            own["frequencies_hz"] = [float(x) for x in p.frequencies_hz]
        if base is not None and int(p.coeff_offset) != int(base.coeff_offset):
            own["coeff_offset"] = int(p.coeff_offset)
        t_begin = time.monotonic()
        pv = self.morph.param_vector(params)
        ddir = self.work / design_id
        ddir.mkdir(parents=True, exist_ok=True)
        design_deadline = t_begin + p.design_timeout_s
        mesh_q: dict[str, Any] = {}
        try:
            v, tri, mesh_q = self._mesh_design(pv, ddir)
        except Exception as exc:  # noqa: BLE001 - recorded, not raised
            return self._failed(design_id, pv, split, f"{'mesh' if self.remesh else 'morph'} error: {exc}", mesh_q, round_index, t_begin)
        if self.validate_geometry and not mesh_q.get("valid", True):
            return self._failed(design_id, pv, split, "invalid geometry: " + "; ".join(mesh_q["reasons"]), mesh_q,
                                round_index, t_begin)
        mesh_file = ddir / "mesh.obj"
        if not mesh_file.is_file():
            tmp_obj = ddir / "mesh.tmp.obj"
            write_obj(str(tmp_obj), v, tri)
            tmp_obj.replace(mesh_file)
        Nf, Na, Np = p.n_freq, p.n_phi, p.n_pol
        nan = np.nan
        acc = _Acc(sigma=np.full((Nf, Na, Np, 2), nan, np.float32), ff_re=np.full((Nf, Na, Np, 2), nan, np.float32),
                   ff_im=np.full((Nf, Na, Np, 2), nan, np.float32), mask=np.zeros((Nf, Na * Np), np.uint8),
                   t_exc=np.full((Nf, Na * Np), nan, np.float32), nit=np.full((Nf, Na * Np), -1, np.int32),
                   setup=np.full(Nf, nan, np.float32), wall=np.full(Nf, nan), resid=np.full(Nf, nan))
        solved_v = solved_t = solved_rwg = None
        n_unknowns = 0
        method = ""
        done = skipped = 0
        for fi in sorted(label_map):
            runs = plan_solver_runs(label_map[fi], Np, p.method, int(os.environ.get("RKA_PHIS_PER_RUN") or 0))
            for run in runs:
                kl = [fi, run.phi_idx, run.pol_idx, p.coeff_every, p.method, p.solver, p.mlfma,
                      [round(float(x), 6) for x in pv]]
                if own:         # (only then: keeps the keys -- and the resumable work files -- of plain profiles)
                    kl.append([float(p.frequencies_hz[fi]), int(p.coeff_offset)])
                key = hashlib.sha1(json.dumps(kl).encode(), usedforsecurity=False).hexdigest()[:10]
                name = f"f{fi}_{key}"
                meta_path, h5 = ddir / f"{name}.json", ddir / f"{name}.h5"
                parsed = None
                if meta_path.is_file() and h5.is_file():
                    try:
                        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
                        parsed = {"info": sidecar}
                        with ResultFile(h5) as rf:
                            parsed["vertices"], parsed["triangles"] = rf.mesh()
                            parsed["rwg"] = rf.rwg() if rf.has_rwg else None
                        skipped += 1
                    except Exception:  # noqa: BLE001 - corrupt leftovers: redo
                        parsed = None
                if parsed is None:
                    parsed = self._run_with_retries(fi, run, name, mesh_file, ddir, deadline, design_deadline)
                    if isinstance(parsed, str):               # "pending" / failure reason
                        if parsed.startswith("pending"):
                            return RunOutcome("pending", None, parsed, time.monotonic() - t_begin, done, skipped)
                        return self._failed(design_id, pv, split, parsed, mesh_q, round_index, t_begin, done, skipped)
                    done += 1
                info = parsed["info"]
                if solved_t is None:
                    solved_v, solved_t, solved_rwg = parsed["vertices"], parsed["triangles"], parsed["rwg"]
                    n_unknowns, method = info["n_unknowns"], info["method"]
                elif not np.array_equal(solved_t, parsed["triangles"]):
                    return self._failed(design_id, pv, split, "solver mesh differs between frequencies", mesh_q,
                                        round_index, t_begin, done, skipped)
                self._merge(acc, fi, info, h5)
        rec = self._record(design_id, pv, split, mesh_q, round_index, acc, solved_v, solved_t, solved_rwg,
                           n_unknowns, method, ddir, v)
        if "frequencies_hz" in own:
            rec.extra_attrs["frequencies_hz"] = np.asarray(own["frequencies_hz"], dtype=np.float64)
        if "coeff_offset" in own:
            rec.extra_attrs["coeff_offset"] = int(own["coeff_offset"])
        return RunOutcome("ok", rec, "", time.monotonic() - t_begin, done, skipped)

    # -- helpers ---------------------------------------------------------------------
    def _run_with_retries(self, fi: int, run: SolverRun, name: str, mesh_file: Path, ddir: Path,
                          deadline: float | None, design_deadline: float):
        p = self.profile
        n_exc = len(run.phi_idx) * len(run.pol_idx)
        last = ""
        for attempt in range(p.retries + 1):
            now = time.monotonic()
            remaining_budget = (deadline - now) if deadline is not None else float("inf")
            if remaining_budget < 5:
                return "pending: wall-time budget used up"
            if self._last_run_s is not None and remaining_budget < 0.5 * self._last_run_s * n_exc / max(self._last_run_exc, 1):
                return "pending: not enough wall time left for the next solver run"
            if deadline is not None and self._last_run_s is None and remaining_budget < 120:
                return "pending: wall-time budget used up"
            limit = min(p.solve_timeout_s, design_deadline - now, remaining_budget)
            if limit <= 5:
                return "failed: design wall-time limit"
            budget_bound = remaining_budget <= min(p.solve_timeout_s, design_deadline - now)
            try:
                job = self._job(mesh_file, fi, run)
                r = self._execute(job, name, ddir, limit, budget_bound)
                tmp = ddir / f"{name}.tmp.h5"
                tmp.replace(ddir / f"{name}.h5")
                parsed = self._parse_run(ddir / f"{name}.h5", fi, run, r["events"], r["wall"])
                (ddir / f"{name}.json").write_text(json.dumps(parsed["info"]), encoding="utf-8")
                self._last_run_s, self._last_run_exc = r["wall"], n_exc
                self.log(f"  {ddir.name} f{fi} ({p.frequencies_hz[fi] / 1e9:.3f} GHz) {n_exc} exc: "
                         f"{r['wall']:.1f} s, N={parsed['info']['n_unknowns']}")
                return parsed
            except RunTimeout as exc:
                if exc.budget:
                    return "pending: " + str(exc)
                return "failed: timeout: " + str(exc)                 # a per-run timeout is not retried
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
                self.log(f"  {ddir.name} f{fi} attempt {attempt + 1} failed: {last}")
        return "failed: " + last

    def _merge(self, acc: _Acc, fi: int, info: dict[str, Any], h5: Path) -> None:
        for r in info["rows"]:
            ia, ip_, e = r["phi"], r["pol"], r["global"]
            acc.sigma[fi, ia, ip_] = r["sigma"]
            acc.ff_re[fi, ia, ip_] = r["ff_re"]
            acc.ff_im[fi, ia, ip_] = r["ff_im"]
            acc.mask[fi, e] = 1
            acc.t_exc[fi, e] = r["seconds"]
            acc.nit[fi, e] = r["iterations"]
            acc.resid[fi] = np.nanmax([acc.resid[fi], r["residual"]])
        acc.peak = max(acc.peak, float(info.get("peak_memory_bytes", 0)))
        acc.setup[fi] = (0.0 if not np.isfinite(acc.setup[fi]) else acc.setup[fi]) + info["setup_seconds"]
        acc.wall[fi] = (0.0 if not np.isfinite(acc.wall[fi]) else acc.wall[fi]) + info["total_seconds"]
        for r in info["rows"]:
            if r["local"] in info["coeff_available"]:
                acc.sources[(fi, r["global"])] = (info["result"], r["local"])

    def _record(self, design_id: str, pv: np.ndarray, split: str, mesh_q: dict[str, Any], round_index: int, acc: _Acc,
                solved_v: np.ndarray, solved_t: np.ndarray, solved_rwg: Optional[dict], n_unknowns: int, method: str,
                ddir: Path, morphed_v: np.ndarray) -> DesignRecord:
        cidx = sorted({e for (_, e) in acc.sources})
        sources = dict(acc.sources)

        def loader(fi: int, e: int) -> Optional[np.ndarray]:
            src = sources.get((fi, e))
            if src is None:
                return None
            with ResultFile(ddir / src[0]) as rf:
                return rf.coefficients(src[1])

        same = np.shape(solved_v) == np.shape(morphed_v)
        dv = float(np.abs(np.asarray(solved_v) - morphed_v).max()) if same else float("nan")
        rec = DesignRecord(
            design_id=design_id, params=pv, split=split, status="ok", round=round_index, n_unknowns=n_unknowns,
            solver_method=method, mesh_quality=mesh_q, vertices=np.asarray(solved_v), triangles=np.asarray(solved_t),
            rwg=solved_rwg, sigma=acc.sigma, ff_re=acc.ff_re, ff_im=acc.ff_im, mask=acc.mask, t_exc=acc.t_exc,
            setup_seconds=acc.setup, solve_seconds=acc.wall, max_rel_residual=acc.resid, n_iterations=acc.nit,
            coeff_exc_index=np.asarray(cidx, dtype=np.int32), coeff_loader=loader,
            extra_attrs={"solver_vertex_dev_m": dv, "peak_memory_bytes": int(acc.peak), **_solver_of(ddir, sources)},
        )
        return rec

    def _failed(self, design_id: str, pv: np.ndarray, split: str, reason: str, mesh_q: dict[str, Any],
                round_index: int, t_begin: float, done: int = 0, skipped: int = 0) -> RunOutcome:
        self.log(f"  {design_id}: FAILED: {reason}")
        rec = DesignRecord(design_id=design_id, params=pv, split=split, status="failed", reason=reason[:500],
                           round=round_index, mesh_quality=mesh_q)
        return RunOutcome("failed", rec, reason, time.monotonic() - t_begin, done, skipped)

    def cleanup(self, design_id: str) -> None:
        if not self.keep_work:
            shutil.rmtree(self.work / design_id, ignore_errors=True)
