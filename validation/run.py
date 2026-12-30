#!/usr/bin/env python3
"""One-command validation of the solver: ``python -m validation.run --suite quick --solver PATH --out DIR``.

Builds the meshes, solves, compares with the exact Mie series, physical optics at broadside and identities that hold
for any PEC body, and writes ``report.json`` and ``report.md`` (Turkish).  Exit code: 0 all criteria met, 1 a
criterion failed or a case did not run, 2 the suite could not start (no solver).  A case that did not run is reported
as "not run", never as passed.  Limits are part of the code: change one only with its reason in the history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from rka_py.analytic import mie_pec_bistatic, mie_pec_cross_sections, mie_pec_monostatic, po_plate_monostatic  # noqa: E402
from rka_py.geometry import build_surface_mesh, edge_length_for, write_msh  # noqa: E402
from rka_py.io.results import ResultFile  # noqa: E402

from .fsv import fsv  # noqa: E402

C0 = 299792458.0
RADIUS = 1.0
TOL = 1e-4
CUT = [float(x) for x in range(0, 181, 2)]


def ka_frequency(ka: float) -> float:
    return ka * C0 / (2 * math.pi * RADIUS)


def db(sigma) -> np.ndarray:
    return 10 * np.log10(np.maximum(np.asarray(sigma, dtype=float), 1e-30))


class NotRun(RuntimeError):
    """The case could not be computed (solver failed, result unreadable, not converged)."""


@dataclass
class Criterion:
    name: str
    value: float
    limit: Optional[float]                               # None: reported for information, not judged
    at_least: bool = False

    @property
    def passed(self) -> Optional[bool]:
        if self.limit is None:
            return None
        return bool(math.isfinite(self.value) and (self.value >= self.limit if self.at_least else self.value <= self.limit))

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "limit": self.limit,
                "relation": None if self.limit is None else ">=" if self.at_least else "<=", "passed": self.passed}


class Runner:
    def __init__(self, solver: str, out: Path, threads: int):
        self.solver, self.out, self.threads = solver, out, threads
        self.runs: list[dict[str, Any]] = []
        self.solver_version: Optional[str] = None

    def mesh(self, name: str, v: np.ndarray, t: np.ndarray) -> Path:
        path = self.out / "work" / f"{name}.msh"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_msh(str(path), v, t, name=name)
        return path

    def shape(self, name: str, shape: str, params: dict, frequency: float, per_wavelength: float) -> Path:
        v, t = build_surface_mesh(shape, params, edge_length_for(frequency, per_wavelength))
        return self.mesh(name, v, t)

    def solve(self, name: str, mesh: Path, frequency: float, excitation: dict, observation: Optional[dict] = None,
              method: str = "mom", formulation: str = "auto") -> Path:
        work = self.out / "work"
        job = {"mesh": {"file": str(mesh.resolve()), "scale": 1.0}, "frequency_hz": frequency,
               "formulation": {"type": formulation, "alpha": 0.5}, "method": method,
               "mlfma": {"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"},
               "solver": {"type": "auto", "restart": 100, "tol": TOL, "max_iter": 1000, "preconditioner": "auto"},
               "excitation": excitation, "outputs": {"save_currents": "none", "save_coefficients": False}}
        if observation:
            job["observation"] = observation
        config, result = work / f"{name}.json", work / f"{name}.h5"
        config.write_text(json.dumps(job, indent=1), encoding="utf-8")
        result.unlink(missing_ok=True)
        t0 = time.time()
        try:
            r = subprocess.run([self.solver, "--config", str(config), "--output", str(result), "--threads", str(self.threads)],
                               capture_output=True, text=True, timeout=1800)
        except (OSError, subprocess.SubprocessError) as exc:
            raise NotRun(f"solver could not be run: {type(exc).__name__}") from exc
        if r.returncode != 0 or not result.is_file():
            tail = (r.stderr or r.stdout).strip().splitlines()
            raise NotRun(f"solver exit code {r.returncode}: {tail[-1][:200] if tail else ''}")
        with ResultFile(result) as rf:
            status = rf.convergence_status()
            if status is not None and not status[0].all():
                raise NotRun(f"{int((~status[0]).sum())} excitation(s) did not converge")
            self.solver_version = rf.solver_version
            n = rf.meta.get("n_unknowns")
        self.runs.append({"name": name, "frequency_hz": frequency, "n_unknowns": None if n is None else int(n),
                          "method": method, "formulation": formulation, "tolerance": TOL,
                          "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 2)})
        return result


# ------------------------------------------------------------------------------------------------ cases
def _sphere_bistatic(run: Runner, ka: float, per_wavelength: float) -> tuple[np.ndarray, np.ndarray]:
    """dB error of the E and H plane cuts against Mie, and the GDM of each cut."""
    f = ka_frequency(ka)
    name = f"sphere_ka{ka:g}_l{per_wavelength:g}"
    mesh = run.shape(name, "sphere", {"radius": RADIUS}, f, per_wavelength)
    h5 = run.solve(name, mesh, f, {"mode": "bistatic", "theta_deg": 0.0, "phi_deg": 0.0, "polarizations": ["theta"]},
                   {"theta_deg": CUT, "phi_deg": [0.0, 90.0]})
    with ResultFile(h5) as rf:
        sigma = rf.sigma_m2()[0, 0]                      # (observations, rx)
        theta, phi = rf.obs_angles()
    ref = mie_pec_bistatic(RADIUS, f, theta, phi)
    errors, gdm = [], []
    for plane, rx in ((0.0, 0), (90.0, 1)):
        sel = phi == plane
        calc, exact = db(sigma[sel, rx]), db(ref["sigma_theta_theta" if rx == 0 else "sigma_phi_theta"][sel])
        errors.append(calc - exact)
        gdm.append(fsv(calc, exact, theta[sel]).gdm)
    return np.concatenate(errors), np.asarray(gdm)


def _rms(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def case_sphere_ka1(run: Runner) -> list[Criterion]:
    err, gdm = _sphere_bistatic(run, 1.0, 20)
    return [Criterion("rms_db", _rms(err), 0.3), Criterion("max_db", float(np.abs(err).max()), 0.75),
            Criterion("fsv_gdm_worst_cut", float(gdm.max()), 0.1)]


def case_sphere_ka3(run: Runner) -> list[Criterion]:
    coarse, _ = _sphere_bistatic(run, 3.0, 10)
    fine, _ = _sphere_bistatic(run, 3.0, 20)
    return [Criterion("rms_db_lambda10", _rms(coarse), 0.2), Criterion("rms_db_lambda20", _rms(fine), 0.06),
            Criterion("error_ratio_on_refinement", _rms(coarse) / max(_rms(fine), 1e-12), 2.5, at_least=True)]


def case_sphere_mono(run: Runner) -> list[Criterion]:
    f = ka_frequency(3.0)
    mesh = run.shape("sphere_mono", "sphere", {"radius": RADIUS}, f, 10)
    h5 = run.solve("sphere_mono", mesh, f, {"mode": "monostatic", "theta_deg": [0, 30, 60, 90, 120, 150, 180],
                                            "phi_deg": 0.0, "polarizations": ["theta", "phi"]})
    with ResultFile(h5) as rf:
        sigma = rf.sigma_m2()                            # (angles, tx, rx)
    exact = db(mie_pec_monostatic(RADIUS, f))
    err = np.abs(np.stack([db(sigma[:, 0, 0]), db(sigma[:, 1, 1])]) - exact)
    return [Criterion("max_db", float(err.max()), 0.5)]


def case_dense_vs_mlfma(run: Runner) -> list[Criterion]:
    f = ka_frequency(3.0)
    mesh = run.shape("sphere_fmm", "sphere", {"radius": RADIUS}, f, 10)
    exc = {"mode": "bistatic", "theta_deg": 0.0, "phi_deg": 0.0, "polarizations": ["theta"]}
    out = []
    for method in ("mom", "mlfma"):
        h5 = run.solve(f"sphere_{method}", mesh, f, exc, {"theta_deg": CUT, "phi_deg": [0.0, 90.0]}, method=method)
        with ResultFile(h5) as rf:
            out.append(np.asarray(rf.sigma_m2()[0, 0], dtype=float))
    strong = out[0] > out[0].max() * 1e-3               # cross-polarised zeros are numerical noise
    return [Criterion("max_db", float(np.abs(db(out[0][strong]) - db(out[1][strong])).max()), 0.05)]


def case_plate(run: Runner) -> list[Criterion]:
    side, f = 0.3, 3.0e9                                 # 3 wavelengths
    mesh = run.shape("plate", "plate", {"length_x": side, "length_y": side}, f, 14)
    angles = [float(x) for x in range(0, 7)]
    h5 = run.solve("plate", mesh, f, {"mode": "monostatic", "theta_deg": angles, "phi_deg": 0.0,
                                      "polarizations": ["theta", "phi"]}, formulation="EFIE")
    with ResultFile(h5) as rf:
        sigma = rf.sigma_m2()
    lam = C0 / f
    broadside = 4 * math.pi * side ** 4 / lam ** 2
    peak = np.abs(np.array([db(sigma[0, 0, 0]), db(sigma[0, 1, 1])]) - db(broadside))
    po = np.stack([po_plate_monostatic(side, side, f, angles, 0.0, p) for p in ("theta", "phi")])
    err = np.stack([db(sigma[:, 0, 0]), db(sigma[:, 1, 1])]) - db(po)
    return [Criterion("broadside_db_vs_4piA2_over_lambda2", float(peak.max()), 0.3),
            Criterion("po_rms_db_0_6deg", _rms(err), 0.3), Criterion("po_max_db_0_6deg", float(np.abs(err).max()), 0.5)]


def asymmetric_body(edge: float) -> tuple[np.ndarray, np.ndarray]:
    """A sphere pushed out differently along each axis: closed, without a plane of symmetry."""
    v, t = build_surface_mesh("sphere", {"radius": 0.5}, edge)
    u = v / np.linalg.norm(v, axis=1)[:, None]
    stretch = 1.0 + 0.5 * np.maximum(u[:, 0], 0) ** 2 + 0.3 * np.maximum(u[:, 1], 0) ** 2 + 0.2 * np.maximum(u[:, 2], 0) ** 2
    out = v * stretch[:, None]
    out[:, 1] += 0.25 * u[:, 0] * np.abs(u[:, 2])
    return out, t


def case_reciprocity(run: Runner) -> list[Criterion]:
    f = 3.0e8                                            # about one wavelength across
    mesh = run.mesh("asymmetric", *asymmetric_body(edge_length_for(f, 10)))
    theta, phi = [30.0, 75.0, 130.0], [0.0, 70.0, 200.0]
    grid = {"theta_deg": theta, "phi_deg": phi}
    h5 = run.solve("asymmetric", mesh, f, {"mode": "bistatic", "polarizations": ["theta", "phi"], **grid}, grid)
    with ResultFile(h5) as rf:
        s = np.asarray(rf.sigma_m2(), dtype=float)       # (incidences, tx, observations, rx), same direction order
    other = s.transpose(2, 3, 0, 1)                      # source and observer exchanged
    strong = s > s.max() * 1e-3
    return [Criterion("max_db_above_peak_minus_30", float(np.abs(db(s[strong]) - db(other[strong])).max()), 0.1)]


def case_optical_theorem(run: Runner) -> list[Criterion]:
    f = ka_frequency(1.0)
    mesh = run.shape("sphere_ot", "sphere", {"radius": RADIUS}, f, 20)
    theta = np.arange(0.0, 180.1, 5.0)
    phi = np.arange(0.0, 360.0, 10.0)
    h5 = run.solve("sphere_ot", mesh, f, {"mode": "bistatic", "theta_deg": 0.0, "phi_deg": 0.0, "polarizations": ["theta"]},
                   {"theta_deg": theta.tolist(), "phi_deg": phi.tolist()})
    with ResultFile(h5) as rf:
        sigma = np.asarray(rf.sigma_m2()[0, 0], dtype=float).reshape(phi.size, theta.size, 2)      # theta fastest
        far = rf.far_field()[0, 0].reshape(phi.size, theta.size, 2)
    w = np.sin(np.deg2rad(theta))
    step = math.radians(5.0)
    weights = np.full(theta.size, step)
    weights[[0, -1]] = step / 2
    scattered = float((sigma.sum(axis=-1) * (w * weights)[None, :]).sum() * (2 * math.pi / phi.size) / (4 * math.pi))
    k = 2 * math.pi * f / C0
    forward_x = -far[0, -1, 0]                           # theta_hat(180, 0) = -x, the incident field is along x
    extinction = float(-4 * math.pi * forward_x.imag / k)
    exact = mie_pec_cross_sections(RADIUS, f)["sigma_extinction"]
    return [Criterion("scattered_vs_forward_percent", 100 * abs(scattered - extinction) / extinction, 3.0),
            # information: the discretisation error of this mesh; the accuracy against Mie is judged in dB above
            Criterion("forward_vs_mie_percent", 100 * abs(extinction - exact) / exact, None)]


QUICK: list[tuple[str, str, Callable[[Runner], list[Criterion]]]] = [
    ("sphere_ka1_bistatic", "PEC küre ka = 1, λ/20, bistatik, Mie serisine karşı", case_sphere_ka1),
    ("sphere_ka3_refinement", "PEC küre ka = 3, λ/10 ve λ/20, Mie serisine karşı", case_sphere_ka3),
    ("sphere_ka3_monostatic", "PEC küre ka = 3, tek durumlu, Mie serisine karşı", case_sphere_mono),
    ("dense_vs_mlfma", "PEC küre ka = 3, yoğun MoM ile MLFMA", case_dense_vs_mlfma),
    ("plate_broadside_and_po", "3 λ kare levha: dik gelişte 4πA²/λ², 0–6° fiziksel optik", case_plate),
    ("reciprocity", "Simetrisiz kapalı cisim: kaynak ve gözlem yönleri yer değiştirince", case_reciprocity),
    ("optical_theorem", "PEC küre ka = 1: saçılan güç, ileri genlik (optik teorem) ve Mie", case_optical_theorem),
]


# ------------------------------------------------------------------------------------------------ report
def _git(*args: str) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def environment(solver: str, threads: int) -> dict[str, Any]:
    h = hashlib.sha256()
    with open(solver, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    commit = _git("rev-parse", "HEAD")
    return {"commit": commit,
            "uncommitted_changes": None if commit is None else bool(_git("status", "--porcelain", "--untracked-files=no")),
            "solver_file": Path(solver).name, "solver_sha256": h.hexdigest(), "threads": threads,
            "system": f"{platform.system()} {platform.machine()}", "cpus": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__}


def render(report: dict[str, Any]) -> str:
    env = report["environment"]
    state = {"pass": "GEÇTİ", "fail": "KALDI", "not run": "ÇALIŞMADI"}
    out = ["# Çözücü doğrulama raporu", "",
           f"Sonuç: **{state[report['result']]}** · takım: {report['suite']} · {report['created_at']}", "",
           f"- Kod: {env['commit'] or 'bilinmiyor'}" + (" (kaydedilmemiş değişikliklerle)" if env["uncommitted_changes"] else ""),
           f"- Çözücü: {env['solver_file']}, sürüm {report['solver_version'] or 'bilinmiyor'}, SHA-256 `{env['solver_sha256']}`",
           f"- Ortam: {env['system']}, {env['cpus']} işlemci, {env['threads']} iş parçacığı, Python {env['python']}",
           "- Geliştiren ve test eden aynı ekiptir; bağımsız doğrulama yapılmamıştır. Bu rapor bir sertifika değildir.", "",
           "| Durum | Ölçüt | Değer | Sınır | Sonuç |", "|---|---|---|---|---|"]
    for c in report["cases"]:
        if not c["criteria"]:
            out.append(f"| {c['title']} | – | – | – | {state[c['result']]}: {c.get('reason', '')} |")
        for x in c["criteria"]:
            limit, verdict = (("–", "bilgi") if x["limit"] is None
                              else (f"{x['relation']} {x['limit']:g}", state["pass" if x["passed"] else "fail"]))
            out.append(f"| {c['title']} | {x['name']} | {x['value']:.4g} | {limit} | {verdict} |")
    out += ["", "## Çözümler", "", "| Ad | Frekans (MHz) | Bilinmeyen | Yöntem | Süre (s) | Ağ SHA-256 |", "|---|---|---|---|---|---|"]
    out += [f"| {r['name']} | {r['frequency_hz'] / 1e6:.3f} | {r['n_unknowns']} | {r['method']} | {r['seconds']} | "
            f"`{r['mesh_sha256'][:16]}…` |" for r in report["solves"]]
    out += ["", "FSV değerleri Duffy vd. (2006) formülleriyle hesaplanır; IEEE 1597.1 metniyle henüz karşılaştırılmamıştır."]
    return "\n".join(out) + "\n"


def run_suite(solver: str, out: Path, threads: int = 2, only: Optional[list[str]] = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(solver, out, threads)
    cases = []
    for name, title, function in QUICK:
        entry: dict[str, Any] = {"name": name, "title": title, "criteria": []}
        if only and name not in only:
            entry.update(result="not run", reason="not selected")
        else:
            try:
                criteria = function(runner)
                entry["criteria"] = [c.as_dict() for c in criteria]
                entry["result"] = "fail" if any(c.passed is False for c in criteria) else "pass"
            except Exception as exc:  # noqa: BLE001 - a case that cannot be computed is "not run", the others go on
                entry.update(result="not run", reason=f"{type(exc).__name__}: {exc}"[:300])
        cases.append(entry)
        print(f"{entry['result']:8s} {name}" + "".join(f"  {c['name']}={c['value']:.4g}" for c in entry["criteria"]), flush=True)
    results = [c["result"] for c in cases]
    overall = "fail" if "fail" in results else "not run" if "not run" in results else "pass"
    report = {"suite": "quick", "result": overall, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "environment": environment(solver, threads), "solver_version": runner.solver_version,
              "cases": cases, "solves": runner.runs}
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render(report), encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", choices=["quick"], default="quick")
    ap.add_argument("--solver", default=os.environ.get("RKA_SOLVER_PATH"), help="rka_solve (default: RKA_SOLVER_PATH)")
    ap.add_argument("--out", default="validation_out")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--case", nargs="*", help="only these cases (the others are reported as not run)")
    args = ap.parse_args(argv)
    solver = args.solver and shutil.which(args.solver)
    if not solver:
        print("validation: no solver. Give --solver PATH or set RKA_SOLVER_PATH to an executable rka_solve.", file=sys.stderr)
        return 2
    report = run_suite(solver, Path(args.out), args.threads, args.case)
    print(f"{report['result']}  {Path(args.out) / 'report.md'}")
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
