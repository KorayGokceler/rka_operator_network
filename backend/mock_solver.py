#!/usr/bin/env python3
"""Mock `rka_solve`: implements docs/contracts/solver_cli.md without a real EM solve.

    mock_solver.py --config job.json --output result.h5 [--threads N]

* stdout: JSON Lines events (flushed after each line); logs go to stderr.
* Result file: contract-compliant HDF5 written with ``rka_py.io.write_result``.
* Physics (plausible, not exact): if the mesh is a sphere the Mie series is used
  (monostatic: angle-independent; bistatic: Mie pattern), otherwise a physical-optics (PO)
  far field with a simple lit/shadow test. Surface currents are PO currents
  ``J = 2 n x H_inc`` on lit triangles and 0 on shadowed ones.
* Environment: ``RKA_MOCK_SPEED`` (float, default 1; larger = faster, 0 = no delays),
  ``RKA_MOCK_FAIL`` (``mesh`` | ``solve``) to simulate failures.
* SIGTERM/SIGINT: emits an error event, removes partial output and exits with code 143.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

import numpy as np  # noqa: E402

from rka_py.io import incidence_grid, expand_angles, write_result  # noqa: E402

VERSION = "0.1.0"
C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
ETA0 = MU0 * C0

_T0 = time.monotonic()
_SPEED = 1.0
_OUTPUT: Optional[Path] = None


class Terminated(Exception):
    """Raised from the signal handler to unwind quickly."""


def emit(event: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def log(msg: str) -> None:
    print(f"[mock_solver] {msg}", file=sys.stderr, flush=True)


def delay(seconds: float) -> None:
    if _SPEED > 0 and seconds > 0:
        time.sleep(seconds / _SPEED)


def peak_memory() -> int:
    """Peak resident memory in bytes; 0 when unknown (Windows without psutil)."""
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
    except ImportError:                              # Windows
        pass
    try:
        import psutil  # type: ignore[import-untyped]
        return int(getattr(psutil.Process().memory_info(), "peak_wset", 0))
    except ImportError:
        return 0


def _on_signal(signum: int, frame: Any) -> None:  # noqa: ARG001
    raise Terminated()


# ---------------------------------------------------------------------------- geometry helpers
def edge_topology(tri: np.ndarray, n_vertices: int) -> dict[str, Any]:
    """Unique edges, boundary/non-manifold counts and the triangle pair of interior edges."""
    nt = tri.shape[0]
    he = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1).reshape(-1, 2).astype(np.int64)
    key = np.sort(he, axis=1)
    code = key[:, 0] * np.int64(n_vertices) + key[:, 1]
    uniq, inv, counts = np.unique(code, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    interior = np.where(counts == 2)[0]
    starts = np.concatenate([[0], np.cumsum(counts)])[:-1]
    h0 = order[starts[interior]]
    h1 = order[starts[interior] + 1]
    ev = np.stack([uniq // n_vertices, uniq % n_vertices], axis=1)[interior]
    return {
        "n_edges": int(uniq.size),
        "n_boundary": int(np.sum(counts == 1)),
        "n_nonmanifold": int(np.sum(counts > 2)),
        "closed": bool(np.all(counts == 2)),
        "interior_edges": ev,
        "tri_pairs": np.stack([h0 // 3, h1 // 3], axis=1),
        "all_edge_lengths_idx": (uniq // n_vertices, uniq % n_vertices),
        "nt": nt,
    }


class PoGeometry:
    """Precomputed per-triangle quantities for the PO model."""

    def __init__(self, v: np.ndarray, t: np.ndarray, closed: bool):
        p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        cr = np.cross(p1 - p0, p2 - p0)
        area2 = np.linalg.norm(cr, axis=1)
        self.area = 0.5 * area2
        self.normal = cr / np.maximum(area2, 1e-300)[:, None]
        self.closed = closed
        if closed:
            # signed volume: positive means counter-clockwise (outward) orientation
            vol = np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0
            if vol < 0:
                self.normal = -self.normal
        self.centroid = (p0 + p1 + p2) / 3.0
        mids = np.stack([(p0 + p1) / 2, (p1 + p2) / 2, (p2 + p0) / 2], axis=1)  # (Nt,3,3)
        self.mid_pts = mids.reshape(-1, 3)

    def lit_normals(self, ri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Effective normals facing the source and lit mask for incidence from direction ri."""
        d = self.normal @ ri
        if self.closed:
            return self.normal, d > 1e-9
        sign = np.where(d < 0, -1.0, 1.0)
        return self.normal * sign[:, None], np.abs(d) > 1e-9


def rhat(th: float, ph: float) -> np.ndarray:
    th, ph = np.radians(th), np.radians(ph)
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def thhat(th: float, ph: float) -> np.ndarray:
    th, ph = np.radians(th), np.radians(ph)
    return np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])


def phhat(th: float, ph: float) -> np.ndarray:
    ph = np.radians(ph)
    return np.array([-np.sin(ph), np.cos(ph), 0.0])


def rhat_arr(th: np.ndarray, ph: np.ndarray) -> np.ndarray:
    th, ph = np.radians(th), np.radians(ph)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)


def thhat_arr(th: np.ndarray, ph: np.ndarray) -> np.ndarray:
    th, ph = np.radians(th), np.radians(ph)
    return np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], axis=-1)


def phhat_arr(th: np.ndarray, ph: np.ndarray) -> np.ndarray:
    ph = np.radians(ph)
    return np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], axis=-1)


def po_current(geo: PoGeometry, k: float, th_i: float, ph_i: float, pol: str) -> np.ndarray:
    """Complex PO surface current (Nt,3) at triangle centroids; zero on shadowed triangles."""
    ri = rhat(th_i, ph_i)
    e = thhat(th_i, ph_i) if pol == "theta" else phhat(th_i, ph_i)
    h0 = np.cross(-ri, e) / ETA0
    n_eff, lit = geo.lit_normals(ri)
    j0 = 2.0 * np.cross(n_eff, h0[None, :])
    j0[~lit] = 0.0
    phase = np.exp(1j * k * (geo.centroid @ ri))
    return j0 * phase[:, None]


def po_far_field(geo: PoGeometry, k: float, th_i: float, ph_i: float, pol: str,
                 obs_th: np.ndarray, obs_ph: np.ndarray) -> np.ndarray:
    """PO far field components (No, 2) = (F_theta, F_phi) in V (E0 = 1 V/m)."""
    ri = rhat(th_i, ph_i)
    e = thhat(th_i, ph_i) if pol == "theta" else phhat(th_i, ph_i)
    h0 = np.cross(-ri, e) / ETA0
    n_eff, lit = geo.lit_normals(ri)
    j0 = 2.0 * np.cross(n_eff, h0[None, :])
    j0[~lit] = 0.0
    w = geo.area / 3.0 * lit  # weight per midpoint
    ro = rhat_arr(obs_th, obs_ph)  # (No,3)
    nt = geo.area.size
    no = ro.shape[0]
    s = np.zeros((no, 3), dtype=np.complex128)
    chunk = max(1, int(3e6 // max(3 * nt, 1)))
    for a in range(0, no, chunk):
        d = ro[a:a + chunk] + ri[None, :]  # (c,3)
        ph = np.exp(1j * k * (geo.mid_pts @ d.T))  # (3Nt, c)
        ph = ph.reshape(nt, 3, -1).sum(axis=1)  # (Nt, c)
        s[a:a + chunk] = ((j0 * w[:, None]).T @ ph).T
    s_perp = s - ro * np.sum(s * ro, axis=1, keepdims=True)
    f = -(1j * k * ETA0 / (4.0 * np.pi)) * s_perp
    f_th = np.sum(f * thhat_arr(obs_th, obs_ph), axis=1)
    f_ph = np.sum(f * phhat_arr(obs_th, obs_ph), axis=1)
    return np.stack([f_th, f_ph], axis=1)


# ---------------------------------------------------------------------------- Mie helpers
def detect_sphere(v: np.ndarray, closed: bool) -> Optional[float]:
    """Return the radius if all vertices lie (within 2 %) on a sphere around the bbox centre."""
    if not closed or v.shape[0] < 20:
        return None
    centre = 0.5 * (v.min(axis=0) + v.max(axis=0))
    r = np.linalg.norm(v - centre, axis=1)
    mean = float(r.mean())
    if mean <= 0 or float(r.std()) / mean > 0.02:
        return None
    return mean


def sphere_far_field(a: float, f: float, th_i: float, ph_i: float, pol: str,
                     obs_th: np.ndarray, obs_ph: np.ndarray) -> np.ndarray:
    """Exact Mie far field (No, 2) = (F_theta, F_phi) for any incidence direction."""
    from rka_py.analytic import mie_pec_rcs
    r = mie_pec_rcs(a, f, th_i, ph_i, pol, obs_th, obs_ph)
    return np.stack([np.asarray(r["F_theta"], dtype=complex).ravel(),
                     np.asarray(r["F_phi"], dtype=complex).ravel()], axis=1)


# ---------------------------------------------------------------------------- main solve
def residual_history(rng: np.random.Generator, n_it: int, tol: float) -> np.ndarray:
    """Geometrically decaying residuals ending below tol."""
    if n_it <= 1:
        return np.array([tol * 0.1])
    target = tol * rng.uniform(0.3, 0.9)
    q = target ** (1.0 / n_it)
    noise = np.exp(rng.normal(0.0, 0.12, n_it))
    noise[-1] = 1.0
    r = q ** np.arange(1, n_it + 1) * noise
    r = np.minimum.accumulate(r)  # keep monotone
    r[-1] = target
    return r


def run(cfg: dict[str, Any], output: Path, threads: int) -> int:
    global _OUTPUT
    _OUTPUT = output
    fail_mode = os.environ.get("RKA_MOCK_FAIL", "")
    emit({"event": "start", "version": VERSION, "threads": threads})

    mesh_cfg = cfg.get("mesh") or {}
    mesh_file = mesh_cfg.get("file")
    scale = float(mesh_cfg.get("scale", 1.0))
    if not mesh_file or not Path(mesh_file).is_file() or fail_mode == "mesh":
        emit({"event": "error", "message": f"Ağ dosyası okunamadı: {mesh_file}"})
        return 2
    from rka_py.geometry import load_mesh
    try:
        v, t = load_mesh(mesh_file, scale)
    except Exception as exc:  # noqa: BLE001
        emit({"event": "error", "message": f"Ağ dosyası okunamadı: {exc}"})
        return 2
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int32)
    nt = t.shape[0]
    f_hz = float(cfg.get("frequency_hz", 3e8))
    lam = C0 / f_hz
    k = 2 * np.pi / lam

    topo = edge_topology(t, v.shape[0])
    closed = topo["closed"]
    n_unknowns = int(topo["interior_edges"].shape[0])
    ea, eb = topo["all_edge_lengths_idx"]
    max_edge = float(np.linalg.norm(v[ea] - v[eb], axis=1).max())
    delay(0.1)
    emit({"event": "mesh", "n_vertices": int(v.shape[0]), "n_triangles": int(nt), "n_unknowns": n_unknowns,
          "closed": closed, "max_edge_wavelengths": max_edge / lam,
          "bbox_min": v.min(axis=0).tolist(), "bbox_max": v.max(axis=0).tolist()})

    # --- resolve method / formulation
    meth = cfg.get("method", "auto")
    if meth == "auto":
        meth = "mom" if n_unknowns <= 15000 else "mlfma"
    form_cfg = cfg.get("formulation") or {}
    form = form_cfg.get("type", "auto")
    alpha = float(form_cfg.get("alpha", 0.5))
    if form == "auto":
        form = "CFIE" if closed else "EFIE"
    if form in ("MFIE", "CFIE") and not closed:
        emit({"event": "error", "message": f"{form} yalnızca kapalı yüzeylerde kullanılabilir"})
        return 3
    levels = 0 if meth == "mom" else max(2, int(np.ceil(np.log2(max(max_edge * 4 / lam, 1.0) * n_unknowns ** (1 / 3) / 4 + 1))) + 2)
    mem = int(n_unknowns ** 2 * 16) if meth == "mom" else int(n_unknowns * 8000)
    emit({"event": "setup", "method": meth, "formulation": form, "levels": levels, "memory_bytes": mem})

    # --- excitation set
    exc = cfg.get("excitation") or {}
    mode = exc.get("mode", "monostatic")
    pols = list(exc.get("polarizations", ["theta", "phi"]))
    th_i, ph_i = incidence_grid(exc.get("theta_deg", {"start": 0, "stop": 180, "step": 1}), exc.get("phi_deg", 0))
    na, npol = th_i.size, len(pols)
    n_exc = na * npol
    obs_th = obs_ph = None
    if mode == "bistatic":
        obs = cfg.get("observation") or {}
        obs_th, obs_ph = incidence_grid(obs.get("theta_deg", {"start": 0, "stop": 180, "step": 1}), obs.get("phi_deg", 0))
    sol = cfg.get("solver") or {}
    tol = float(sol.get("tol", 1e-3))
    max_iter = int(sol.get("max_iter", 1000))
    direct = sol.get("type") == "direct"
    out_cfg = cfg.get("outputs") or {}
    save_cur = out_cfg.get("save_currents", "first")
    save_coef = bool(out_cfg.get("save_coefficients", False))

    geo = PoGeometry(v, t, closed)
    radius = detect_sphere(v, closed)
    if radius is not None:
        log(f"sphere detected, radius={radius:.4f} m -> Mie")

    # --- fill / precondition
    emit({"event": "stage", "stage": "fill", "message": "Matris/ağ yapıları hazırlanıyor"})
    for i in range(1, 6):
        delay(0.04 * (1 + n_unknowns / 20000))
        emit({"event": "progress", "stage": "fill", "fraction": i / 5})
    emit({"event": "stage", "stage": "precondition", "message": "Ön koşullayıcı kuruluyor"})
    delay(0.05)
    emit({"event": "progress", "stage": "precondition", "fraction": 1.0})

    # --- solve loop
    emit({"event": "stage", "stage": "solve", "message": f"{n_exc} uyarım çözülüyor"})
    t_solve = time.monotonic()
    it_delay = 0.004 * (1 + n_unknowns / 10000)
    last_it_emit = 0.0
    residuals: list[np.ndarray] = []
    shape = (na, npol, 2) if mode == "monostatic" else (na, npol, obs_th.size, 2)
    sigma = np.zeros(shape)
    ffield = np.zeros(shape, dtype=np.complex128)
    currents: dict[int, np.ndarray] = {}
    base_it = 8 + int(3 * np.log2(1 + n_unknowns / 500))
    for ia in range(na):
        for ip, pol in enumerate(pols):
            e = ia * npol + ip
            if fail_mode == "solve" and e >= 2:
                emit({"event": "error", "message": "Çözücü yakınsamadı (sahte hata)"})
                return 1
            rng = np.random.default_rng(1000 + e)
            t_e = time.monotonic()
            n_it = 1 if direct else int(min(max_iter, base_it + rng.integers(0, 8)))
            hist = residual_history(rng, n_it, tol) if not direct else np.array([1e-13])
            for i, r in enumerate(hist, start=1):
                delay(it_delay)
                now = time.monotonic()
                if now - last_it_emit >= 0.1 or (e == 0 and i == 1):
                    last_it_emit = now
                    emit({"event": "iteration", "excitation": e, "n_excitations": n_exc,
                          "iteration": i, "residual": float(r)})
            residuals.append(hist)
            # physics: far field (No, 2) for this excitation
            if mode == "monostatic":
                o_th, o_ph = th_i[ia:ia + 1], ph_i[ia:ia + 1]
            else:
                o_th, o_ph = obs_th, obs_ph
            if radius is not None:
                f2 = sphere_far_field(radius, f_hz, th_i[ia], ph_i[ia], pol, o_th, o_ph)
            else:
                f2 = po_far_field(geo, k, th_i[ia], ph_i[ia], pol, o_th, o_ph)
            if mode == "monostatic":
                f2 = f2[0]
            ffield[ia, ip] = f2
            sigma[ia, ip] = 4 * np.pi * np.abs(f2) ** 2
            if save_cur == "all" or (save_cur == "first" and e == 0):
                currents[e] = po_current(geo, k, th_i[ia], ph_i[ia], pol)
            emit({"event": "excitation_done", "excitation": e, "n_excitations": n_exc,
                  "iterations": int(hist.size), "residual": float(hist[-1]),
                  "seconds": time.monotonic() - t_e})
    solve_seconds = time.monotonic() - t_solve

    emit({"event": "stage", "stage": "farfield", "message": "Uzak alan ve RCS hesaplanıyor"})
    delay(0.05)
    emit({"event": "progress", "stage": "farfield", "fraction": 1.0})

    coefs = None
    if save_coef and currents:
        coefs = {e: rwg_coefficients(v, t, topo, j) for e, j in currents.items()}

    emit({"event": "stage", "stage": "write", "message": "Sonuçlar yazılıyor"})
    delay(0.05)
    total = time.monotonic() - _T0
    peak = peak_memory()
    tmp = output.with_name(output.name + ".tmp")
    write_result(
        tmp, vertices=v, triangles=t, theta_deg=th_i, phi_deg=ph_i, polarizations=pols, sigma_m2=sigma,
        far_field=ffield, frequency_hz=f_hz, mode=mode, obs_theta_deg=obs_th, obs_phi_deg=obs_ph,
        method=meth, formulation=form, alpha=alpha, n_unknowns=n_unknowns, solve_seconds=solve_seconds,
        total_seconds=total, peak_memory_bytes=peak, config=cfg, residuals=residuals,
        currents=currents or None, coefficients=coefs, solver_version=VERSION + "-mock")
    os.replace(tmp, output)
    emit({"event": "done", "output": str(output.resolve()), "seconds": time.monotonic() - _T0,
          "peak_memory_bytes": peak})
    return 0


def rwg_coefficients(v: np.ndarray, t: np.ndarray, topo: dict[str, Any], j: np.ndarray) -> np.ndarray:
    """Mock RWG coefficients: l_n * (mean J of the two triangles . in-plane edge-normal)."""
    ev = topo["interior_edges"]
    tp = topo["tri_pairs"]
    d = v[ev[:, 1]] - v[ev[:, 0]]
    length = np.linalg.norm(d, axis=1)
    tang = d / np.maximum(length, 1e-300)[:, None]
    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
    nav = nrm[tp[:, 0]] + nrm[tp[:, 1]]
    nav /= np.maximum(np.linalg.norm(nav, axis=1), 1e-300)[:, None]
    perp = np.cross(nav, tang)
    jm = 0.5 * (j[tp[:, 0]] + j[tp[:, 1]])
    return length * np.einsum("ij,ij->i", jm, perp)


def main(argv: Optional[list[str]] = None) -> int:
    global _SPEED
    ap = argparse.ArgumentParser(description="Mock rka_solve (docs/contracts/solver_cli.md)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        _SPEED = float(os.environ.get("RKA_MOCK_SPEED", "1"))
    except ValueError:
        _SPEED = 1.0
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    output = Path(args.output).resolve()
    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        emit({"event": "error", "message": f"job.json okunamadı: {exc}"})
        return 2
    try:
        return run(cfg, output, args.threads)
    except Terminated:
        for p in (output, output.with_name(output.name + ".tmp")):
            try:
                p.unlink()
            except OSError:
                pass
        emit({"event": "error", "message": "SIGTERM ile durduruldu"})
        return 143
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc(file=sys.stderr)
        emit({"event": "error", "message": f"Beklenmeyen hata: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
