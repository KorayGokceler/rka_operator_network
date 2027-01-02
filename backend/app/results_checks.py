"""What a reader of a result has to know before using its numbers: warnings derived from the result file.

A job whose solver ended normally is "completed" even if some excitations did not reach the tolerance, the mesh is
coarse for the frequency, the surface is open or the numbers are made up by the mock solver. ``result_warnings``
states these as ``{"code": ..., values}``; the job keeps them (``job["warnings"]``), the pages and the exports show them.

Codes: ``not_converged`` | ``sensitive`` | ``mesh_coarse`` | ``open_mesh`` | ``mock_solver`` | ``check_failed``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from rka_py.geometry.estimate import MOM_MAX_UNKNOWNS
from rka_py.io import ResultFile

log = logging.getLogger("rka.results")

MESH_LIMIT_WAVELENGTHS = 1.0 / 8.0   # longest edge / wavelength above this: coarse (same limit as rka_py estimate)
LISTED = 100                         # excitations named one by one in a warning; ``indices`` has all of them


def boundary_edges(triangles: np.ndarray) -> int:
    """Number of edges that belong to one triangle only (0: the surface is closed)."""
    t = np.asarray(triangles, dtype=np.int64)
    if not t.size:
        return 0
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, count = np.unique(e[:, 0] * (int(e.max()) + 1) + e[:, 1], return_counts=True)
    return int((count == 1).sum())


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _advice(rf: ResultFile) -> str:
    """What to change so that the excitations converge, the surest step first: ``mesh`` (the direct solver itself missed
    the tolerance) | ``direct`` (small enough for LU) | ``auto_precond`` (a preconditioner chosen by hand) | ``max_iter``."""
    config, meta = rf.config, rf.meta
    solver = config.get("solver") or {}
    n = int(meta.get("n_unknowns") or 0)
    if config and meta.get("method") == "mom" and solver.get("type", "auto") in ("auto", "direct"):
        return "mesh"                     # dense: "auto" is the direct solver
    if 0 < n <= MOM_MAX_UNKNOWNS:
        return "direct"
    return "auto_precond" if solver.get("preconditioner", "auto") != "auto" else "max_iter"


def file_warnings(rf: ResultFile) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if rf.solver_version.endswith("-mock"):
        out.append({"code": "mock_solver"})
    status = rf.convergence_status()
    if status is not None:
        ok, last = status
        bad = np.flatnonzero(~ok)
        if bad.size:
            worst = last[bad][np.isfinite(last[bad])]
            out.append({
                "code": "not_converged", "count": int(bad.size), "total": int(ok.size), "tolerance": rf.tolerance,
                "worst_residual": _finite(worst.max()) if worst.size else None,
                "advice": _advice(rf), "indices": [int(i) for i in bad],
                "excitations": [dict({k: v for k, v in rf.excitation_info(int(e)).items() if k != "angle_index"},
                                     residual=_finite(last[e])) for e in bad[:LISTED]],
            })
    if rf.meta.get("method") == "mlfma" and rf.fallback_from() is not None:
        out.append({"code": "sensitive"})    # converged or not: the error of the MLFMA product is amplified
    v, t = rf.mesh()
    if t.size:
        edge = max(float(np.linalg.norm(v[t[:, i]] - v[t[:, (i + 1) % 3]], axis=1).max()) for i in range(3))
        ratio = edge / (299792458.0 / rf.frequency_hz)
        if ratio > MESH_LIMIT_WAVELENGTHS * (1.0 + 1e-9):
            out.append({"code": "mesh_coarse", "max_edge_wavelengths": ratio, "limit": MESH_LIMIT_WAVELENGTHS})
        n_open = boundary_edges(t)
        if n_open:
            out.append({"code": "open_mesh", "boundary_edges": n_open})
    return out


def result_warnings(path: str | Path) -> list[dict[str, Any]]:
    """``file_warnings`` of a result file. A file that cannot be checked says so: no warnings would claim more
    than is known."""
    try:
        with ResultFile(path) as rf:
            return file_warnings(rf)
    except (OSError, KeyError, ValueError, IndexError) as exc:
        log.warning("sonuç dosyası denetlenemedi: %s", exc)
        return [{"code": "check_failed"}]


_ADVICE = {
    "mesh": ("Ağı denetleyin: çakışan ya da çok ince üçgenler olabilir.",
             "Check the mesh: it may have overlapping or very thin triangles."),
    "direct": ("Çözücü tipini Doğrudan (LU), yöntemi Otomatik yapıp yeniden çözün.",
               "Set the solver type to Direct (LU) and the method to Auto, then solve again."),
    "auto_precond": ("Ön koşullayıcıyı Otomatik yapıp yeniden çözün.",
                     "Set the preconditioner to Auto and solve again."),
    "max_iter": ("En fazla iterasyon sayısını artırıp yeniden çözün; yetmezse ağı gözden geçirin.",
                 "Raise the maximum number of iterations and solve again; if that is not enough, review the mesh."),
}


def texts(w: dict[str, Any], lang: str) -> str:
    """One sentence for exported files ("tr" | "en"); the pages word the codes themselves."""
    tr = lang == "tr"
    code = w.get("code")
    if code == "not_converged":
        r = w.get("worst_residual")
        r_s = "-" if r is None else f"{r:.2e}"
        todo = _ADVICE.get(str(w.get("advice")), _ADVICE["max_iter"])[0 if tr else 1]
        return (f"{w['count']} / {w['total']} uyarım yakınsamadı (en büyük rezidü {r_s}, tolerans {w['tolerance']:g}). "
                f"Bu açılardaki sonuçlar güvenilir değildir. {todo}" if tr else
                f"{w['count']} of {w['total']} excitations did not converge (largest residual {r_s}, tolerance "
                f"{w['tolerance']:g}). The results at these angles are not reliable. {todo}")
    if code == "mesh_coarse":
        n = 1.0 / float(w["max_edge_wavelengths"])
        return (f"Ağ bu frekans için kaba: en uzun kenar λ/{n:.1f} (λ/8 veya daha ince olmalı)." if tr else
                f"The mesh is coarse for this frequency: longest edge λ/{n:.1f} (λ/8 or finer is needed).")
    if code == "open_mesh":
        return (f"Yüzey kapalı değil ({w['boundary_edges']} sınır kenarı): ince iletken levha olarak çözüldü." if tr else
                f"The surface is not closed ({w['boundary_edges']} boundary edges): solved as a thin conducting sheet.")
    if code == "sensitive":
        return ("Çözüm hassas (örneğin birbirine çok yakın açık yüzeyler): MLFMA hatası RCS'te 1 dB'yi aşabilir. Yöntemi "
                "Otomatik yapın ya da MLFMA hassasiyetini 5 basamak, en küçük kutu boyunu 0,4 λ yapıp sonuçları karşılaştırın." if tr else
                "The solution is sensitive (for example open surfaces very close to each other): the MLFMA error can exceed "
                "1 dB in the RCS. Set the method to Auto, or set the MLFMA accuracy to 5 digits and the smallest box to 0.4 λ and compare the results.")
    if code == "mock_solver":
        return ("Bu sonuç deneme çözücüsüyle üretildi: sayılar gerçek değildir." if tr else
                "This result was made by the stand-in solver: the numbers are not real.")
    return "Sonuç dosyası denetlenemedi." if tr else "The result file could not be checked."
