"""Finds rka_solve and lets it solve a very small problem (sphere, 120 unknowns, well below a second)."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Optional

from .host import Host

SIGILL = 4


def find(h: Host, repo: Optional[Path]) -> Optional[Path]:
    if h.env.get("RKA_SOLVER_PATH"):
        p = Path(h.env["RKA_SOLVER_PATH"]).expanduser()
        return p if p.is_file() else None
    if repo is not None:
        for pattern in ("build/*/apps/rka_solve/rka_solve", "build/apps/rka_solve/rka_solve"):
            for p in sorted(repo.glob(pattern)):
                if p.is_file():
                    return p
    found = h.which("rka_solve")
    return Path(found) if found else None


def sphere_obj(radius: float) -> str:
    """Icosahedron, every triangle split in four, on a sphere: 80 triangles, outward normals."""
    g = (1 + math.sqrt(5)) / 2
    v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
         (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    pts = [tuple(float(x) for x in p) for p in v]
    mid: dict[tuple[int, int], int] = {}

    def middle(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in mid:
            mid[key] = len(pts)
            pts.append(tuple((x + y) / 2 for x, y in zip(pts[a], pts[b])))
        return mid[key]
    tri = []
    for a, b, c in f:
        ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
        tri += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    rows = []
    for p in pts:
        n = radius / math.sqrt(sum(x * x for x in p))
        rows.append("v " + " ".join(f"{x * n:.9f}" for x in p))
    return "\n".join(rows + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in tri]) + "\n"


def check(h: Host, path: Path) -> dict[str, Any]:
    """{"ok", "version", "error"}: starts the solver and solves the small sphere."""
    r = h.run([str(path), "--version"], timeout=20)
    out: dict[str, Any] = {"ok": False, "path": str(path), "version": None, "error": None}
    if r.code in (-SIGILL, 128 + SIGILL):
        out["error"] = "illegal_instruction"
        return out
    if not r.ok:
        out["error"] = (r.err or r.out).strip()[:300] or f"kod {r.code}"
        return out
    out["version"] = r.out.strip().split(" ")[-1]
    with tempfile.TemporaryDirectory(prefix="rka_doctor_") as tmp:
        d = Path(tmp)
        (d / "sphere.obj").write_text(sphere_obj(0.1), encoding="utf-8")
        job = {"mesh": {"file": str(d / "sphere.obj")}, "frequency_hz": 3.0e8,
               "excitation": {"mode": "monostatic", "theta_deg": [0, 90], "phi_deg": 0, "polarizations": ["theta"]}}
        (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
        r = h.run([str(path), "--config", str(d / "job.json"), "--output", str(d / "result.h5"), "--threads", "1"],
                  timeout=60)
        if r.code in (-SIGILL, 128 + SIGILL):
            out["error"] = "illegal_instruction"
        elif not r.ok or not (d / "result.h5").is_file():
            out["error"] = (r.err or r.out).strip()[-300:] or f"kod {r.code}"
        else:
            out["ok"] = True
    return out
