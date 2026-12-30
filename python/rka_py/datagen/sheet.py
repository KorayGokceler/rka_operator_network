"""Data sheet of data set files: ``python -m rka_py.datagen.sheet FILE.h5 ... [--out DATASHEET.md]``.

Everything is read from the files. What a file does not hold is printed as "kaydedilmemiş" (not recorded), never
guessed.  The sheet is a customer document, so it is written in Turkish.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import h5py
import numpy as np

from ..geometry.families import kind_of

__all__ = ["geometry_source", "read_sheet", "render", "main"]

MISSING = "kaydedilmemiş"


def geometry_source(base_geometry: Optional[str]) -> dict[str, str]:
    """Where the shapes of a family come from and under which terms."""
    name = (base_geometry or "").lower()
    if not name:
        return {"source": MISSING, "licence": MISSING}
    if kind_of(name) in ("uav", "ship") or "standin" in name or "stand-in" in name:
        return {"source": "Bu programın parametrik modeliyle üretildi", "licence": "programın kendi koşulları"}
    return {"source": "Austin PRIME (kapalı kanal) temel geometrisinden türetildi; (c) The University of Texas at Austin, "
                      "Computational Electromagnetics Group, https://github.com/UTAustinCEMGroup/AustinCEMBenchmarks",
            "licence": "CC BY-SA 4.0 (atıf ve aynı koşullarla paylaşım)"}


def _text(x: Any) -> str:
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)


def read_sheet(path: str | Path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        a = f.attrs
        if _text(a.get("format", "")) != "rka-surrogate":
            raise ValueError(f"{Path(path).name}: not an rka-surrogate data file")
        profile = json.loads(_text(a["profile_json"])) if "profile_json" in a else {}
        ok, splits, failed, residuals, unknowns, params, solvers = 0, Counter(), [], [], [], [], Counter()
        for did, g in f.get("designs", {}).items():
            status = _text(g.attrs.get("status", "ok"))
            if status != "ok":
                failed.append({"id": did, "reason": _text(g.attrs.get("reason", ""))[:200] or status})
                continue
            ok += 1
            splits[_text(g.attrs.get("split", "train"))] += 1
            if "max_rel_residual" in g.attrs:
                r = np.asarray(g.attrs["max_rel_residual"], dtype=float)
                residuals += [float(x) for x in r[np.isfinite(r)]]
            if "n_unknowns" in g.attrs:
                unknowns.append(int(g.attrs["n_unknowns"]))
            if "params" in g.attrs:
                params.append(np.asarray(g.attrs["params"], dtype=float))
            solvers[_text(g.attrs.get("solver_version", "")) or MISSING] += 1
        names = [_text(x) for x in np.asarray(a["param_names"])] if "param_names" in a else []
        lo, hi = (np.asarray(a[k], dtype=float) if k in a else None for k in ("param_lo", "param_hi"))
        used = np.stack(params) if params and all(p.size == len(names) for p in params) else None
        base = _text(a.get("base_geometry", "")) or profile.get("base_geometry")
        return {
            "file": Path(path).name, "family": _text(a.get("family", "")), "base_geometry": base,
            "geometry": geometry_source(base), "created_at": _text(a.get("created_at", "")) or MISSING,
            "generator_version": _text(a.get("generator_version", "")) or MISSING,
            "frequencies_hz": [float(x) for x in np.atleast_1d(a["frequencies_hz"])],
            "theta_deg": [float(x) for x in np.unique(a["theta_deg"])], "phi_deg": [float(x) for x in np.unique(a["phi_deg"])],
            "polarizations": [_text(x) for x in np.asarray(a["polarizations"])],
            "solver": {k: profile.get(k) for k in ("method", "formulation", "solver", "mlfma", "mesh_edge_m") if k in profile},
            "solver_versions": dict(solvers),
            "designs": {"ok": ok, "failed": failed, "splits": dict(splits)},
            "n_unknowns": [min(unknowns), max(unknowns)] if unknowns else None,
            "residual": {"median": float(np.median(residuals)), "max": float(np.max(residuals))} if residuals else None,
            "parameters": [{"name": n, "lo": None if lo is None else float(lo[i]), "hi": None if hi is None else float(hi[i]),
                            "used": None if used is None else [float(used[:, i].min()), float(used[:, i].max())]}
                           for i, n in enumerate(names)],
        }


def _num(x: Optional[float], digits: int = 4) -> str:
    return MISSING if x is None else f"{x:.{digits}g}"


def render(sheets: Sequence[dict[str, Any]]) -> str:
    out = ["# Veri sayfası", "",
           "RCS etiketleri tam dalga çözücüyle (MoM / MLFMA) hesaplanmıştır; yüzey mükemmel iletkendir (PEC), ortam serbest "
           "uzaydır. Çözücünün ayrıklaştırma (ağ yakınsaması) hatası bu dosyalarda ölçülmemiştir."]
    for s in sheets:
        d = s["designs"]
        f = s["frequencies_hz"]
        solver = ", ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in s["solver"].items()) or MISSING
        out += ["", f"## {s['file']}", "",
                f"- Aile: {s['family']} (temel geometri: {s['base_geometry'] or MISSING})",
                f"- Geometri kaynağı: {s['geometry']['source']}",
                f"- Geometri lisansı: {s['geometry']['licence']}",
                f"- Üretim: {s['created_at']}, {s['generator_version']}",
                f"- Çözücü sürümü (tasarım sayısı): " + ", ".join(f"{k} ({n})" for k, n in s["solver_versions"].items()),
                f"- Çözücü ayarları: {solver}",
                f"- Frekanslar (GHz): {', '.join(f'{x / 1e9:g}' for x in f)}",
                f"- Açılar: θ {_num(s['theta_deg'][0])} … {_num(s['theta_deg'][-1])}°, φ {_num(s['phi_deg'][0])} … "
                f"{_num(s['phi_deg'][-1])}° ({len(s['phi_deg'])} açı); polarizasyon: {', '.join(s['polarizations'])}",
                f"- Tasarım: {d['ok']} çözüldü, {len(d['failed'])} başarısız; bölümler: "
                + (", ".join(f"{k} {n}" for k, n in sorted(d["splits"].items())) or "yok"),
                f"- Bilinmeyen sayısı: " + (MISSING if not s["n_unknowns"] else f"{s['n_unknowns'][0]} … {s['n_unknowns'][1]}"),
                f"- Bağıl artık (tasarım başına en büyük): " + (MISSING if not s["residual"] else
                                                                f"ortanca {s['residual']['median']:.2e}, en büyük {s['residual']['max']:.2e}")]
        if s["parameters"]:
            out += ["", "| Parametre | Örnekleme alt | Örnekleme üst | Verideki en küçük | Verideki en büyük |", "|---|---|---|---|---|"]
            out += [f"| {p['name']} | {_num(p['lo'])} | {_num(p['hi'])} | "
                    f"{_num(p['used'][0] if p['used'] else None)} | {_num(p['used'][1] if p['used'] else None)} |" for p in s["parameters"]]
        if d["failed"]:
            out += ["", "Başarısız tasarımlar:", ""] + [f"- {x['id']}: {x['reason']}" for x in d["failed"][:50]]
    return "\n".join(out) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Write the data sheet of data set files.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="DATASHEET.md")
    args = ap.parse_args(argv)
    Path(args.out).write_text(render([read_sheet(f) for f in args.files]), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
