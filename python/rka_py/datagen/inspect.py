"""Inspect shard files: counts, failures, label coverage, timing statistics, topology consistency.

    python -m rka_py.datagen.inspect shards/*.h5 [--manifest manifest.json] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from .shard import RWG_KEYS

__all__ = ["inspect_shards", "main"]


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def _topo_digest(f: h5py.File) -> str | None:
    if "topology" not in f:
        return None
    h = hashlib.sha1(usedforsecurity=False)
    g = f["topology"]
    h.update(g["triangles"][()].tobytes())
    if "rwg" in g:
        for k in RWG_KEYS:
            h.update(g["rwg"][k][()].tobytes())
    return h.hexdigest()[:12]


def _stats(a: np.ndarray) -> dict[str, float] | None:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max()), "sum": float(a.sum())}


def inspect_shards(paths: Iterable[str | Path], manifest: str | Path | None = None) -> dict[str, Any]:
    paths = sorted(Path(p) for p in paths)
    rep: dict[str, Any] = {"shards": [], "n_files": len(paths)}
    status: Counter = Counter()
    splits: Counter = Counter()
    failures: list[dict[str, str]] = []
    seen: Counter = Counter()
    digests: dict[str, list[str]] = {}
    own_topo = 0
    unknowns: list[float] = []
    setup, texc, wall, iters, resid, cover, peak = [], [], [], [], [], [], []
    size = 0
    nf = n_exc = 0
    ok_ids, failed_ids = set(), set()
    for p in paths:
        try:
            f = h5py.File(p, "r")
        except OSError as e:   # a running task holds the shard open for writing (HDF5 file lock): skip it for now
            rep["shards"].append({"file": p.name, "busy": True, "reason": str(e).split("(")[0].strip(),
                                  "bytes": p.stat().st_size})
            continue
        with f:
            size += p.stat().st_size
            d = _topo_digest(f)
            digests.setdefault(d or "none", []).append(p.name)
            nf = len(f.attrs["frequencies_hz"])
            n_exc = len(f.attrs["phi_deg"]) * len(f.attrs["polarizations"])
            row = {"file": p.name, "round": int(f.attrs.get("round", 0)), "profile": _s(f.attrs.get("profile_name", "")),
                   "ok": 0, "failed": 0, "incomplete": 0, "bytes": p.stat().st_size}
            for did, g in (f["designs"].items() if "designs" in f else []):
                if "status" not in g.attrs:
                    row["incomplete"] += 1
                    continue
                st = _s(g.attrs["status"])
                row[st] = row.get(st, 0) + 1
                status[st] += 1
                splits[(_s(g.attrs["split"]), st)] += 1
                seen[did] += 1
                if st == "failed":
                    failed_ids.add(did)
                    failures.append({"design": did, "shard": p.name, "reason": _s(g.attrs.get("reason", ""))})
                    continue
                ok_ids.add(did)
                if "triangles" in g:
                    own_topo += 1
                unknowns.append(float(g.attrs["n_unknowns"]))
                m = g["label_mask"][()].astype(bool)
                cover.append(float(m.mean()))
                te = g["solve_seconds_per_exc"][()]
                texc.append(te[m])
                setup.append(g["setup_seconds"][()])
                wall.append(np.asarray(g.attrs["solve_seconds"]))
                it = g["n_iterations"][()]
                iters.append(it[m & (it >= 0)])
                resid.append(np.asarray(g.attrs["max_rel_residual"]))
                peak.append(float(g.attrs.get("peak_memory_bytes", 0)))
            rep["shards"].append(row)
    cat = lambda xs: np.concatenate([np.ravel(x) for x in xs]) if xs else np.array([])  # noqa: E731
    rep.update({
        "designs_ok": int(status["ok"]), "designs_failed": int(status["failed"]),
        "designs_unique": len(seen), "designs_in_several_shards": int(sum(1 for c in seen.values() if c > 1)),
        "splits": {f"{a}/{b}": c for (a, b), c in sorted(splits.items())},
        "failures": failures[:50],
        "n_unknowns": _stats(np.array(unknowns)),
        "label_coverage_mean": float(np.mean(cover)) if cover else None,
        "setup_seconds_per_freq": _stats(cat(setup)),
        "seconds_per_excitation": _stats(cat(texc)),
        "solver_wall_seconds_per_freq": _stats(cat(wall)),
        "iterations": _stats(cat(iters)),
        "max_rel_residual": _stats(cat(resid)),
        "peak_memory_bytes": _stats(np.array(peak)) if peak else None,
        "bytes_total": size,
        "bytes_per_ok_design": (size / status["ok"]) if status["ok"] else None,
        "topology_digests": {k: v for k, v in digests.items()},
        "topology_consistent": len([k for k in digests if k != "none"]) <= 1,
        "designs_with_own_topology": own_topo,
        "n_freq": nf, "n_exc_per_freq": n_exc,
    })
    s_setup, s_exc = rep["setup_seconds_per_freq"], rep["seconds_per_excitation"]
    if s_setup and s_exc:
        rep["full_cost_per_design_s_est"] = nf * (s_setup["mean"] + n_exc * s_exc["mean"])
    cost = [float(np.nansum(w)) for w in wall]
    rep["spent_solver_seconds"] = float(sum(cost))
    if manifest:
        from .sampling import read_manifest
        m = read_manifest(manifest)
        want = [d["id"] for d in m["designs"]]
        rep["manifest_designs"] = len(want)
        rep["missing_ids"] = [d for d in want if d not in ok_ids and d not in failed_ids]
        rep["not_in_manifest"] = sorted(set(seen) - set(want))[:20]
    return rep


def _fmt(rep: dict[str, Any]) -> str:
    out = [f"files: {rep['n_files']}   designs ok/failed: {rep['designs_ok']}/{rep['designs_failed']}   "
           f"unique: {rep['designs_unique']}   in several shards: {rep['designs_in_several_shards']}"]
    out.append("splits (split/status): " + ", ".join(f"{k}={v}" for k, v in rep["splits"].items()))
    busy = [r for r in rep["shards"] if r.get("busy")]
    if busy:
        out.append(f"  {len(busy)} shard(s) open for writing by running tasks, not read now: "
                   + ", ".join(r["file"] for r in busy[:8]) + (" ..." if len(busy) > 8 else ""))
    for row in rep["shards"]:
        if row.get("busy"):
            continue
        out.append(f"  {row['file']}: round {row['round']} ok={row.get('ok', 0)} failed={row.get('failed', 0)} "
                   f"incomplete={row['incomplete']} {row['bytes'] / 1e6:.1f} MB")
    if rep["n_unknowns"]:
        out.append(f"unknowns: mean {rep['n_unknowns']['mean']:.0f}  max {rep['n_unknowns']['max']:.0f}")
    if rep["label_coverage_mean"] is not None:
        out.append(f"label coverage (simulated fraction of freq x excitation): {rep['label_coverage_mean']:.3f}")
    for key, title in (("setup_seconds_per_freq", "setup s / frequency"), ("seconds_per_excitation", "s / excitation"),
                       ("solver_wall_seconds_per_freq", "solver wall s / frequency"), ("iterations", "iterations"),
                       ("max_rel_residual", "max residual"), ("peak_memory_bytes", "peak memory [B]")):
        s = rep[key]
        if s:
            out.append(f"{title}: n={s['n']} mean={s['mean']:.4g} median={s['median']:.4g} p95={s['p95']:.4g} max={s['max']:.4g}")
    if "full_cost_per_design_s_est" in rep:
        out.append(f"estimated cost of a FULL design (all frequencies and excitations): {rep['full_cost_per_design_s_est'] / 3600:.2f} h")
    out.append(f"spent solver wall time: {rep['spent_solver_seconds'] / 3600:.2f} h   storage: {rep['bytes_total'] / 1e9:.3f} GB"
               + (f" ({rep['bytes_per_ok_design'] / 1e6:.1f} MB / design)" if rep["bytes_per_ok_design"] else ""))
    out.append(f"topology consistent across shards: {rep['topology_consistent']}   designs with own topology: "
               f"{rep['designs_with_own_topology']}")
    for fl in rep["failures"][:20]:
        out.append(f"  FAILED {fl['design']} ({fl['shard']}): {fl['reason'][:150]}")
    if "missing_ids" in rep:
        out.append(f"manifest: {rep['manifest_designs']} designs, missing (not yet ok/failed): {len(rep['missing_ids'])}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rka_py.datagen.inspect", description=__doc__)
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--manifest")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = inspect_shards(a.shards, a.manifest)
    print(json.dumps(rep, indent=1, default=float) if a.json else _fmt(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
