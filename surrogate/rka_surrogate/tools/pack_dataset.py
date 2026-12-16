"""Pack many shards into ONE dataset file with precomputed static features (run on the cluster, use in the UI).

    python -m rka_surrogate.tools.pack_dataset --out large_pack.h5 --tokens 4096,8192 --workers 16 \\
        /arf/scratch/$USER/rka_surrogate/large_v1/shards/*.h5 /arf/scratch/$USER/rka_surrogate/large2_v1/shards/*.h5

The output is an ordinary ``rka-surrogate`` shard (every reader works unchanged) plus

* ``/features/<key>/<design>``: the per-design static features of a data config (tokens, token features, kNN graph,
  RWG -> token interpolation; ``data.feature_key``).  ``RcsDataset`` uses them instead of computing them when the
  training config has the same key (token budget / method, knn, interp_k, sharp_deg); other configs compute as before.
* root attrs ``pack_format_version``, ``pack_created``, ``pack_sources`` (JSON), ``pack_features`` (JSON {key: cfg}).

Design groups are copied as they are (labels, coefficients, per-design frequencies / coefficient offsets, attrs).
Designs with the shared topology of their source file keep it when that equals the pack's topology; otherwise the
topology is copied into the design group.  A design id present in several files: the ok group of the highest
``round`` (then the later file name) is kept.  Unreadable / non-shard files are skipped and listed.  The file is
written as ``<out>.tmp`` and renamed at the end.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

import h5py
import numpy as np

from ..data import RWG_KEYS, build_design_cache, feature_key, write_features

PACK_FORMAT_VERSION = 1
FEATURE_DEFAULTS = dict(token_method="auto", knn=8, interp_k=4, sharp_deg=30.0)


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _topology(src) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return (np.asarray(src["triangles"], dtype=np.int32),
            {k: np.asarray(src["rwg"][k], dtype=np.int32) for k in RWG_KEYS})


def _same_topology(a, b) -> bool:
    return np.array_equal(a[0], b[0]) and all(np.array_equal(a[1][k], b[1][k]) for k in RWG_KEYS)


def _open(path: str) -> Optional[h5py.File]:
    try:
        f = h5py.File(path, "r")
    except OSError:
        return None
    if _s(f.attrs.get("format", "")) != "rka-surrogate" or "designs" not in f:
        f.close()
        return None
    return f


def _features_job(args: tuple) -> tuple[str, str, dict[str, Any]]:
    """Worker: features of one (design, config); returns plain arrays (pickled back to the writer)."""
    path, did, cfg, key = args
    with h5py.File(path, "r") as f:
        g = f["designs"][did]
        tri, rwg = _topology(g if "triangles" in g else f["topology"])
        v = np.asarray(g["vertices"], dtype=np.float64)
    dc = build_design_cache(v, tri, rwg, cfg)
    keep = ("tok_feat", "tok_x", "tok_n", "tok_w", "edge_index", "interp_idx", "interp_w",
            "L", "center", "tok_spacing", "symmetric", "n_tokens")
    return did, key, {k: getattr(dc, k) for k in keep}


class _Obj:
    def __init__(self, d: dict[str, Any]):
        self.__dict__.update(d)


def pack(paths: list[str], out: str, tokens: list[Optional[int]], workers: int = 1,
         extra_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    t0 = time.time()
    files: dict[str, h5py.File] = {}
    skipped: list[str] = []
    for p in sorted(dict.fromkeys(paths)):
        f = _open(p)
        if f is None:
            skipped.append(os.path.basename(p))
        else:
            files[p] = f
    if not files:
        raise SystemExit("no readable rka-surrogate shard among the inputs")
    first = next(iter(files.values()))
    grid = {k: np.asarray(first.attrs[k]) for k in ("frequencies_hz", "theta_deg", "phi_deg")}
    for p, f in files.items():
        for k, a in grid.items():
            if np.asarray(f.attrs[k]).shape != a.shape or (k != "frequencies_hz" and not np.allclose(f.attrs[k], a)):
                raise SystemExit(f"{p}: {k} differs from {next(iter(files))} (one pack = one excitation grid)")
    # choose one group per design id: ok first, then highest round, then later file
    chosen: dict[str, tuple[str, int, int]] = {}
    for p, f in files.items():
        for did, g in f["designs"].items():
            if "status" not in g.attrs:                      # interrupted write
                continue
            rank = (int(_s(g.attrs["status"]) == "ok"), int(g.attrs.get("round", f.attrs.get("round", 0))))
            cur = chosen.get(did)
            if cur is None or rank >= cur[1:]:
                chosen[did] = (p, *rank)
    ids = sorted(chosen)
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    topo_pack = None
    feats: dict[str, dict[str, Any]] = {}
    n_own = 0
    with h5py.File(tmp, "w") as fo:
        for k, v in first.attrs.items():
            fo.attrs[k] = v
        if "topology" in first:
            first.copy(first["topology"], fo, name="topology")
            topo_pack = _topology(first["topology"])
        topo_of: dict[str, Any] = {}
        dg = fo.create_group("designs")
        for i, did in enumerate(ids):
            p = chosen[did][0]
            f = files[p]
            g = f["designs"][did]
            f.copy(g, dg, name=did)
            if "triangles" not in g and "topology" in f:
                if p not in topo_of:
                    topo_of[p] = _topology(f["topology"])
                if topo_pack is None or not _same_topology(topo_of[p], topo_pack):
                    tri, rwg = topo_of[p]
                    d = dg[did]
                    d.create_dataset("triangles", data=tri, compression="gzip", compression_opts=1)
                    for k in RWG_KEYS:
                        d.create_dataset(f"rwg/{k}", data=rwg[k], compression="gzip", compression_opts=1)
                    d.attrs["topology"] = "own"
                    n_own += 1
            if (i + 1) % 20 == 0 or i + 1 == len(ids):
                _log(f"copied {i + 1}/{len(ids)} designs")
        fo.flush()
        # features (static, frequency independent) of the ok designs, for each token budget
        jobs = []
        for tb in tokens:
            cfg = dict(FEATURE_DEFAULTS, **(extra_cfg or {}), token_budget=tb)
            key = feature_key(cfg)
            feats[key] = {k: cfg[k] for k in ("token_budget", "token_method", "knn", "interp_k", "sharp_deg")}
            fg = fo.require_group(f"features/{key}")
            fg.attrs["config"] = json.dumps(feats[key])
            for did in ids:
                if _s(dg[did].attrs.get("status", "")) == "ok" and "vertices" in dg[did]:
                    jobs.append((chosen[did][0], did, cfg, key))
        n_done = 0

        def write(res):
            nonlocal n_done
            did, key, arrs = res
            write_features(fo[f"features/{key}"].create_group(did), _Obj(arrs))
            n_done += 1
            if n_done % 20 == 0 or n_done == len(jobs):
                _log(f"features {n_done}/{len(jobs)}")

        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(workers) as ex:
                for res in ex.map(_features_job, jobs, chunksize=1):
                    write(res)
        else:
            for j in jobs:
                write(_features_job(j))
        fo.attrs["pack_format_version"] = PACK_FORMAT_VERSION
        fo.attrs["pack_created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        fo.attrs["pack_sources"] = json.dumps(sorted(os.path.basename(p) for p in files))
        fo.attrs["pack_features"] = json.dumps(feats)
        splits: dict[str, int] = {}
        for did in ids:
            if _s(dg[did].attrs.get("status", "")) == "ok":
                sp = _s(dg[did].attrs.get("split", "train"))
                splits[sp] = splits.get(sp, 0) + 1
        fo.attrs["pack_splits"] = json.dumps(splits)
    for f in files.values():
        f.close()
    os.replace(tmp, out)
    rep = {"out": out, "designs": len(ids), "splits": splits, "own_topology": n_own, "features": list(feats),
           "skipped_files": skipped, "size_gb": round(os.path.getsize(out) / 1e9, 3),
           "seconds": round(time.time() - t0, 1)}
    _log(json.dumps(rep))
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shards", nargs="+", help="shard files or glob patterns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="4096,8192",
                    help="token budgets whose features are precomputed (comma list; 'all' = every RWG; '' = none)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    paths = [p for s in a.shards for p in (sorted(glob.glob(s)) if any(c in s for c in "*?[") else [s])]
    tokens = [None if t.strip() == "all" else int(t) for t in a.tokens.split(",") if t.strip()]
    pack(paths, a.out, tokens, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
