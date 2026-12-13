"""Mini benchmark: a small, CPU-solvable stand-in for the `large` dataset, for method development without a cluster.

Stand-in aircraft (standin.py: ellipsoid fuselage, swept wings, canted V fins; PRIME scale-model frame and size)
meshed at 10 mm (N = 2922 RWG), the same 5-parameter morph family and splits as the real dataset, 3 frequencies
2.0-3.0 GHz (kL = 9.8-14.6) and phi 0..180 step 2 deg x 2 polarizations (182 excitations), dense MoM + LU.
One design takes ~8 s on 4 cores; the default 220 designs (160/20/20/20) ~30 min.

    python -m rka_py.datagen.minibench --out data/minibench [--n-train 160 --n-val 20 --n-test 20 --n-ood 20]
                                       [--threads 4] [--solver build/.../rka_solve]
    -> <out>/shards/minibench.h5 (+ manifest.json, profile.json, base.npz); rerun = resume

The electrical size is ~10x smaller than `large` (kL 100-150), so absolute errors do not transfer; the benchmark is
for RANKING architectures and losses cheaply (docs/SURROGATE_RESEARCH.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PROFILE = {
    "name": "minibench", "family": "standin-morph5-mini", "base_geometry": "standin-aircraft-e10mm",
    "frequencies_hz": [2.0e9, 2.5e9, 3.0e9], "mesh_edge_m": 0.010, "method": "mom", "solver": {"type": "direct"},
    "phi_step": 2.0, "coeff_every": 4, "threads": 4, "cpus": 4, "mem_gb": 8, "designs_per_task": 1000,
    "description": "mini benchmark: stand-in aircraft morph (N=2922), 2-3 GHz, dense MoM + LU, 182 excitations",
}


def main(argv=None) -> int:
    from . import cli
    from .standin import standin_aircraft

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    for k, d in (("train", 160), ("val", 20), ("test", 20), ("ood", 20)):
        ap.add_argument(f"--n-{k}", type=int, default=d)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--solver", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base, prof, man = out / "base.npz", out / "profile.json", out / "manifest.json"
    if not base.is_file():
        v, t = standin_aircraft(PROFILE["mesh_edge_m"])
        np.savez(base, v=v, t=t.astype(np.int32), info=json.dumps({"n_unknowns": int(len(t) * 3 // 2)}))
    prof.write_text(json.dumps(PROFILE, indent=1))
    common = ["--profile", str(prof), "--base-mesh", str(base)]
    if not man.is_file():
        rc = cli.main(["plan", *common, "--out", str(man), "--seed", str(args.seed),
                       *[f"--n-{k}={getattr(args, 'n_' + k)}" for k in ("train", "val", "test", "ood")]])
        if rc:
            return rc
    run = ["run", *common, "--manifest", str(man), "--out", str(out / "shards" / "minibench.h5"), "--threads", str(args.threads)]
    if args.solver:
        run += ["--solver", args.solver]
    return cli.main(run)


if __name__ == "__main__":
    raise SystemExit(main())
