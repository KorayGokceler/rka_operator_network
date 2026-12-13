"""Import designs of a surrogate dataset (TRUBA shards, docs/contracts/surrogate_dataset.md) into the web UI.

Every selected (design, frequency) becomes a *completed job* with a result file in the solver's own format
(docs/contracts/result_hdf5.md), so the Results page shows its RCS, surface currents (excitations with stored RWG
coefficients) and iteration counts exactly like a job that ran in the UI. Each design also becomes a geometry (the
mesh that was solved), named after the design id.

    python -m backend.import_shard "drive_shards/*.h5" --list                      # designs, splits, frequencies
    python -m backend.import_shard "drive_shards/*.h5" --designs d000012 d000140 --freqs 0 8
    python -m backend.import_shard "drive_shards/*.h5" --split test --limit 3 --freqs 4
    python -m backend.import_shard "drive_shards/*.h5" --designs d000012 --freqs 8 --model runs/anchor_Tall/s0

--model adds a second job per (design, frequency) with the surrogate's prediction of the same quantities (needs the
`surrogate` package and PyTorch). The data directory is RKA_DATA_DIR (default backend/data); restart the backend
afterwards so that it picks up the new geometries and jobs. The same import is available in the web UI on the
"Veri seti" page (folders from RKA_DATASET_DIRS); the logic lives in backend/app/datasets.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "surrogate"):   # fallbacks when not pip-installed
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from backend.app.datasets import Shards, import_designs, triangle_currents, write_result  # noqa: E402,F401
from backend.app.settings import Settings  # noqa: E402
from backend.app.storage import Store  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help="shard files or glob patterns (quote the pattern)")
    ap.add_argument("--list", action="store_true", help="list the designs and exit")
    ap.add_argument("--designs", nargs="*", default=None, help="design ids (default: all of --split, up to --limit)")
    ap.add_argument("--split", default=None, help="train | val | test | ood")
    ap.add_argument("--limit", type=int, default=1, help="designs taken when --designs is not given")
    ap.add_argument("--freqs", nargs="*", type=int, default=None, help="frequency indices (default: all)")
    ap.add_argument("--model", default=None, help="trained surrogate run dir: also import its prediction")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default=None, help="UI data directory (default: RKA_DATA_DIR or backend/data)")
    a = ap.parse_args(argv)

    with Shards(a.shards) as sh:
        if a.list:
            rows = sh.describe()
            for r in rows:
                fq = [f / 1e9 for f in r["frequencies_hz"]]
                print(f"{r['id']}  split={r['split']:5s}  N={r['n_unknowns']:7d}  freqs={len(fq)} "
                      f"({min(fq):g}-{max(fq):g} GHz)  currents={r['n_current_excitations'] or 'no'}")
            print(f"{len(rows)} designs")
            return 0
        if a.designs:
            dids = list(a.designs)
        else:
            dids = [r["id"] for r in sh.describe() if a.split is None or r["split"] == a.split][: a.limit]
        settings = Settings.from_env()
        store = Store(Path(a.data_dir) if a.data_dir else settings.data_dir)
        try:
            import_designs(store, sh, dids, a.freqs, a.model, a.device, log=lambda s: print(s, flush=True))
        except (KeyError, ValueError) as exc:
            raise SystemExit(str(exc).strip("'\""))
        print(f"done; data directory {store.root}. Restart the backend (or use the UI's Veri seti page) to see them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
