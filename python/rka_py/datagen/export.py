"""Slim copy of shards for Google Drive / Colab training.

    python -m rka_py.datagen export --out drive_shards/ [--coeff-freqs 0,4,8] [--coeff-every 3] [--max-gb 15] shards/*.h5

Everything small is copied unchanged (sigma, complex far field, label mask, timings, vertices, topology).  The RWG
coefficients are kept only for the chosen frequency indices and the chosen stored excitations; the datasets keep their
full ``(Nf, Nc, N)`` shape (contract unchanged): the dropped chunks are never allocated and read back as NaN, so the
exported file is a valid shard of the same format.

``--coeff-every n``: keep every n-th of the STORED coefficient excitations (``coeff_exc_index`` positions
0, n, 2n, ...; use an odd n to keep both polarizations when they alternate).  Without ``--coeff-freqs`` the
frequencies are chosen automatically (evenly spaced incl. both ends) so that the estimated total stays below
``--max-gb`` (default 15).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np

__all__ = ["export_shards", "main"]

_COEFF = ("coeff_re", "coeff_im")


def _evenly(nf: int, k: int) -> list[int]:
    k = max(1, min(k, nf))
    if k == 1:
        return [nf // 2]
    return sorted({int(round(x)) for x in np.linspace(0, nf - 1, k)})


def _coeff_bytes_per_freq(paths: list[Path], every: int) -> tuple[int, int, int]:
    """(n_designs_ok, bytes of kept coefficients per design per frequency, nf)."""
    n_ok, per, nf = 0, 0, 0
    for p in paths:
        with h5py.File(p, "r") as f:
            nf = len(f.attrs["frequencies_hz"])
            for g in (f["designs"].values() if "designs" in f else []):
                if g.attrs.get("status") in ("ok", b"ok"):
                    n_ok += 1
                    nc = g["coeff_exc_index"].shape[0]
                    nk = len(range(0, nc, every))
                    per = max(per, nk * int(g.attrs["n_unknowns"]) * 8)
    return n_ok, per, nf


def export_shards(paths: Iterable[str | Path], out_dir: str | Path, *, coeff_freqs: list[int] | None = None,
                  coeff_every: int = 1, max_gb: float = 15.0, log=print) -> dict:
    paths = sorted(Path(p) for p in paths)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ok, per_freq, nf = _coeff_bytes_per_freq(paths, coeff_every)
    if coeff_freqs is None:
        k = int(max_gb * 1e9 // max(n_ok * per_freq, 1)) if per_freq else nf
        coeff_freqs = _evenly(nf, k if k > 0 else 1)
        log(f"auto coefficient frequencies (<= {max_gb:g} GB): {coeff_freqs}")
    est = n_ok * per_freq * len(coeff_freqs)
    log(f"{n_ok} designs; estimated coefficient payload {est / 1e9:.2f} GB "
        f"({per_freq / 1e6:.1f} MB per design and frequency, {len(coeff_freqs)} frequencies)")
    total_in = total_out = 0
    for p in paths:
        dst = out_dir / p.name
        if dst.exists():
            dst.unlink()
        with h5py.File(p, "r") as fi, h5py.File(dst, "w") as fo:
            for k, v in fi.attrs.items():
                fo.attrs[k] = v
            fo.attrs["export"] = json.dumps({"source": p.name, "coeff_freqs": coeff_freqs, "coeff_every": coeff_every})
            if "topology" in fi:
                fi.copy("topology", fo)
            go = fo.create_group("designs")
            for did, g in (fi["designs"].items() if "designs" in fi else []):
                if "status" not in g.attrs:
                    continue
                if g.attrs["status"] not in ("ok", b"ok"):
                    fi.copy(g, go, name=did)
                    continue
                h = go.create_group(did)
                for k, v in g.attrs.items():
                    h.attrs[k] = v
                for name, ds in g.items():
                    if name in _COEFF or name == "coeff_exc_index":
                        continue
                    fi.copy(ds, h, name=name)
                cidx = g["coeff_exc_index"][()]
                keep = np.arange(0, cidx.shape[0], coeff_every)
                h.create_dataset("coeff_exc_index", data=cidx[keep])
                n = int(g.attrs["n_unknowns"])
                shape = (g["coeff_re"].shape[0], len(keep), n)
                for nm in _COEFF:
                    dd = h.create_dataset(nm, shape=shape, dtype=np.float32, fillvalue=np.nan,
                                          chunks=(1, 1, n) if len(keep) and n else None)
                    for f_ in coeff_freqs:
                        if f_ < shape[0] and len(keep):
                            for j, k in enumerate(keep):
                                dd[f_, j, :] = g[nm][f_, k, :]
                h.attrs["coeff_freqs_exported"] = np.asarray(coeff_freqs, dtype=np.int32)
        total_in += p.stat().st_size
        total_out += dst.stat().st_size
        log(f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB -> {dst.stat().st_size / 1e6:.1f} MB")
    log(f"export done: {total_in / 1e9:.2f} GB -> {total_out / 1e9:.2f} GB in {out_dir}")
    return {"bytes_in": total_in, "bytes_out": total_out, "coeff_freqs": coeff_freqs, "n_designs": n_ok}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rka_py.datagen export", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coeff-freqs", default=None, help="comma list of frequency indices (default: automatic)")
    ap.add_argument("--coeff-every", type=int, default=1)
    ap.add_argument("--max-gb", type=float, default=15.0)
    a = ap.parse_args(argv)
    cf = [int(x) for x in a.coeff_freqs.split(",")] if a.coeff_freqs else None
    export_shards(a.shards, a.out, coeff_freqs=cf, coeff_every=a.coeff_every, max_gb=a.max_gb,
                  log=lambda m: print(m, file=sys.stderr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
