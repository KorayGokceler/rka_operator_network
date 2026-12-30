"""One-file datasets: ``pack`` (every design of many shards, unchanged) and ``subset`` (a smaller file cut from it).

    python -m rka_py.datagen pack   --out full.h5   shards/*.h5
    python -m rka_py.datagen subset --out train_small.h5 full.h5 \\
        --splits train,test,ood --freqs 0,2,4,6,8 --coef stride:10:rotate --eval-coef stride:20 --field all

Both write an ordinary ``rka-surrogate`` shard (every reader works unchanged): root attrs of the first input,
``/topology`` shared, ``/designs/<id>`` one group per design.  Extra root attrs: ``pack_format_version``,
``pack_created``, ``pack_sources`` (JSON), ``pack_splits`` (JSON) and, for a subset, ``subset_spec`` (JSON: the
selection, for reproducibility).

Selection specs (``--coef`` = which excitations keep their current (RWG coefficient) labels on train / val designs,
``--eval-coef`` the same for test / ood designs (default: as --coef), ``--field`` = which keep their far-field / sigma
labels).  A spec picks from the excitations that HAVE that label in the input:

* ``all`` / ``none``
* ``stride:K[:rotate]`` -- every K-th excitation (polarization alternating, phi step K/2 angles); ``rotate``: each
  design its own rotation of that set (hash of the id), so the designs together cover every excitation
* ``count:N`` -- N random excitations per design (seeded by the id and --seed; the same N at every frequency)
* ``phi:A,B,..[:pol]`` -- the excitations at these phi angles (degrees; nearest grid angle), both polarizations or
  only ``theta`` / ``phi``

``--coef-dtype f16`` stores the currents in half precision (half the size; relative error ~2e-4, far below the solver
tolerance; the readers convert to float32).  Designs whose frequencies were solved at different excitations: a spec picks
among the solved ones of each frequency (count:N = N per frequency), rows that were never solved take no space.

Frequencies (``--freqs``, indices of the grid) are cut from every per-frequency array.  Designs: ``--splits``,
``--designs`` (ids), ``--max-per-split`` (first N ids of each split).  A design id found in several inputs: the ok
group of the highest round, then the one with more stored currents, then the later file.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import h5py
import numpy as np

from .profiles import strided_excitations
from .shard import RWG_KEYS

PACK_FORMAT_VERSION = 1
# per-design datasets whose first axis is the frequency
FREQ_DATASETS = ("sigma_m2", "far_field_re", "far_field_im", "label_mask", "n_iterations", "solve_seconds_per_exc",
                 "setup_seconds", "coeff_re", "coeff_im")
FREQ_ATTRS = ("solve_seconds", "max_rel_residual", "frequencies_hz")


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def _hash01(*parts: Any) -> float:
    return int(hashlib.sha1("|".join(map(str, parts)).encode(), usedforsecurity=False).hexdigest()[:8], 16) / 2.0 ** 32


# ------------------------------------------------------------------------------------------------ selection specs
@dataclass
class ExcSpec:
    """Which excitations keep a label: all | none | stride:K[:rotate] | count:N | phi:A,B[:theta|phi]."""
    kind: str = "all"
    k: int = 1
    rotate: bool = False
    n: int = 0
    phi: tuple[float, ...] = ()
    pol: Optional[str] = None
    text: str = "all"

    @classmethod
    def parse(cls, text: Optional[str]) -> "ExcSpec":
        t = (text or "all").strip()
        parts = t.split(":")
        kind = parts[0].lower()
        try:
            if kind in ("all", "none") and len(parts) == 1:
                return cls(kind, text=t)
            if kind == "stride" and len(parts) in (2, 3) and int(parts[1]) >= 1:
                if len(parts) == 3 and parts[2] != "rotate":
                    raise ValueError
                return cls(kind, k=int(parts[1]), rotate=len(parts) == 3, text=t)
            if kind == "count" and len(parts) == 2 and int(parts[1]) >= 0:
                return cls(kind, n=int(parts[1]), text=t)
            if kind == "phi" and len(parts) in (2, 3):
                pol = parts[2] if len(parts) == 3 else None
                if pol not in (None, "theta", "phi"):
                    raise ValueError
                return cls(kind, phi=tuple(float(x) for x in parts[1].split(",") if x.strip()), pol=pol, text=t)
        except ValueError:
            pass
        raise ValueError(f"bad excitation spec {t!r}: all | none | stride:K[:rotate] | count:N | phi:A,B[:theta|phi]")

    def select(self, have: np.ndarray, design_id: str, phi_deg: np.ndarray, pols: list[str], seed: int = 0
               ) -> np.ndarray:
        """Sorted subset of ``have`` (global excitation indices that carry the label)."""
        have = np.unique(np.asarray(have, dtype=np.int64))
        npol, n_exc = len(pols), phi_deg.size * len(pols)
        if self.kind == "all":
            want = have
        elif self.kind == "none":
            want = have[:0]
        elif self.kind == "stride":
            off = int(_hash01("coef-rotate", seed, design_id) * self.k) if self.rotate else 0
            want = strided_excitations(n_exc, npol, self.k, off)
        elif self.kind == "count":
            rng = np.random.default_rng([int(seed), int(_hash01("count", design_id) * 2 ** 31)])
            want = np.sort(rng.permutation(have)[: self.n]) if have.size else have
        else:   # phi
            ang = sorted({int(np.argmin(np.abs(phi_deg - a))) for a in self.phi})
            pi = [i for i, p in enumerate(pols) if self.pol in (None, p)]
            want = np.array([a * npol + p for a in ang for p in pi], dtype=np.int64)
        return np.intersect1d(have, np.asarray(want, dtype=np.int64))


# ------------------------------------------------------------------------------------------------ inputs
def _open(path: str) -> Optional[h5py.File]:
    try:
        f = h5py.File(path, "r")
    except OSError:
        return None
    if _s(f.attrs.get("format", "")) != "rka-surrogate" or "designs" not in f:
        f.close()
        return None
    return f


def _topology(src) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return np.asarray(src["triangles"]), {k: np.asarray(src["rwg"][k]) for k in RWG_KEYS}


def _same_topology(a, b) -> bool:
    return np.array_equal(a[0], b[0]) and all(np.array_equal(a[1][k], b[1][k]) for k in RWG_KEYS)


def _choose(files: dict[str, h5py.File]) -> dict[str, str]:
    """design id -> input path (ok > failed, then highest round, then more stored currents, then later file)."""
    chosen: dict[str, tuple[str, tuple]] = {}
    for p in sorted(files):
        f = files[p]
        for did, g in f["designs"].items():
            if "status" not in g.attrs:                     # interrupted write
                continue
            nc = int(g["coeff_exc_index"].shape[0]) if "coeff_exc_index" in g else 0
            rank = (int(_s(g.attrs["status"]) == "ok"), int(g.attrs.get("round", f.attrs.get("round", 0))), nc)
            if did not in chosen or rank >= chosen[did][1]:
                chosen[did] = (p, rank)
    return {d: v[0] for d, v in chosen.items()}


# ------------------------------------------------------------------------------------------------ writer
def build_dataset(inputs: Iterable[str], out: str, *, splits: Optional[list[str]] = None,
                  design_ids: Optional[list[str]] = None, max_per_split: Optional[int] = None,
                  freq_indices: Optional[list[int]] = None, coef: str = "all", eval_coef: Optional[str] = None,
                  field: str = "all", seed: int = 0, include_failed: bool = False, coef_dtype: str = "f32",
                  log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write ONE dataset file from shards / packs (see the module doc).  Returns a report dict."""
    t0 = time.time()
    sc, sf = ExcSpec.parse(coef), ExcSpec.parse(field)
    se = ExcSpec.parse(eval_coef) if eval_coef else sc
    files: dict[str, h5py.File] = {}
    skipped: list[str] = []
    for p in dict.fromkeys(str(x) for x in inputs):
        f = _open(p)
        if f is None:
            skipped.append(os.path.basename(p))
        else:
            files[p] = f
    if not files:
        raise SystemExit("no readable rka-surrogate file among the inputs")
    try:
        first = files[sorted(files)[0]]
        grid = {k: np.asarray(first.attrs[k]) for k in ("frequencies_hz", "theta_deg", "phi_deg")}
        for p, f in files.items():
            for k, a in grid.items():
                b = np.asarray(f.attrs[k])
                if b.shape != a.shape or not np.allclose(b, a):
                    raise SystemExit(f"{p}: {k} differs from {sorted(files)[0]} (one dataset = one excitation grid)")
        nf = grid["frequencies_hz"].size
        fidx = list(range(nf)) if freq_indices is None else [int(i) for i in freq_indices]
        if not fidx or any(not 0 <= i < nf for i in fidx) or len(set(fidx)) != len(fidx):
            raise SystemExit(f"--freqs must be distinct indices in 0..{nf - 1}")
        all_f = fidx == list(range(nf))
        phi_deg = np.asarray(first.attrs["phi_deg"], dtype=np.float64)
        pols = [_s(p) for p in np.asarray(first.attrs["polarizations"])]
        E = phi_deg.size * len(pols)
        chosen = _choose(files)
        ids = sorted(chosen)
        if design_ids:
            keep = set(design_ids)
            ids = [d for d in ids if d in keep]

        def split_of(did: str) -> str:
            return _s(files[chosen[did]]["designs"][did].attrs.get("split", "train"))

        def status_ok(did: str) -> bool:
            return _s(files[chosen[did]]["designs"][did].attrs["status"]) == "ok"

        ids = [d for d in ids if (include_failed or status_ok(d)) and (not splits or split_of(d) in splits)]
        if max_per_split:
            cnt: dict[str, int] = {}
            kept = []
            for d in ids:
                sp = split_of(d)
                if cnt.get(sp, 0) < max_per_split:
                    kept.append(d)
                    cnt[sp] = cnt.get(sp, 0) + 1
            ids = kept
        if coef_dtype not in ("f32", "f16"):
            raise SystemExit("--coef-dtype is f32 or f16")
        plain = coef_dtype == "f32" and all_f and sc.kind == "all" and se.kind == "all" and sf.kind == "all"
        spec = {"splits": splits, "design_ids": design_ids, "max_per_split": max_per_split, "freq_indices": fidx,
                "coef": sc.text, "eval_coef": se.text, "field": sf.text, "seed": seed, "coef_dtype": coef_dtype}
        tmp = str(out) + ".tmp"
        Path(tmp).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        topo_pack = None
        n_own = 0
        n_coef = 0
        bytes_coef = 0
        lost: list[str] = []          # designs that had current labels in the input but keep none
        splits_out: dict[str, int] = {}
        with h5py.File(tmp, "w") as fo:
            for k, v in first.attrs.items():
                fo.attrs[k] = v
            fo.attrs["frequencies_hz"] = grid["frequencies_hz"][fidx]
            if "topology" in first:
                first.copy(first["topology"], fo, name="topology")
                topo_pack = _topology(first["topology"])
            topo_of: dict[str, Any] = {}
            dg = fo.create_group("designs")
            for i, did in enumerate(ids):
                p = chosen[did]
                f = files[p]
                g = f["designs"][did]
                sp = split_of(did)
                if plain or not status_ok(did):
                    f.copy(g, dg, name=did)
                    d = dg[did]
                else:
                    d = dg.create_group(did)
                    _copy_selected(g, d, fidx, all_f, sc if sp not in ("test", "ood") else se, sf, phi_deg, pols, E,
                                   seed, did, np.float16 if coef_dtype == "f16" else np.float32)
                if "triangles" not in g and "topology" in f:
                    if p not in topo_of:
                        topo_of[p] = _topology(f["topology"])
                    if topo_pack is None or not _same_topology(topo_of[p], topo_pack):
                        tri, rwg = topo_of[p]
                        d.create_dataset("triangles", data=tri, compression="gzip", compression_opts=1)
                        for k in RWG_KEYS:
                            d.create_dataset(f"rwg/{k}", data=rwg[k], compression="gzip", compression_opts=1)
                        d.attrs["topology"] = "own"
                        n_own += 1
                if "coeff_exc_index" in d:
                    nc = int(d["coeff_exc_index"].shape[0])
                    if nc == 0 and "coeff_exc_index" in g and g["coeff_exc_index"].shape[0] > 0 and \
                            (sc if sp not in ("test", "ood") else se).kind != "none":
                        lost.append(did)
                    n_coef += nc * len(fidx)
                    if "coeff_re" in d:
                        bytes_coef += 2 * d["coeff_re"].size * 4
                if status_ok(did):
                    splits_out[sp] = splits_out.get(sp, 0) + 1
                if (i + 1) % 10 == 0 or i + 1 == len(ids):
                    log(f"{i + 1}/{len(ids)} designs")
            fo.attrs["pack_format_version"] = PACK_FORMAT_VERSION
            fo.attrs["pack_created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            fo.attrs["pack_sources"] = json.dumps(sorted(os.path.basename(p) for p in files))
            fo.attrs["pack_splits"] = json.dumps(splits_out)
            if not plain:
                fo.attrs["subset_spec"] = json.dumps(spec)
    finally:
        for f in files.values():
            f.close()
    os.replace(tmp, out)
    rep = {"out": str(out), "designs": len(ids), "splits": splits_out, "frequencies": len(fidx),
           "current_labels": n_coef, "current_label_bytes": bytes_coef, "own_topology": n_own,
           "designs_without_currents": lost,
           "skipped_files": skipped, "size_gb": round(os.path.getsize(out) / 1e9, 3), "spec": spec,
           "seconds": round(time.time() - t0, 1)}
    if lost:
        log(f"WARNING: {len(lost)} designs keep no current label (the spec matches none of their stored currents, "
            f"e.g. a stride that the input's own stride does not contain): {lost[:5]}")
    log(json.dumps(rep))
    return rep


def _copy_selected(g: h5py.Group, d: h5py.Group, fidx: list[int], all_f: bool, sc: ExcSpec, sf: ExcSpec,
                   phi_deg: np.ndarray, pols: list[str], E: int, seed: int, did: str, dtype: Any = np.float32) -> None:
    """One ok design with the frequency cut, the current-label and the field-label selection."""
    for k, v in g.attrs.items():
        if k in FREQ_ATTRS and np.ndim(v) == 1 and not all_f:
            v = np.asarray(v)[fidx]
        d.attrs[k] = v
    nf_in = int(g["sigma_m2"].shape[0]) if "sigma_m2" in g else len(fidx)
    # field labels: drop (NaN + label_mask 0) the excitations the field spec does not keep
    lm = np.asarray(g["label_mask"])[fidx].astype(bool) if "label_mask" in g else np.ones((len(fidx), E), bool)
    have_f = np.flatnonzero(lm.any(0))
    keep_f = sf.select(have_f, did, phi_deg, pols, seed)
    drop = np.ones(E, bool)
    drop[keep_f] = False
    for name, ds in g.items():
        if not isinstance(ds, h5py.Dataset) or name in ("coeff_re", "coeff_im", "coeff_exc_index"):
            continue
        a = ds[()]
        if name in FREQ_DATASETS and a.ndim >= 1 and a.shape[0] == nf_in and not all_f:
            a = a[fidx]
        if name in ("sigma_m2", "far_field_re", "far_field_im") and drop.any():
            a = np.array(a, dtype=np.float32)
            a.reshape(a.shape[0], E, -1)[:, drop] = np.nan
        if name == "label_mask" and drop.any():
            a = np.array(a)
            a[:, drop] = 0
        kw = dict(compression=ds.compression, compression_opts=ds.compression_opts) if ds.compression else {}
        d.create_dataset(name, data=a, **kw)
    if "rwg" in g:                                            # own topology of the design
        g.copy(g["rwg"], d, name="rwg")
    if "coeff_exc_index" not in g:
        return
    cidx = np.asarray(g["coeff_exc_index"], dtype=np.int64)
    # per frequency among the currents solved there (the same choice everywhere when all frequencies have the same ones)
    solved = np.asarray(g["n_iterations"])[fidx].reshape(len(fidx), E)[:, cidx] >= 0 if "n_iterations" in g else np.zeros((1, 0), bool)
    sets = [cidx[s] for s in solved if s.any()] or [cidx]
    keep = np.unique(np.concatenate([np.asarray(sc.select(s, did, phi_deg, pols, seed), dtype=np.int64) for s in sets]))
    slots = [int(np.flatnonzero(cidx == e)[0]) for e in keep]
    d.create_dataset("coeff_exc_index", data=keep.astype(np.int32))
    if "coeff_re" not in g:
        return
    n = int(g["coeff_re"].shape[2])
    kw = dict(shape=(len(fidx), len(slots), n), dtype=dtype, fillvalue=np.nan, chunks=(1, 1, n) if slots and n else None)
    cre, cim = d.create_dataset("coeff_re", **kw), d.create_dataset("coeff_im", **kw)
    sre, sim = g["coeff_re"], g["coeff_im"]
    for j, s in enumerate(slots):
        for a, fi in enumerate(fidx):
            re, im = sre[fi, s], sim[fi, s]
            if not np.isfinite(re).any():                     # not solved at this frequency: takes no space
                continue
            if dtype == np.float16:
                rms = float(np.sqrt(np.nanmean(np.square(re, dtype=np.float64) + np.square(im, dtype=np.float64))))
                if not 1e-4 < rms < 1e2 or max(np.nanmax(np.abs(re)), np.nanmax(np.abs(im))) > 6e4:
                    raise SystemExit(f"{did}: currents of rms {rms:.1e} do not fit half precision (use --coef-dtype f32)")
            cre[a, j], cim[a, j] = re.astype(dtype), im.astype(dtype)
