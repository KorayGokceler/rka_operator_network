"""Design-of-experiments: Sobol designs, splits, per-design excitation subsets and the manifest.

Manifest (JSON, ``format = "rka-datagen-manifest"``)::

    {"profile": {...}, "param_names": [...], "param_lo": [...], "param_hi": [...], "seed": 0,
     "designs": [{"id": "d000000", "params": [...], "split": "train", "valid": true,
                  "labels": {"0": [0, 1, 2, ...], "4": [...]} | null}, ...]}

``labels`` maps frequency index -> list of global excitation indices to simulate (``null`` = every
frequency and excitation).  The ids are unique across the family (``d`` + 6 digits).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import qmc

from ..geometry.families import params_of
from .profiles import Profile

MANIFEST_FORMAT = "rka-datagen-manifest"
SPLITS = ("train", "val", "test", "ood")

__all__ = ["sobol_points", "random_angles", "plan_designs", "write_manifest", "read_manifest", "design_label_map",
           "MANIFEST_FORMAT", "SPLITS"]


def sobol_points(n: int, dim: int, seed: int) -> np.ndarray:
    """``n`` scrambled Sobol points in [0, 1)^dim (deterministic for a seed; a prefix of a longer sequence)."""
    s = qmc.Sobol(d=dim, scramble=True, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s.random(n)


def _subset(rng: np.random.Generator, n_freq: int, n_exc: int, frac_freq: float,
            frac_exc: float) -> dict[str, list[int]] | None:
    if frac_freq >= 1.0 and frac_exc >= 1.0:
        return None
    k_f = max(1, int(math.ceil(frac_freq * n_freq)))
    freqs = sorted(rng.choice(n_freq, size=k_f, replace=False).tolist())
    out = {}
    for f in freqs:
        k_e = max(1, int(math.ceil(frac_exc * n_exc)))
        out[str(f)] = sorted(rng.choice(n_exc, size=k_e, replace=False).tolist())
    return out


def random_angles(rng: np.random.Generator, n_phi: int, n_pol: int, n_angles: int) -> list[int]:
    """Excitations of ``n_angles`` random angles, one in each of n equal parts of the phi grid (both polarizations)."""
    n = min(int(n_angles), n_phi)
    edges = np.arange(n + 1) * n_phi // n                                    # integer bounds: no angle twice
    return [int(i) * n_pol + p for i in rng.integers(edges[:-1], edges[1:]) for p in range(n_pol)]


def _angle_labels(rng: np.random.Generator, profile: Profile, n_angles: int) -> dict[str, list[int]]:
    """Every frequency with its own random angles."""
    return {str(f): random_angles(rng, profile.n_phi, profile.n_pol, n_angles) for f in range(profile.n_freq)}


def plan_designs(profile: Profile, n_train: int = 210, n_val: int = 45, n_test: int = 45, n_ood: int = 30,
                 seed: int = 0, ood_margin: float = 0.15, test_seed: int | None = None, frac_exc: float = 1.0, frac_freq: float = 1.0,
                 n_test_full: int | None = None, validate: Callable[[dict[str, float]], bool] | None = None,
                 id_offset: int = 0, n_angles: int | None = None, sweep_freqs: list[int] | None = None,
                 eval_first: bool = False, sweep_splits: Sequence[str] = ()) -> dict[str, Any]:
    """Build the manifest dict.

    Pool (train/val): scrambled Sobol (``seed``) over the box [lo, hi]^P, split by design with a seeded permutation.
    Test: a SEPARATE scrambled Sobol sequence (``test_seed``, default seed + 1000) inside the same box.
    OOD: Sobol points of the box expanded by ``ood_margin`` x width on each side (default 15 %), keeping only points
    OUTSIDE the original box, i.e. beyond one or more bounds.  Ids run pool, test, ood.
    ``frac_exc`` / ``frac_freq`` give train/val designs a random subset of excitations / frequencies (seeded per
    design); test and ood designs are fully simulated; ``n_test_full`` limits the fully simulated test designs
    to the first n (the rest follow the train policy).  ``validate(params) -> bool`` (optional) rejects invalid
    geometries; rejected points are listed in ``rejected`` and skipped (the Sobol sequence continues).
    ``n_angles``: every design gets that many random angles per frequency (other angles at every frequency, both
    polarizations) instead of ``frac_exc``; the first ``n_test_full`` test designs (default 0 then) are full phi sweeps at
    the frequencies ``sweep_freqs`` and random angles at the others; ``sweep_splits`` (e.g. val, test):
    every design of these splits is a full phi sweep at one frequency, 0, 1, 2, 0, ... in turn.  ``eval_first`` orders the manifest test, ood, val,
    train (Sobol order), so that running only the first n designs gives a complete smaller dataset.
    """
    PARAMS = params_of(profile.base_geometry)
    PARAM_NAMES = tuple(p.name for p in PARAMS)
    lo = np.array([p.lo for p in PARAMS])
    hi = np.array([p.hi for p in PARAMS])
    P = lo.size
    rejected: list[dict[str, Any]] = []

    verdicts: dict[tuple[float, ...], bool] = {}

    def is_valid(x: np.ndarray) -> bool:
        if validate is None:
            return True
        k = tuple(x.tolist())
        if k not in verdicts:
            verdicts[k] = bool(validate(dict(zip(PARAM_NAMES, k))))
        return verdicts[k]

    def draw(n_wanted: int, seed_: int, box_lo: np.ndarray, box_hi: np.ndarray, outside: bool) -> np.ndarray:
        n_try = max(64, 4 * n_wanted)
        while True:
            pts = sobol_points(n_try, P, seed_)       # prefix-stable: longer sequences extend shorter ones
            got, seen = [], 0
            rej_local: list[dict[str, Any]] = []
            for u in pts:
                seen += 1
                x = box_lo + u * (box_hi - box_lo)
                if outside and np.all((x >= lo) & (x <= hi)):
                    continue
                if not is_valid(x):
                    rej_local.append({"params": x.tolist(), "outside": outside})
                    continue
                got.append(x)
                if len(got) == n_wanted:
                    break
            if len(got) == n_wanted:
                rejected.extend(rej_local)
                return np.array(got).reshape(-1, P)
            if n_try > 64 * max(n_wanted, 8):
                raise RuntimeError(f"the validity filter rejected {len(rej_local)} of {seen} design points: "
                                   "the parameter ranges do not fit this base mesh / top frequency")
            n_try *= 2

    n_pool = n_train + n_val
    x_pool = draw(n_pool, seed, lo, hi, False)
    x_test = draw(n_test, seed + 1000 if test_seed is None else test_seed, lo, hi, False) if n_test else np.zeros((0, P))
    w = hi - lo
    x_ood = (draw(n_ood, seed + 2000, lo - ood_margin * w, hi + ood_margin * w, True)
             if n_ood else np.zeros((0, P)))
    rng = np.random.default_rng(seed + 2)
    perm = rng.permutation(n_pool)
    split_of = np.empty(n_pool, dtype=object)
    split_of[perm[:n_train]] = "train"
    split_of[perm[n_train:]] = "val"
    designs: list[dict[str, Any]] = []

    def add(x: np.ndarray, split: str, subset: dict[str, list[int]] | None) -> None:
        designs.append({"id": f"d{id_offset + len(designs):06d}", "params": x.tolist(), "split": split,
                        "valid": True, "labels": subset})

    full_exc = list(range(profile.n_exc))
    for i in range(n_pool):
        add(x_pool[i], str(split_of[i]), _angle_labels(np.random.default_rng([seed, 10, i]), profile, n_angles) if n_angles else
            _subset(np.random.default_rng([seed, 10, i]), profile.n_freq, profile.n_exc, frac_freq, frac_exc))
    for j in range(n_test):
        if n_angles:
            lab = _angle_labels(np.random.default_rng([seed, 11, j]), profile, n_angles)
            if j < (n_test_full or 0):
                lab.update({str(f): full_exc for f in (range(profile.n_freq) if sweep_freqs is None else sweep_freqs)})
            add(x_test[j], "test", lab)
            continue
        full = n_test_full is None or j < n_test_full
        add(x_test[j], "test", None if full else
            _subset(np.random.default_rng([seed, 11, j]), profile.n_freq, profile.n_exc, frac_freq, frac_exc))
    for j in range(x_ood.shape[0]):
        add(x_ood[j], "ood", _angle_labels(np.random.default_rng([seed, 12, j]), profile, n_angles) if n_angles else None)
    if eval_first:
        order = {"test": 0, "ood": 1, "val": 2, "train": 3}
        designs.sort(key=lambda d: order[d["split"]])                 # stable: Sobol order within a split
        for k, d in enumerate(designs):
            d["id"] = f"d{id_offset + k:06d}"
    for split in sweep_splits:
        if not n_angles:
            raise ValueError("sweep_splits needs n_angles")
        for k, d in enumerate(d for d in designs if d["split"] == split):
            d["labels"][str(k % profile.n_freq)] = full_exc
    per_design_sampling(designs, profile, seed)
    return {
        "format": MANIFEST_FORMAT, "format_version": 1, "profile": profile.to_dict(),
        "param_names": list(PARAM_NAMES), "param_lo": lo.tolist(), "param_hi": hi.tolist(),
        "seed": seed, "test_seed": seed + 1000 if test_seed is None else test_seed, "ood_margin": ood_margin,
        "policy": {"frac_exc": frac_exc, "frac_freq": frac_freq, "n_test_full": n_test_full, "n_angles": n_angles, "sweep_freqs": sweep_freqs,
                   "sweep_splits": list(sweep_splits),
                   "coeff_rotate": bool(profile.coeff_rotate), "freq_jitter": float(profile.freq_jitter),
                   "freq_grid_splits": list(profile.freq_grid_splits)},
        "n_rejected": len(rejected), "rejected": rejected[:200],
        "designs": designs,
    }


def per_design_sampling(designs: list[dict[str, Any]], profile: Profile, seed: int) -> None:
    """Adds ``coeff_offset`` / ``frequencies_hz`` to the manifest designs when the profile asks for them.

    coeff_rotate: within every split, each block of ``coeff_every`` designs uses every offset 0..coeff_every-1 once
    (random order), so the stored currents of the split cover all angles and both polarizations evenly.
    freq_jitter: designs outside ``freq_grid_splits`` get f_j + jitter * step_j * (u - 1/2) per grid frequency j, with
    u a Latin-hypercube sample over those designs (each frequency band is covered evenly), reflected at the band
    edges, rounded to 1 MHz.  The frequency index keeps its meaning (the j-th band of the grid)."""
    if profile.coeff_rotate and int(profile.coeff_every) > 1:
        k = int(profile.coeff_every)
        rng = np.random.default_rng([seed, 20])
        by_split: dict[str, list[dict[str, Any]]] = {}
        for d in designs:
            by_split.setdefault(d["split"], []).append(d)
        for sp in sorted(by_split):
            ds = by_split[sp]
            offs = np.concatenate([rng.permutation(k) for _ in range(-(-len(ds) // k))])[:len(ds)]
            for d, o in zip(ds, offs):
                d["coeff_offset"] = int(o)
    if profile.freq_jitter > 0 and profile.n_freq > 1:
        f = np.asarray(profile.frequencies_hz, dtype=np.float64)
        lo, hi = float(f.min()), float(f.max())
        step = np.gradient(f)
        ds = [d for d in designs if d["split"] not in set(profile.freq_grid_splits)]
        n = len(ds)
        if n:
            rng = np.random.default_rng([seed, 21])
            u = (np.stack([rng.permutation(n) for _ in range(f.size)], 1) + rng.uniform(size=(n, f.size))) / n
            fj = f[None] + min(float(profile.freq_jitter), 1.0) * step[None] * (u - 0.5)
            fj = np.where(fj < lo, 2 * lo - fj, fj)
            fj = np.where(fj > hi, 2 * hi - fj, fj)
            fj = np.sort(np.round(fj / 1e6) * 1e6, axis=1)
            for d, row in zip(ds, fj):
                d["frequencies_hz"] = [float(x) for x in row]


def design_profile(profile: Profile, design: dict[str, Any]) -> Profile:
    """The profile of one manifest design (its own frequencies / coefficient offset, if the manifest gives them)."""
    from dataclasses import replace
    kw: dict[str, Any] = {}
    if design.get("frequencies_hz"):
        fr = [float(x) for x in design["frequencies_hz"]]
        if len(fr) != profile.n_freq:
            raise ValueError(f"{design.get('id')}: {len(fr)} frequencies, the profile has {profile.n_freq}")
        kw["frequencies_hz"] = fr
    if design.get("coeff_offset") is not None:
        kw["coeff_offset"] = int(design["coeff_offset"])
    return replace(profile, **kw) if kw else profile


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    """JSON; with per-design labels (many numbers) one design per line instead of one number per line."""
    if any(d.get("labels") for d in manifest["designs"]):
        head = json.dumps({k: v for k, v in manifest.items() if k != "designs"}, indent=1)
        body = ",\n".join("  " + json.dumps(d) for d in manifest["designs"])
        text = head[: head.rindex("}")].rstrip() + ',\n "designs": [\n' + body + "\n ]\n}\n"
    else:
        text = json.dumps(manifest, indent=1)
    Path(path).write_text(text, encoding="utf-8")


def read_manifest(path: str | Path) -> dict[str, Any]:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if m.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{path}: not a datagen manifest")
    return m


def design_label_map(design: dict[str, Any], profile: Profile) -> dict[int, list[int]]:
    """{frequency_index: sorted excitation indices} to simulate for a manifest design (default: everything)."""
    lab = design.get("labels")
    if not lab:
        full = list(range(profile.n_exc))
        return {f: full for f in range(profile.n_freq)}
    return {int(f): sorted(int(e) for e in es) for f, es in lab.items()}
