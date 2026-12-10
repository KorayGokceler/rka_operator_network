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
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

from ..geometry.morph import PARAMS, PARAM_NAMES
from .profiles import Profile

MANIFEST_FORMAT = "rka-datagen-manifest"
SPLITS = ("train", "val", "test", "ood")

__all__ = ["sobol_points", "plan_designs", "write_manifest", "read_manifest", "design_label_map",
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


def plan_designs(profile: Profile, n_train: int = 210, n_val: int = 45, n_test: int = 45, n_ood: int = 30,
                 seed: int = 0, ood_margin: float = 0.3, frac_exc: float = 1.0, frac_freq: float = 1.0,
                 n_test_full: int | None = None, validate: Callable[[dict[str, float]], bool] | None = None,
                 id_offset: int = 0) -> dict[str, Any]:
    """Build the manifest dict.

    In-range designs: scrambled Sobol over the box [lo, hi]^P, split by design into train/val/test with a
    seeded permutation (every split is then a space-filling subsample).  OOD designs: Sobol points of the box
    expanded by ``ood_margin`` x width on each side, keeping only points OUTSIDE the original box.
    ``frac_exc`` / ``frac_freq`` give train/val designs a random subset of excitations / frequencies (seeded per
    design); test and ood designs are fully simulated; ``n_test_full`` limits the fully simulated test designs
    to the first n (the rest follow the train policy).  ``validate(params) -> bool`` (optional) rejects invalid
    geometries; rejected points are listed in ``rejected`` and skipped (the Sobol sequence continues).
    """
    lo = np.array([p.lo for p in PARAMS])
    hi = np.array([p.hi for p in PARAMS])
    P = lo.size
    n_in = n_train + n_val + n_test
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
            n_try *= 2

    x_in = draw(n_in, seed, lo, hi, False)
    w = hi - lo
    x_ood = (draw(n_ood, seed + 1, lo - ood_margin * w, hi + ood_margin * w, True)
             if n_ood else np.zeros((0, P)))
    rng = np.random.default_rng(seed + 2)
    perm = rng.permutation(n_in)
    split_of = np.empty(n_in, dtype=object)
    split_of[perm[:n_train]] = "train"
    split_of[perm[n_train:n_train + n_val]] = "val"
    split_of[perm[n_train + n_val:]] = "test"
    designs: list[dict[str, Any]] = []
    k_test = 0
    for i in range(n_in):
        sp = str(split_of[i])
        subset = None
        if sp in ("train", "val"):
            subset = _subset(np.random.default_rng([seed, 10, i]), profile.n_freq, profile.n_exc, frac_freq, frac_exc)
        elif sp == "test":
            if n_test_full is not None and k_test >= n_test_full:
                subset = _subset(np.random.default_rng([seed, 10, i]), profile.n_freq, profile.n_exc,
                                 frac_freq, frac_exc)
            k_test += 1
        designs.append({"id": f"d{id_offset + i:06d}", "params": x_in[i].tolist(), "split": sp, "valid": True,
                        "labels": subset})
    for j in range(x_ood.shape[0]):
        designs.append({"id": f"d{id_offset + n_in + j:06d}", "params": x_ood[j].tolist(), "split": "ood",
                        "valid": True, "labels": None})
    return {
        "format": MANIFEST_FORMAT, "format_version": 1, "profile": profile.to_dict(),
        "param_names": list(PARAM_NAMES), "param_lo": lo.tolist(), "param_hi": hi.tolist(),
        "seed": seed, "ood_margin": ood_margin,
        "policy": {"frac_exc": frac_exc, "frac_freq": frac_freq, "n_test_full": n_test_full},
        "n_rejected": len(rejected), "rejected": rejected[:200],
        "designs": designs,
    }


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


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
