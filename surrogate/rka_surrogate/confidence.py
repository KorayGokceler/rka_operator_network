"""Calibrated confidence of the surrogate's predictions: locally scaled split conformal prediction, grouped by design.

    python -m rka_surrogate.confidence --run runs/abupt --eval-splits test ood      # writes <run>/confidence.json

Why this method, what it guarantees and the measured results: docs/research/confidence.md. In short:

1. *Local scale* u(x) > 0: a small ridge regression of log|error| on quantities known at inference: the spread of the
   prediction (deep-ensemble members, or anchor draws of an AB-UPT model), the shape of the predicted curve (level below
   the peak, slope, nulls), frequency, polarisation, angle and the distance to the training designs. More spread or more
   distance can never lower u (non-negative coefficients).
2. *Conformal calibration* on designs the model did not train on: scores s = |error| / u. The design is the
   exchangeable unit, not the angle: the angles and frequencies of one design are strongly dependent, so 40 designs x
   546 points are 40 samples, not 21840. Hierarchical conformal prediction (Lee, Barber, Willett, arXiv 2306.06342)
   weights each of the N_k scores of design k by 1 / ((K + 1) N_k) and leaves the mass 1 / (K + 1) at infinity.
3. Results for a new prediction: an error bar per angle (dB), an upper bound on the RMS dB error of the curve and on the
   relative L2 error of the surface current, and the *confidence score* = the conformal probability that the RMS error
   of the curve stays below a tolerance. It cannot exceed K / (K + 1): few calibration designs = no high confidence.
4. *Domain check*: conformal guarantees hold for designs like the calibration designs only. A design farther from the
   training set than every calibration design, or a frequency that was not calibrated, is reported as "outside".

u is cross-fitted over folds of designs, so that no score uses a scale fitted on its own design. Everything here is
numpy / scipy; only the collection of predictions from a run (`collect_run`) needs PyTorch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

FORMAT = "rka-confidence"
VERSION = 1
FILE_NAME = "confidence.json"
THRESH_DBSM = -80.0            # entries whose label lies below are not counted (the rms_db metric)
TOLERANCES_DB = (1.0, 2.0, 3.0, 5.0)
DEFAULT_TOL_DB = 3.0           # a factor 2 in power
MIN_DESIGNS = 5
HIGH, MEDIUM = 0.8, 0.5        # levels of the confidence score
FREQ_RTOL = 0.02               # a frequency within 2 % of a calibrated one counts as calibrated
MAX_SCORES = 1500


# ================================================================================================ data
@dataclass
class CurrentSample:
    """Surface current of one excitation: relative L2 error of the RWG coefficients (label) and its spread."""
    phi_deg: float
    rel_err: float = float("nan")
    spread: Optional[float] = None


@dataclass
class Curve:
    """Co-polar monostatic cut of one (design, frequency, transmit polarisation)."""
    design: str
    freq_hz: float
    pol: int
    phi_deg: np.ndarray
    pred_db: np.ndarray
    spread_db: Optional[np.ndarray] = None
    label_db: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None            # labelled angles
    dist: float = float("nan")                   # `train_distance`; NaN: family without parameters
    currents: list = field(default_factory=list)

    def valid(self) -> np.ndarray:
        lab = np.asarray(self.label_db, float)
        ok = np.isfinite(lab) & (np.nan_to_num(lab, nan=-999.0) > THRESH_DBSM)
        return ok if self.mask is None else ok & np.asarray(self.mask, bool)

    def errors(self) -> np.ndarray:
        """|dB error| at the valid angles."""
        v = self.valid()
        return np.abs(np.asarray(self.pred_db, float)[v] - np.asarray(self.label_db, float)[v])

    def rms(self) -> float:
        e = self.errors()
        return float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")


def train_distance(params, train: np.ndarray, lo, hi, k: int = 3) -> float:
    """Mean distance to the k nearest training designs, every parameter scaled by its range."""
    train = np.asarray(train, float)
    if train.size == 0 or np.size(params) == 0:
        return float("nan")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = np.where(hi > lo, hi - lo, 1.0)
    d = np.sqrt((((train - np.asarray(params, float)) / span) ** 2).sum(1))
    return float(np.sort(d)[: min(k, d.size)].mean())


# ================================================================================================ features
def _log(x, eps: float = 0.05):
    return np.log(np.maximum(np.asarray(x, float), 0.0) + eps)


def _level(pred_db) -> np.ndarray:
    return np.maximum(np.asarray(pred_db, float), -120.0)


def _slope(p: np.ndarray) -> np.ndarray:
    return np.abs(np.gradient(p)) if p.size > 1 else np.zeros_like(p)


def _dip(p: np.ndarray, half: int = 3) -> np.ndarray:
    """Level relative to the mean over +- `half` samples: strongly negative in a null."""
    k = np.ones(2 * half + 1)
    return p - np.convolve(p, k, "same") / np.convolve(np.ones_like(p), k, "same")


# name -> monotone (coefficient >= 0)
POINT_FEATURES = {"spread": True, "spread_curve": True, "dist": True, "rel_peak": False, "slope": False, "dip": False,
                  "level": False, "freq": False, "pol": False, "cos": False, "cos2": False}
CURVE_FEATURES = {"spread_curve": True, "dist": True, "rough": False, "std": False, "level": False, "freq": False,
                  "pol": False}
CURRENT_FEATURES = {"spread": True, "dist": True, "rel_peak": False, "dip": False, "freq": False, "pol": False,
                    "cos": False, "cos2": False}


def point_features(c: Curve) -> np.ndarray:
    p = _level(c.pred_db)
    ph = np.deg2rad(np.asarray(c.phi_deg, float))
    s = np.zeros_like(p) if c.spread_db is None else np.asarray(c.spread_db, float)
    one = np.ones_like(p)
    f = dict(spread=_log(s), spread_curve=one * _log(np.sqrt(np.mean(s ** 2))), dist=one * _log(np.nan_to_num(c.dist)),
             rel_peak=p - p.max(), slope=_log(_slope(p)), dip=_dip(p), level=one * p.mean(),
             freq=one * math.log(c.freq_hz), pol=one * c.pol, cos=np.cos(ph), cos2=np.cos(2 * ph))
    return np.stack([f[k] for k in POINT_FEATURES], 1)


def curve_features(c: Curve) -> np.ndarray:
    p = _level(c.pred_db)
    s = np.zeros_like(p) if c.spread_db is None else np.asarray(c.spread_db, float)
    f = dict(spread_curve=_log(np.sqrt(np.mean(s ** 2))), dist=_log(np.nan_to_num(c.dist)), rough=_log(_slope(p).mean()),
             std=p.std(), level=p.mean(), freq=math.log(c.freq_hz), pol=c.pol)
    return np.array([[float(f[k]) for k in CURVE_FEATURES]])


def current_features(c: Curve, phi_deg: float, spread: Optional[float]) -> np.ndarray:
    p, phi = _level(c.pred_db), np.asarray(c.phi_deg, float)
    ph = math.radians(phi_deg)
    f = dict(spread=_log(spread or 0.0, 0.01), dist=_log(np.nan_to_num(c.dist)),
             rel_peak=np.interp(phi_deg, phi, p) - p.max(), dip=np.interp(phi_deg, phi, _dip(p)),
             freq=math.log(c.freq_hz), pol=c.pol, cos=math.cos(ph), cos2=math.cos(2 * ph))
    return np.array([[float(f[k]) for k in CURRENT_FEATURES]])


# ================================================================================================ scale + conformal
class ScaleModel:
    """u(x) = exp(b0 + b . z(x)): weighted ridge regression of log|error|, monotone features with b >= 0."""

    def __init__(self, mu, sd, zlo, zhi, coef, monotone):
        self.mu, self.sd, self.zlo, self.zhi, self.coef = (np.asarray(a, float) for a in (mu, sd, zlo, zhi, coef))
        self.monotone = np.asarray(monotone, bool)

    @classmethod
    def fit(cls, X: np.ndarray, err: np.ndarray, w: np.ndarray, monotone: Sequence[bool], alpha: float = 1.0,
            eps: float = 1e-6) -> "ScaleModel":
        from scipy.optimize import lsq_linear
        w = np.asarray(w, float)
        mu = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
        sd = np.where(sd > 1e-9 * (1.0 + np.abs(mu)), sd, np.inf)               # constant column: z = 0
        Z = (X - mu) / sd
        A = np.concatenate([Z, np.ones((len(Z), 1))], 1)
        y = np.log(np.asarray(err, float) + eps)
        R = alpha * np.eye(A.shape[1])
        R[-1, -1] = 1e-9
        L = np.linalg.cholesky(A.T @ (A * w[:, None]) + R)                       # normal equations -> small LSQ problem
        lb = np.where(np.append(np.asarray(monotone, bool), False), 0.0, -np.inf)
        coef = lsq_linear(L.T, np.linalg.solve(L, A.T @ (w * y)), bounds=(lb, np.inf)).x
        return cls(mu, sd, Z.min(0), Z.max(0), coef, monotone)

    def log_u(self, X: np.ndarray) -> np.ndarray:
        # no extrapolation, except that more spread / distance than ever seen keeps raising u
        Z = (np.asarray(X, float) - self.mu) / self.sd
        Z = np.maximum(Z, self.zlo)
        Z = np.where(self.monotone, Z, np.minimum(Z, self.zhi))
        return Z @ self.coef[:-1] + self.coef[-1]

    def to_dict(self) -> dict:
        return dict(mu=self.mu.tolist(), sd=[None if not np.isfinite(s) else float(s) for s in self.sd],
                    zlo=self.zlo.tolist(), zhi=self.zhi.tolist(), coef=self.coef.tolist(), monotone=self.monotone.tolist())

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleModel":
        return cls(d["mu"], [np.inf if s is None else s for s in d["sd"]], d["zlo"], d["zhi"], d["coef"], d["monotone"])


def _group_index(groups) -> tuple[np.ndarray, int]:
    _, gi = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return gi, int(gi.max()) + 1


class HierarchicalConformal:
    """Weighted distribution of the scores of K groups; the missing mass 1 / (K + 1) sits at infinity."""

    def __init__(self, scores, cum, n_groups: int):
        self.scores, self.cum, self.n_groups = np.asarray(scores, float), np.asarray(cum, float), int(n_groups)

    @classmethod
    def fit(cls, scores: np.ndarray, groups) -> "HierarchicalConformal":
        gi, K = _group_index(groups)
        w = 1.0 / ((K + 1) * np.bincount(gi, minlength=K)[gi])
        o = np.argsort(scores, kind="stable")
        s, c = np.asarray(scores, float)[o], np.cumsum(w[o])
        if s.size > MAX_SCORES:                  # a subset of the steps: quantiles only grow, probabilities only shrink
            keep = np.unique(np.linspace(0, s.size - 1, MAX_SCORES).round().astype(int))
            s, c = s[keep], c[keep]
        return cls(s, c, K)

    def quantile(self, level: float) -> float:
        """Smallest q with P(score <= q) >= level (inf if the K groups cannot support the level)."""
        i = int(np.searchsorted(self.cum, level - 1e-9, side="left"))
        return float(self.scores[i]) if i < self.scores.size else float("inf")

    def prob(self, t) -> np.ndarray:
        """Conformal probability of score <= t; at most K / (K + 1)."""
        i = np.searchsorted(self.scores, np.asarray(t, float), side="right")
        return np.concatenate([[0.0], self.cum])[i]

    def to_dict(self) -> dict:
        return dict(scores=[float(f"{x:.6g}") for x in self.scores], cum=[float(f"{x:.9g}") for x in self.cum],
                    n_groups=self.n_groups)

    @classmethod
    def from_dict(cls, d: dict) -> "HierarchicalConformal":
        return cls(d["scores"], d["cum"], d["n_groups"])


class ErrorModel:
    """Conformalised error scale of one error kind: |error| <= quantile(level) * u(x)."""

    def __init__(self, scales: list[ScaleModel], conformal: HierarchicalConformal):
        self.scales, self.conformal = scales, conformal

    @classmethod
    def fit(cls, X, err, groups, monotone, folds: int = 5, seed: int = 0) -> "ErrorModel":
        X, err = np.asarray(X, float), np.asarray(err, float)
        gi, K = _group_index(groups)
        if K < 2:
            raise ValueError("kalibrasyon için en az 2 tasarım gerekir")
        w = 1.0 / np.bincount(gi, minlength=K)[gi]                                   # every design counts the same
        eps = 0.05 * float(np.median(err)) + 1e-12
        F = min(folds, K)
        fold = np.random.default_rng(seed).permutation(K) % F
        scales, s = [], np.empty_like(err)
        for k in range(F):
            out = fold[gi] == k
            m = ScaleModel.fit(X[~out], err[~out], w[~out], monotone, eps=eps)
            scales.append(m)
            s[out] = err[out] / np.exp(m.log_u(X[out]))
        return cls(scales, HierarchicalConformal.fit(s, gi))

    def scale(self, X) -> np.ndarray:
        """Geometric mean of the fold models."""
        return np.exp(np.mean([m.log_u(X) for m in self.scales], 0))

    def bound(self, X, level: float) -> np.ndarray:
        return self.conformal.quantile(level) * self.scale(X)

    def prob_within(self, X, tol: float) -> np.ndarray:
        return self.conformal.prob(tol / self.scale(X))

    def to_dict(self) -> dict:
        return dict(scales=[m.to_dict() for m in self.scales], conformal=self.conformal.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "ErrorModel":
        return cls([ScaleModel.from_dict(m) for m in d["scales"]], HierarchicalConformal.from_dict(d["conformal"]))


# ================================================================================================ calibration
def _f(x) -> Optional[float]:
    x = float(x)
    return x if math.isfinite(x) else None


class Calibration:
    """All a consumer needs to attach a confidence to a prediction; stored as <run>/confidence.json."""

    def __init__(self, point: ErrorModel, curve: ErrorModel, current: Optional[ErrorModel], info: dict):
        self.point, self.curve, self.current, self.info = point, curve, current, info

    # ---- fit / store
    @classmethod
    def fit(cls, curves: Sequence[Curve], info: Optional[dict] = None, folds: int = 5) -> "Calibration":
        curves = [c for c in curves if c.valid().any()]
        designs = sorted({c.design for c in curves})
        if len(designs) < MIN_DESIGNS:
            raise ValueError(f"Güven kalibrasyonu için en az {MIN_DESIGNS} doğrulama tasarımı gerekir (bulunan: {len(designs)}).")
        if len({c.spread_db is None for c in curves}) != 1:
            raise ValueError("a calibration set needs a spread for every curve or for none")
        X, e, g = [], [], []
        for c in curves:
            X.append(point_features(c)[c.valid()]), e.append(c.errors()), g.append(np.full(e[-1].size, c.design, object))
        point = ErrorModel.fit(np.concatenate(X), np.concatenate(e), np.concatenate(g), list(POINT_FEATURES.values()), folds)
        curve = ErrorModel.fit(np.concatenate([curve_features(c) for c in curves]), [c.rms() for c in curves],
                               [c.design for c in curves], list(CURVE_FEATURES.values()), folds)
        cur = [(c, s) for c in curves for s in c.currents if np.isfinite(s.rel_err)]
        current = None
        if len({c.design for c, _ in cur}) >= MIN_DESIGNS:
            current = ErrorModel.fit(np.concatenate([current_features(c, s.phi_deg, s.spread) for c, s in cur]),
                                     [s.rel_err for _, s in cur], [c.design for c, _ in cur],
                                     list(CURRENT_FEATURES.values()), folds)
        d = np.array([next(c.dist for c in curves if c.design == i) for i in designs], float)
        inf = dict(n_designs=len(designs), n_curves=len(curves), n_currents=len(cur),
                   frequencies_hz=sorted({float(c.freq_hz) for c in curves}),
                   max_dist=float(d.max()) if np.isfinite(d).all() else None, has_spread=curves[0].spread_db is not None)
        return cls(point, curve, current, {**(info or {}), **inf})

    def to_dict(self) -> dict:
        return dict(format=FORMAT, version=VERSION, info=self.info, point=self.point.to_dict(), curve=self.curve.to_dict(),
                    current=self.current.to_dict() if self.current else None)

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        if d.get("format") != FORMAT or d.get("version") != VERSION:
            raise ValueError("not a confidence calibration of this version")
        return cls(ErrorModel.from_dict(d["point"]), ErrorModel.from_dict(d["curve"]),
                   ErrorModel.from_dict(d["current"]) if d.get("current") else None, d["info"])

    def save(self, path) -> str:
        path = Path(path)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
        return str(path)

    @classmethod
    def load(cls, path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- use
    @property
    def band_level(self) -> float:
        """0.9 where the number of designs supports it (K >= 9), else 0.8 (K >= 4)."""
        return 0.9 if self.info["n_designs"] >= 9 else 0.8

    def domain(self, c: Curve) -> list[str]:
        """Why the calibration does not apply to this prediction: [] | "shape" | "frequency"."""
        out = []
        md = self.info.get("max_dist")
        if md is not None and np.isfinite(c.dist) and c.dist > md * (1 + 1e-9):
            out.append("shape")
        f = np.asarray(self.info["frequencies_hz"], float)
        if np.min(np.abs(f / c.freq_hz - 1.0)) > FREQ_RTOL:
            out.append("frequency")
        return out

    def assess(self, c: Curve, current_phi: Optional[float] = None, current_spread: Optional[float] = None) -> dict:
        """JSON-ready confidence of one predicted curve (and of the current at `current_phi`)."""
        if (c.spread_db is not None) != bool(self.info["has_spread"]):
            raise ValueError("the prediction and its calibration use different spread sources")
        lv = self.band_level
        Xc = curve_features(c)
        reasons = self.domain(c)
        prob = [[t, round(float(self.curve.prob_within(Xc, t)[0]), 4)] for t in TOLERANCES_DB]
        score = dict(map(tuple, prob))[DEFAULT_TOL_DB]
        cur = None
        if self.current is not None and current_phi is not None:
            b = self.current.bound(current_features(c, current_phi, current_spread), lv)[0]
            cur = dict(phi_deg=float(current_phi), rel_err_bound=_f(b))
        return dict(score=score, tol_db=DEFAULT_TOL_DB, level=score_level(score, reasons), outside=reasons,
                    prob_within=prob, band_level=lv, band_db=[_f(x) for x in self.point.bound(point_features(c), lv)],
                    rms_bound_db=_f(self.curve.bound(Xc, lv)[0]), current=cur, dist=_f(c.dist),
                    max_dist=self.info.get("max_dist"), n_designs=self.info["n_designs"])


def score_level(score: float, outside: Sequence[str] = ()) -> str:
    return "outside" if outside else "high" if score >= HIGH else "medium" if score >= MEDIUM else "low"


# ================================================================================================ check on held-out designs
def evaluate(cal: Calibration, curves: Sequence[Curve], level: Optional[float] = None) -> dict:
    """Does the calibration hold on labelled designs it has not seen? Coverages are means over the designs.
    `raw_spread_coverage`: the uncalibrated +-1.645 std band of the spread, for comparison."""
    lv = level or cal.band_level
    curves = [c for c in curves if c.valid().any()]
    per: dict[str, dict[str, list]] = {}
    width, su, se, scores, rms = [], [], [], [], []
    tolp = {t: [] for t in TOLERANCES_DB}
    for c in curves:
        v, e = c.valid(), c.errors()
        b = cal.point.bound(point_features(c), lv)[v]
        r = per.setdefault(c.design, {k: [] for k in ("point", "curve", "current", "raw")})
        r["point"].append(np.mean(e <= b))
        r["curve"].append(c.rms() <= cal.curve.bound(curve_features(c), lv)[0])
        if c.spread_db is not None:
            r["raw"].append(np.mean(e <= 1.645 * np.asarray(c.spread_db)[v]))
        for s in c.currents:
            if cal.current is not None and np.isfinite(s.rel_err):
                r["current"].append(s.rel_err <= cal.current.bound(current_features(c, s.phi_deg, s.spread), lv)[0])
        width.append(np.median(b)), su.append(b), se.append(e), rms.append(c.rms())
        scores.append(cal.curve.scale(curve_features(c))[0])
        for t in TOLERANCES_DB:
            tolp[t].append(float(cal.curve.prob_within(curve_features(c), t)[0]))

    def cov(k):
        x = [np.mean(r[k]) for r in per.values() if len(r[k])]
        return float(np.mean(x)) if x else None

    from scipy.stats import spearmanr

    def rank(a, b):
        return _f(spearmanr(a, b).statistic) if len(a) > 2 and np.ptp(a) > 0 and np.ptp(b) > 0 else None
    rms = np.array(rms)
    best = np.argsort(scores, kind="stable")[: max(1, len(scores) // 2)]
    return dict(n_designs=len(per), n_curves=len(curves), level=lv, coverage_point=cov("point"),
                coverage_curve=cov("curve"), coverage_current=cov("current"), raw_spread_coverage=cov("raw"),
                median_halfwidth_db=float(np.median(width)), rms_db=float(np.sqrt(np.mean(rms ** 2))),
                rms_db_confident_half=float(np.sqrt(np.mean(rms[best] ** 2))),
                spearman_point=rank(np.concatenate(su), np.concatenate(se)), spearman_curve=rank(scores, rms),
                outside_fraction=float(np.mean([bool(cal.domain(c)) for c in curves])),
                reliability=[dict(tol_db=t, predicted=float(np.mean(p)), observed=float(np.mean(rms <= t)))
                             for t, p in tolp.items()])


def cross_check(curves: Sequence[Curve], folds: int = 5, seed: int = 0) -> Optional[dict]:
    """`evaluate` without extra labelled designs: calibrate on 4/5 of the calibration designs, check on the rest, average
    over the folds. None below 10 designs."""
    curves = [c for c in curves if c.valid().any()]
    ids = sorted({c.design for c in curves})
    K = len(ids)
    if K < 2 * MIN_DESIGNS:
        return None
    lv = 0.9 if K - math.ceil(K / folds) >= 9 else 0.8
    fold = dict(zip(ids, np.random.default_rng(seed).permutation(K) % folds))
    parts = [evaluate(Calibration.fit([c for c in curves if fold[c.design] != k]),
                      [c for c in curves if fold[c.design] == k], lv) for k in range(folds)]
    n = np.array([q["n_designs"] for q in parts], float)

    def mean(k):
        ok = [i for i, q in enumerate(parts) if q[k] is not None]
        return float(np.average([parts[i][k] for i in ok], weights=n[ok])) if ok else None
    return dict(n_designs=K, level=lv, **{k: mean(k) for k in ("coverage_point", "coverage_curve", "coverage_current",
                                                              "median_halfwidth_db", "spearman_curve")})


# ================================================================================================ predictions of a run
def run_members(run: str) -> list[str]:
    """The run itself first, then the other members of its deep ensemble (<exp>/m0, m1, ...)."""
    from .inference import member_dirs
    p = Path(run)
    subs = member_dirs(str(p))
    if subs != [str(p)]:
        return subs
    if re.fullmatch(r"m\d+", p.name):
        return [str(p)] + [s for s in member_dirs(str(p.parent)) if Path(s).name != p.name]
    return [str(p)]


def spread_source(members: Sequence[str], abupt: bool, draws: int = 4) -> dict:
    """Where the spread of a prediction comes from: ensemble members if there are any, else the anchor draws of an
    AB-UPT model, else none (the scale then rests on the curve and the distance features)."""
    if len(members) > 1:
        return {"kind": "members", "n": len(members)}
    return {"kind": "anchor_draws", "n": draws} if abupt and draws > 1 else {"kind": "none", "n": 1}


def fingerprint(paths: Sequence[str]) -> str:
    """Identity of the checkpoints: a calibration is valid for these weights only."""
    from .train import find_checkpoint
    h = hashlib.sha1()
    for p in paths:
        with open(find_checkpoint(p), "rb") as f:
            while b := f.read(1 << 22):
                h.update(b)
    return h.hexdigest()[:16]


def spread_db(sigmas: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """Std of the dBsm values over members / draws; None for a single prediction."""
    from .metrics import dbsm
    return np.std([dbsm(s) for s in sigmas], axis=0) if len(sigmas) > 1 else None


def current_spread(coefs: np.ndarray) -> Optional[float]:
    """sqrt(mean_m ||I_m - mean||^2) / ||I_0|| of one excitation, coefs (M, N); None for M = 1."""
    if len(coefs) < 2:
        return None
    d = np.sqrt(np.mean(np.sum(np.abs(coefs - coefs.mean(0)) ** 2, -1)))
    return float(d / max(np.linalg.norm(coefs[0]), 1e-300))


def pick_excitations(cidx: np.ndarray, pol: np.ndarray, p: int, n: int) -> np.ndarray:
    """Up to n stored-current excitations of polarisation p, evenly spread over the angles."""
    c = np.asarray(cidx)[np.asarray(pol)[cidx] == p]
    return c if c.size <= n else c[np.linspace(0, c.size - 1, n).round().astype(int)]


def collect_run(run: str, splits: Sequence[str], shards=None, device: str = "cpu", draws: int = 4,
                currents_per_curve: int = 4, max_designs: Optional[int] = None,
                progress: Callable[[str], None] = lambda s: None) -> tuple[dict[str, list[Curve]], dict]:
    """Labelled curves of a run on dataset splits ({split: curves}) and the calibration info (training parameters,
    spread source, checkpoint fingerprint)."""
    import torch

    from .data import RcsDataset, collate, to_device
    from .inference import (abupt_draw_batches, inference_data_cfg, is_abupt, load_model, model_forward,
                            strip_query_keys)
    from .metrics import dbsm
    from .routing import _sub_item
    members = run_members(run)
    models, cfgs = zip(*[load_model(m, device) for m in members])
    src = spread_source(members, is_abupt(cfgs[0].get("model")), draws)
    dcfgs = [dict(inference_data_cfg(c), label_fraction=1.0, preload=False) for c in cfgs]
    shards = shards or dcfgs[0]["shards"]
    n_draws = src["n"] if src["kind"] == "anchor_draws" else 1
    tr = RcsDataset(shards, dcfgs[0], splits=dcfgs[0].get("train_splits") or ["train"], mode="none")
    P = [d["params"] for d in tr.designs]
    info0 = tr.info
    has_p = all(p is not None and p.size for p in P) and info0.param_lo is not None
    P = np.stack(P) if has_p else np.zeros((0, 0))
    lo, hi = (info0.param_lo, info0.param_hi) if has_p else (np.zeros(0), np.zeros(0))
    out: dict[str, list[Curve]] = {}
    for sp in splits:
        dss = [RcsDataset(shards, c, splits=[sp], mode="eval", with_coefficients=False) for c in dcfgs]
        ds = dss[0]
        pol, phi = ds.exc_pol, ds.exc_phi
        keep = set(range(len(ds.designs)))
        if max_designs and len(keep) > max_designs:
            keep = set(np.linspace(0, len(ds.designs) - 1, max_designs).round().astype(int).tolist())
        curves = out.setdefault(sp, [])
        for i, (d, f) in enumerate(ds.items):
            if d not in keep:
                continue
            des = ds.designs[d]
            have = des["coef_idx"][des["coef_have"][f]]
            sel = np.concatenate([pick_excitations(have, pol, p, currents_per_curve) for p in np.unique(pol)]) \
                if have.size and currents_per_curve else np.zeros(0, int)
            sig, coef = [], []
            with torch.no_grad():
                for m, dsm, dc in zip(models, dss, dcfgs):
                    it = dsm[i]
                    b = to_device(strip_query_keys(collate([it])), device)
                    bs = to_device(strip_query_keys(collate([_sub_item(it, sel)])), device) if sel.size else None
                    for bj in (abupt_draw_batches(b, dc, n_draws, [des["id"]]) if n_draws > 1 else [b]):
                        sig.append(model_forward(m, bj, return_coefficients=False)["sigma"][0].float().cpu().numpy())
                    if bs is not None:
                        for bj in (abupt_draw_batches(bs, dc, n_draws, [des["id"]]) if n_draws > 1 else [bs]):
                            coef.append(m.predict_coefficients(bj)[0].cpu().numpy())
            cop = [np.take_along_axis(s, pol[:, None], 1)[:, 0] for s in sig]
            lab = dbsm(np.take_along_axis(des["sigma"][f], pol[:, None], 1)[:, 0])
            spr = spread_db(cop)
            dist = train_distance(des["params"], P, lo, hi) if has_p else float("nan")
            g = ds._file(des["path"])["designs"][des["id"]]
            for p in np.unique(pol):
                e = np.flatnonzero(pol == p)
                e = e[np.argsort(phi[e], kind="stable")]
                cur = []
                for j in np.flatnonzero(pol[sel] == p) if sel.size else []:
                    s = int(np.flatnonzero(des["coef_idx"] == sel[j])[0])
                    T = np.asarray(g["coeff_re"][f, s]) + 1j * np.asarray(g["coeff_im"][f, s])
                    nt = np.linalg.norm(T)
                    I = np.stack([c[j] for c in coef])
                    if np.isfinite(nt) and nt > 0:
                        cur.append(CurrentSample(float(phi[sel[j]]), float(np.linalg.norm(I[0] - T) / nt), current_spread(I)))
                curves.append(Curve(des["id"], float(des["freqs"][f]), int(p), phi[e], dbsm(cop[0][e]),
                                    None if spr is None else spr[e], lab[e], des["mask"][f][e], dist, cur))
            progress(f"{sp}: {i + 1}/{len(ds.items)}")
    info = dict(train_params=P.tolist(), param_lo=np.asarray(lo).tolist(), param_hi=np.asarray(hi).tolist(),
                spread=src, fingerprint=fingerprint(members), pipeline="dataset")
    return out, info


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Calibrate the confidence of a trained run on designs it was not trained on.")
    ap.add_argument("--run", required=True, help="run directory (deep ensemble: the directory with m0, m1, ... or a member)")
    ap.add_argument("--shards", default=None, help="default: data.shards of the run")
    ap.add_argument("--calib-splits", nargs="+", default=["val"])
    ap.add_argument("--eval-splits", nargs="*", default=[], help="labelled splits to check the coverage on (test ood)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--draws", type=int, default=4, help="anchor draws of a single AB-UPT model")
    ap.add_argument("--max-designs", type=int, default=None, help="per split")
    ap.add_argument("--out", default=None, help=f"default: <run>/{FILE_NAME} (of the first member)")
    a = ap.parse_args(argv)
    if set(a.calib_splits) & set(a.eval_splits):
        ap.error("a split cannot be used for the calibration and for its check")
    data, info = collect_run(a.run, [*a.calib_splits, *a.eval_splits], a.shards, a.device, a.draws,
                             max_designs=a.max_designs, progress=lambda s: print(f"\r[confidence] {s}   ", end="", flush=True))
    print()
    cal = Calibration.fit([c for s in a.calib_splits for c in data[s]], dict(info, calib_splits=a.calib_splits))
    cal.info["cross_check"] = cross_check([c for s in a.calib_splits for c in data[s]])
    cal.info["check"] = {s: evaluate(cal, data[s]) for s in a.eval_splits}
    path = cal.save(a.out or os.path.join(run_members(a.run)[0], FILE_NAME))
    print(f"[confidence] {cal.info['n_designs']} designs, spread: {info['spread']} -> {path}")
    for s, r in cal.info["check"].items():
        print(f"[confidence] {s}: " + json.dumps(r))
    return cal.info


if __name__ == "__main__":
    main()
