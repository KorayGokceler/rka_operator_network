"""Real-coded genetic algorithm with bounds and constraints. NumPy only; the caller evaluates the designs.

    ga = Genetic(lo, hi, size=24, seed=0, start=[x0])
    while ...:
        X = ga.ask()                       # (n, d) new designs of this generation
        ga.tell(X, score, violation)       # smaller score is better; violation > 0: not allowed

Deb's rules rank the designs: an allowed one beats one that is not, two allowed ones by score, two others by violation.
Selection by tournament, simulated binary crossover, polynomial mutation, and the best designs survive (elitism). The
first population is a Latin hypercube plus the given start designs. ``valid`` is a cheap test for designs that cannot be
built: they are drawn again and never evaluated.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np


class NoDesign(ValueError):
    """The rules leave (almost) nothing of the search box."""


def elite_size(size: int) -> int:
    """A third of the population survives: best on 34-parameter test functions with 300 - 1000 evaluations."""
    return max(1, size // 3)


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    u = (rng.random((n, d)) + np.arange(n)[:, None]) / max(n, 1)
    for j in range(d):
        u[:, j] = rng.permutation(u[:, j])
    return u


class Genetic:
    def __init__(self, lo: Sequence[float], hi: Sequence[float], size: int = 16, seed: int = 0,
                 start: Sequence[Sequence[float]] = (), valid: Optional[Callable[[np.ndarray], bool]] = None,
                 eta_cross: float = 10.0, eta_mut: float = 15.0, p_cross: float = 0.9, elite: Optional[int] = None):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        if self.lo.shape != self.hi.shape or self.lo.ndim != 1 or not self.lo.size or np.any(self.hi <= self.lo):
            raise ValueError("bounds: lo < hi for every variable")
        if size < 4:
            raise ValueError("size >= 4")
        self.size, self.d = int(size), self.lo.size
        self.rng = np.random.default_rng(seed)
        self.valid = valid or (lambda x: True)
        self.eta_c, self.eta_m, self.p_c = float(eta_cross), float(eta_mut), float(p_cross)
        self.elite = elite_size(self.size) if elite is None else int(elite)
        self.start = [self._unit(x) for x in start]
        self.U = np.zeros((0, self.d))               # population in the unit cube, best first
        self.score, self.violation = np.zeros(0), np.zeros(0)
        self.generation = 0

    def _unit(self, x: Sequence[float]) -> np.ndarray:
        return np.clip((np.asarray(x, float) - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def decode(self, U: np.ndarray) -> np.ndarray:
        return np.clip(self.lo + U * (self.hi - self.lo), self.lo, self.hi)

    def _ok(self, u: np.ndarray) -> bool:
        return bool(self.valid(self.decode(u)))

    def _random_valid(self, tries: int = 400) -> np.ndarray:
        for _ in range(tries):
            u = self.rng.random(self.d)
            if self._ok(u):
                return u
        raise NoDesign("no valid design found inside the bounds")

    def _tournament(self) -> np.ndarray:
        return self.U[min(self.rng.integers(self.U.shape[0], size=2))]      # sorted: the smaller index is the better one

    def _cross(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """One child of the simulated binary crossover (Deb & Agrawal 1995)."""
        if self.rng.random() > self.p_c:
            return a.copy()
        r = self.rng.random(self.d)
        beta = np.where(r <= 0.5, (2 * r) ** (1 / (self.eta_c + 1)), (0.5 / np.maximum(1 - r, 1e-12)) ** (1 / (self.eta_c + 1)))
        side = np.where(self.rng.random(self.d) < 0.5, 1.0, -1.0)
        c = 0.5 * ((a + b) + side * beta * (a - b))
        return np.where(self.rng.random(self.d) < 0.5, c, a)                # half of the variables stay as they are

    def _mutate(self, u: np.ndarray) -> np.ndarray:
        """Polynomial mutation; on average one or two variables change."""
        hit = self.rng.random(self.d) < max(1.5 / self.d, 0.08)
        r = self.rng.random(self.d)
        delta = np.where(r < 0.5, (2 * r) ** (1 / (self.eta_m + 1)) - 1, 1 - (2 * (1 - r)) ** (1 / (self.eta_m + 1)))
        return np.where(hit, u + delta, u)

    def ask(self) -> np.ndarray:
        if self.generation == 0:
            out = [u for u in self.start if self._ok(u)][:self.size]
            for u in latin_hypercube(self.size - len(out), self.d, self.rng):
                out.append(u if self._ok(u) else self._random_valid())
            return self.decode(np.array(out))
        out, seen = [], [tuple(np.round(u, 9)) for u in self.U]
        for _ in range(self.size - self.elite):
            for attempt in range(60):
                u = np.clip(self._mutate(self._cross(self._tournament(), self._tournament())), 0.0, 1.0)
                if tuple(np.round(u, 9)) not in seen and self._ok(u):
                    break
            else:
                u = self._random_valid()
            seen.append(tuple(np.round(u, 9)))
            out.append(u)
        return self.decode(np.array(out))

    def tell(self, X: np.ndarray, score: Sequence[float], violation: Optional[Sequence[float]] = None) -> None:
        X = np.asarray(X, float).reshape(-1, self.d)
        s = np.asarray(score, float)
        v = np.zeros(s.size) if violation is None else np.maximum(np.asarray(violation, float), 0.0)
        s, v = np.where(np.isfinite(s), s, np.inf), np.where(np.isfinite(v), v, np.inf)
        keep = self.elite if self.generation else 0
        U = np.concatenate([self.U[:keep], (X - self.lo) / (self.hi - self.lo)])
        s, v = np.concatenate([self.score[:keep], s]), np.concatenate([self.violation[:keep], v])
        order = np.lexsort((s, v))
        self.U, self.score, self.violation = U[order], s[order], v[order]
        self.generation += 1

    @property
    def spread(self) -> float:
        """Mean standard deviation of the population, as a share of the ranges: small when it has converged."""
        return float(self.U.std(0).mean()) if self.U.size else 1.0
