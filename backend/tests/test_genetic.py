"""The genetic algorithm on functions with known answers."""
import numpy as np
import pytest

from backend.app.genetic import Genetic, NoDesign


def _run(f, lo, hi, n_gen, violation=None, **kw):
    ga = Genetic(lo, hi, **kw)
    seen = []
    for _ in range(n_gen):
        X = ga.ask()
        assert np.all(X >= np.asarray(lo) - 1e-12) and np.all(X <= np.asarray(hi) + 1e-12)
        ga.tell(X, [f(x) for x in X], None if violation is None else [violation(x) for x in X])
        seen.append(X)
    return ga, seen


def test_finds_the_minimum_of_many_variables():
    d = 34
    c = np.random.default_rng(1).uniform(-1, 2, d)
    f = lambda x: float(((x - c) ** 2).sum())  # noqa: E731
    lo, hi = np.full(d, -2.0), np.full(d, 3.0)
    start = 0.5 * (lo + hi)
    ga, _ = _run(f, lo, hi, 60, start=[start], seed=3)
    rng = np.random.default_rng(0)
    n = 16 + 59 * 11
    rand = min(f(x) for x in rng.uniform(lo, hi, (n, d)))
    assert ga.score[0] < 0.3 * f(start) < rand            # random draws do not even reach the start design


def test_constraint_is_respected_and_active():
    # smallest x + y with x * y >= 1: x = y = 1
    ga, _ = _run(lambda x: x.sum(), [0.1, 0.1], [4, 4], 60, violation=lambda x: max(0.0, 1 - x[0] * x[1]), seed=0)
    best = ga.decode(ga.U)[0]
    assert ga.violation[0] == 0 and best.prod() >= 1 and best.sum() == pytest.approx(2.0, abs=0.05)


def test_invalid_designs_are_never_proposed():
    ok = lambda x: x[0] + x[1] < 1.0  # noqa: E731
    _, seen = _run(lambda x: -x.sum(), [0, 0], [1, 1], 20, valid=ok, seed=2)
    assert all(ok(x) for X in seen for x in X)
    with pytest.raises(NoDesign):
        Genetic([0, 0], [1, 1], valid=lambda x: False).ask()


def test_same_seed_same_search_and_best_never_lost():
    f = lambda x: float(np.sin(5 * x).sum())  # noqa: E731
    a, sa = _run(f, [0] * 5, [3] * 5, 12, seed=7)
    b, sb = _run(f, [0] * 5, [3] * 5, 12, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(sa, sb))
    assert a.score[0] == min(f(x) for X in sa for x in X)
    assert np.isfinite(a.spread)


def test_failed_evaluations_rank_last():
    ga = Genetic([0], [1], size=4, seed=0)
    ga.tell(ga.ask(), [np.nan, 3.0, 1.0, 2.0])
    assert ga.score.tolist()[:3] == [1.0, 2.0, 3.0] and np.isinf(ga.score[3])
