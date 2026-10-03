"""The LP loop of `solve._solve_axis` (sparse matrix, `scipy.optimize.milp`) and its per-`derive` memo."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from tensor_engine import ADAM, Graph, Mono, derive, derive_for, solve
from tensor_engine.exponents import Affine, Var
from tests.models import mlp, transformer

F = Fraction
A, B, C = Var("mu", "a"), Var("mu", "b"), Var("mu", "c")


def _rows(rows):
    """'sum coef * var <= bound' over the width axis, as the rows of `solve._build` (expr <= 0)."""
    return [(Affine(Mono.of(width=-bound), tuple((v, F(c)) for v, c in coefs.items())), f"row {k}")
            for k, (coefs, bound) in enumerate(rows)]


def test_lexicographic_maximum_of_a_small_lp():
    """a + b <= 1, a, b >= 0: maximising a first leaves b = 0; the other order leaves a = 0."""
    rows = _rows([({A: 1, B: 1}, 1), ({A: -1}, 0), ({B: -1}, 0)])
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}) == {A: 1, B: 0}
    assert solve._solve_axis(rows, [A, B], [B, A], "width", {}) == {A: 0, B: 1}


def test_pins_and_several_axes():
    """A pinned variable stays fixed; along two axes growing together the rows' constants add with the rates."""
    rows = [(Affine(Mono.of(width=-1, depth=-3), ((A, F(1)), (B, F(1)))), "a + b <= n + 3 L")]
    assert solve._solve_axis(rows, [A, B], [A, B], {"width": F(1), "depth": F(1)}, {B: F(1)}) == {A: 3, B: 1}
    assert solve._solve_axis(rows, [A, B], [A, B], "depth", {B: F(0)}) == {A: 3, B: 0}


def test_no_rows():
    """Without constraints a bounded variable is its pin, and a free one is unbounded."""
    with pytest.raises(solve.DerivationError, match="is unbounded"):
        solve._solve_axis([], [A], [A], "width", {})
    assert solve._solve_axis([], [A], [A], "width", {A: F(2)}) == {A: 2}


def test_infeasible_and_unbounded_errors():
    infeasible = _rows([({A: 1}, -1), ({A: -1}, -1)])        # a <= -1 and a >= 1
    with pytest.raises(solve.DerivationError, match=r"no stable parameterization exists: The problem is infeasible"):
        solve._solve_axis(infeasible, [A], [A], "width", {})
    unbounded = _rows([({B: 1}, 1)])
    with pytest.raises(solve.DerivationError, match=r"\[width\] mu\[a\] is unbounded"):
        solve._solve_axis(unbounded, [A, B], [B, A], "width", {})


def test_matches_a_dense_linprog_oracle():
    """Random sparse rows, each ordered variable maximised in turn with linprog on the dense matrix (the earlier
    implementation), rounded the same way."""
    rng = np.random.default_rng(0)
    variables = [Var("mu", f"v{i}") for i in range(12)]
    rows = []
    for _ in range(40):
        picked = rng.choice(len(variables), size=rng.integers(1, 4), replace=False)
        rows.append(({variables[i]: int(rng.choice([-2, -1, 1, 1, 2])) for i in picked}, int(rng.integers(0, 4))))
    rows += [({v: 1}, 5) for v in variables] + [({v: -1}, 5) for v in variables]       # bounded box: feasible
    built = _rows(rows)
    order = list(variables)

    dense = np.array([[float(coefs.get(v, 0)) for v in variables] for coefs, _ in rows])
    bound = np.array([float(b) for _, b in rows])
    bounds = [(None, None)] * len(variables)
    expected = {}
    for i, v in enumerate(order):
        cost = np.zeros(len(variables))
        cost[i] = -1.0
        res = linprog(cost, A_ub=dense, b_ub=bound, bounds=bounds, method="highs")
        expected[v] = F(float(res.x[i])).limit_denominator(1000)
        bounds[i] = (float(expected[v]), float(expected[v]))
    assert solve._solve_axis(built, variables, order, "width", {}) == expected


def test_derive_memo_is_exact_and_per_call(monkeypatch):
    """Inside `derive` the repeated solves reuse earlier solutions: the derivation is the same as without the memo,
    with fewer LP loops, and nothing is remembered once `derive` returns (or raises)."""
    calls = []
    real = solve._lexicographic_max
    monkeypatch.setattr(solve, "_lexicographic_max", lambda *args: calls.append(args) or real(*args))
    graph = transformer(2, qk_norm=True, glu=True)

    with_memo = derive_for(graph, ADAM)
    assert solve._solve_memo.get() is None
    memo_calls = len(calls)

    class NoMemo:                       # the same code path with the memo switched off
        get = staticmethod(lambda: None)
        set = staticmethod(lambda value: None)
        reset = staticmethod(lambda token: None)

    monkeypatch.setattr(solve, "_solve_memo", NoMemo)
    calls.clear()
    without_memo = derive_for(graph, ADAM)
    assert memo_calls < len(calls)
    assert with_memo.params == without_memo.params and with_memo.factors == without_memo.factors
    assert (with_memo.forward, with_memo.delta, with_memo.grad) == (without_memo.forward, without_memo.delta,
                                                                    without_memo.grad)
    assert with_memo.coupled == without_memo.coupled and with_memo.issues == without_memo.issues


def test_memo_does_not_leak_between_derive_calls_or_failures():
    """A second `derive` of the same graph is a fresh memo; a failing `derive` resets it too."""
    graph = mlp()
    first, second = derive(graph), derive(graph)
    assert first is not second and first.params == second.params
    assert solve._solve_memo.get() is None
    with pytest.raises(solve.DerivationError):
        derive(Graph())                   # no loss
    assert solve._solve_memo.get() is None


def test_memo_returns_copies():
    """Callers add entries to the returned solution (`_couplings` adds gradient scales): a memo hit must not see them."""
    token = solve._solve_memo.set({})
    try:
        rows = _rows([({A: 1}, 1)])
        first = solve._solve_axis(rows, [A], [A], "width", {})
        first[C] = F(7)
        second = solve._solve_axis(_rows([({A: 1}, 1)]), [A], [A], "width", {})
        assert second == {A: 1} and second is not first
    finally:
        solve._solve_memo.reset(token)
