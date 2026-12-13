"""Enclosure of h(rho) = sum_k a_k rho^k from the leading coefficients' intervals (Mehler's formula, a_k >= 0).

Parseval (classical, cited, not formalised) gives the totals M_j = sum_k k^(j) a_k (k^(j) = k (k - 1) .. (k - j + 1)),
j = 0, 1, ..: M_0 = h(1), M_j from the Hermite coefficients of the j-th derivative (``totals``, None from the first
unavailable one). For a test function phi(k) = sum_j c_j k^(j) with phi(k) >= rho^k at every integer k > d,
h(rho) <= sum_(k <= d) a_k (rho^k - phi(k)) + sum_j c_j M_j (each a_k and M_j read once, at the end its coefficient's
sign picks); with phi(k) <= rho^k there, the same sum bounds h below.
For rho in (0, 1), f(k) = rho^k has f^(m+1) of sign (-1)^(m+1), and the degree-m interpolant p of f at nodes n_i has
f - p = f^(m+1)(xi) / (m+1)! prod (k - n_i). Nodes in pairs of consecutive integers (s, s + 1) keep the product >= 0 at
every integer, and a node d + 1 keeps it >= 0 at k > d, so:
- below: 0, and the interpolants at (m + 1) / 2 pairs, m odd (m = 1: the secants);
- above: rho^(d+1) (m = 0), and the interpolants at d + 1 and m / 2 pairs, m even.
These are taken at dyadic rho'' <= rho (below) and rho' >= |rho| (above), since rho''^k <= rho^k and |rho|^k <= rho'^k;
for rho < 0, minus a majorant of |rho|^k bounds below.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

Interval = tuple[Fraction, Fraction]
DYADIC = 1 << 24        # the interpolants' rho is rounded outward to this grid (exact powers stay small)
NODES = 120             # pair nodes searched past the last coefficient


def square(x: Interval) -> Interval:
    """The image of the interval under x -> x^2."""
    lo, hi = x
    return (min(lo * lo, hi * hi) if lo * hi > 0 else Fraction(0)), max(lo * lo, hi * hi)


def _falling(k, j: int):
    return math.prod(k - i for i in range(j))


def _interpolant(nodes, x: Fraction) -> tuple[Fraction, ...]:
    """The coefficients c_j (k^(j) basis) of the polynomial through (n, x^n), n in ``nodes``, exactly (Newton's divided
    differences: the Newton basis on integer nodes, expanded)."""
    values = [x ** n for n in nodes]
    table = list(values)
    newton = [table[0]]
    for level in range(1, len(nodes)):
        table = [(table[i + 1] - table[i]) / (nodes[i + level] - nodes[i]) for i in range(len(table) - 1)]
        newton.append(table[0])
    # expand sum_i newton_i prod_(l < i) (k - n_l) in powers of k, then in falling factorials (Stirling numbers)
    power = [Fraction(0)] * len(nodes)
    basis = [Fraction(1)]
    for i, coefficient in enumerate(newton):
        for j, b in enumerate(basis):
            power[j] += coefficient * b
        basis = [Fraction(0)] + basis
        for j in range(len(basis) - 1):
            basis[j] -= nodes[i] * basis[j + 1]
    falling = [Fraction(0)] * len(nodes)
    for n, coefficient in enumerate(power):
        for j in range(n + 1):
            falling[j] += coefficient * _stirling(n, j)
    return tuple(falling)


def _stirling(n: int, j: int) -> int:
    """Stirling numbers of the second kind: k^n = sum_j S(n, j) k^(j)."""
    if n == j:
        return 1
    if j == 0 or j > n:
        return 0
    return j * _stirling(n - 1, j) + _stirling(n - 1, j - 1)


def _families(d: int, orders: int, below: bool):
    """Node sets of the interpolants of degree < ``orders`` that bound rho^k below (above) at integers k > d: pairs of
    consecutive integers from 0 (below) or d + 2 (above, after the node d + 1)."""
    starts = range(0, d + NODES) if below else range(d + 2, d + 2 + NODES)
    for m in range(1 if below else 2, orders):
        if m % 2 == below:
            for firsts in itertools.combinations(starts[::1 if m < 3 else 2], (m + 1) // 2):
                if all(b - a >= 2 for a, b in zip(firsts, firsts[1:])):
                    yield ([] if below else [d + 1]) + [n for s in firsts for n in (s, s + 1)]


def _bound(coefficients, totals, rho, phi, d: int, upper: bool):
    """sum_(k <= d) a_k (rho^k - phi(k)) + sum_j phi_j M_j at the ends bounding it above (below), exactly."""
    total = Fraction(0)
    for c, interval in zip(phi, totals):
        if c:
            total += c * interval[1 if (c > 0) == upper else 0]
    for k, (lo, hi) in enumerate(coefficients[:d + 1]):
        psi = rho ** k - sum(c * _falling(k, j) for j, c in enumerate(phi))
        total += psi * (hi if (psi > 0) == upper else lo)
    return total


def _scores(coefficients, totals, rho: float, phis: np.ndarray, upper: bool) -> np.ndarray:
    """`_bound` in floats for each row of ``phis`` (its coefficients padded with 0), to rank them."""
    lo, hi = (np.array([float(c[i]) for c in coefficients]) for i in (0, 1))
    ks = np.arange(len(coefficients))
    basis = np.stack([np.array([float(_falling(k, j)) for k in ks]) for j in range(phis.shape[1])], axis=1)
    psi = rho ** ks - phis @ basis.T
    pick = lambda positive, a, b: np.where(positive == upper, b, a)    # noqa: E731
    head = (psi * pick(psi > 0, lo, hi)).sum(axis=1)
    ends = [np.array([float(t[0]) for t in totals]), np.array([float(t[1]) for t in totals])]
    tail = phis * pick(phis > 0, ends[0], ends[1])
    return head + tail.sum(axis=1)


def _best(coefficients, totals, rho: Fraction, x: Fraction, candidates, d: int, upper: bool) -> Fraction:
    """The exact bound of the node set (interpolants of x^k) whose float bound is best."""
    phis = np.zeros((len(candidates), len(totals)))
    for i, nodes in enumerate(candidates):
        phis[i, :len(nodes)] = _float_interpolant(nodes, float(x))
    scores = _scores(coefficients, totals, float(rho), phis, upper)
    pick = candidates[int(np.argmin(scores) if upper else np.argmax(scores))]
    return _bound(coefficients, totals, rho, _interpolant(pick, x), d, upper)


def _float_interpolant(nodes, x: float) -> np.ndarray:
    matrix = np.array([[float(_falling(n, j)) for j in range(len(nodes))] for n in nodes])
    return np.linalg.solve(matrix, np.array([x ** n for n in nodes]))


def enclose(coefficients, totals, rho: Fraction) -> Interval:
    """An interval holding h(rho): the tightest of the test functions above (the constant majorant at every
    truncation degree, the interpolants past the last coefficient), within Cauchy-Schwarz's [-M_0, M_0]."""
    known = list(itertools.takewhile(lambda t: t is not None, totals))
    unit = known[0]
    d = len(coefficients) - 1
    size = abs(rho)
    zero = (Fraction(0),)
    high = min(_bound(coefficients, known, rho, (size ** (j + 1),), j, True) for j in range(d + 1))
    up = min(Fraction(math.ceil(size * DYADIC), DYADIC), Fraction(1))
    above = list(_families(d, len(known), below=False)) if 0 < size and up < 1 else []
    if above:
        high = min(high, _best(coefficients, known, rho, up, above, d, True))
    if rho >= 0:
        low = _bound(coefficients, known, rho, zero, d, False)
        below = list(_families(d, len(known), below=True)) if rho > 0 else []
        if below:
            low = max(low, _best(coefficients, known, rho, Fraction(math.floor(rho * DYADIC), DYADIC), below, d,
                                 False))
    else:
        low = max(_bound(coefficients, known, rho, (-size ** (j + 1),), j, False) for j in range(d + 1))
        if above:
            phis = np.zeros((len(above), len(known)))
            for i, nodes in enumerate(above):
                phis[i, :len(nodes)] = -_float_interpolant(nodes, float(up))
            pick = above[int(np.argmax(_scores(coefficients, known, float(rho), phis, False)))]
            low = max(low, _bound(coefficients, known, rho, tuple(-c for c in _interpolant(pick, up)), d, False))
    return max(low, -unit[1]), min(high, unit[1])


def correlation(coefficients, totals, rho: Fraction) -> Interval:
    """`enclose` over h(1) = M_0, within [-1, 1] (Cauchy-Schwarz); exactly 1 at rho = 1."""
    if rho == 1:
        return Fraction(1), Fraction(1)
    unit = totals[0]
    low, high = enclose(coefficients, totals, rho)
    corners = [x / y for x in (low, high) for y in unit]
    return max(min(corners), Fraction(-1)), min(max(corners), Fraction(1))
