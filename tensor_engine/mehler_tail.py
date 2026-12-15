"""Enclosure of h(rho) = sum_k a_k rho^k (a_k >= 0) from the leading coefficients' intervals and the Parseval totals
M_j = sum_k k^(j) a_k (k^(j) = k (k - 1) .. (k - j + 1); None from the first unavailable one). Univariate Mehler /
Parseval is proved (`HermiteGauss.correlation_mem_enclosure`; status in docs/todo.md (h)): for an activation g,
a_k = c_k^2 / k! and M_j = E (g^(j))^2 satisfy Parseval and the derivative totals, and h(rho) = E g(X) g(Y).
Not proved: that the Python programs behind the intervals denote those quantities (`gauss_quad`), and the softmax
rows' multivariate Mehler / Parseval (`softmax_moments.MehlerSeries`).

The verified core accepts or rejects each test function phi(k) = sum_j c_j k^(j) and evaluates the enclosure from the
accepted ones (`Core/Mehler.lean`, `Mehler.sound`, which states the tail condition). This module only proposes them,
untrusted: the constants, and the interpolants of rho^k at node sets (pairs of consecutive integers, so the error's
product stays >= 0; at a dyadic rho'' <= rho below, rho' >= |rho| above, minus a majorant of |rho|^k below for
rho < 0) ranked by their float bound, each at the smallest cutoff where a float check of the tail condition holds.
Without the core the enclosure is Cauchy-Schwarz's [-M_0, M_0] (|rho| <= 1, a_k >= 0).
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from . import core

Interval = tuple[Fraction, Fraction]
DYADIC = 24             # bits of the interpolants' rho grid (rounded outward), plus the bits of 1 / (1 - |rho|)
NODES = 120             # pair nodes searched past the last coefficient
CUTOFF_LIMIT = 1 << 16  # the core rejects a certificate whose cutoff is larger (`Mehler.cutoffLimit`)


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


def _scores(coefficients, totals, rho: float, phis: np.ndarray, upper: bool) -> np.ndarray:
    """The bound in floats for each row of ``phis`` (its coefficients padded with 0), to rank them."""
    lo, hi = (np.array([float(c[i]) for c in coefficients]) for i in (0, 1))
    ks = np.arange(len(coefficients))
    basis = np.stack([np.array([float(_falling(k, j)) for k in ks]) for j in range(phis.shape[1])], axis=1)
    psi = rho ** ks - phis @ basis.T
    pick = lambda positive, a, b: np.where(positive == upper, b, a)    # noqa: E731
    head = (psi * pick(psi > 0, lo, hi)).sum(axis=1)
    ends = [np.array([float(t[0]) for t in totals]), np.array([float(t[1]) for t in totals])]
    tail = phis * pick(phis > 0, ends[0], ends[1])
    return head + tail.sum(axis=1)


def _differences(phi, k: int, size: float, order: int, plus: bool) -> bool:
    """In floats: whether the finite differences of ``phi`` at ``k`` clear the tail's bound (the core's test, as a
    forecast; a wrong forecast costs a rejected certificate)."""
    lead = (1 if plus else -1) * size ** k
    for i in range(max(len(phi), order)):
        if math.fsum(c * _falling(k, j) for j, c in enumerate(phi)) < (lead * (size - 1) ** i if i < order else 0):
            return False
        phi = [(j + 1) * phi[j + 1] for j in range(len(phi) - 1)]
    return True


def _cutoffs(phi, first: int, size: float, x: Fraction, plus: bool):
    """The smallest cutoff past ``first`` (the last node's next integer, doubling the sqrt(1 / (1 - x)) steps) where
    the forecast clears, and the next one."""
    floats, spread = [float(c) for c in phi], math.sqrt(1 / (1 - x)) if x < 1 else 0
    ks = [first]
    while spread and (k := first + math.ceil(spread * 2 ** (len(ks) - 1))) <= CUTOFF_LIMIT:
        ks.append(k)
    for i, k in enumerate(ks):
        if k <= CUTOFF_LIMIT and _differences(floats, k, size, len(phi), plus):
            return ks[i:i + 2]
    return []


def _best(coefficients, totals, rho: float, x: Fraction, candidates, upper: bool, sign: int = 1):
    """Certificates of ``sign`` times the interpolant of x^k (exactly) at the node set whose float bound is best, with
    the tail order of its length (the nodes' count has the side's parity)."""
    phis = np.zeros((len(candidates), len(totals)))
    for i, nodes in enumerate(candidates):
        phis[i, :len(nodes)] = sign * _float_interpolant(nodes, float(x))
    scores = _scores(coefficients, totals, rho, phis, upper)
    nodes = candidates[int(np.argmin(scores) if upper else np.argmax(scores))]
    phi = tuple(sign * c for c in _interpolant(nodes, x))
    first = max(nodes[-1] + 1, len(coefficients))
    plus = upper or rho < 0
    scaled = [(1 if upper else -1) * float(c) for c in phi]
    return [(upper, k, len(phi), phi) for k in _cutoffs(scaled, first, abs(rho), x, plus)]


def _float_interpolant(nodes, x: float) -> np.ndarray:
    matrix = np.array([[float(_falling(n, j)) for j in range(len(nodes))] for n in nodes])
    return np.linalg.solve(matrix, np.array([x ** n for n in nodes]))


def _certificates(coefficients, totals, rho: Fraction) -> list[tuple]:
    """The test functions as certificates (direction, cutoff, tail order, coefficients), each once: the constant
    majorants (1 and -1 are Cauchy-Schwarz's) and the best interpolants."""
    d, size = len(coefficients) - 1, abs(rho)
    certificates = [(True, d + 1, 1, (Fraction(1),)), (False, d + 1, int(rho < 0), (Fraction(-1),))]
    certificates += [(True, d + 1, 1, (size ** (j + 1),)) for j in range(d + 1)]
    certificates += [(False, d + 1, 1, (-size ** (j + 1),)) for j in range(d + 1)] if rho < 0 else \
        [(False, d + 1, 0, (Fraction(0),))]
    grid = 1 << (DYADIC + (math.ceil(1 / (1 - size)).bit_length() if size < 1 else 0))
    up = min(Fraction(math.ceil(size * grid), grid), Fraction(1))
    if 0 < size and up < 1:
        above = list(_families(d, len(totals), below=False))
        if above:
            certificates += _best(coefficients, totals, float(rho), up, above, True)
            if rho < 0:
                certificates += _best(coefficients, totals, float(rho), up, above, False, -1)
    if rho > 0 and (below := list(_families(d, len(totals), below=True))):
        low = Fraction(math.floor(rho * grid), grid)
        certificates += _best(coefficients, totals, float(rho), low, below, False)
    return list(dict.fromkeys(certificates))


def _intervals(pairs) -> list[str]:
    return [str(len(pairs)), *(f"{core._fraction(lo)} {core._fraction(hi)}" for lo, hi in pairs)]


def _unavailable(coefficients, totals, rho: Fraction) -> Interval:
    return -totals[0][1], totals[0][1]


@core.verified(_unavailable)
def mehler_enclose(coefficients, totals, rho: Fraction) -> Interval:
    """An interval holding h(rho) from the proposed certificates the core accepts, within [-M_0, M_0]."""
    known = list(itertools.takewhile(lambda t: t is not None, totals))
    certificates = [f"{int(upper)} {cutoff} {order} {len(phi)} {' '.join(map(core._fraction, phi))}"
                    for upper, cutoff, order, phi in _certificates(coefficients, known, rho)]
    text = " ".join(["mehler", core._fraction(rho), *_intervals(coefficients), *_intervals(known),
                     str(len(certificates)), *certificates])
    low_n, low_d, high_n, high_d = (int(t, 0) for t in core.ask(text).split())
    return Fraction(low_n, low_d), Fraction(high_n, high_d)


def correlation(coefficients, totals, rho: Fraction) -> Interval:
    """`mehler_enclose` over h(1) = M_0, within [-1, 1] (Cauchy-Schwarz); exactly 1 at rho = 1."""
    if rho == 1:
        return Fraction(1), Fraction(1)
    unit = totals[0]
    low, high = mehler_enclose(coefficients, totals, rho)
    corners = [x / y for x in (low, high) for y in unit]
    return max(min(corners), Fraction(-1)), min(max(corners), Fraction(1))
