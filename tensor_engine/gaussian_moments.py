"""Exact trace moments of Gaussian random matrices and enclosed bounds on their power statistics."""
from __future__ import annotations

import math
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache

import mpmath
import numpy as np
from mpmath import libmp

MAX_K = 8
_CHUNK = 100_000
_PRECISION = 256  # bits of the interval arithmetic
_NODE_WIDTH = Fraction(1, 2 ** 180)  # relative width the rational isolation intervals shrink to


def _partitions(k: int, largest: int | None = None) -> list[tuple[int, ...]]:
    largest = k if largest is None else largest
    if k == 0:
        return [()]
    return [(j,) + rest for j in range(min(k, largest), 0, -1) for rest in _partitions(k - j, j)]


def _all_pairings(k: int) -> np.ndarray:
    """Every perfect matching of 2k points as partner arrays, shape ((2k-1)!!, 2k)."""
    pairings = np.array([[1, 0]], dtype=np.int8)
    for n in range(4, 2 * k + 2, 2):
        u, v = n - 2, n - 1
        rows = np.arange(len(pairings))
        grown = [np.concatenate([pairings, np.tile(np.array([v, u], dtype=np.int8), (len(pairings), 1))], axis=1)]
        for x in range(n - 2):
            new = np.empty((len(pairings), n), dtype=np.int8)
            new[:, :u] = pairings
            partner = pairings[:, x]
            new[:, x] = v
            new[rows, partner] = u
            new[:, u] = partner
            new[:, v] = x
            grown.append(new)
        pairings = np.concatenate(grown)
    return pairings


def _cycle_key(pairings: np.ndarray, matching: np.ndarray, k: int) -> np.ndarray:
    """Encoded cycle type of pairing-union-matching: sum over l of (#cycles with l matching edges) (k+1)^(l-1)."""
    count, n = pairings.shape
    step = (pairings[:, matching].astype(np.int64) + np.arange(count)[:, None] * n).ravel()
    ids = np.arange(count * n)
    length = np.zeros(count * n, dtype=np.int8)
    walk = step
    for t in range(1, k + 1):
        length[(walk == ids) & (length == 0)] = t
        if length.all():
            break
        walk = step[walk]
    length = length.reshape(count, n)
    key = np.zeros(count, dtype=np.int64)
    for size in range(1, k + 1):
        key += (length == size).sum(axis=1) // (2 * size) * (k + 1) ** (size - 1)
    return key


def _decode(key: int, k: int) -> tuple[int, ...]:
    sizes = [(key // (k + 1) ** (size - 1)) % (k + 1) for size in range(1, k + 1)]
    return tuple(size for size in range(k, 0, -1) for _ in range(sizes[size - 1]))


def _trace_matching(mu: tuple[int, ...]) -> np.ndarray:
    """Matching joining each copy of Z^T to the next copy of Z around the traces of mu."""
    matching = np.empty(2 * sum(mu), dtype=np.int64)
    base = 0
    for length in mu:
        for t in range(length):
            tail, head = base + 2 * t + 1, base + 2 * ((t + 1) % length)
            matching[tail], matching[head] = head, tail
        base += 2 * length
    return matching


@lru_cache(maxsize=None)
def pairing_counts(k: int) -> dict[tuple[int, ...], dict[tuple[tuple[int, ...], tuple[int, ...]], int]]:
    """Table N with E prod_i tr((Z A Z^T B)^mu_i) = sum N[mu][lam, nu] p_lam(B) p_nu(A), real Gaussian Z.

    Each of the (2k-1)!! Wick pairings of the 2k copies of Z glues row indices into cycles through B and
    column indices into cycles through A; lam and nu are those cycle types.
    """
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be in 1..{MAX_K}")
    pairings = _all_pairings(k)
    col_matching = np.arange(2 * k) ^ 1
    table = {}
    for mu in _partitions(k):
        row_matching = _trace_matching(mu)
        rows = {}
        for start in range(0, len(pairings), _CHUNK):
            chunk = pairings[start:start + _CHUNK]
            key = _cycle_key(chunk, col_matching, k) * (k + 1) ** k + _cycle_key(chunk, row_matching, k)
            for joint, count in zip(*np.unique(key, return_counts=True)):
                rows[int(joint)] = rows.get(int(joint), 0) + int(count)
        table[mu] = {(_decode(joint % (k + 1) ** k, k), _decode(joint // (k + 1) ** k, k)): count
                     for joint, count in rows.items()}
    return table


def _power_sums(spectrum, kmax: int) -> list[Fraction]:
    """Power sums p_0..p_kmax of a spectrum given as values or as (values, multiplicities), over the exact rationals
    of its floats."""
    if isinstance(spectrum, tuple) and len(spectrum) == 2 and np.ndim(spectrum[0]) == 1:
        values, mult = (np.asarray(part, dtype=float) for part in spectrum)
    else:
        values = np.asarray(spectrum, dtype=float)
        mult = np.ones_like(values)
    if values.ndim != 1 or values.shape != mult.shape or (values < 0).any() or (mult < 0).any():
        raise ValueError("a spectrum is a 1-d array of nonnegative eigenvalues (with matching multiplicities)")
    distinct, inverse = np.unique(values, return_inverse=True)
    counts = [Fraction(0)] * len(distinct)
    for index, count in zip(inverse.tolist(), mult.tolist()):
        counts[index] += Fraction(count)
    exact = [Fraction(float(v)) for v in distinct]
    return [sum((c * v ** j for c, v in zip(counts, exact)), Fraction(0)) for j in range(kmax + 1)]


def _product(sums: list[Fraction], partition: tuple[int, ...]) -> Fraction:
    return math.prod(sums[part] for part in partition)


def trace_moments(kmax: int, rows, cols, uses=None) -> list[Fraction]:
    """E tr(G G^T)^k for k = 1..kmax, exact (the Wick counts over the spectra's exact rationals), for
    G = R^(1/2) Z B^(1/2) or the two-factor ensemble.

    `rows`, `cols`, `uses` hold the eigenvalues of R, B, C = M^T M, each as an array or as (values,
    multiplicities); with `uses` given, G = R^(1/2) Z1 M Z2^T B^(1/2) with Z1 (m x K) and Z2 (n x K) independent.
    """
    row_sums = _power_sums(rows, kmax)
    col_sums = _power_sums(cols, kmax)
    use_sums = None if uses is None else _power_sums(uses, kmax)
    moments = []
    for k in range(1, kmax + 1):
        top = pairing_counts(k)[(k,)]
        if use_sums is None:
            moments.append(sum(count * _product(row_sums, lam) * _product(col_sums, nu)
                               for (lam, nu), count in top.items()))
            continue
        inner = pairing_counts(k)
        total = Fraction(0)
        for (lam, nu), count in top.items():
            inner_mean = sum(c * _product(col_sums, lam2) * _product(use_sums, nu2)
                             for (lam2, nu2), c in inner[nu].items())
            total += count * _product(row_sums, lam) * inner_mean
        moments.append(total)
    return moments


def _recurrence(m: list[Fraction]) -> tuple[list[Fraction], list[Fraction], int | None]:
    """Exact monic three-term coefficients (alpha_k, beta_k) from moments m_0..m_K (Chebyshev algorithm).

    beta_k = int pi_k^2 / int pi_{k-1}^2; the third value is the atom count j when int pi_j^2 = 0 exactly.
    """
    top = len(m) - 1
    alphas = [m[1] / m[0]] if top >= 1 else []
    betas = [m[0]]
    previous2 = [Fraction(0)] * (top + 1)
    previous = list(m)
    for k in range(1, top // 2 + 1):
        row = [Fraction(0)] * (top + 1)
        for l in range(k, top - k + 1):
            row[l] = previous[l + 1] - alphas[k - 1] * previous[l] - betas[k - 1] * previous2[l]
        if row[k] < 0:
            raise ValueError("moments are not those of a positive measure (negative Hankel pivot)")
        if row[k] == 0:
            return alphas, betas, k
        betas.append(row[k] / previous[k - 1])
        if k + 1 <= top - k:
            alphas.append(row[k + 1] / row[k] - previous[k] / previous[k - 1])
        previous2, previous = previous, row
    return alphas, betas, None


@contextmanager
def _interval_precision():
    previous = mpmath.iv.prec
    mpmath.iv.prec = _PRECISION
    try:
        yield mpmath.iv
    finally:
        mpmath.iv.prec = previous


def _lift(value: Fraction):
    """An interval enclosing the rational."""
    iv = mpmath.iv
    return iv.mpf(value.numerator) if value.denominator == 1 else iv.mpf(value.numerator) / iv.mpf(value.denominator)


def _ends(interval) -> tuple[Fraction, Fraction]:
    """The exact rational endpoints of an interval."""
    ends = []
    for end in interval._mpi_:
        if end in (libmp.finf, libmp.fninf, libmp.fnan):
            raise ValueError("interval arithmetic returned an unbounded enclosure")
        man, exp = libmp.to_man_exp(end)
        ends.append(Fraction(int(man)) * Fraction(2) ** exp)
    return ends[0], ends[1]


def _directed_float(value: Fraction, up: bool) -> float:
    """The float nearest to `value` on the chosen side (value itself if it is a float)."""
    result = float(value)
    toward = math.inf if up else -math.inf
    while (Fraction(result) < value) if up else (Fraction(result) > value):
        result = math.nextafter(result, toward)
    return result


def _evaluate(poly: list[Fraction], x):
    """Horner evaluation of a coefficient list (low to high) at a rational or an interval."""
    result = 0
    for coefficient in reversed(poly):
        result = result * x + (coefficient if isinstance(x, Fraction) else _lift(coefficient))
    return result


def _derivative(poly: list[Fraction]) -> list[Fraction]:
    return [k * c for k, c in enumerate(poly)][1:]


def _orthogonal(alphas, betas, q: int) -> list[list[Fraction]]:
    """Exact monic orthogonal polynomials pi_0..pi_q, coefficients low to high."""
    polys = [[Fraction(1)]]
    for k in range(q):
        shifted = [Fraction(0)] + polys[k]
        step = [s - alphas[k] * (polys[k][i] if i < len(polys[k]) else 0) for i, s in enumerate(shifted)]
        if k:
            step = [c - betas[k] * (polys[k - 1][i] if i < len(polys[k - 1]) else 0) for i, c in enumerate(step)]
        polys.append(step)
    return polys


def _isolate(poly: list[Fraction], guesses: list[float]) -> list[tuple[Fraction, Fraction]]:
    """Disjoint rational intervals [l, u] in (0, inf), one per root of the monic `poly`, each with exact opposite
    signs at its ends (so exactly one simple root), shrunk to relative width `_NODE_WIDTH`. The float `guesses` only
    choose where to look."""
    degree = len(poly) - 1
    bound = 1 + max(abs(c) for c in poly[:-1])
    separators = [Fraction(0)]
    separators += [(Fraction(x) + Fraction(y)) / 2 for x, y in zip(guesses, guesses[1:])] + [bound]
    signs = [(_evaluate(poly, s) > 0) - (_evaluate(poly, s) < 0) for s in separators]
    if signs != [(-1) ** (degree - i) for i in range(degree + 1)]:
        raise ValueError("cannot isolate the nodes: moments not positive definite or ill-conditioned")
    roots = []
    for (low, sign_low), high in zip(zip(separators, signs), separators[1:]):
        while high - low > _NODE_WIDTH * low:
            middle = (low + high) / 2
            value = _evaluate(poly, middle)
            if value == 0:
                low = high = middle
            elif (value > 0) == (sign_low > 0):
                low = middle
            else:
                high = middle
        roots.append((low, high))
    return roots


def _weight(node, derivative: list[Fraction], below: list[Fraction], mass: Fraction):
    """Christoffel weight h / (poly'(x) below(x)) of a node of poly, h the squared norm of `below`."""
    return _lift(mass) / (_evaluate(derivative, node) * _evaluate(below, node))


def _contains(interval, value: Fraction) -> bool:
    low, high = _ends(interval)
    return low <= value <= high


def _rule(alphas, betas, size: int, radau: bool, moments: list[Fraction]):
    """Nodes and weights (intervals) of the Gauss rule with `size` nodes or the Radau rule with a node at 0 and `size`
    free nodes, for the measure with exact moments `moments`, checked against those moments."""
    polys = _orthogonal(alphas, betas, size)
    mass = math.prod(betas[:size + radau])
    if radau:
        below = polys[size]
        if below[0] == 0:
            raise ValueError("Radau rule lost its fixed node at 0 (ill-conditioned moments)")
        shift = -betas[size] * polys[size - 1][0] / below[0]
        padded = lambda poly: poly + [Fraction(0)] * (size + 2 - len(poly))
        node_poly = [x - shift * c - betas[size] * d for x, c, d in zip(
            padded([Fraction(0)] + below), padded(below), padded(polys[size - 1]))]
        free = node_poly[1:]
        zero_weight = mass / (_evaluate(_derivative(node_poly), Fraction(0)) * below[0])
    else:
        node_poly, below, free, zero_weight = polys[size], polys[size - 1], polys[size], Fraction(0)
    jacobi = np.diag([float(a) for a in alphas[:size]] + ([float(shift)] if radau else []))
    off = np.sqrt([float(b) for b in betas[1:size + radau]])
    jacobi += np.diag(off, 1) + np.diag(off, -1)
    guesses = sorted(np.linalg.eigvalsh(jacobi))[radau:]
    derivative = _derivative(node_poly)
    rule = []
    for low, high in _isolate(free, guesses):
        node = _lift(low) if low == high else mpmath.iv.mpf([_lift(low).a, _lift(high).b])
        rule.append((node, _weight(node, derivative, below, mass)))
    for k in range(2 * size + radau):
        total = sum((w * x ** k for x, w in rule), mpmath.iv.mpf(0)) + (_lift(zero_weight) if k == 0 else 0)
        if not _contains(total, moments[k]):
            raise ValueError(f"quadrature weights fail the exact moment m_{k}: rule not enclosed")
    return rule


def _derivative_sign(a: Fraction, order: int) -> int:
    return -1 if sum(1 for j in range(order) if a - j < 0) % 2 else 1


def _power(x, exponent: Fraction):
    return mpmath.iv.exp(_lift(exponent) * mpmath.iv.log(x))


def power_bounds(a: float, rank: float, moments) -> tuple[float, float]:
    """(lower, upper) floats enclosing E sum over nonzero eigenvalues lambda^a of G G^T, from moments m_1..m_K.

    The measure sigma is the expected counting measure of the nonzero eigenvalues, with mass `rank`. For a > 0
    every derivative of x^a has constant sign on (0, inf). The q-node Gauss rule (m_0..m_{2q-1}) has error
    f^(2q)(xi)/(2q)! int pi_q^2 dsigma and the Gauss-Radau rule with a node at 0 and q free nodes (m_0..m_{2q})
    has error f^(2q+1)(xi)/(2q+1)! int x pi_q^2 dsigma (for fractional a the remainder of (x + eps)^a at eps -> 0;
    the node at 0 then adds nothing), so each rule bounds the exact expectation on the side given by that
    derivative sign; the tightest lower and upper rule are returned. Integer a <= K returns the floats enclosing
    the exact moment.

    Enclosed by: the moments (the exact rationals of the floats, so equal floats and Fractions agree) and the
    three-term recurrence in exact rationals; nodes as rational intervals with exact opposite signs of the
    orthogonal polynomial at their ends; weights, x^a and the scale as `mpmath.iv` intervals; and the interval
    weights are checked to contain the exact moments the rule integrates (`ValueError` otherwise); the end floats
    are rounded outward. Rests on the remainder's derivative sign and on the correctness of mpmath's interval
    arithmetic. Raises ValueError for non-positive-definite or inconsistent moments, or when one side cannot be
    bounded from the moments. A Hankel pivot that is exactly zero means a discrete measure with that many atoms,
    and the Gauss rule with that many nodes is then exact.
    """
    exponent = Fraction(a)
    if not exponent > 0:
        raise ValueError("a must be positive")
    exact = [Fraction(rank)] + [Fraction(m) for m in moments]
    if all(value == 0 for value in exact):
        return 0.0, 0.0
    if exact[0] <= 0 or len(exact) < 2 or exact[1] <= 0:
        raise ValueError("rank and first moment must be positive")
    if exponent.denominator == 1:
        if exponent >= len(exact):
            raise ValueError("integer exponent beyond the supplied moments")
        moment = exact[int(exponent)]
        return _directed_float(moment, False), _directed_float(moment, True)
    scale = exact[1] / exact[0]
    scaled = [value / scale ** j for j, value in enumerate(exact)]
    alphas, betas, atoms = _recurrence(scaled)
    top = len(exact) - 1
    with _interval_precision():
        factor = _power(_lift(scale), exponent)

        def total(size, radau):
            rule = _rule(alphas, betas, size, radau, scaled)
            return factor * sum((w * _power(x, exponent) for x, w in rule), mpmath.iv.mpf(0))

        if atoms is not None:
            low, high = _ends(total(atoms, False))
            return _directed_float(low, False), _directed_float(high, True)
        lowers, uppers = [], []
        for q in range(1, (top + 1) // 2 + 1):
            rules = [(2 * q, False)] + ([(2 * q + 1, True)] if 2 * q <= top else [])
            for order, radau in rules:
                low, high = _ends(total(q, radau))
                if _derivative_sign(exponent, order) > 0:
                    lowers.append(low)
                else:
                    uppers.append(high)
    if not lowers or not uppers:
        raise ValueError("moments cannot bound both sides for this exponent")
    return _directed_float(max(lowers), False), _directed_float(min(uppers), True)
