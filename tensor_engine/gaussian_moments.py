"""Exact trace moments of Gaussian random matrices and certified power-statistic bounds."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import mpmath
import numpy as np

MAX_K = 8
_CHUNK = 100_000
_DPS = 60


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
    counts = [Fraction(float(c)) for c in np.bincount(inverse, weights=mult, minlength=len(distinct))]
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


def _quadrature(alphas, betas, size: int, mass: Fraction, radau: bool) -> list[tuple]:
    """Nodes and weights of the Gauss rule (size nodes) or the Radau rule with a node at 0 (size free nodes)."""
    diag = [mpmath.mpf(a.numerator) / a.denominator for a in alphas[:size]]
    if radau:
        low, high = Fraction(0), Fraction(1)
        for k in range(size):
            low, high = high, (0 - alphas[k]) * high - (betas[k] if k else 0) * low
        diag.append(mpmath.mpf((-betas[size] * low / high).numerator) / (-betas[size] * low / high).denominator)
    off = [mpmath.sqrt(mpmath.mpf(b.numerator) / b.denominator) for b in betas[1:len(diag)]]
    matrix = mpmath.zeros(len(diag))
    for i, value in enumerate(diag):
        matrix[i, i] = value
    for i, value in enumerate(off):
        matrix[i, i + 1] = matrix[i + 1, i] = value
    nodes, vectors = mpmath.eigsy(matrix)
    mass = mpmath.mpf(mass.numerator) / mass.denominator
    rule = sorted((nodes[i], mass * vectors[0, i] ** 2) for i in range(len(diag)))
    if radau:
        if abs(rule[0][0]) > mpmath.mpf(10) ** (-_DPS // 2):
            raise ValueError("Radau rule lost its fixed node at 0 (ill-conditioned moments)")
        rule = rule[1:]
    if any(node <= 0 for node, _ in rule):
        raise ValueError("quadrature node not positive: moments not numerically positive definite")
    return rule


def _derivative_sign(a: Fraction, order: int) -> int:
    return -1 if sum(1 for j in range(order) if a - j < 0) % 2 else 1


def _outward(value, up: bool) -> float:
    result = float(value)
    return math.nextafter(result, math.inf if up else -math.inf)


def power_bounds(a: float, rank: float, moments) -> tuple[float, float]:
    """Certified (lower, upper) for E sum over nonzero eigenvalues lambda^a of G G^T, from moments m_1..m_K.

    The measure sigma is the expected counting measure of the nonzero eigenvalues, with mass `rank`. For a > 0
    every derivative of x^a has constant sign on (0, inf). The q-node Gauss rule (m_0..m_{2q-1}) has error
    f^(2q)(xi)/(2q)! int pi_q^2 dsigma and the Gauss-Radau rule with a node at 0 and q free nodes (m_0..m_{2q})
    has error f^(2q+1)(xi)/(2q+1)! int x pi_q^2 dsigma, so each rule bounds the exact expectation on the side
    given by that derivative sign; the tightest lower and upper rule are returned (Gauss quadrature remainder,
    Chebyshev-Markov-Stieltjes). Integer a <= K returns the moment as both bounds.

    The moments are taken as the exact rationals the floats denote, and the Jacobi matrices are built in exact
    arithmetic; only the eigenproblem runs at 60 digits, with outward rounding to floats. Raises ValueError for
    non-positive-definite or inconsistent moments, or when one side cannot be certified from the moments. A
    Hankel pivot that is exactly zero means a discrete measure with that many atoms, and the Gauss rule with
    that many nodes is then exact.
    """
    if not a > 0:
        raise ValueError("a must be positive")
    exact = [Fraction(rank)] + [Fraction(m) for m in moments]
    if all(value == 0 for value in exact):
        return 0.0, 0.0
    if exact[0] <= 0 or len(exact) < 2 or exact[1] <= 0:
        raise ValueError("rank and first moment must be positive")
    if a == int(a):
        if int(a) >= len(exact):
            raise ValueError("integer exponent beyond the supplied moments")
        return float(exact[int(a)]), float(exact[int(a)])
    scale = exact[1] / exact[0]
    mp_scale = mpmath.mpf(scale.numerator) / scale.denominator
    scaled = [value / scale ** j for j, value in enumerate(exact)]
    alphas, betas, atoms = _recurrence(scaled)
    exponent = Fraction(a)
    top = len(exact) - 1
    with mpmath.workdps(_DPS):
        def total(rule):
            return mp_scale ** mpmath.mpf(a) * mpmath.fsum(w * node ** mpmath.mpf(a) for node, w in rule)
        if atoms is not None:
            value = total(_quadrature(alphas, betas, atoms, scaled[0], False))
            return _outward(value, False), _outward(value, True)
        lowers, uppers = [], []
        for q in range(1, (top + 1) // 2 + 1):
            rules = [(2 * q, False)] + ([(2 * q + 1, True)] if 2 * q <= top else [])
            for order, radau in rules:
                value = total(_quadrature(alphas, betas, q, scaled[0], radau))
                (lowers if _derivative_sign(exponent, order) > 0 else uppers).append(value)
        if not lowers or not uppers:
            raise ValueError("moments cannot certify both sides for this exponent")
        return _outward(max(lowers), False), _outward(min(uppers), True)
