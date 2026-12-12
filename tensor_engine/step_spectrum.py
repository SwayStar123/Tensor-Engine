"""Fixed-trace real Wishart count integrals. Powers use the Laguerre density directly (including the hard
edge); odd polynomials use integer moments with an evaluated cosine-tail bound."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.fft import dct
from scipy.special import betainc, poch

from .errors import FirstStepRefused

ORDER = 1024
NODES = 4096     # resolve the whole degree-3125 energy polynomial without aliasing, then truncate


def _traces(m: int, r: int):
    """E tr((ZZᵀ)^j), Z standard real r x m, m >= r >= 2. Cunden et al., Moments of Random Matrices
    and Hypergeometric Orthogonal Polynomials, (8.16), (8.18), (8.23); the first three by Gaussian pairing."""
    yield r
    last, current = m * r, m * r * (m + r + 1)
    yield last
    yield current
    b, a2 = m + r - 1, (m - r) ** 2
    previous, remainder = 0, -3 * m * r * (m - 1) * (r - 1)
    for j in range(2, ORDER - 1):
        last, current = current, 2 * b * current + ((2 * j - 1) ** 2 - a2) * last + remainder
        yield current
        previous, remainder = remainder, ((2 * j + 1) * b * remainder + (j - 2) * (j * j - a2) * previous) // (j + 3)


@lru_cache(maxsize=128)
def _cosines(m: int, r: int) -> np.ndarray:
    """Integrals of T_k(2x-1), x = s²/||G||². Divide out independent chi-square(mr) radial moments."""
    # Fixed point: T_k(2x-1) has alternating coefficients with absolute sum T_k(3) ≤ 6^k.
    # Thus truncation of the power moments amplified by cancellation still costs less than 2^-64.
    unit = 1 << (3 * ORDER + 64)
    moments = []
    radial = 1
    for j, trace in enumerate(_traces(m, r)):
        moments.append(unit * trace // radial)
        radial *= m * r + 2 * j
    # Row k holds integrals of x^j T_k(2x-1). The first column gives the cosine moments.
    a = moments
    b = [2 * y - x for x, y in zip(a, a[1:])]
    cosines = [a[0] / unit]
    while b:
        cosines.append(b[0] / unit)
        a, b = b, [4 * y - 2 * x - z for x, y, z in zip(b, b[1:], a)]
    return np.array(cosines)


def _boundary(c, b, p):
    """Last Laguerre function integrated against the primitive of the first (even rank), or against
    a constant (odd rank). Start with a beta probability comparing independent gamma variables."""
    ratio = 2 ** p * poch(b, p) / poch(2 * b, p)
    even = len(c) % 2 == 0
    current = ratio * math.sqrt(math.pi) / poch(b, 0.5) * (1 - 2 * betainc(b + p, b, 0.5)) if even else ratio
    last, source, mass = 0, int(even), 1
    for j in range(len(c) - 1):
        last, current = current, (c[j] * last + 2 * p * current + 2 * source) / c[j + 1]
        source *= (p - j) / c[j + 1]
        if j % 2:
            mass *= c[j] / c[j + 1]
    return current / mass if not even else current


@lru_cache(maxsize=256)
def _moment(m: int, r: int, p: float) -> float:
    """E sum x^p for m >= r >= 2, p > -(m-r+1)/2. Cunden et al. (A.5), (A.12) in the orthonormal basis.
    Shift the Laguerre weight by p: inner products become dot products, without alternating monomial sums."""
    if p == 0:
        return float(r)
    if p == 1:
        return 1.0
    a = m - r
    indices = np.arange(r, dtype=float)
    c = np.sqrt(indices * (a + indices))
    i = indices[1:]
    diagonal = np.r_[1, np.cumprod(np.sqrt(1 + p / (a + i)))]
    ratio, scale = (i - 1 - p) / i, np.sqrt(i / (a + p + i))

    def row(j):
        # Connection coefficients to parameter a+p, ignoring signs common to the same-parity products below.
        return diagonal[j] * np.r_[np.cumprod(ratio[:j] * scale[:j][::-1])[::-1], 1.0]

    top = row(r - 1)
    boundary = _boundary(c, (a + 1) / 2, p)
    primitive = boundary if r % 2 == 0 else 0
    trace = 0
    for j in range(r - 1):
        v = row(j)
        trace += v @ v
        if (r - 1 - j) % 2 == 0:
            primitive = (c[j] * primitive - 2 * (top[:j + 1] @ v)) / c[j + 1]
    correction = c[-1] * primitive / 2 + (boundary if r % 2 else 0)
    return float((trace + correction) * poch(a + 1, p) / (2 ** p * poch(m * r / 2, p)))


@dataclass(frozen=True)
class SpectralLaw:
    """Normalised singular atoms, or the real Gaussian law with given rank and longer side m.
    A product retains (G, X): the spectrum alone cannot give the Stein projection onto uses."""
    t: np.ndarray
    frob: float
    rank: int
    m: int | None = None
    pair: tuple[np.ndarray, np.ndarray] | None = None

    def moment(self, p: float) -> float:
        """Count integral of s^(2p) on the nonzero directions."""
        if self.m is None:
            return float(np.sum((self.frob * self.t) ** (2 * p)))
        return self.frob ** (2 * p) * _moment(self.m, self.rank, p)

    def polynomial(self, f: Callable, degree: int) -> tuple[float, float]:
        """Integral of f(t), polynomial of degree ≤ degree in x=t², and absolute truncation bound.
        Exact cosine transform through degree NODES-1; |T_k| ≤ 1 bounds the discarded terms. Excludes roundoff."""
        if self.m is None:
            return float(np.sum(f(self.t))), 0.0
        if degree >= NODES:
            raise FirstStepRefused(f"spectral polynomial of degree {degree} exceeds the {NODES}-node rule")
        t = np.cos((np.arange(NODES) + 0.5) * (math.pi / (2 * NODES)))
        coefficients = dct(f(t), type=2) / NODES
        coefficients[0] /= 2
        tail = self.rank * np.abs(coefficients[ORDER:degree + 1]).sum()
        return float(_cosines(self.m, self.rank) @ coefficients[:ORDER]), float(tail)

    def band(self, threshold: float) -> float:
        """Minorise 1[t >= threshold] by 1 - (U(t)/U(threshold))². U(t)=sin(kθ)/sin θ decreases
        up to θ=π/(2k), θ=asin t. Integrate U² exactly by its finite cosine expansion."""
        if self.m is None:
            return float(np.sum(self.t >= threshold))
        if threshold <= 0:
            return float(self.rank)
        if threshold >= 1:
            return 0.0
        angle = math.asin(threshold)
        k = math.floor(math.pi / (2 * max(angle, math.pi / (2 * ORDER))))
        j = np.arange(1, k)
        square = self.rank * k + 2 * ((k - j) * (-1) ** j) @ _cosines(self.m, self.rank)[1:k]
        return max(0.0, float(self.rank - square * (threshold / math.sin(k * angle)) ** 2))
