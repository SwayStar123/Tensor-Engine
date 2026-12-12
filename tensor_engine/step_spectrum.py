"""Finite real Gaussian singular-value quadrature at fixed Frobenius norm.

x = s² / ||G||². Integrate the first ORDER modes of the cosine interpolant at x = cos²(theta/2)
(exact through degree ORDER-1 apart from arithmetic). Higher modes vanish or alias to ± a retained one,
so absolute error per mode is at most twice the absolute coefficient tail from ORDER. For the shipped
five-fold quintic the tails
of t f(t) and f(t)², t = √x, are below 5e-15 (Laurent convolution). For x^p, 0 < p < ORDER, coefficients
satisfy c_{j+1}/c_j = (p-j)/(p+j+1) for j >= 1, so the tail telescopes to |c_ORDER|(ORDER+p)/(2p).
Inverse weighting integrates x times the integrand against the measure divided by x: multiply the bound by E[1/x].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.fft import dct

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
def fixed_trace(m: int, r: int, inverse: bool) -> tuple[np.ndarray, np.ndarray]:
    """Nodes s/||G|| and integration weights (total r, not probabilities). The radius squared is chi-square(mr),
    independent of direction: divide out its moments. For inverse weighting (m > r+1), an inverse Gram diagonal
    is the reciprocal squared distance of one row to the span of the others, hence inverse chi-square(m-r+1)."""
    if r <= 1:
        return np.ones(r), np.ones(r)
    # Fixed point: T_k(2x-1) has alternating coefficients with absolute sum T_k(3) < 6^k.
    # Thus truncation of the power moments amplified by cancellation still costs less than 2^-64.
    unit = 1 << (3 * ORDER + 64)
    moments = [unit * r * (m * r - 2) // (m - r - 1)] if inverse else []
    radial = 1
    for j, trace in enumerate(_traces(m, r)):
        moments.append(unit * trace // radial)
        radial *= m * r + 2 * j
    # Row k holds integrals of x^j T_k(2x-1). The first column gives the cosine moments.
    a = moments[:ORDER]
    b = [2 * y - x for x, y in zip(a, a[1:])]
    cosines = [a[0] / unit]
    while b:
        cosines.append(b[0] / unit)
        a, b = b, [4 * y - 2 * x - z for x, y, z in zip(b, b[1:], a)]
    t = np.cos((np.arange(NODES) + 0.5) * (math.pi / (2 * NODES)))
    weights = dct(cosines, type=3, n=NODES) / NODES
    if inverse:
        weights *= t ** 2
    t.flags.writeable = weights.flags.writeable = False
    return t, weights


@dataclass(frozen=True)
class SpectralLaw:
    """Count integral over nonzero normalised singular values. A finite product can keep its (G, X) for
    partial divergence; the one-point law alone does not determine the projection onto the uses."""
    t: np.ndarray
    frob: float
    rank: int
    weights: np.ndarray | None = None
    pair: tuple[np.ndarray, np.ndarray] | None = None

    def response(self, f: Callable, normalised: bool) -> tuple[float, float]:
        """Mean gain and root mean squared step length."""
        s = self.frob * self.t
        step = f(self.t if normalised else s)
        total = np.sum if self.weights is None else self.weights.dot
        return float(total(s * step)), math.sqrt(float(total(step ** 2)))

    def band(self, threshold: float) -> float:
        """Lower bound on the expected count t >= threshold. For quadrature, minorise the indicator by
        1 - (U_{k-1}(√(1-x)) / U_{k-1}(√(1-threshold²)))², degree k-1 in x. U = sin(kθ)/sin θ is positive
        decreasing up to θ = π/(2k) (sum of cosines with frequencies ≤ k-1), θ = asin t."""
        if self.weights is None or self.rank <= 1:
            return float(np.sum(self.t >= threshold))
        if threshold <= 0:
            return float(self.rank)
        if threshold >= 1:
            return 0.0
        angle = math.asin(threshold)
        k = math.floor(math.pi / (2 * max(angle, math.pi / (2 * (ORDER - 1)))))
        u = np.sin(k * np.arcsin(self.t)) / self.t
        return max(0.0, float(self.weights @ (1 - (u * threshold / math.sin(k * angle)) ** 2)))
