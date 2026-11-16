"""A spectral readout's mean response to a weak signal on one matrix shape: linear gain j, noise power S and cubic
coefficient k(u), from one Monte Carlo over isotropic Gaussian G (P102 (8)-(12), refereed).

For Phi(X) = U q(S / ||X||_F) V^T (`Transform.singular_value_rules`) at eps = 0 and G with iid N(0, 1) entries,
E <Phi(G + a u), u> = j a (1 + k(u) a^2 + O(a^4)) for a unit direction u, with k affine in its spectral purity
tau(u) = sum s_i(u)^4: k = -1/(2(d + 2)) + beta (tau - (m + n + 1)/(d + 2)), d = m n. beta reads T0 = E sum t q(t) and
T1 = E sum t^3 q(t) over the singular values t of G / ||G||_F; j = T0 E||G|| / d and S = E ||Phi(G)||^2 from the same
draws. kappa(u) = -k(u) is the efficiency lost per unit a^2 (positive: the response saturates).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .assumptions import Stated

WINDOW_LOSS = 0.1           # the window's efficiency loss: kappa a^2 = 0.1 (cubic order only)
SAMPLES = 200_000
SEED = 0
CHUNK = 20_000

CUBIC_RESPONSE = Stated(
    "spectral cubic response",
    "A spectral readout's weak-signal response on a shape is read at its cubic order from one seeded Monte Carlo of "
    "the isotropic Gaussian law at eps = 0 (`cubic_response`, P102 (8)-(12), refereed; numerical, its standard error "
    "reported): exact in the law's symmetry, beyond it (anisotropic noise, damping) not derived.")


@dataclass(frozen=True)
class CubicResponse:
    """`cubic_response`'s coefficients for one (m, n): k(u) = alpha + beta tau(u), its standard error ``beta_se``
    |tau - purity_mean|, the linear gain ``j`` and noise power ``noise`` S per unit isotropic noise."""
    m: int
    n: int
    alpha: float
    beta: float
    beta_se: float
    purity_mean: float
    j: float
    noise: float
    samples: int

    @property
    def size(self) -> int:
        return self.m * self.n

    def kappa(self, tau: float) -> float:
        return -(self.alpha + self.beta * tau)

    def kappa_se(self, tau: float) -> float:
        return self.beta_se * abs(tau - self.purity_mean)

    @property
    def purity_range(self) -> tuple[float, float]:
        """tau over unit directions: 1 / min(m, n) (flat) to 1 (rank one)."""
        return 1 / min(self.m, self.n), 1.0

    @property
    def kappa_extreme(self) -> float:
        """The kappa of largest |kappa| over `purity_range` (affine in tau: an endpoint)."""
        return max((self.kappa(t) for t in self.purity_range), key=abs)

    def window(self, tau: float) -> float:
        """The filtered SNR rho s at which the cubic term costs `WINDOW_LOSS` of the efficiency: sqrt(0.1 / |kappa|)
        per sqrt(d) (a = ||mean|| / sigma in Frobenius units, rho s its per-entry rms)."""
        return math.sqrt(WINDOW_LOSS / abs(self.kappa(tau))) / math.sqrt(self.size)

    @property
    def nu(self) -> float:
        """j^2 / S: P99's noise-curvature weight."""
        return self.j ** 2 / self.noise


def purity(direction: np.ndarray) -> float:
    """tau = sum s_i^4 of a direction's normalised singular values."""
    s = np.linalg.svd(np.asarray(direction, dtype=float), compute_uv=False)
    return float(((s / np.linalg.norm(s)) ** 4).sum())


@functools.cache
def cubic_response(singular_value_map: Callable, m: int, n: int, samples: int = SAMPLES,
                   seed: int = SEED) -> CubicResponse:
    """The coefficients of ``singular_value_map`` (q on the singular values of G / ||G||_F, numpy) at shape (m, n)
    (cached)."""
    rng = np.random.default_rng(seed)
    low, high = min(m, n), max(m, n)
    t0, t1, power = [], [], []
    for start in range(0, samples, CHUNK):
        s = np.linalg.svd(rng.standard_normal((min(CHUNK, samples - start), low, high)), compute_uv=False)
        t = s / np.linalg.norm(s, axis=1, keepdims=True)
        q = singular_value_map(t)
        t0.append((t * q).sum(1))
        t1.append((t ** 3 * q).sum(1))
        power.append((q ** 2).sum(1))
    t0, t1 = np.concatenate(t0), np.concatenate(t1)
    d = m * n
    mean_tau = (m + n + 1) / (d + 2)
    gram = (m - 1) * (n - 1) * (m + 2) * (n + 2)
    T0, T1 = t0.mean(), t1.mean()
    if gram:
        scale = (d + 1) * (d + 2) / gram
        beta = scale * (T1 / T0 - mean_tau)
        se = float((scale * (t1 - T1 / T0 * t0) / T0).std() / math.sqrt(samples))
    else:
        beta, se = 0.0, 0.0           # a vector: tau = 1 for every direction, k = -1/(2(d + 2)) exactly
    radius = math.sqrt(2) * math.exp(math.lgamma((d + 1) / 2) - math.lgamma(d / 2))      # E ||G||_F
    return CubicResponse(m, n, -1 / (2 * (d + 2)) - mean_tau * beta, float(beta), se, mean_tau,
                         float(T0 * radius / d), float(np.concatenate(power).mean()), samples)
