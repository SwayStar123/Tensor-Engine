"""The orthogonalised step of a mean plus Gaussian noise: E Phi(M + Z) by its deterministic equivalent.

X = M + Z (n x m), Z iid N(0, s^2), M = sum_k theta_k u_k v_k^T (N = min(n, m) values, zeros allowed). Phi acts on
singular values with X's singular vectors, so by bi-orthogonal invariance of Z, E Phi = sum_k phi_k u_k v_k^T. In units
s = 1, the information-plus-noise deterministic equivalent (Hachem, Loubaton & Najim 2007, Ann. Appl. Probab. 17(3),
at a flat variance profile; Dozier & Silverstein 2007) of Q = (X X^T - z)^-1 is T = diag(a / (theta_i^2 + zeta)),
a = 1 + delta = 1 / (1 - S_n(zeta)), b = 1 + delta~ = 1 / (1 - S_m(zeta)), zeta = -z a b, with S_n(zeta) =
sum_{i <= n} 1 / (theta_i^2 + zeta) (theta_i = 0 past N; S_m likewise over m), i.e. one scalar equation
zeta (1 - S_n)(1 - S_m) = -z, unique with Im delta, Im delta~ >= 0 on C+. Gaussian integration by parts gives
E[Q Z] = -E[tr Q Q X] - E[Q^2 X]; dropping the second and tr Q's fluctuation (relative O(1/N) each), E[Q X] ~ T M / a:
u_k^T E[Q X] v_k ~ G_k(z) = theta_k / (theta_k^2 + zeta(z)), the Stieltjes transform of
mu_k = sum_i sigma_i <u_k, u^_i><v^_i, v_k> delta_{sigma_i^2}.

Polar: X (X^T X)^-1/2 = (2/pi) int_0^inf X (X^T X + t^2)^-1 dt, so phi_k = (2/pi) int_0^inf G_k(-t^2) dt, on the
negative axis where everything is real. Newton-Schulz: Phi_Q = sum q(sigma_i / F) u^_i v^_i^T, F = ||X||_F (+ eps),
which concentrates at F^2 = ||M||_F^2 + n m (relative spread O(1 / sqrt(n m)), dropped); q(s) / s is a polynomial
in s^2, so phi_k = int q(sqrt(lambda) / F) / sqrt(lambda) dmu_k is Cauchy's formula on a contour round the support
[0, (theta_1 + sqrt(n) + sqrt(m))^2] (Weyl, the replicated model): with z = (F s)^2,
phi_k = -(2F / pi) Im int_gamma q(s) G_k(F^2 s^2) ds, gamma from s_R through s_R + i e to i e. The contour height e
sets only conditioning (|q| stays O(1) on it). Both integrals are adaptive Gauss-Legendre with a nested error
estimate (`quadrature_error`, an estimate, not a proof); zeta is continued down vertical lines in the s-plane from
Im s = 4 max Re s + 5, where zeta ~ n + m - z.

Noise-dominant limit (theta -> 0): phi_k = chi theta_k, chi = E<Phi(Z), Z> / (s^2 n m) by invariance; for the polar
factor chi = E||Z||_* / (s^2 n m) = I(c) / (s sqrt(M)) with the Marchenko-Pastur mean singular value
I(c) = (1 / (pi c)) int_{1 - sqrt c}^{1 + sqrt c} sqrt((b^2 - y^2)(y^2 - a^2)) dy = b ((a^2 + b^2) E(k) - 2 a^2 K(k))
/ (3 pi c), a = 1 - sqrt c, b = 1 + sqrt c, k^2 = 1 - a^2 / b^2 (I(1) = 8 / (3 pi)). Spike outlier above
theta_c = s (n m)^(1/4): sigma^2 = (theta^2 + s^2 n)(theta^2 + s^2 m) / theta^2 (Benaych-Georges & Nadakuditi 2012,
J. Multivariate Anal. 111; checked against Monte Carlo), bulk edge s (sqrt(n) + sqrt(m)). The equivalent's error is
O(1 / N); |error| <= 1 / N at every measured case (tests/test_spectral_response.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.special import ellipe, ellipk

from .linear_filter import Filter
from .newton_schulz import NEWTON_SCHULZ_EPS, Orthogonaliser, newton_schulz_polynomial

TOLERANCE = 1e-9            # absolute quadrature tolerance on each phi_k
NODES = 12                  # Gauss-Legendre nodes per panel
MAX_PANELS = 1 << 14
CONTOUR_BOUND = 2.0         # largest |q| allowed on the Newton-Schulz contour (conditioning only)
CONTINUATION = 0.75         # the continuation's step: distance to the target height shrinks by this factor


class Regime(StrEnum):
    """Where a direction's phi_k sits: on its linear response chi theta_k, at the mean's own step, or between."""
    NOISE_DOMINANT = "noise_dominant"
    CROSSOVER = "crossover"
    MEAN_DOMINANT = "mean_dominant"


@dataclass(frozen=True)
class Spectrum:
    """M's singular values ``theta`` (length min(rows, cols)) over iid N(0, ``noise``^2) entries."""
    theta: np.ndarray
    rows: int
    cols: int
    noise: float

    def __post_init__(self):
        theta = np.asarray(self.theta, dtype=float)
        if theta.shape != (min(self.rows, self.cols),) or (theta < 0).any() or not np.isfinite(theta).all():
            raise ValueError("theta must hold min(rows, cols) finite nonnegative singular values")
        if not self.noise > 0:
            raise ValueError("the noise scale must be positive")
        object.__setattr__(self, "theta", theta)

    @property
    def unit(self) -> np.ndarray:
        """theta / s: the equations' units."""
        return self.theta / self.noise

    @property
    def frobenius(self) -> float:
        """The concentrated ||X||_F / s."""
        return math.sqrt(float(self.unit @ self.unit) + self.rows * self.cols)


def bbp_threshold(rows: int, cols: int, noise: float) -> float:
    """theta_c = s (n m)^(1/4): a spike above it leaves the bulk."""
    return noise * (rows * cols) ** 0.25


def bulk_edge(rows: int, cols: int, noise: float) -> float:
    """The noise's largest singular value, s (sqrt(n) + sqrt(m))."""
    return noise * (math.sqrt(rows) + math.sqrt(cols))


def outlier(theta: float, rows: int, cols: int, noise: float) -> float:
    """The singular value a spike theta > theta_c lands at."""
    t2, s2 = theta * theta, noise * noise
    return math.sqrt((t2 + s2 * rows) * (t2 + s2 * cols) / t2)


def polar_susceptibility(rows: int, cols: int, noise: float) -> float:
    """chi of the polar factor in closed form (module docstring)."""
    c = min(rows, cols) / max(rows, cols)
    a, b = 1 - math.sqrt(c), 1 + math.sqrt(c)
    k2 = 1 - a * a / (b * b)
    singular = 2 * a * a * ellipk(k2) if a else 0.0       # a^2 K(k) -> 0 at the square shape (k = 1)
    mean_singular = b * ((a * a + b * b) * ellipe(k2) - singular) / (3 * math.pi * c)
    return mean_singular / (noise * math.sqrt(max(rows, cols)))


def filtered_state(filt: Filter, gradient_noise: float, batch: int, mean_gradient: np.ndarray, rows: int,
                   cols: int) -> Spectrum:
    """X = M + Z of a momentum filter at white minibatch noise: theta = (sum h) g_k, s^2 = sigma^2 sum h^2 / B."""
    return Spectrum(filt.dc_gain * np.asarray(mean_gradient, dtype=float), rows, cols,
                    gradient_noise * math.sqrt(filt.power_sum(2) / batch))


@dataclass(frozen=True)
class OrthogonalisedStep:
    """E Phi(M + Z) = sum_k phi_k u_k v_k^T for one `Spectrum` and orthogonaliser."""
    spectrum: Spectrum
    orthogonaliser: Orthogonaliser
    phi: np.ndarray
    quadrature_error: float

    @property
    def weighted_response(self) -> float:
        """sum phi_k theta_k / sum theta_k: the descent rate along M per unit of its nuclear norm."""
        theta = self.spectrum.theta
        return float(self.phi @ theta / theta.sum())

    @property
    def alignment(self) -> float:
        """cos(E Phi, M)."""
        theta = self.spectrum.theta
        return float(self.phi @ theta / (np.linalg.norm(self.phi) * np.linalg.norm(theta)))

    def linear(self) -> np.ndarray:
        """chi theta_k: the noise-dominant response."""
        return susceptibility(self.spectrum, self.orthogonaliser) * self.spectrum.theta

    def at_mean(self) -> np.ndarray:
        """Phi(M)'s value on each direction: the mean-dominant response."""
        theta = self.spectrum.theta
        if self.orthogonaliser is Orthogonaliser.EXACT_POLAR:
            return (theta > 0).astype(float)
        return newton_schulz_polynomial(theta / (np.linalg.norm(theta) + NEWTON_SCHULZ_EPS))

    def regimes(self, tolerance: float) -> list[Regime]:
        """Each direction's regime: within relative ``tolerance`` of chi theta_k, of Phi(M), or neither (the
        nearer one wins if both hold). Null directions of M are noise-dominant (phi = chi theta = 0)."""
        out = []
        for phi, lin, mean in zip(self.phi, self.linear(), self.at_mean()):
            gaps = {Regime.NOISE_DOMINANT: abs(phi - lin), Regime.MEAN_DOMINANT: abs(phi - mean)}
            near = min(gaps, key=gaps.get)
            out.append(near if gaps[near] <= tolerance * abs(phi) else Regime.CROSSOVER)
        return out


def expected_step(spectrum: Spectrum, orthogonaliser: Orthogonaliser) -> OrthogonalisedStep:
    """phi_k by the deterministic equivalent (module docstring)."""
    theta = spectrum.unit
    if orthogonaliser is Orthogonaliser.EXACT_POLAR:
        phi, err = _polar_integral(spectrum, lambda zeta: theta / (theta * theta + zeta[:, None]))
    else:
        phi, err = _contour_integral(spectrum, lambda zeta: theta / (theta * theta + zeta[:, None]),
                                     newton_schulz_polynomial)
    return OrthogonalisedStep(spectrum, orthogonaliser, phi, err)


def susceptibility(spectrum: Spectrum, orthogonaliser: Orthogonaliser) -> float:
    """chi = lim phi_k / theta_k as M -> 0: the polar factor's closed form, the quintic's (Marchenko-Pastur) through
    the same contour with G_k / theta_k -> 1 / zeta at M = 0."""
    if orthogonaliser is Orthogonaliser.EXACT_POLAR:
        return polar_susceptibility(spectrum.rows, spectrum.cols, spectrum.noise)
    noise = Spectrum(np.zeros_like(spectrum.theta), spectrum.rows, spectrum.cols, spectrum.noise)
    value, _ = _contour_integral(noise, lambda zeta: 1 / zeta[:, None], newton_schulz_polynomial)
    return float(value[0]) / spectrum.noise


def _counts(spectrum: Spectrum):
    """The distinct theta_i^2 and their multiplicities among the n row and m column directions."""
    theta = spectrum.unit
    rows = np.concatenate([theta, np.zeros(spectrum.rows - theta.size)])
    cols = np.concatenate([theta, np.zeros(spectrum.cols - theta.size)])
    values = np.unique(np.concatenate([rows, cols]))
    count = lambda full: np.array([(full == v).sum() for v in values], dtype=float)
    return values * values, count(rows), count(cols)


def _solve(spectrum: Spectrum, x: np.ndarray, height: np.ndarray, frobenius: float) -> np.ndarray:
    """zeta at z = (F (x + i height))^2, continued down vertical lines in the s-plane (module docstring)."""
    squares, n_count, m_count = _counts(spectrum)

    def residual(zeta, z):
        d = 1 / (zeta[:, None] + squares)
        sn, sm = 1 - (d * n_count).sum(1), 1 - (d * m_count).sum(1)
        dn, dm = (d * d * n_count).sum(1), (d * d * m_count).sum(1)
        return zeta * sn * sm + z, sn * sm + zeta * (dn * sm + dm * sn), sn, sm

    distance = np.maximum(4 * x.max(initial=0.0) + 5 - height, 0.0)
    zeta = spectrum.rows + spectrum.cols - (frobenius * (x + 1j * (height + distance))) ** 2
    for step in range(int(math.ceil(math.log(1e-14) / math.log(CONTINUATION))) + 1):
        z = (frobenius * (x + 1j * (height + distance * CONTINUATION ** step))) ** 2
        for _ in range(3):
            r, dr, _, _ = residual(zeta, z)
            zeta = zeta - r / dr
    z = (frobenius * (x + 1j * height)) ** 2
    for _ in range(50):
        r, dr, sn, sm = residual(zeta, z)
        zeta = zeta - r / dr
        if np.all(np.abs(r) <= 1e-12 * (np.abs(z) + np.abs(zeta))):
            break
    else:
        raise ArithmeticError("the deterministic equivalent's fixed point did not converge")
    upper = z.imag > 0
    if np.any(((1 / sn).imag[upper] < -1e-12) | ((1 / sm).imag[upper] < -1e-12)):
        raise ArithmeticError("the continued fixed point left the Stieltjes branch")
    return zeta


def _adaptive(f, lo: float, hi: float):
    """int_lo^hi f by panel bisection: Gauss-Legendre on a panel against its two halves; returns (value, error)."""
    nodes, weights = np.polynomial.legendre.leggauss(NODES)
    panels = np.linspace(lo, hi, 9)
    pending = np.stack([panels[:-1], panels[1:]], axis=1)
    total = error = 0.0
    while len(pending):
        if len(pending) > MAX_PANELS:
            raise ArithmeticError("adaptive quadrature exceeded its panel budget")
        a, b = pending[:, :1], pending[:, 1:]
        mid = (a + b) / 2
        spans = [(a, b), (a, mid), (mid, b)]
        points = np.concatenate([(l + r) / 2 + (r - l) / 2 * nodes for l, r in spans], axis=1)
        values = f(points.ravel()).reshape(*points.shape, -1)
        parts = [np.einsum("pj,pjk->pk", (r - l) / 2 * weights, values[:, i * NODES:(i + 1) * NODES])
                 for i, (l, r) in enumerate(spans)]
        whole, halves = parts[0], parts[1] + parts[2]
        gap = np.abs(whole - halves).max(axis=1)
        done = gap <= TOLERANCE * (b - a)[:, 0] / (hi - lo)
        total = total + halves[done].sum(axis=0)
        error += float(gap[done].sum())
        a, mid, b = a[~done, 0], mid[~done, 0], b[~done, 0]
        pending = np.concatenate([np.stack([a, mid], 1), np.stack([mid, b], 1)])
    return total, error


def _polar_integral(spectrum: Spectrum, kernel):
    """(2F / pi) int_0^inf kernel(zeta(-(F tau)^2)) dtau, tau = u / (1 - u)."""
    frobenius = spectrum.frobenius

    def f(u):
        tau = u / (1 - u)
        zeta = _solve(spectrum, np.zeros_like(tau), tau, frobenius).real
        return kernel(zeta) / ((1 - u) ** 2)[:, None]
    value, error = _adaptive(f, 0.0, 1.0)
    return 2 * frobenius / math.pi * value, 2 * frobenius / math.pi * error


def _contour_integral(spectrum: Spectrum, kernel, singular_map):
    """-(2F / pi) Im int_gamma q(s) kernel(zeta(F^2 s^2)) ds over gamma (module docstring), F the executed norm and
    q = ``singular_map``, odd and entire."""
    normaliser = spectrum.frobenius + NEWTON_SCHULZ_EPS / spectrum.noise
    edge = (spectrum.unit.max() + math.sqrt(spectrum.rows) + math.sqrt(spectrum.cols)) / normaliser
    right = 1.01 * edge
    height = right / 8
    grid = np.linspace(0.0, right, 4097)
    while np.abs(singular_map(grid + 1j * height)).max() > CONTOUR_BOUND:
        height /= 2
    if np.abs(singular_map(right + 1j * np.linspace(0, height, 257))).max() > CONTOUR_BOUND:
        raise ArithmeticError("the Newton-Schulz map is unbounded on the contour's right side")

    def side(y):     # s = right + i y, ds = i dy
        zeta = _solve(spectrum, np.full_like(y, right), y, normaliser)
        return 1j * singular_map(right + 1j * y)[:, None] * kernel(zeta)

    def top(x):      # s = x + i height, traversed from right to 0
        zeta = _solve(spectrum, x, np.full_like(x, height), normaliser)
        return -singular_map(x + 1j * height)[:, None] * kernel(zeta)
    pieces = [_adaptive(lambda t, g=g: g(t).imag, 0.0, hi) for g, hi in ((side, height), (top, right))]
    value = sum(v for v, _ in pieces)
    return -2 * normaliser / math.pi * value, 2 * normaliser / math.pi * sum(e for _, e in pieces)
