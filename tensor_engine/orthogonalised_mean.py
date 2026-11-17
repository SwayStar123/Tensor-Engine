"""E Phi(M + Z) for Z iid N(0, s^2) (n x m), Phi the polar factor or the shipped quintic: sum_k phi_k u_k v_k^T by
bi-orthogonal invariance, phi_k from the information-plus-noise deterministic equivalent (Hachem, Loubaton & Najim
2007, Ann. Appl. Probab. 17(3); Dozier & Silverstein 2007). In units s = 1: zeta (1 - S_n)(1 - S_m) = -z,
S_n = sum_{i <= n} 1 / (theta_i^2 + zeta) (theta = 0 past min(n, m)), and u_k^T E[(X X^T - z)^-1 X] v_k ~
G_k(z) = theta_k / (theta_k^2 + zeta), Stieltjes transform of sum_i sigma_i <u_k, u^_i><v^_i, v_k> delta_{sigma_i^2}.
Polar: phi_k = (2 / pi) int_0^inf G_k(-t^2) dt. Quintic, ||X||_F taken at its concentrated value F: q(s) / s is a
polynomial in s^2, so phi_k = -(2F / pi) Im int q(s) G_k(F^2 s^2) ds on a contour (z = F^2 s^2) round the support.
Not exact in O17's sense: a large-matrix equivalent with an O(1/N) error whose constant is measured, not bounded
(tests), and an adaptive Gauss-Legendre error estimate that is not a certificate.
Polar chi = E||Z||_* / (s^2 n m) = I(c) / (s sqrt(max(n, m))), I the Marchenko-Pastur mean singular value
b((a^2 + b^2) E(k) - 2 a^2 K(k)) / (3 pi c), a, b = 1 -+ sqrt c, k^2 = 1 - a^2 / b^2. Outlier: Benaych-Georges &
Nadakuditi 2012 (J. Multivariate Anal. 111), checked against Monte Carlo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.special import ellipe, ellipk

from .linear_filter import Filter
from .newton_schulz import NEWTON_SCHULZ_EPS, Orthogonaliser, newton_schulz_polynomial

TOLERANCE = 1e-9            # absolute quadrature budget on each phi_k
GAUSS = np.polynomial.legendre.leggauss(12)     # nodes and weights per panel
MAX_PANELS = 1 << 14
CONTOUR_BOUND = 2.0         # largest |q| allowed on the quintic's contour (conditioning only)
MIN_HEIGHT = 1e-6           # the contour's lowest height, relative to its right end
CONTINUATION = 0.75         # the continuation's step: distance to the target height shrinks by this factor
EDGE_GRID = 4097            # log-spaced zeta for the support's right edge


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
    kernel = _directions(spectrum.unit)
    if orthogonaliser is Orthogonaliser.EXACT_POLAR:
        phi, err = _polar_integral(spectrum, kernel)
    else:
        phi, err = _contour_integral(spectrum, kernel, newton_schulz_polynomial)
    return OrthogonalisedStep(spectrum, orthogonaliser, phi, err)


def susceptibility(spectrum: Spectrum, orthogonaliser: Orthogonaliser) -> float:
    """chi = lim phi_k / theta_k as M -> 0, at zero mean (the quintic's F = sqrt(n m)): the polar factor's closed
    form, the quintic's through the contour with G_k / theta_k -> 1 / zeta."""
    if orthogonaliser is Orthogonaliser.EXACT_POLAR:
        return polar_susceptibility(spectrum.rows, spectrum.cols, spectrum.noise)
    noise = Spectrum(np.zeros_like(spectrum.theta), spectrum.rows, spectrum.cols, spectrum.noise)
    value, _ = _contour_integral(noise, lambda zeta: 1 / zeta[:, None], newton_schulz_polynomial)
    return float(value[0]) / spectrum.noise


def _directions(theta: np.ndarray):
    """zeta -> G_k = theta_k / (theta_k^2 + zeta) for every k (units s = 1)."""
    return lambda zeta: theta / (theta * theta + zeta[:, None])


def _counts(spectrum: Spectrum):
    """The distinct theta_i^2 and their multiplicities among the n row and m column directions."""
    theta = spectrum.unit
    rows = np.concatenate([theta, np.zeros(spectrum.rows - theta.size)])
    cols = np.concatenate([theta, np.zeros(spectrum.cols - theta.size)])
    values = np.unique(np.concatenate([rows, cols]))
    n_count, m_count = ((full[:, None] == values).sum(0).astype(float) for full in (rows, cols))
    return values * values, n_count, m_count


def _support_edge(spectrum: Spectrum) -> float:
    """The equivalent's largest squared singular value: on real zeta < -theta_max^2 the equation's inverse
    lambda(zeta) = -zeta (1 - S_n)(1 - S_m) runs from +inf down to the edge, its first local minimum from the left."""
    squares, n_count, m_count = _counts(spectrum)
    top = squares.max()
    u = np.geomspace(1e-9, 1e9, EDGE_GRID) * (top + spectrum.rows + spectrum.cols)
    d = 1 / (squares - top - u[:, None])        # 1 / (theta_i^2 + zeta), zeta = -top - u
    lam = (top + u) * (1 - (d * n_count).sum(1)) * (1 - (d * m_count).sum(1))
    rising = np.flatnonzero(np.diff(lam[::-1]) > 0)     # walking from zeta = -inf
    return float(lam[::-1][rising[0]]) if rising.size else float(lam.min())


def _solve(spectrum: Spectrum, x: np.ndarray, height: np.ndarray, frobenius: float) -> np.ndarray:
    """zeta at z = (F (x + i height))^2, continued down vertical lines in the s-plane from Im s = 4 max x + 5, where
    zeta ~ n + m - z, then Newton to relative convergence of zeta and of every theta_i^2 + zeta (each term of S and
    each G_k; 1 - S itself cancels to below its rounding near the hard edge)."""
    squares, n_count, m_count = _counts(spectrum)

    def newton(zeta, z):
        d = 1 / (zeta[:, None] + squares)
        sn, sm = 1 - (d * n_count).sum(1), 1 - (d * m_count).sum(1)     # elementwise: complex BLAS threads stall
        dn, dm = (d * d * n_count).sum(1), (d * d * m_count).sum(1)
        step = (zeta * sn * sm + z) / (sn * sm + zeta * (dn * sm + dm * sn))
        change = np.abs(step) * (1 / np.abs(zeta) + np.abs(d).max(axis=1))
        return zeta - step, change, sn, sm

    distance = np.maximum(4 * x.max(initial=0.0) + 5 - height, 0.0)
    zeta = spectrum.rows + spectrum.cols - (frobenius * (x + 1j * (height + distance))) ** 2
    for step in range(int(math.ceil(math.log(1e-14) / math.log(CONTINUATION))) + 1):
        z = (frobenius * (x + 1j * (height + distance * CONTINUATION ** step))) ** 2
        for _ in range(3):
            zeta = newton(zeta, z)[0]
    z = (frobenius * (x + 1j * height)) ** 2
    for _ in range(50):
        zeta, change, sn, sm = newton(zeta, z)
        if np.all(change <= 1e-12):
            break
    else:
        raise ArithmeticError("the deterministic equivalent's fixed point did not converge")
    upper, negative = z.imag > 0, (z.imag == 0) & (z.real < 0)
    if np.any(((1 / sn).imag[upper] < -1e-12) | ((1 / sm).imag[upper] < -1e-12)):
        raise ArithmeticError("the continued fixed point left the Stieltjes branch")
    if np.any((np.abs(zeta.imag) > 1e-12 * np.abs(zeta))[negative] | (sn.real <= 0)[negative]
              | (sm.real <= 0)[negative]):
        raise ArithmeticError("the fixed point on the negative axis is not the real root with 1 - S > 0")
    return zeta


def _adaptive(f, lo: float, hi: float, budget: float):
    """int_lo^hi f by panel bisection, Gauss-Legendre on a panel against its two halves, each panel's gap within its
    share of ``budget``; returns (value, summed gap)."""
    nodes, weights = GAUSS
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
        parts = [np.einsum("pj,pjk->pk", (r - l) / 2 * weights, values[:, i * nodes.size:(i + 1) * nodes.size])
                 for i, (l, r) in enumerate(spans)]
        whole, halves = parts[0], parts[1] + parts[2]
        gap = np.abs(whole - halves).max(axis=1)
        done = gap <= budget * (b - a)[:, 0] / (hi - lo)
        total = total + halves[done].sum(axis=0)
        error += float(gap[done].sum())
        a, mid, b = a[~done, 0], mid[~done, 0], b[~done, 0]
        pending = np.concatenate([np.stack([a, mid], 1), np.stack([mid, b], 1)])
    return total, error


def _checked(value, error, scale):
    """phi = scale * value, its error within TOLERANCE."""
    if scale * error > TOLERANCE:
        raise ArithmeticError(f"quadrature error {scale * error:.3g} exceeds its budget {TOLERANCE:g}")
    return scale * value, scale * error


def _polar_integral(spectrum: Spectrum, kernel):
    """(2F / pi) int_0^inf kernel(zeta(-(F tau)^2)) dtau, tau = u / (1 - u)."""
    frobenius = spectrum.frobenius
    scale = 2 * frobenius / math.pi

    def f(u):
        tau = u / (1 - u)
        zeta = _solve(spectrum, np.zeros_like(tau), tau, frobenius).real
        return kernel(zeta) / ((1 - u) ** 2)[:, None]
    return _checked(*_adaptive(f, 0.0, 1.0, TOLERANCE / scale), scale)


def _contour_integral(spectrum: Spectrum, kernel, singular_map):
    """-(2F / pi) Im int_gamma q(s) kernel(zeta(F^2 s^2)) ds, F the executed norm and q = ``singular_map`` (odd,
    entire), gamma from the right end s_R (past the support) up to s_R + i h and left to i h."""
    normaliser = spectrum.frobenius + NEWTON_SCHULZ_EPS / spectrum.noise
    scale = 2 * normaliser / math.pi
    right = 1.01 * math.sqrt(_support_edge(spectrum)) / normaliser
    with np.errstate(over="ignore", invalid="ignore"):
        escapes = not np.abs(singular_map(np.array([right]))).max() <= CONTOUR_BOUND
    if escapes:
        raise ArithmeticError(f"the equivalent's support reaches s = {right:.3g}, past the map's bounded band")
    height = right / 8
    grid = np.linspace(0.0, right, 4097)
    while np.abs(singular_map(grid + 1j * height)).max() > CONTOUR_BOUND:
        height /= 2
        if height < MIN_HEIGHT * right:
            raise ArithmeticError("no contour height keeps the map bounded")
    if np.abs(singular_map(right + 1j * np.linspace(0, height, 257))).max() > CONTOUR_BOUND:
        raise ArithmeticError("the map is unbounded on the contour's right side")

    def side(y):     # s = right + i y, ds = i dy
        zeta = _solve(spectrum, np.full_like(y, right), y, normaliser)
        return (1j * singular_map(right + 1j * y)[:, None] * kernel(zeta)).imag

    def top(x):      # s = x + i height, traversed from right to 0
        zeta = _solve(spectrum, x, np.full_like(x, height), normaliser)
        return (-singular_map(x + 1j * height)[:, None] * kernel(zeta)).imag
    budget = TOLERANCE / (2 * scale)
    (v1, e1), (v2, e2) = _adaptive(side, 0.0, height, budget), _adaptive(top, 0.0, right, budget)
    return _checked(-(v1 + v2), e1 + e2, scale)
