"""Closed-form Gaussian expectations of activations, the exact side of `constants`.

A piecewise-polynomial activation (`Piecewise`: identity, relu, leaky relu, abs, relu6, hardsigmoid, hardswish) has
every moment, mean absolute value and correlation kernel in closed form: truncated Gaussian moments (Phi and phi at
the breakpoints) in one dimension, and in two the same plus bivariate normal rectangle probabilities (Owen's T). exp,
sin and exact GELU state their own (`Exp`, `Sin`, `Gelu`: lognormal, the Gaussian characteristic function, Stein's
lemma with orthant probabilities). A form returns None for what it does not cover; `constants` integrates that by
quadrature. Inputs are centred Gaussians of variance ``v`` (for `abs_mean`, RMS ``r``); a kernel reads two at correlation ``rho``.
"""
from __future__ import annotations

import math
from functools import cache
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.special import erfcx, ndtr, owens_t

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
NEAR_ONE = 1e-9
_X = P([0.0, 1.0])
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_UNIT_NODES = (_NODES + 1) / 2


def _partners(indices):
    """Pair the first slot with each other slot; the rest still need pairing."""
    for j in range(1, len(indices)):
        yield indices[j], indices[1:j] + indices[j + 1:]


def isserlis(covariance, terms) -> float:
    """E sum c prod_i X_i for centred joint Gaussians. Terms are (c, tuple of indices), repetitions allowed."""
    @cache
    def moment(indices):
        if not indices:
            return 1.0
        if len(indices) % 2:
            return 0.0
        return math.fsum(covariance[indices[0]][j] * moment(rest) for j, rest in _partners(indices))

    return math.fsum(c * moment(indices) for c, indices in terms if c)


def gram_pair(a, b, direct, crossed, reversed_):
    """Contract E[R_ij R_kl], R the Gram of i.i.d. Gaussian rows given covariance S, a=E(tr S)^2, b=E tr S².
    Pairing i with j leaves two feature traces; with k or l one. Arguments give the three row contractions."""
    return a * direct + b * (crossed + reversed_)


def gram_moments(a, b, d):
    """E(tr R/d)^2, E tr((R/d)^2) for d rows. Crossing the trace's row indices costs a factor 1/d."""
    return gram_pair(a, b, 1, 1 / d, 1 / d), gram_pair(a, b, 1 / d, 1 / d, 1)


def _pdf(x: float) -> float:
    return INV_SQRT_2PI * math.exp(-0.5 * x * x) if math.isfinite(x) else 0.0


def _cdf(x: float) -> float:
    return float(ndtr(x))


def _width(rho: float) -> float:
    """sqrt(1 - rho^2), accurate near |rho| = 1."""
    return math.sqrt((1.0 - rho) * (1.0 + rho))


def bivariate_cdf(h: float, k: float, rho: float, c: float | None = None) -> float:
    """P(X <= h, Y <= k) for standard normals of correlation |rho| < 1, by Owen's T (Owen 1956); ``c`` is
    sqrt(1 - rho^2) when the caller has it more accurately than from rho."""
    if math.isinf(h) or math.isinf(k):
        low = min(h, k)
        return 0.0 if math.isinf(low) and low < 0 else _cdf(low)
    c = _width(rho) if c is None else c
    if h == 0 and k == 0:
        return 0.25 + math.atan2(rho, c) / (2 * math.pi)

    def t(a: float, b: float) -> float:          # T(a, (b - rho a) / (a c)), and its limit at a = 0
        return math.copysign(0.25, b) if a == 0 else float(owens_t(a, (b - rho * a) / (a * c)))

    jump = 0.0 if h * k > 0 or (h * k == 0 and h + k >= 0) else 0.5
    return 0.5 * (_cdf(h) + _cdf(k)) - t(h, k) - t(k, h) - jump


def _truncated(n: int, a: float, b: float) -> list[float]:
    """Integrals of z^j phi(z), j=0..n. Reflect to the positive half-line, cancelling odd parts exactly."""
    if not a < b:
        return [0.0] * (n + 1)
    if -a > b:
        return [(-m if j % 2 else m) for j, m in enumerate(_truncated(n, -b, -a))]
    if a < 0:
        half, rest = _truncated(n, 0.0, -a), _truncated(n, -a, b)
        return [r if j % 2 else r + 2 * h for j, (h, r) in enumerate(zip(half, rest))]

    # Factor exp(-a²/2) out; split it in two so z^j can rescue an underflowing density.
    factor = math.exp(-0.25 * a * a)
    if not factor:
        return [0.0] * (n + 1)
    width = b - a
    drop = width * (a + b) / 2
    if drop <= 4:
        # Positive rule, exact through degree 63. For j <= 8 expand exp(-u), u=(z²-a²)/2,
        # about 2 through order 27: relative quadrature error <= 2 exp(4) 2^28 / 28! < 1e-18.
        t = width * _UNIT_NODES
        weights = _WEIGHTS * np.exp(-t * (a + t / 2))
        values = [width * INV_SQRT_2PI / 2 * float(weights @ ((a + t) ** j)) for j in range(n + 1)]
    else:
        # Survival probabilities, not two CDFs near 1. Here phi(b)/phi(a) < exp(-4), b > sqrt(8).
        ratio = math.exp(-drop)
        mass = (erfcx(a / math.sqrt(2)) - ratio * erfcx(b / math.sqrt(2))) / 2
        values = [float(mass), INV_SQRT_2PI * (1 - ratio)]
        for j in range(2, n + 1):
            boundary = a ** (j - 1) - (b ** (j - 1) * ratio if ratio else 0.0)
            values.append(INV_SQRT_2PI * boundary + (j - 1) * values[j - 2])
    return [factor * (factor * m) for m in values[:n + 1]]


def poly_mean(poly: P, a: float = -math.inf, b: float = math.inf, r: float = 1.0) -> float:
    """Integral of poly(x) over (a,b) against N(0,r²). Horner avoids forming powers of r."""
    if not a < b:
        return 0.0
    if math.isinf(a) and math.isinf(b):
        return isserlis([[r * r]], ((c, (0,) * j) for j, c in enumerate(poly.coef)))
    moments = _truncated(len(poly.coef) - 1, a / r, b / r)
    integral = 0.0
    for c, moment in zip(reversed(poly.coef), reversed(moments)):
        integral = integral * r + float(c) * moment
    return integral


def _shifted_mean(poly: P, a: float, b: float, s: float, mu: float) -> float:
    """int_a^b poly(x) phi(s (x + mu)) dx (s > 0), by u = s (x + mu)."""
    return poly_mean(poly(P([-mu, 1.0 / s])), s * (a + mu), s * (b + mu)) / s


def _cdf_moments(n: int, alpha: float, beta: float, a: float, b: float) -> list[float]:
    """[int_a^b x^m phi(x) Phi(alpha + beta x) dx for m = 0..n], x^m phi(x) integrated by parts; m = 0 is a bivariate
    normal probability."""
    s = math.sqrt(1.0 + beta * beta)
    mu, scale = alpha * beta / (s * s), _pdf(alpha / s)     # phi(x) phi(alpha + beta x) = scale phi(s (x + mu))
    out = [bivariate_cdf(b, alpha / s, -beta / s, 1.0 / s) - bivariate_cdf(a, alpha / s, -beta / s, 1.0 / s)]
    for m in range(1, n + 1):
        ends = sum(sign * x ** (m - 1) * _pdf(x) * _cdf(alpha + beta * x)
                   for sign, x in ((1.0, a), (-1.0, b)) if math.isfinite(x))
        cross = beta * scale * _shifted_mean(_X ** (m - 1), a, b, s, mu) if scale else 0.0
        out.append(ends + cross + (m - 1) * (out[m - 2] if m >= 2 else 0.0))
    return out


def _ladder(n: int, t: P) -> P:
    """A_n(t): A_0 = 0, A_1 = 1, A_n = t^(n-1) + (n-1) A_(n-2), so int_L^U w^n phi = A_n(L) phi(L) - A_n(U) phi(U)
    + (n-1)!! [Phi(U) - Phi(L)] (the double factorial for even n, else 0)."""
    a = [P([0.0]), P([1.0])]
    for j in range(2, n + 1):
        a.append(t ** (j - 1) + (j - 1) * a[j - 2])
    return a[n]


def _bivariate_mean(f: P, a: tuple[float, float], g: P, b: tuple[float, float], rho: float) -> float:
    """E[f(X) g(Y) 1{X in a} 1{Y in b}] for standard normals of correlation |rho| < 1: with Y = rho X + c W, the W
    integral over [(b0 - rho X) / c, (b1 - rho X) / c] is Phi and phi of lines in X, integrated against f(X) phi(X)."""
    if not (a[0] < a[1] and b[0] < b[1]):
        return 0.0
    if all(map(math.isinf, (*a, *b))):
        return isserlis([[1, rho], [rho, 1]], ((x * y, (0,) * i + (1,) * j)
                                              for i, x in enumerate(f.coef) for j, y in enumerate(g.coef)))
    c = _width(rho)
    lines = [None if not math.isfinite(edge) else (edge / c, -rho / c) for edge in b]   # L(X), U(X) = alpha + beta X
    total = 0.0
    for n in range(len(g.coef)):                     # g(rho x + c w) = sum_n q_n(x) w^n
        q = sum((P([0.0] * (k - n) + [g.coef[k] * math.comb(k, n) * rho ** (k - n) * c ** n])
                 for k in range(n, len(g.coef))), P([0.0]))
        weight = f * q
        if not np.any(weight.coef):
            continue
        double = isserlis([[1]], [(1, (0,) * n)])
        for sign, line, edge in ((1.0, lines[1], b[1]), (-1.0, lines[0], b[0])):
            if double:
                if line is None:
                    total += sign * double * (poly_mean(weight, *a) if edge > 0 else 0.0)
                else:
                    total += sign * double * float(np.dot(weight.coef, _cdf_moments(len(weight.coef) - 1, *line, *a)))
            if n >= 1 and line is not None:
                alpha, beta = line
                s = math.sqrt(1.0 + beta * beta)
                if scale := _pdf(alpha / s):
                    total -= sign * scale * _shifted_mean(weight * _ladder(n, P([alpha, beta])), *a, s,
                                                          alpha * beta / (s * s))
    return total


Piece = tuple[float, float, tuple[float, ...]]       # (low, high, polynomial coefficients from degree 0)


@dataclass(frozen=True)
class Piecewise:
    """phi(x) = a polynomial on each interval (low, high] (zero elsewhere); x in the activation's own input units."""
    pieces: tuple[Piece, ...]

    def _scaled(self, r: float) -> list[tuple[float, float, P]]:
        """The pieces of phi(r z) in z."""
        return [(lo / r, hi / r, P(coef)(P([0.0, r]))) for lo, hi, coef in self.pieces]

    def derivative(self) -> Piecewise:
        return Piecewise(tuple((lo, hi, tuple(P(coef).deriv().coef)) for lo, hi, coef in self.pieces))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        return sum((np.where((lo < x) & (x <= hi), P(coef)(x), 0.0) for lo, hi, coef in self.pieces), np.zeros_like(x))

    def moment(self, p: int, v: float) -> float:
        return self.moment_at_rms(p, math.sqrt(v))

    def moment_at_rms(self, p: int, r: float) -> float:
        return sum(poly_mean(P(coef) ** p, lo, hi, r) for lo, hi, coef in self.pieces)

    def abs_mean(self, r: float) -> float:
        """Split at roots in the original coordinates. Each resulting piece has one sign."""
        total = 0.0
        for lo, hi, coef in self.pieces:
            poly = P(coef)
            roots = sorted(float(z.real) for z in poly.roots() if abs(z.imag) < 1e-12 and lo < z.real < hi)
            for a, b in zip([lo, *roots], [*roots, hi]):
                total += abs(poly_mean(poly, a, b, r))
        return total

    @property
    def continuous(self) -> bool:
        ends = {e for lo, hi, _ in self.pieces for e in (lo, hi) if math.isfinite(e)}
        left = {e: sum(float(P(c)(e)) for lo, hi, c in self.pieces if lo < e <= hi) for e in ends}
        right = {e: sum(float(P(c)(e)) for lo, hi, c in self.pieces if lo <= e < hi) for e in ends}
        return all(math.isclose(left[e], right[e], abs_tol=1e-15) for e in ends)

    def kernel(self, v: float, rho: float) -> float:
        """E[phi(x) phi(y)] for x, y ~ N(0, v) of correlation rho. Within NEAR_ONE of |rho| = 1 the Owen-T differences
        cancel (error ~1e-16 / sqrt(1 - |rho|)); a continuous phi takes Price's first order there, dK/drho =
        v E[phi'(x) phi'(y)], off by O((1 - |rho|)^(3/2))."""
        side = math.copysign(1.0, rho)
        if 0 < 1 - abs(rho) < NEAR_ONE and self.continuous:
            return self.kernel(v, side) + (rho - side) * v * self.derivative().kernel(v, side)
        pieces = self._scaled(math.sqrt(v))
        if rho == 1:
            return self.moment(2, v)
        if rho == -1:
            return sum(poly_mean(f * g(-_X), max(a0, -b1), min(a1, -b0))
                       for a0, a1, f in pieces for b0, b1, g in pieces)
        return sum(_bivariate_mean(f, (a0, a1), g, (b0, b1), rho) for a0, a1, f in pieces for b0, b1, g in pieces)


class Exp:
    """exp of N(0, v): lognormal, E e^(p x) = e^(p^2 v / 2), E e^(x + y) = e^(v (1 + rho)); exp' = exp."""

    @staticmethod
    def derivative() -> type:
        return Exp

    @staticmethod
    def moment(p: int, v: float) -> float:
        return math.exp(p * p * v / 2)

    @staticmethod
    def abs_mean(r: float) -> float:
        return math.exp(r * r / 2)

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        return math.exp(v * (1 + rho))


class Sin:
    """sin of N(0, v), from E cos(k x) = e^(-k^2 v / 2): E sin x sin y = e^(-v) sinh(rho v),
    E sin^2 = (1 - e^(-2v)) / 2, E sin^4 = (3 - 4 e^(-2v) + e^(-8v)) / 8; E|sin| has no closed form."""

    @staticmethod
    def derivative() -> type:
        return Cos

    @staticmethod
    def moment(p: int, v: float) -> float | None:
        return {1: 0.0, 2: (1 - math.exp(-2 * v)) / 2, 4: (3 - 4 * math.exp(-2 * v) + math.exp(-8 * v)) / 8}.get(p)

    @staticmethod
    def abs_mean(r: float) -> None:
        return None

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        return math.exp(-v) * math.sinh(rho * v)


class Cos:
    """sin' = cos of N(0, v): E cos x cos y = e^(-v) cosh(rho v), E cos = e^(-v/2), E cos^2 = (1 + e^(-2v)) / 2,
    E cos^4 = (3 + 4 e^(-2v) + e^(-8v)) / 8."""

    @staticmethod
    def moment(p: int, v: float) -> float | None:
        return {1: math.exp(-v / 2), 2: (1 + math.exp(-2 * v)) / 2,
                4: (3 + 4 * math.exp(-2 * v) + math.exp(-8 * v)) / 8}.get(p)

    @staticmethod
    def abs_mean(r: float) -> None:
        return None

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        return math.exp(-v) * math.cosh(rho * v)


def _orthant(rho: float) -> float:
    """P(A >= 0, B >= 0) for centred normals of correlation rho (Sheppard)."""
    return 0.25 + math.asin(max(-1.0, min(1.0, rho))) / (2 * math.pi)


class Gelu:
    """Exact GELU x Phi(x) of N(0, v). Phi(x) = P(U <= x) for an independent standard U, so with A = x - U, B = y - U'
    (variance 1 + v, covariance rho v) Stein's lemma gives E[x Phi(x)] = v / sqrt(2 pi (1 + v)) and
    E[x Phi(x) y Phi(y)] = rho v P(A, B >= 0) + v (v - rho^2 v (v - 1) / (1 + v)) / (2 pi sqrt((1 + v)^2 - rho^2 v^2))
    with P(A, B >= 0) = 1/4 + arcsin(rho v / (1 + v)) / (2 pi). E gelu^4 is not
    closed here."""

    @staticmethod
    def derivative() -> type:
        return GeluDerivative

    @staticmethod
    def moment(p: int, v: float) -> float | None:
        if p == 1:
            return v * INV_SQRT_2PI / math.sqrt(1 + v)
        return Gelu.kernel(v, 1.0) if p == 2 else None

    @staticmethod
    def abs_mean(r: float) -> None:
        return None

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        s = 1 + v
        return (rho * v * _orthant(rho * v / s)
                + v * (v - rho * rho * v * (v - 1) / s) / (2 * math.pi * math.sqrt(s * s - rho * rho * v * v)))


class GeluDerivative:
    """gelu' = Phi(x) + x phi(x) of N(0, v), Sigma = v [[1, rho], [rho, 1]]: E[Phi Phi] = P(A, B >= 0);
    E[Phi(x) y phi(y)] tilts y's law by phi(y) (Sigma'' = Sigma (I + D Sigma)^-1, D = diag(0, 1), mass
    1 / sqrt(2 pi (1 + v))) and is then Sigma''_12 / sqrt(2 pi (1 + Sigma''_11)); E[x phi(x) y phi(y)] =
    Sigma'_12 / (2 pi sqrt(det(I + Sigma))), Sigma' = Sigma (I + Sigma)^-1. E gelu' = 1/2."""

    @staticmethod
    def moment(p: int, v: float) -> float | None:
        if p == 1:
            return 0.5
        return GeluDerivative.kernel(v, 1.0) if p == 2 else None

    @staticmethod
    def abs_mean(r: float) -> None:
        return None

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        sigma = v * np.array([[1.0, rho], [rho, 1.0]])
        eye = np.eye(2)
        both = sigma @ np.linalg.inv(eye + sigma)
        tilt = sigma @ np.linalg.inv(eye + np.diag([0.0, 1.0]) @ sigma)
        cross = tilt[0, 1] / math.sqrt(2 * math.pi * (1 + tilt[0, 0])) / math.sqrt(2 * math.pi * (1 + v))
        return (_orthant(rho * v / (1 + v)) + 2 * cross
                + both[0, 1] / (2 * math.pi * math.sqrt(np.linalg.det(eye + sigma))))
