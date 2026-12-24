"""Closed-form Gaussian expectations of activations, the exact side of `constants`.

A piecewise-polynomial activation (`Piecewise`: identity, relu, leaky relu, abs, relu6, hardsigmoid, hardswish) has
every moment, mean absolute value and correlation kernel in closed form: truncated Gaussian moments (Phi and phi at
the breakpoints) in one dimension, and in two the same plus bivariate normal rectangle probabilities (Owen's T). exp,
sin and exact GELU state their own (`Exp`, `Sin`, `Gelu`: lognormal, the Gaussian characteristic function, Stein's
lemma with orthant probabilities); a sum of x^m e^(k x) its tilted Gaussian (`ExpPolynomial`). A form returns None for what it does not cover; `constants` integrates that by
quadrature. Inputs are centred Gaussians of variance ``v``; a kernel reads two of them at correlation ``rho``.
"""
from __future__ import annotations

import math
from fractions import Fraction
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.special import ndtr, owens_t

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
NEAR_ONE = 1e-9
_X = P([0.0, 1.0])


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
    """[int_a^b z^j phi(z) dz for j = 0..n]: M_j = a^(j-1) phi(a) - b^(j-1) phi(b) + (j-1) M_(j-2)."""
    pa, pb = _pdf(a), _pdf(b)
    out = [_cdf(b) - _cdf(a), pa - pb]
    for j in range(2, n + 1):
        out.append((a ** (j - 1) * pa if pa else 0.0) - (b ** (j - 1) * pb if pb else 0.0) + (j - 1) * out[j - 2])
    return out[:n + 1]


def _poly_mean(poly: P, a: float, b: float) -> float:
    """int_a^b poly(z) phi(z) dz."""
    return float(np.dot(poly.coef, _truncated(len(poly.coef) - 1, a, b))) if a < b else 0.0


def _shifted_mean(poly: P, a: float, b: float, s: float, mu: float) -> float:
    """int_a^b poly(x) phi(s (x + mu)) dx (s > 0), by u = s (x + mu)."""
    return _poly_mean(poly(P([-mu, 1.0 / s])), s * (a + mu), s * (b + mu)) / s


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
    c = _width(rho)
    lines = [None if not math.isfinite(edge) else (edge / c, -rho / c) for edge in b]   # L(X), U(X) = alpha + beta X
    total = 0.0
    for n in range(len(g.coef)):                     # g(rho x + c w) = sum_n q_n(x) w^n
        q = sum((P([0.0] * (k - n) + [g.coef[k] * math.comb(k, n) * rho ** (k - n) * c ** n])
                 for k in range(n, len(g.coef))), P([0.0]))
        weight = f * q
        if not np.any(weight.coef):
            continue
        double = math.prod(range(n - 1, 0, -2)) if n % 2 == 0 else 0
        for sign, line, edge in ((1.0, lines[1], b[1]), (-1.0, lines[0], b[0])):
            if double:
                if line is None:
                    total += sign * double * (_poly_mean(weight, *a) if edge > 0 else 0.0)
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


def _common(a, b):
    """Two piece lists covering the line on their common refinement: (low, high, (their polynomials))."""
    ends = sorted({e for lo, hi, _ in (*a, *b) for e in (lo, hi)})
    at = lambda pieces, x: next(u for lo, hi, u in pieces if lo <= x <= hi)  # noqa: E731
    return [(lo, hi, (at(a, m), at(b, m))) for lo, hi in zip(ends, ends[1:])
            for m in [(lo + hi) / 2 if math.isfinite(lo + hi) else hi - 1 if math.isfinite(hi) else lo + 1
                      if math.isfinite(lo) else 0.0]]


@dataclass(frozen=True)
class Piecewise:
    """phi(x) = a polynomial on each interval (low, high] (zero elsewhere); x in the activation's own input units."""
    pieces: tuple[Piece, ...]

    @classmethod
    def of(cls, instructions: tuple[str, ...]) -> Piecewise | None:
        """A continuous one-variable `gauss_quad.Program` of polynomials, abs and sign whose abs and sign read affine
        pieces (so its breakpoints are their roots), as pieces; None where it is not one."""
        slots: list[list[tuple[float, float, P]]] = []
        for line in instructions:
            op, *args = line.split()
            a = [slots[int(i)] for i in args] if op not in ("r", "p") else []
            if op == "x":
                pieces = [(-math.inf, math.inf, _X)]
            elif op in ("r", "pi"):
                pieces = [(-math.inf, math.inf, P([int(args[0]) / int(args[1]) if op == "r" else math.pi]))]
            elif op in ("+", "-", "*"):
                f = {"+": lambda u, w: u + w, "-": lambda u, w: u - w, "*": lambda u, w: u * w}[op]
                pieces = [(lo, hi, f(u, w)) for lo, hi, (u, w) in _common(a[0], a[1])]
            elif op in ("neg", "sq"):
                pieces = [(lo, hi, -u if op == "neg" else u * u) for lo, hi, u in a[0]]
            elif op == "inv" and all(u.degree() == 0 for _, _, u in a[0]):
                pieces = [(lo, hi, P([1 / u.coef[0]])) for lo, hi, u in a[0]]
            elif op in ("abs", "sign") and all(u.trim().degree() <= 1 for _, _, u in a[0]):
                pieces = []
                for lo, hi, u in a[0]:
                    u = u.trim()
                    root = -u.coef[0] / u.coef[1] if u.degree() == 1 else None
                    for l, h in ([(lo, root), (root, hi)] if root is not None and lo < root < hi else [(lo, hi)]):
                        mid = (l + h) / 2 if math.isfinite(l + h) else (h - 1 if math.isfinite(h) else l + 1 if
                                                                        math.isfinite(l) else 0.0)
                        sign = float(np.sign(u(mid)))
                        pieces.append((l, h, sign * u if op == "abs" else P([sign])))
            else:
                return None
            slots.append(pieces)
        out = cls(tuple((lo, hi, tuple(u.coef)) for lo, hi, u in slots[-1]))
        return out if out.continuous else None

    def _scaled(self, r: float) -> list[tuple[float, float, P]]:
        """The pieces of phi(r z) in z."""
        return [(lo / r, hi / r, P(coef)(P([0.0, r]))) for lo, hi, coef in self.pieces]

    def derivative(self) -> Piecewise:
        return Piecewise(tuple((lo, hi, tuple(P(coef).deriv().coef)) for lo, hi, coef in self.pieces))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        return sum((np.where((lo < x) & (x <= hi), P(coef)(x), 0.0) for lo, hi, coef in self.pieces), np.zeros_like(x))

    def moment(self, p: int, v: float) -> float:
        return sum(_poly_mean(poly ** p, lo, hi) for lo, hi, poly in self._scaled(math.sqrt(v)))

    def abs_mean(self, v: float) -> float:
        total = 0.0
        for lo, hi, poly in self._scaled(math.sqrt(v)):
            roots = sorted(z.real for z in poly.roots() if abs(z.imag) < 1e-12 and lo < z.real < hi)
            for a, b in zip([lo, *roots], [*roots, hi]):
                inside = (a + b) / 2 if math.isfinite(a) and math.isfinite(b) else (
                    b - 1 if math.isfinite(b) else a + 1 if math.isfinite(a) else 0.0)
                total += math.copysign(1.0, float(poly(inside))) * _poly_mean(poly, a, b)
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
            return sum(_poly_mean(f * g(-_X), max(a0, -b1), min(a1, -b0))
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
    def abs_mean(v: float) -> float:
        return math.exp(v / 2)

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
    def abs_mean(v: float) -> None:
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
    def abs_mean(v: float) -> None:
        return None

    @staticmethod
    def kernel(v: float, rho: float) -> float:
        return math.exp(-v) * math.cosh(rho * v)


Terms = dict[tuple[int, complex], complex]       # (m, k) -> c of c x^m e^(k x)
_MAX_TERMS = 4096
CANCELLATION = 1e-6     # a closed-form sum kept only above this share of its terms' magnitude (float64 rounding)


def _exact(op, args, e) -> tuple[Fraction, Fraction, bool] | None:
    """An affine slot's constant part a + b pi (rational a, b) and whether it is x-free; None for any other slot."""
    if op == "x":
        return Fraction(0), Fraction(0), False
    if op == "r":
        return Fraction(int(args[0]), int(args[1])), Fraction(0), True
    if op == "pi":
        return Fraction(0), Fraction(1), True
    if not e or None in e:
        return None
    if op in ("+", "-"):
        sign = 1 if op == "+" else -1
        return e[0][0] + sign * e[1][0], e[0][1] + sign * e[1][1], e[0][2] and e[1][2]
    if op == "neg":
        return -e[0][0], -e[0][1], e[0][2]
    if op == "*" and (scale := next((f for f in e if f[2] and f[1] == 0), None)) is not None:
        other = e[1] if scale is e[0] else e[0]
        return scale[0] * other[0], scale[0] * other[1], other[2]
    if op == "*" and e[0][2] and e[1][2] and 0 in (e[0][1], e[1][1]):
        return e[0][0] * e[1][0], e[0][0] * e[1][1] + e[0][1] * e[1][0], True
    return None


def _phase(affine) -> complex | None:
    """e^(i s) exactly for a constant part s = b pi, b a multiple of 1/2: i^(2b); None otherwise (rounded by numpy)."""
    if affine is None or affine[0] != 0 or (2 * affine[1]).denominator != 1:
        return None
    return (1, 1j, -1, -1j)[int(2 * affine[1]) % 4]


def _summed(terms) -> float | None:
    """The real part of a sum of complex terms; None where it is not finite or cancels below `CANCELLATION` of the
    terms' total magnitude (the core's quadrature, or a refusal, reads it then)."""
    with np.errstate(over="ignore", invalid="ignore"):
        terms = list(terms)
        total, size = sum(terms), sum(abs(t) for t in terms)
    if not (math.isfinite(total.real) and math.isfinite(size)) or abs(total.real) < CANCELLATION * size:
        return None
    return float(total.real)


def _times(a: Terms, b: Terms) -> Terms | None:
    if len(a) * len(b) > _MAX_TERMS:
        return None
    out: Terms = {}
    for (m, k), c in a.items():
        for (n, l), d in b.items():
            out[m + n, k + l] = out.get((m + n, k + l), 0) + c * d
    return out


def _gaussian_moment(j: int, v: float) -> float:
    return v ** (j // 2) * math.prod(range(j - 1, 0, -2)) if j % 2 == 0 else 0.0


class ExpPolynomial:
    """A sum of c x^m e^(k x) (complex k: exp and sin of affine arguments, their sums and products) of N(0, v), from the
    tilted Gaussian E x^m e^(k x) = e^(k^2 v / 2) E (z + k v)^m, z ~ N(0, v), and its bivariate form with means
    v (k + l rho), v (l + k rho); the real part of the complex sum."""

    def __init__(self, terms: Terms):
        self.terms = {key: c for key, c in terms.items() if c != 0}

    @classmethod
    def of(cls, instructions: tuple[str, ...]) -> ExpPolynomial | None:
        """A one-variable `gauss_quad.Program` as an exponential polynomial; None where an instruction is none."""
        slots: list[Terms] = []
        exact: list = []        # each slot's `_exact` form
        for line in instructions:
            op, *args = line.split()
            a = [slots[int(i)] for i in args] if op not in ("r", "p") else []
            e = [exact[int(i)] for i in args] if op not in ("r", "p") else []
            exact.append(_exact(op, args, e))
            if op == "x":
                term = {(1, 0j): 1 + 0j}
            elif op in ("r", "pi"):
                term = {(0, 0j): complex(int(args[0]) / int(args[1]) if op == "r" else math.pi)}
            elif op in ("+", "-"):
                term = dict(a[0])
                for key, c in a[1].items():
                    term[key] = term.get(key, 0) + (c if op == "+" else -c)
            elif op == "neg":
                term = {key: -c for key, c in a[0].items()}
            elif op in ("*", "sq"):
                term = _times(a[0], a[-1])
            elif op == "inv" and set(a[0]) == {(0, 0j)}:
                term = {(0, 0j): 1 / a[0][0, 0j]}
            elif op in ("exp", "sin") and set(a[0]) <= {(0, 0j), (1, 0j)}:
                rate, shift = a[0].get((1, 0j), 0j), a[0].get((0, 0j), 0j)
                phase = _phase(e[0]) if op == "sin" else None
                turn = np.exp(1j * shift) if phase is None else phase
                parts = ([((0, rate), np.exp(shift))] if op == "exp" else
                         [((0, 1j * rate), turn / 2j), ((0, -1j * rate), -turn.conjugate() / 2j)])
                term = {}
                for key, c in parts:        # sin of a constant: its two rates coincide
                    term[key] = term.get(key, 0) + c
            else:
                return None
            if term is None or len(term) > _MAX_TERMS:
                return None
            slots.append(term)
        return cls(slots[-1])

    @property
    def odd(self) -> bool:
        """f(-x) = -f(x): the coefficient of x^m e^(-k x) is -(-1)^m that of x^m e^(k x), decided on its coefficients."""
        return all(self.terms.get((m, -k), 0) == -(-1) ** m * c for (m, k), c in self.terms.items())

    def derivative(self) -> ExpPolynomial:
        out: Terms = {}
        for (m, k), c in self.terms.items():
            out[m, k] = out.get((m, k), 0) + k * c
            if m:
                out[m - 1, k] = out.get((m - 1, k), 0) + m * c
        return ExpPolynomial(out)

    def moment(self, p: int, v: float) -> float | None:
        if p % 2 and self.odd:
            return 0.0
        power: Terms | None = {(0, 0j): 1 + 0j}
        for _ in range(p):
            if (power := _times(power, self.terms)) is None:
                return None
        return _summed(c * np.exp(k * k * v / 2) * sum(math.comb(m, j) * (k * v) ** (m - j) * _gaussian_moment(j, v)
                                                       for j in range(m + 1))
                       for (m, k), c in power.items())

    @staticmethod
    def abs_mean(v: float) -> None:
        return None

    def kernel(self, v: float, rho: float) -> float | None:
        if len(self.terms) ** 2 > _MAX_TERMS:
            return None
        if rho == 0 and self.odd:
            return 0.0      # (E f)^2
        s = math.sqrt(max(0.0, 1 - rho * rho))

        def centred(i, j):      # E x^i y^j, y = rho x + s w
            return sum(math.comb(j, l) * rho ** l * s ** (j - l) * _gaussian_moment(i + l, v) * _gaussian_moment(j - l, v)
                       for l in range(j + 1))
        def pair(m, k, c, n, l, d):
            mx, my = v * (k + l * rho), v * (l + k * rho)
            shifted = sum(math.comb(m, i) * math.comb(n, j) * mx ** (m - i) * my ** (n - j) * centred(i, j)
                          for i in range(m + 1) for j in range(n + 1))
            return c * d * np.exp(v * (k * k + l * l + 2 * k * l * rho) / 2) * shifted
        return _summed(pair(m, k, c, n, l, d) for (m, k), c in self.terms.items() for (n, l), d in self.terms.items())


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
    def abs_mean(v: float) -> None:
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
    def abs_mean(v: float) -> None:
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
