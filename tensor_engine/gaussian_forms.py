"""Declared closed forms of scalar activations and arb enclosures of their Gaussian moments and correlation maps.

An activation declares its executed function as a form (`Activation.gaussian_form`): exp(a x) (`Exponential`),
sin(x + q pi / 2) (`Sine`), a piecewise polynomial (`Piecewise`), P(x) + Q(x) Phi(s x) + R(x) phi(s x) (`ErfForm`)
or pieces arb evaluates on complex balls (`Analytic`). Every value below is an arb ball (python-flint) enclosing the
declared form's value; that the form is the executed function is a grid test (tests/test_o17_constants.py), not a
proof (`constants.DECLARED_FORMS`). X, Y ~ N(0, r^2) with correlation rho.

* Moments E h(f(X)): closed for exp and sin; else `acb.integral` over each piece of [-R r, R r] (rigorous for an
  integrand analytic on each ball it is evaluated on with the flag set: pieces with a branch cut or a kink honour it)
  plus the Gaussian tail of the declared growth bound |f(x)| <= min(a + b |x|, cap).
* Correlation E f(X) f(Y): closed for exp and sin; a piecewise polynomial by conditioning on X: g(x) = E f(Y) | X = x
  is a sum of polynomials times Phi and phi of complex arguments, so E f(X) g(X) is one integral as above, exact at
  every |rho| < 1. Otherwise Mehler, Sum_n c_n^2 rho^n with c_n^2 = I_n^2 / n!, I_n = E f(X) He_n(X / r) = n! a_n
  for a_n the Taylor coefficients of the entire G(t) = E f(r (Z + t)) = Int f(r z) phi(z - t) dz: a discrete Cauchy
  integral of M samples on |t| = rho_c, its aliasing bounded by Cauchy's estimate on |t| = 2 rho_c, and the
  truncation by Parseval, |rho|^N (E f^2 - Sum_{n<N} c_n^2). rho = -1: E f(X) f(-X), one integral.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Callable

PRECISION = 128     # arb working bits: the balls carry every rounding; 128 keeps them far below RADIUS
HALF_WIDTH = 12     # integrals run over |X| <= HALF_WIDTH r; past it the tail bound (2 P(Z > 12) ~ 4e-33 per unit)
# Mehler truncations tried; the last is the budget: ~1-2 s cold per form at r = 1, up to ~20 s at r = 3, and doubling it
# quadruples that
TERMS = (64, 128, 256)


def ball(value):
    """``value`` (a Fraction, int or float) as an arb ball: exact where it is dyadic."""
    from flint import arb, fmpq
    value = Fraction(value)
    return arb(fmpq(value.numerator, value.denominator))


def _phi(z):
    from flint import arb
    return (-z * z / 2).exp() / (2 * arb.pi()).sqrt()


def _Phi(z):
    from flint import arb
    return (-z / arb(2).sqrt()).erfc() / 2


def _polynomial(p, x):
    out = 0 * x
    for c in reversed(p):
        out = out * x + ball(c)
    return out


def _derivative(coefficients: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(i * c for i, c in enumerate(coefficients))[1:]


def _times_x(coefficients: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return (Fraction(0), *coefficients) if coefficients else ()


def _add(*polynomials: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    out = [Fraction(0)] * max(map(len, polynomials), default=0)
    for p in polynomials:
        for i, c in enumerate(p):
            out[i] += c
    while out and out[-1] == 0:
        out.pop()
    return tuple(out)


def _scaled(p: tuple[Fraction, ...], factor: Fraction) -> tuple[Fraction, ...]:
    return _add(tuple(factor * c for c in p))


# ----- forms -----------------------------------------------------------------------------------------------------------

class _Pieces:
    """A form given by pieces on the line, ``pieces()``: (low, high, fn) with Fraction ends (None: infinite) and fn(x,
    analytic) an acb function honouring acb.integral's analytic flag."""

    def __call__(self, x: float) -> float:
        """f(x) evaluated in arb (for the grid tests)."""
        from flint import acb, ctx
        with ctx.workprec(PRECISION):
            fn = next(fn for low, high, fn in self.pieces() if (low is None or low < x) and (high is None or x <= high))
            return float(fn(acb(x), False).real.mid())


@dataclass(frozen=True)
class Exponential:
    """f(x) = factor exp(rate x)."""
    rate: float
    factor: float = 1.0

    def derivative(self) -> Exponential:
        return Exponential(self.rate, self.factor * self.rate)

    def __call__(self, x: float) -> float:
        return self.factor * math.exp(self.rate * x)


@dataclass(frozen=True)
class Sine(_Pieces):
    """f(x) = sin(x + quarter pi / 2)."""
    quarter: int = 0

    def derivative(self) -> Sine:
        return Sine((self.quarter + 1) % 4)

    def pieces(self):
        from flint import arb
        return ((None, None, lambda x, analytic: (x + self.quarter * arb.pi() / 2).sin()),)


@dataclass(frozen=True)
class Piecewise(_Pieces):
    """f(x) = pieces[i](x) between edges[i - 1] and edges[i] (ascending edges, one more piece than edges; ascending
    polynomial coefficients)."""
    edges: tuple[Fraction, ...]
    polynomials: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        if len(self.polynomials) != len(self.edges) + 1 or list(self.edges) != sorted(set(self.edges)):
            raise ValueError("a piecewise form needs ascending edges and one more piece than edges")

    def derivative(self) -> Piecewise:
        return Piecewise(self.edges, tuple(_derivative(p) for p in self.polynomials))

    def pieces(self):
        ends = (None, *self.edges, None)
        return tuple((ends[i], ends[i + 1], lambda x, analytic, p=p: _polynomial(p, x))
                     for i, p in enumerate(self.polynomials))

    def halves(self) -> tuple[float, float] | None:
        """(negative, positive) slopes where f = a x + b |x| (pieces linear through 0, at most an edge at 0)."""
        if self.edges not in ((), (Fraction(0),)) or any(len(p) > 2 or p and p[0] for p in self.polynomials):
            return None
        slopes = [float(p[1]) if len(p) == 2 else 0.0 for p in self.polynomials]
        return slopes[0], slopes[-1]


@dataclass(frozen=True)
class ErfForm(_Pieces):
    """f(x) = P(x) + Q(x) Phi(s x) + R(x) phi(s x) on the whole line."""
    p: tuple[Fraction, ...]
    q: tuple[Fraction, ...]
    r: tuple[Fraction, ...]
    s: Fraction

    def derivative(self) -> ErfForm:
        """(P + Q Phi + R phi)' = P' + Q' Phi + (s Q + R' - s^2 x R) phi."""
        r = _add(_scaled(self.q, self.s), _derivative(self.r), _scaled(_times_x(self.r), -self.s ** 2))
        return ErfForm(_derivative(self.p), _derivative(self.q), r, self.s)

    def pieces(self):
        def fn(x, analytic):
            y = ball(self.s) * x
            return _polynomial(self.p, x) + _polynomial(self.q, x) * _Phi(y) + _polynomial(self.r, x) * _phi(y)
        return ((None, None, fn),)


@dataclass(frozen=True)
class Analytic(_Pieces):
    """f(x) = functions[i](x) between edges[i - 1] and edges[i] (acb functions of (x, analytic) honouring the flag),
    with f' declared likewise by ``slopes`` (None: the derivative of a derivative, not declared)."""
    edges: tuple[Fraction, ...]
    functions: tuple[Callable, ...]
    slopes: tuple[Callable, ...] | None = None

    def derivative(self) -> Analytic:
        if self.slopes is None:
            raise ValueError("no declared derivative")
        return Analytic(self.edges, self.slopes)

    def pieces(self):
        ends = (None, *self.edges, None)
        return tuple((ends[i], ends[i + 1], fn) for i, fn in enumerate(self.functions))


# ----- integrals -------------------------------------------------------------------------------------------------------

def _tail(bound, half_width) -> object:
    """Int_{|z| > half_width} B(|z|) phi(z) dz for B a polynomial in |z| (ascending arb coefficients), an arb ball."""
    from flint import arb
    t = [2 * _Phi(-half_width), 2 * _phi(half_width)]       # 2 Int_R^inf z^k phi, k = 0, 1
    for k in range(2, len(bound)):
        t.append(2 * half_width ** (k - 1) * _phi(half_width) + (k - 1) * t[k - 2])
    return sum((c * t[k] for k, c in enumerate(bound)), arb(0))


def _growth(bound, r) -> list:
    """|f(r z)| <= this polynomial in |z| (ascending), from the declared (a, b, cap)."""
    a, b, cap = bound
    return [ball(cap)] if cap is not None else [ball(a), ball(b) * r]


def _times(p, q) -> list:
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += x * y
    return out


def _integral(pieces, r, weight, half_width=None):
    """Sum over pieces (low, high, h) of Int h(x, analytic) weight(x) dx clipped to |x| <= half_width r (Fraction
    ends; None: HALF_WIDTH), an acb ball."""
    from flint import acb
    reach = Fraction(HALF_WIDTH if half_width is None else half_width) * Fraction(r)
    total = acb(0)
    for low, high, h in pieces:
        low = -reach if low is None else max(low, -reach)
        high = reach if high is None else min(high, reach)
        if low < high:
            total += acb.integral(lambda x, analytic: h(x, analytic) * weight(x), ball(low), ball(high))
    return total


def _normal(r):
    """The N(0, r^2) density."""
    def weight(x):
        return _phi(x / r) / r
    return weight


def _expectation(form, bound, r: float, h) -> object:
    """E h(f(X)) for h(y, analytic) with |h(y)| <= |y|^power, ``power`` its degree: (h, power)."""
    from flint import arb
    h, power = h
    rb = arb(r)
    pieces = [(low, high, lambda x, analytic, fn=fn: h(fn(x, analytic), analytic)) for low, high, fn in form.pieces()]
    growth = [arb(1)]
    for _ in range(power):
        growth = _times(growth, _growth(bound, rb))
    tail = _tail(growth, arb(HALF_WIDTH))
    return _integral(pieces, r, _normal(rb)).real + arb(0, tail.upper())


MEAN = (lambda y, analytic: y, 1)
SQUARE = (lambda y, analytic: y * y, 2)
FOURTH = (lambda y, analytic: (y * y) ** 2, 4)
ABSOLUTE = (lambda y, analytic: y.real_abs(analytic=analytic), 1)


@lru_cache(maxsize=1024)
def moment(form, bound, r: float, h) -> object:
    """E h(f(X)), h one of MEAN, SQUARE, FOURTH, ABSOLUTE; ``bound``: the declared (a, b, cap) growth bound of f."""
    from flint import arb, ctx
    with ctx.workprec(PRECISION):
        rb = arb(r)
        if isinstance(form, Exponential):        # E e^{p a X} = e^{(p a r)^2 / 2}
            power = {MEAN: 1, SQUARE: 2, FOURTH: 4, ABSOLUTE: 1}[h]
            factor = abs(ball(form.factor)) if h is ABSOLUTE else ball(form.factor)
            return factor ** power * (ball(power * form.rate) ** 2 * rb * rb / 2).exp()
        if isinstance(form, Sine):
            return _sine_moment(form.quarter, rb, h)
        return _expectation(form, bound, r, h)


def _sine_moment(quarter: int, r, h):
    """E h(sin(X + quarter pi / 2)): E sin(aX + c) = sin(c) e^{-a^2 r^2 / 2} on sin^2 = (1 - cos 2u) / 2,
    sin^4 = (3 - 4 cos 2u + cos 4u) / 8 and |sin u| = 2 / pi - (4 / pi) Sum_k cos(2 k u) / (4 k^2 - 1), whose terms
    past K sum to at most e^{-2 (K + 1)^2 r^2} / (2 (2 K + 1)) (telescoping 1 / (4 k^2 - 1))."""
    from flint import arb
    sign = 1 - 2 * (quarter % 2)                                       # cos(quarter pi)
    decay = (-2 * r * r).exp()
    if h is MEAN:
        return [0, 1, 0, -1][quarter] * (-r * r / 2).exp()
    if h is SQUARE:
        return (1 - sign * decay) / 2
    if h is FOURTH:
        return (3 - 4 * sign * decay + decay ** 4) / 8
    terms = math.ceil(math.sqrt(PRECISION / 2) / float(r)) + 1         # e^{-2 K^2 r^2} below 2^-PRECISION
    series = sum((sign ** k * (-2 * k * k * r * r).exp() / (4 * k * k - 1) for k in range(1, terms + 1)), arb(0))
    rest = (-2 * (terms + 1) ** 2 * r * r).exp() / (2 * (2 * terms + 1))
    return 2 / arb.pi() - 4 / arb.pi() * (series + arb(0, rest.upper()))


# ----- correlation -----------------------------------------------------------------------------------------------------

def _reflected_product(form) -> list:
    """The pieces of f(x) f(-x)."""
    pieces = list(form.pieces())
    reflected = [(None if high is None else -high, None if low is None else -low,
                  lambda x, analytic, fn=fn: fn(-x, analytic)) for low, high, fn in pieces]
    cuts = sorted({e for low, high, _ in pieces + reflected for e in (low, high) if e is not None})
    ends = [None, *cuts, None]

    def at(table, low, high):
        x = (0 if high is None else high - 1) if low is None else low + 1 if high is None else (low + high) / 2
        return next(fn for a, b, fn in table if (a is None or a < x) and (b is None or x <= b))
    out = []
    for low, high in zip(ends, ends[1:]):
        f, g = at(pieces, low, high), at(reflected, low, high)
        out.append((low, high, lambda x, analytic, f=f, g=g: f(x, analytic) * g(x, analytic)))
    return out


def _shifted(p, mean, sigma) -> list:
    """p(mean + sigma u)'s coefficients in u (ascending), by Horner."""
    out = []
    for c in reversed(p):
        out = [mean * a + (sigma * out[k - 1] if k else 0) for k, a in enumerate(out + [0 * mean])]
        out[0] += ball(c)
    return out


def _truncated_moments(low, high, count: int) -> list:
    """Int_low^high u^i phi(u) du for i < count (None: an infinite end; complex ends allowed)."""
    def ends(z):
        return (0, 0) if z is None else (_phi(z), z)
    (pl, zl), (ph, zh) = ends(low), ends(high)
    out = [(_Phi(high) if high is not None else 1) - (_Phi(low) if low is not None else 0), pl - ph]
    for i in range(2, count):
        out.append((i - 1) * out[i - 2] + zl ** (i - 1) * pl - zh ** (i - 1) * ph)
    return out[:count]


def _inner(form: Piecewise, mean, sigma):
    """E f(mean + sigma U), U ~ N(0, 1), for a complex ``mean``: each piece's polynomial in U against the truncated
    moments of phi between its ends in U."""
    from flint import acb
    total = acb(0)
    ends = (None, *form.edges, None)
    for i, p in enumerate(form.polynomials):
        if p:
            low, high = ((None if e is None else (ball(e) - mean) / sigma) for e in (ends[i], ends[i + 1]))
            moments = _truncated_moments(low, high, len(p))
            total += sum((a * m for a, m in zip(_shifted(p, mean, sigma), moments)), acb(0))
    return total


def _conditional(form: Piecewise, bound, r: float, rho: float):
    """E f(X) f(Y) for a piecewise polynomial: E f(X) g(X), g(x) = E f(rho x + sigma U) (`_inner`), entire in x; the
    integral is split where g turns fastest (x = edge / rho) as well as at f's edges."""
    from flint import arb
    rb, c = arb(r), arb(rho)
    sigma = rb * (1 - c * c).sqrt()
    cuts = {Fraction(float(e) / rho) for e in form.edges} if rho else set()
    split = []
    for low, high, fn in form.pieces():
        inside = sorted(x for x in cuts if (low is None or low < x) and (high is None or x < high))
        ends = [low, *inside, high]
        split += [(a, b, lambda x, analytic, fn=fn: fn(x, analytic) * _inner(form, c * x, sigma))
                  for a, b in zip(ends, ends[1:])]
    a, b, cap = bound
    given = [ball(cap)] if cap is not None else [ball(a) + ball(b) * sigma, ball(b) * rb]   # |g| <= a + b(|x| + s)
    tail = _tail(_times(_growth(bound, rb), given), arb(HALF_WIDTH))
    return _integral(split, r, _normal(rb)).real + arb(0, tail.upper())


@lru_cache(maxsize=64)
def hermite_energies(form, bound, r: float, count: int) -> list:
    """c_n^2 = I_n^2 / n! for n < count, arb balls: I_n = n! a_n, a_n the Taylor coefficients of G(t) = E f(r (Z + t))
    from M = 2 count samples on |t| = rho_c = sqrt(count / e) (the radius balancing the rounding of the first and last
    coefficients), less the aliasing Sum_{j >= 1} a_{n + j M} rho_c^{n + j M}, bounded through |a_m| <= B / (2 rho_c)^m,
    B >= max |G| on |t| = 2 rho_c (|G(t)| <= e^{Im(t)^2 / 2} E|f(r (Z + Re t))|)."""
    from flint import acb, arb, ctx
    with ctx.workprec(PRECISION + count // 2):     # the samples reach e^{rho_c^2 / 2} = e^{count / 2e}
        rb, samples = arb(r), 2 * count
        radius = (arb(count) / arb(1).exp()).sqrt()
        half_width = math.ceil(math.sqrt(HALF_WIDTH ** 2 + 2 * count / math.e) + math.sqrt(count / math.e))
        a, b, cap = bound
        values = []
        for k in range(samples // 2 + 1):
            t = radius * acb.exp_pi_i(acb(2 * k) / samples)

            def weight(x, t=t):
                z = x / rb - t
                return (-z * z / 2).exp() / ((2 * arb.pi()).sqrt() * rb)
            # beyond |z| = half_width: e^{Im(t)^2 / 2} Int_{|u| > half_width - rho_c} (a + b r (rho_c + |u|)) phi(u)
            near = [ball(cap)] if cap is not None else [ball(a) + ball(b) * rb * radius, ball(b) * rb]
            tail = (radius * radius / 2).exp() * _tail(near, arb(half_width) - radius)
            value = _integral(form.pieces(), r, weight, half_width) + acb(arb(0, tail.upper()), arb(0, tail.upper()))
            values.append(value)
        values += [v.conjugate() for v in reversed(values[1:samples // 2])]
        coefficients = acb.dft(values)
        outer = 2 * radius
        largest = (outer * outer / 2).exp() * (ball(cap) if cap is not None else ball(a) + ball(b) * rb * (outer + 1))
        ratio = arb(2) ** -samples
        aliasing = largest * ratio / (1 - ratio)
        energies, factorial = [], arb(1)
        for n in range(count):
            factorial *= max(n, 1)
            a_n = (coefficients[n].real / samples) / radius ** n + arb(0, (aliasing / outer ** n).upper())
            energies.append(a_n * a_n * factorial)
        return energies


def _parseval_tail(x, norm, energies):
    """|Sum_{n >= N} c_n^2 x^n| <= |x|^N (E f^2 - Sum_{n < N} c_n^2), an upper bound (Parseval)."""
    return abs(x) ** len(energies) * (norm - sum(energies, x * 0)).upper()


def _mehler(form, bound, r: float, rho: float):
    """E f(X) f(Y) / E f^2 by Mehler's series (`hermite_energies`) to the first truncation in TERMS whose enclosure
    is within RADIUS (else the last, wider one: the reader refuses it)."""
    from flint import arb, arb_poly, ctx
    norm = moment(form, bound, r, SQUARE)
    with ctx.workprec(PRECISION):
        x = arb(rho)
    for count in TERMS:
        energies = hermite_energies(form, bound, r, count)
        with ctx.workprec(PRECISION):
            tail = _parseval_tail(x, norm, energies)
            value = (arb_poly(energies)(x) + (arb(0, tail) if rho < 0 else arb(tail / 2, tail / 2))) / norm
        if float(value.rad()) <= RADIUS:
            break
    return value


RADIUS = 2.0 ** -46     # widest accepted half-width of a correlation (and relative, of a moment): ~64 float64 ulps


@lru_cache(maxsize=4096)
def correlation(form, bound, r: float, rho: float):
    """C(rho) = E f(X) f(Y) / E f(X)^2, an arb ball, for 0 < r and -1 <= rho < 1."""
    from flint import arb, ctx
    if not -1 <= rho < 1:
        raise ValueError(f"rho must be in [-1, 1), got {rho}")
    with ctx.workprec(PRECISION):
        rb, c = arb(r), arb(rho)
        if isinstance(form, Exponential):
            return (ball(form.rate) ** 2 * rb * rb * (c - 1)).exp()
        if isinstance(form, Sine):
            sign = 1 - 2 * (form.quarter % 2)
            return ((-rb * rb * (1 - c)).exp() - sign * (-rb * rb * (1 + c)).exp()) / 2 / moment(form, bound, r,
                                                                                               SQUARE)
        norm = moment(form, bound, r, SQUARE)
        if rho == -1:
            tail = _tail(_times(_growth(bound, rb), _growth(bound, rb)), arb(HALF_WIDTH))
            return (_integral(_reflected_product(form), r, _normal(rb)).real + arb(0, tail.upper())) / norm
        if isinstance(form, Piecewise):
            return _conditional(form, bound, r, rho) / norm
    return _mehler(form, bound, r, rho)
