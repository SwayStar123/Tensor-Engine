"""Declared closed forms of scalar activations and arb enclosures of their Gaussian moments and correlation maps.

An activation declares its executed function as a form (`Activation.gaussian_form`): exp(a x) (`Exponential`),
sin(x + q pi / 2) (`Sine`), a piecewise polynomial (`Piecewise`), P(x) + Q(x) Phi(s x) + R(x) phi(s x) (`ErfForm`)
or pieces arb evaluates on complex balls (`Analytic`). Every value below is an arb ball (python-flint) enclosing the
declared form's value; that the form is the executed function is a grid test (tests/test_o17_constants.py), not a
proof (`constants.DECLARED_FORMS`). X, Y ~ N(0, r^2) with correlation rho.

* Moments E h(f(X)): closed for exp, sin (its |.| integrated below SINE_SERIES) and a homogeneous piecewise form
  (s_+- |x|^d: relu, abs, the identity); else `acb.integral` over each piece of [-R r, R r] (rigorous for an integrand
  analytic on each ball it is evaluated on with the flag set: pieces with a branch cut or a kink honour it) to a
  relative goal, plus the Gaussian tail of the declared growth bound |f(x)| <= min(a + b |x|, cap).
* Correlation E f(X) f(Y): closed for exp and sin; else by conditioning on X: E f(X) g(X), g(x) = E f(rho x + sigma U)
  entire in x, so one integral as above, exact at every |rho| < 1. g is closed for a piecewise polynomial (Phi and phi
  of complex arguments) and else an inner `acb.integral` (`_smoothed`). rho = -1: E f(X) f(-X), one integral.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce
from itertools import product
from typing import Callable

PRECISION = 128     # arb working bits: the balls carry every rounding; 128 keeps them far below a float's spacing
HALF_WIDTH = 12     # integrals run over |X| <= HALF_WIDTH r; past it the tail bound (2 P(Z > 12) ~ 4e-33 per unit)
EVALUATIONS = 100_000   # acb.integral's work budget per integral: past it the ball is wide and the reader refuses it
PASSES = 24         # integrations to a relative goal: each refines the absolute goal to the magnitude found
SKETCH = 10_000     # acb.integral's budget where only a magnitude is wanted (an inner integral on a wide ball)
WORK = 50_000_000   # evaluations of f a correlation's inner integrals may spend (~5 minutes); past it: indeterminate
CORE = 96          # a correlation's |x| <= 2^-CORE of its span is bounded, not integrated (see `_conditional`)
GOAL = 64           # a correlation's integrals aim at 2^-GOAL of its scale: 11 bits finer than the float it determines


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


# ----- forms ----------------------------------------------------------------------------------------------------------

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


# ----- integrals ------------------------------------------------------------------------------------------------------

def _tail(bound, half_width) -> object:
    """Int_{|z| > half_width} B(|z|) phi(z) dz for B a polynomial in |z| (ascending arb coefficients), an arb ball."""
    from flint import arb
    t = [2 * _Phi(-half_width), 2 * _phi(half_width)]       # 2 Int_R^inf z^k phi, k = 0, 1
    for k in range(2, len(bound)):
        t.append(2 * half_width ** (k - 1) * _phi(half_width) + (k - 1) * t[k - 2])
    return sum((c * t[k] for k, c in enumerate(bound)), arb(0))


def _times(p, q) -> list:
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            out[i + j] += x * y
    return out


def _least_tail(factors, half_width):
    """Int_{|z| > half_width} prod_i min_j B_ij(|z|) phi(z) dz, at most that of every choice of one polynomial B_ij per
    factor (each min is at most each of its polynomials): the least of those bounds, an arb upper bound."""
    from flint import arb
    tails = [_tail(reduce(_times, choice, [arb(1)]), half_width).upper() for choice in product(*factors)]
    return min(tails, key=float)


def _growth(bound, centre, slope) -> list:
    """The polynomials in |u| bounding |f(centre + slope u)| for real centre, from the declared |f(x)| <= min(a + b |x|,
    cap): a + b |centre| + b slope |u| and the cap."""
    a, b, cap = bound
    return [[ball(a) + ball(b) * abs(centre), ball(b) * slope]] + ([[ball(cap)]] if cap is not None else [])


def _integral(pieces, low: Fraction, high: Fraction, weight, tolerance, limit=None):
    """Sum over pieces (a, b, h) of Int h(x, analytic) weight(x) dx over their overlap with [low, high] (None ends:
    unbounded), an acb ball; ``tolerance``: acb.integral's absolute goal, ``limit`` its work budget (None:
    `EVALUATIONS`; past it the ball is wide and the reader refuses it)."""
    from flint import acb
    total = acb(0)
    for a, b, h in pieces:
        a = low if a is None else max(a, low)
        b = high if b is None else min(b, high)
        if a < b:
            total += acb.integral(lambda x, analytic: h(x, analytic) * weight(x), ball(a), ball(b),
                                  abs_tol=tolerance, eval_limit=EVALUATIONS if limit is None else limit)
    return total


def _split(pieces, cuts) -> list:
    """``pieces`` (low, high, fn) cut further at ``cuts`` (Fractions)."""
    out = []
    for low, high, fn in pieces:
        inside = sorted(c for c in set(cuts) if (low is None or low < c) and (high is None or c < high))
        ends = [low, *inside, high]
        out += [(a, b, fn) for a, b in zip(ends, ends[1:])]
    return out


def _normal(r):
    """The N(0, r^2) density."""
    def weight(x):
        return _phi(x / r) / r
    return weight


def _expectation(form, bound, r: float, h, tolerance, cuts=()) -> object:
    """E h(f(X)) for h(y, analytic) with |h(y)| <= |y|^power, ``power`` its degree: (h, power), integrated over
    |X| <= HALF_WIDTH r (split at ``cuts``) plus the tail of the declared bound; ``tolerance``: the absolute goal, None
    for 2^-PRECISION relative."""
    from flint import arb
    h, power = h
    rb = arb(r)
    pieces = [(low, high, lambda x, analytic, fn=fn: h(fn(x, analytic), analytic))
              for low, high, fn in _split(form.pieces(), cuts)]
    reach = HALF_WIDTH * Fraction(r)
    tail = _least_tail([_growth(bound, arb(0), rb)] * power, arb(HALF_WIDTH))
    if tolerance is not None:
        return _integral(pieces, -reach, reach, _normal(rb), tolerance).real + arb(0, tail)
    tolerance = arb(2) ** -PRECISION
    for _ in range(PASSES):         # a relative goal: the absolute one follows the magnitude found
        value = _integral(pieces, -reach, reach, _normal(rb), tolerance).real + arb(0, tail)
        goal = abs(value).upper() * arb(2) ** -PRECISION
        if goal > tolerance / 2 ** 16:
            break
        tolerance = goal
    return value


def _homogeneous(form) -> tuple[int, Fraction, Fraction] | None:
    """(d, s_-, s_+) for a form s_+- |x|^d on either side of 0 (a piecewise form with edges at most {0} whose pieces are
    monomials of one degree d), else None."""
    if not isinstance(form, Piecewise) or form.edges not in ((), (Fraction(0),)):
        return None
    sides = (form.polynomials[0], form.polynomials[-1])
    degrees = {len(p) - 1 for p in sides if p}
    if len(degrees) > 1 or any(c for p in sides for c in p[:-1]):
        return None
    d = degrees.pop() if degrees else 0
    negative, positive = (p[-1] if p else Fraction(0) for p in sides)
    return d, negative * (-1) ** d, positive


def _absolute_moment(j: int):
    """E |Z|^j = 2^{j / 2} Gamma((j + 1) / 2) / sqrt(pi)."""
    from flint import arb
    return arb(2) ** (arb(j) / 2) * (arb(j + 1) / 2).gamma() / arb.pi().sqrt()


MEAN = (lambda y, analytic: y, 1)
SQUARE = (lambda y, analytic: y * y, 2)
FOURTH = (lambda y, analytic: (y * y) ** 2, 4)
ABSOLUTE = (lambda y, analytic: y.real_abs(analytic=analytic), 1)


@lru_cache(maxsize=1024)
def moment(form, bound, r: float, h) -> object:
    """E h(f(X)), h one of MEAN, SQUARE, FOURTH, ABSOLUTE; ``bound``: the declared (a, b, cap) growth bound of f.
    Closed for exp, sin and a homogeneous form (`_homogeneous`: E h(s |X|^d) = h(s) r^{d p} E|Z|^{d p}, h of degree p);
    else integrated to a relative goal (an absolute one of 2^-PRECISION sqrt(E f^2) for the mean, which may be 0)."""
    from flint import acb, arb, ctx
    with ctx.workprec(PRECISION):
        rb = arb(r)
        power = h[1]
        if isinstance(form, Exponential):        # E e^{p a X} = e^{(p a r)^2 / 2}
            factor = abs(ball(form.factor)) if h is ABSOLUTE else ball(form.factor)
            return factor ** power * (ball(power * form.rate) ** 2 * rb * rb / 2).exp()
        if isinstance(form, Sine) and (h is not ABSOLUTE or r >= SINE_SERIES):
            return _sine_moment(form.quarter, rb, h)
        homogeneous = _homogeneous(form)
        if homogeneous is not None:
            d, *sides = homogeneous
            each = sum((h[0](acb(ball(s)), False).real for s in sides), arb(0)) / 2
            return each * rb ** (d * power) * _absolute_moment(d * power)
        tolerance = None if h is not MEAN else moment(form, bound, r, SQUARE).sqrt().upper() * arb(2) ** -PRECISION
        return _expectation(form, bound, r, h, tolerance, _sine_zeros(form, r) if isinstance(form, Sine) else ())


SINE_SERIES = 1 / 32    # E|sin| by its series at r >= this (~8 / r terms), else integrated (at most one zero inside)


def _sine_zeros(form: Sine, r: float) -> list:
    """The zeros k pi - quarter pi / 2 of sin(x + quarter pi / 2) within HALF_WIDTH r, as Fractions (cuts, at which a
    kink of |sin| sits within a rounding of the cut)."""
    reach = HALF_WIDTH * r
    first, last = math.floor((-reach / math.pi) + form.quarter / 2), math.ceil(reach / math.pi + form.quarter / 2)
    return [Fraction(k * math.pi - form.quarter * math.pi / 2) for k in range(first, last + 1)]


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


# ----- correlation ----------------------------------------------------------------------------------------------------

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


def _smoothed(pieces, bound, mean, sigma, tolerance):
    """E f(mean + sigma U), U ~ N(0, 1), analytic in a complex ball ``mean`` (h = |Im mean|, K = HALF_WIDTH + h /
    sigma). Where one piece of f is analytic on the rectangle R = [Re mean - K sigma, Re mean + K sigma] x [0, Im mean]
    (its function finite on R with the flag set), along the shifted line Int_{-K}^{K} f(mean + sigma u) phi(u) du (the
    contour moved across R: no growth in h), plus the two sides of R, below 2 h max |f| e^{-(K^2 - (h / sigma)^2) / 2}
    / (sigma sqrt(2 pi)); else along the real line, Int f(y) phi((y - mean) / sigma) / sigma dy over the same span
    (|phi| grows by e^{h^2 / 2 sigma^2} there, so the caller's ball narrows only as h does). The real tails past K sigma
    from Re mean are below e^{h^2 / 2 sigma^2} times the declared bound's Gaussian tail past K."""
    from flint import acb, arb
    h = arb(abs(mean.imag).upper())
    # a ``mean`` wider than the goal (the caller bounding g on a ball) gets a magnitude: SKETCH evaluations
    limit = EVALUATIONS if mean.rad() <= tolerance else SKETCH
    lift = (h * h / (2 * sigma * sigma)).exp()
    reach = Fraction(math.ceil(HALF_WIDTH + float((h / sigma).upper())) + 1)     # one sigma for the span's rounding
    span = (mean.real - ball(reach) * sigma).union(mean.real + ball(reach) * sigma)
    piece = next((fn for a, b, fn in pieces if (a is None or ball(a) < span) and (b is None or span < ball(b))), None)
    k, height = ball(reach), arb(0).union(mean.imag)
    if piece is not None and piece(acb(span, height), True).is_finite():
        body = acb.integral(lambda u, analytic: piece(mean + sigma * u, analytic) * _phi(u), -k, k,
                            abs_tol=tolerance, eval_limit=limit)
        size = max((abs(piece(acb(mean.real + side * k * sigma, height), True)) for side in (-1, 1)), key=float)
        sides = 2 * h * size * (-(k * k - (h / sigma) ** 2) / 2).exp() / (sigma * (2 * arb.pi()).sqrt())
        bound_ = lift * _least_tail([_growth(bound, abs(mean.real), sigma)], k) + sides.upper()
        return body + acb(arb(0, bound_), arb(0, bound_))
    centre = Fraction(float(mean.real.mid()))
    width = reach * Fraction(float(sigma.mid()))
    distance = (ball(width) - abs(mean.real - ball(centre))) / sigma     # in sigmas, from Re mean to the span's ends
    if not distance > HALF_WIDTH:          # a wide real ball: |g| <= min(a + b (|mean| + sigma), cap)
        if not mean.imag.is_zero():
            return acb("nan")
        a, b, cap = bound
        crude = (ball(a) + ball(b) * (abs(mean.real) + sigma)).upper()
        return acb(arb(0, crude if cap is None else min(crude, ball(cap), key=float)))

    def weight(y):
        u = (y - mean) / sigma
        return (-u * u / 2).exp() / ((2 * arb.pi()).sqrt() * sigma)
    body = _integral(pieces, centre - width, centre + width, weight, tolerance, limit)
    bound_ = lift * _least_tail([_growth(bound, abs(mean.real), sigma)], distance)
    return body + acb(arb(0, bound_), arb(0, bound_))


def _conditional(form, bound, r: float, rho: float, norm):
    """E f(X) f(Y) = E f(X) g(X), g(x) = E f(rho x + sigma U), sigma = r sqrt(1 - rho^2): closed for a piecewise
    polynomial (`_inner`), else `_smoothed`; g is entire, the integral split where it turns fastest (x = edge / rho) as
    well as at f's edges. |g(x)| <= min(a + b (sigma + |rho x|), cap) bounds the tail, and the core |x| <= w = 2^-CORE
    HALF_WIDTH r by 2 w max|f| max|g| phi_r(0): the integrator never resolves f's O(1) features against a huge r."""
    from flint import acb, arb
    rb, c = arb(r), arb(rho)
    sigma = rb * ((1 - c) * (1 + c)).sqrt()
    goal = norm.upper() * arb(2) ** -GOAL
    if isinstance(form, Piecewise):
        def inner(x):
            return _inner(form, c * x, sigma)
    else:
        spent = [0]

        def counted(fn):
            def evaluate(y, analytic):
                spent[0] += 1
                return fn(y, analytic)
            return evaluate
        smoothing = [(low, high, counted(fn)) for low, high, fn in form.pieces()]

        def inner(x):           # past the budget, indeterminate: the integral's ball is then not finite (refused)
            if spent[0] > WORK:
                return acb("nan")
            return _smoothed(smoothing, bound, c * x, sigma, norm.sqrt().upper() * arb(2) ** -GOAL)
    edges = [e for low, high, _ in form.pieces() for e in (low, high) if e is not None]
    pieces = [(low, high, lambda x, analytic, fn=fn: fn(x, analytic) * inner(x))
              for low, high, fn in _split(form.pieces(), [e / Fraction(rho) for e in edges])]
    reach = HALF_WIDTH * Fraction(r)
    a, b, cap = bound
    given = [[ball(a) + ball(b) * sigma, ball(b) * abs(c) * rb]] + ([[ball(cap)]] if cap is not None else [])
    tail = _least_tail([_growth(bound, arb(0), rb), given], arb(HALF_WIDTH))
    core = reach / 2 ** CORE        # |x| <= core: below 2 core max|f| max|g| phi_r(0), not integrated
    w = ball(core)
    bounds = [(ball(a) + ball(b) * w) * (ball(a) + ball(b) * (sigma + abs(c) * w))]
    near = 2 * w * min(bounds + ([ball(cap) ** 2] if cap is not None else []), key=float) / (rb * (2 * arb.pi()).sqrt())
    body = sum((_integral(pieces, low, high, _normal(rb), goal).real for low, high in ((-reach, -core), (core, reach))),
               arb(0))
    return body + arb(0, (tail + near).upper())


@lru_cache(maxsize=4096)
def correlation(form, bound, r: float, rho: float):
    """C(rho) = E f(X) f(Y) / E f(X)^2, an arb ball, for 0 < r and -1 <= rho < 1: closed for exp and sin; (E f)^2 at
    rho = 0; E f(X) f(-X), one integral, at rho = -1; else `_conditional`."""
    from flint import arb, ctx
    if not -1 <= rho < 1:
        raise ValueError(f"rho must be in [-1, 1), got {rho}")
    with ctx.workprec(PRECISION):
        rb, c = arb(r), arb(rho)
        norm = moment(form, bound, r, SQUARE)
        if isinstance(form, Exponential):
            return (ball(form.rate) ** 2 * rb * rb * (c - 1)).exp()
        if isinstance(form, Sine):
            sign = 1 - 2 * (form.quarter % 2)
            return ((-rb * rb * (1 - c)).exp() - sign * (-rb * rb * (1 + c)).exp()) / 2 / norm
        if rho == 0:
            return moment(form, bound, r, MEAN) ** 2 / norm
        if rho == -1:
            tail = _least_tail([_growth(bound, arb(0), rb)] * 2, arb(HALF_WIDTH))
            reach = HALF_WIDTH * Fraction(r)
            goal = norm.upper() * arb(2) ** -GOAL
            return (_integral(_reflected_product(form), -reach, reach, _normal(rb), goal).real + arb(0, tail)) / norm
        return _conditional(form, bound, r, rho, norm) / norm
