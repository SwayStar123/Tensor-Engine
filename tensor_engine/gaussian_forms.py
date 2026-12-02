"""Declared closed forms of scalar activations and certified enclosures of their Gaussian Mehler correlations.

An activation may declare one of three forms (`Activation.gaussian_form`): exp(a x); a piecewise polynomial; or
P(x) + Q(x) Phi(s x) + R(x) phi(s x) on the whole line (Phi, phi the standard normal CDF and density). The last two are
closed under differentiation, and the Hermite coefficients I_n = E[f(rZ) He_n(Z)] and E f(rZ)^2 have closed forms in
Phi, phi, exp, sqrt and asin, evaluated in arb ball arithmetic (python-flint): each enclosure holds for the declared
form (that the form is the executed function is checked on a grid by tests/test_o17_constants.py, not proved):

* piecewise: integrating by parts with He_n phi = -(He_{n-1} phi)',
  I_n = Sum_edges phi(z) Sum_j r^j [P^(j)] He_{n-1-j}(z) for n above the degree ([P^(j)]: the jump across the
  edge, z = edge / r); truncated Gaussian moments below it;
* Phi/phi form: Stein's identity I_n = r^n E[f^(n)(X)], X ~ N(0, r^2), whose terms are polynomial moments against
  He_m(sX) phi(sX) (a Gaussian generating function), Phi(sX), Phi(sX)^2 and phi(sX)^2.

Mehler: C(rho) = Sum_n c_n^2 rho^n / E f^2 with c_n^2 = I_n^2 / n!; Parseval bounds the omitted terms by
|rho|^N (E f^2 - Sum_{n<N} c_n^2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

PRECISION = 192         # arb working bits (plus one per term on an edge recurrence); widths are checked
TERMS = (64, 256, 1024, 4096, 16384)    # Mehler truncations tried, the last the budget
TOLERANCE = 2e-14       # largest accepted half-width of a correlation's enclosure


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


def _negated(p: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    """P(-x)."""
    return tuple(c if i % 2 == 0 else -c for i, c in enumerate(p))


def _numpy_poly(p, x):
    return np.polynomial.polynomial.polyval(x, [float(c) for c in p]) if p else np.zeros_like(x)


@dataclass(frozen=True)
class Exponential:
    """f(x) = exp(rate x)."""
    rate: float


@dataclass(frozen=True)
class Piecewise:
    """f(x) = pieces[i](x) between edges[i - 1] and edges[i] (ascending edges, one more piece than edges; ascending
    polynomial coefficients)."""
    edges: tuple[Fraction, ...]
    pieces: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        if len(self.pieces) != len(self.edges) + 1 or list(self.edges) != sorted(set(self.edges)):
            raise ValueError("a piecewise form needs ascending edges and one more piece than edges")

    def derivative(self) -> Piecewise:
        return Piecewise(self.edges, tuple(_derivative(p) for p in self.pieces))

    def reflected(self) -> Piecewise:
        """x -> f(-x)."""
        return Piecewise(tuple(-e for e in reversed(self.edges)), tuple(_negated(p) for p in reversed(self.pieces)))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        index = np.searchsorted([float(e) for e in self.edges], x, side="right")
        return np.choose(index, [_numpy_poly(p, x) for p in self.pieces])

    def halves(self) -> tuple[float, float] | None:
        """(negative, positive) slopes where f = a x + b |x| (pieces linear through 0, at most an edge at 0)."""
        if self.edges not in ((), (Fraction(0),)) or any(len(p) > 2 or p and p[0] for p in self.pieces):
            return None
        slopes = [float(p[1]) if len(p) == 2 else 0.0 for p in self.pieces]
        return slopes[0], slopes[-1]


@dataclass(frozen=True)
class ErfForm:
    """f(x) = P(x) + Q(x) Phi(s x) + R(x) phi(s x) on the whole line."""
    p: tuple[Fraction, ...]
    q: tuple[Fraction, ...]
    r: tuple[Fraction, ...]
    s: Fraction

    def derivative(self) -> ErfForm:
        """(P + Q Phi + R phi)' = P' + Q' Phi + (s Q + R' - s^2 x R) phi."""
        r = _add(_scaled(self.q, self.s), _derivative(self.r), _scaled(_times_x(self.r), -self.s ** 2))
        return ErfForm(_derivative(self.p), _derivative(self.q), r, self.s)

    def reflected(self) -> ErfForm:
        """x -> f(-x), with Phi(-y) = 1 - Phi(y) and phi even."""
        q = _negated(self.q)
        return ErfForm(_add(_negated(self.p), q), _scaled(q, Fraction(-1)), _negated(self.r), self.s)

    def __call__(self, x):
        from scipy.special import ndtr
        x = np.asarray(x, dtype=float)
        y = float(self.s) * x
        return (_numpy_poly(self.p, x) + _numpy_poly(self.q, x) * ndtr(y)
                + _numpy_poly(self.r, x) * np.exp(-y * y / 2) / math.sqrt(2 * math.pi))


# ----- arb evaluation ------------------------------------------------------------------------------------------------

def _arb(value):
    from flint import arb, fmpq
    value = Fraction(value)
    return arb(fmpq(value.numerator, value.denominator))


def _phi(z):
    from flint import arb
    return (-z * z / 2).exp() / (2 * arb.pi()).sqrt()


def _Phi(z):
    from flint import arb
    return (-z / arb(2).sqrt()).erfc() / 2


def _value(p, x):
    out = 0
    for c in reversed(p):
        out = out * x + _arb(c)
    return out


def _gaussian_moments(variance, count: int) -> list:
    """E W^i, W ~ N(0, variance), i < count."""
    out = [1, 0]
    for i in range(2, count):
        out.append((i - 1) * variance * out[i - 2])
    return out[:count]


def _truncated_moments(low, high, count: int) -> list:
    """Int_low^high z^i phi(z) dz for i < count (None: an infinite end)."""
    def ends(z):
        return (0, 0) if z is None else (_phi(z), z)
    (pl, zl), (ph, zh) = ends(low), ends(high)
    out = [(_Phi(high) if high is not None else 1) - (_Phi(low) if low is not None else 0), pl - ph]
    for i in range(2, count):
        out.append((i - 1) * out[i - 2] + zl ** (i - 1) * pl - zh ** (i - 1) * ph)
    return out[:count]


def _polynomial_product(a, b):
    out = [Fraction(0)] * max(len(a) + len(b) - 1, 0)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return tuple(out)


def _hermite(count: int) -> list[tuple[Fraction, ...]]:
    """He_n's coefficients, n < count (He_{n+1} = x He_n - n He_{n-1})."""
    out = [(Fraction(1),), (Fraction(0), Fraction(1))]
    for n in range(1, count - 1):
        out.append(_add(_times_x(out[n]), _scaled(out[n - 1], Fraction(-n))))
    return out[:count]


def _rescaled(p, r) -> list:
    """P(r z)'s coefficients in z."""
    return [_arb(c) * r ** i for i, c in enumerate(p)]


def _arb_product(a, b) -> list:
    out = [0] * max(len(a) + len(b) - 1, 0)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _piece_integrals(edges, polys, r) -> object:
    """Sum_k Int_piece_k polys[k](z) phi(z) dz (arb coefficients in z) over the pieces between ``edges`` (in x)."""
    ends = [None, *(_arb(e) / r for e in edges), None]
    total = 0
    for k, poly in enumerate(polys):
        moments = _truncated_moments(ends[k], ends[k + 1], max(len(poly), 2))
        total += sum((c * moments[i] for i, c in enumerate(poly)), 0)
    return total


def _piecewise_inner(f: Piecewise, g: Piecewise, r):
    """E f(rZ) g(rZ)."""
    edges = tuple(sorted(set(f.edges) | set(g.edges)))
    middles = [edges[0] - 1, *((a + b) / 2 for a, b in zip(edges, edges[1:])), edges[-1] + 1] if edges else [0]

    def at(form, x):
        return _rescaled(form.pieces[sum(e <= x for e in form.edges)], r)
    pieces = [_arb_product(at(f, x), at(g, x)) for x in middles]
    return _piece_integrals(edges, pieces, r)


def _piecewise_coefficients(form: Piecewise, r, count: int) -> list:
    """I_n for n < count."""
    degree = max(len(p) for p in form.pieces) - 1
    low = min(count, degree + 1)
    hermite = _hermite(low)
    coefficients = [_piece_integrals(form.edges, [_arb_product(_rescaled(p, r), list(map(_arb, hermite[n])))
                                                  for p in form.pieces], r) for n in range(low)]
    jumps = []          # per edge: phi(z), [r^j P^(j)] for j <= degree, and He_m(z) for m < count
    for e, edge in enumerate(form.edges if count > low else ()):
        z = _arb(edge) / r
        left, right = form.pieces[e], form.pieces[e + 1]
        jump = []
        for j in range(degree + 1):
            jump.append(r ** j * (_value(right, _arb(edge)) - _value(left, _arb(edge))))
            left, right = _derivative(left), _derivative(right)
        he = [1, z]
        for m in range(1, count - 1):
            he.append(z * he[m] - m * he[m - 1])
        jumps.append((_phi(z), jump, he))
    for n in range(low, count):
        coefficients.append(sum((density * sum(jump[j] * he[n - 1 - j] for j in range(degree + 1))
                                 for density, jump, he in jumps), 0))
    return coefficients


class _ErfMoments:
    """Expectations against X ~ N(0, r^2) that the Phi/phi form reads (see the module docstring)."""

    def __init__(self, s: Fraction, r, small: int):
        from flint import arb
        self.s, self.small, self.ms = _arb(s), small, r * r
        s, ms = self.s, self.ms
        spread = 1 + s * s * ms
        self.kappa = 1 / (2 * arb.pi() * spread).sqrt()     # E[g(X) phi(sX)] = kappa E[g(W)]
        self.var_w = ms / spread                             # Var W
        self.v = -1 / spread                                 # s^2 Var W - 1
        self.x = _gaussian_moments(ms, small)                # E X^i
        self.Phi = self._Phi_moments(ms)                     # E X^i Phi(sX)
        self.phi = self._phi_moments(ms)                     # E X^i phi(sX)
        self.cross = [self.kappa * a for a in self._Phi_moments(self.var_w)]       # E X^i Phi(sX) phi(sX)
        twice = 1 + 2 * s * s * ms
        self.phi2 = [m / (2 * arb.pi() * twice.sqrt()) for m in _gaussian_moments(ms / twice, small)]   # E X^i phi^2
        self.Phi2 = [arb(1) / 4 + (s * s * ms / spread).asin() / (2 * arb.pi()), ms * 2 * s * self.cross[0]]
        for i in range(2, small):
            self.Phi2.append(ms * ((i - 1) * self.Phi2[i - 2] + 2 * s * self.cross[i - 1]))   # E X^i Phi^2

    def _phi_moments(self, variance) -> list:
        from flint import arb
        width = 1 + self.s * self.s * variance
        return [m / (2 * arb.pi() * width).sqrt() for m in _gaussian_moments(variance / width, self.small)]

    def _Phi_moments(self, variance) -> list:          # Stein: E[Y g(Y)] = variance E[g'(Y)]
        from flint import arb
        density = self._phi_moments(variance)
        out = [arb(1) / 2, variance * self.s * density[0]]
        for i in range(2, self.small):
            out.append(variance * ((i - 1) * out[i - 2] + self.s * density[i - 1]))
        return out


def _dot(poly, values) -> object:
    return sum((_arb(c) * values[i] for i, c in enumerate(poly)), 0)


def _erf_inner(f: ErfForm, g: ErfForm, r):
    """E f(rZ) g(rZ) for forms with one s."""
    if f.s != g.s:
        raise ValueError("Phi/phi forms with different s")
    e = _ErfMoments(f.s, r, len(f.p) + len(f.q) + len(f.r) + len(g.p) + len(g.q) + len(g.r) + 2)
    return (_dot(_polynomial_product(f.p, g.p), e.x)
            + _dot(_add(_polynomial_product(f.p, g.q), _polynomial_product(f.q, g.p)), e.Phi)
            + _dot(_add(_polynomial_product(f.p, g.r), _polynomial_product(f.r, g.p)), e.phi)
            + _dot(_polynomial_product(f.q, g.q), e.Phi2)
            + _dot(_add(_polynomial_product(f.q, g.r), _polynomial_product(f.r, g.q)), e.cross)
            + _dot(_polynomial_product(f.r, g.r), e.phi2))


def _erf_coefficients(form: ErfForm, r, count: int) -> list:
    """I_n = r^n E[f^(n)(X)] for n < count (Stein's identity; see the module docstring)."""
    from flint import arb
    e = _ErfMoments(form.s, r, max(len(form.p), len(form.q), len(form.r)) + 2)
    s, var_w, v = e.s, e.var_w, e.v
    double_factorial = [arb(1), arb(1)]                 # (k - 1)!! at index k
    for k in range(2, count + 1):
        double_factorial.append(double_factorial[k - 2] * (k - 1))

    def he_phi(i, m):                   # E[X^i He_m(sX) phi(sX)] = kappa E[W^i He_m(sW)], generating function
        total = 0
        for a in range(i % 2, min(i, m) + 1, 2):
            if (m - a) % 2:
                continue
            b = (i - a) // 2
            total += (math.factorial(i) // (math.factorial(a) * math.factorial(b))) * (var_w / 2) ** b \
                * (var_w * s) ** a * math.prod(range(m - a + 1, m + 1)) * double_factorial[m - a] * v ** ((m - a) // 2)
        return e.kappa * total

    def chain(p):                       # p, p', p'', ... while nonzero
        out = []
        while p:
            out.append(p)
            p = _derivative(p)
        return out
    ps, qs, rs = chain(form.p), chain(form.q), chain(form.r)
    coefficients = []
    for n in range(count):
        total = _dot(ps[n], e.x) if n < len(ps) else 0
        for j in range(min(n + 1, max(len(qs), len(rs)))):
            binomial = math.comb(n, j) * s ** (n - j)
            m = n - j
            if j < len(qs):
                total += binomial * (_dot(qs[j], e.Phi) if m == 0
                                     else (-1) ** (m - 1) * sum((_arb(c) * he_phi(i, m - 1)
                                                                 for i, c in enumerate(qs[j])), 0))
            if j < len(rs):
                total += binomial * (-1) ** m * sum((_arb(c) * he_phi(i, m) for i, c in enumerate(rs[j])), 0)
        coefficients.append(r ** n * total)
    return coefficients


def _inner(f: Piecewise | ErfForm, g: Piecewise | ErfForm, r):
    return (_piecewise_inner if isinstance(f, Piecewise) else _erf_inner)(f, g, r)


@lru_cache(maxsize=256)
def hermite_energies(form: Piecewise | ErfForm, input_rms: float, count: int) -> list:
    """c_n^2 = I_n^2 / n! for n < count, arb balls, at r = ``input_rms`` > 0."""
    from flint import arb, ctx
    piecewise = isinstance(form, Piecewise)
    # the edge recurrence for He_m loses bits to the balls' wrapping effect, under one per term
    with ctx.workprec(PRECISION + count * piecewise):
        r = arb(input_rms)
        compute = _piecewise_coefficients if piecewise else _erf_coefficients
        factorial, energies = arb(1), []
        for n, c in enumerate(compute(form, r, count)):
            factorial = factorial * max(n, 1)
            energies.append(c * c / factorial)
        return energies


@lru_cache(maxsize=256)
def _moments(form: Piecewise | ErfForm, input_rms: float) -> tuple:
    """(E f(X)^2, E f(X) f(-X)), X ~ N(0, r^2)."""
    from flint import arb, ctx
    with ctx.workprec(PRECISION):
        r = arb(input_rms)
        return _inner(form, form, r), _inner(form, form.reflected(), r)


def certified_corr(form: Piecewise | ErfForm, input_rms: float, rho: float) -> float | None:
    """C(rho) = E f(X) f(Y) / E f^2 for jointly Gaussian X, Y of RMS ``input_rms`` and correlation ``rho``, enclosed to
    TOLERANCE (rho = -1 in closed form, E f(X) f(-X) / E f^2); None where the enclosure is wider at every truncation
    in TERMS."""
    from flint import arb, arb_poly, ctx
    if not -1 <= rho <= 1:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    norm, reflected = _moments(form, input_rms)
    with ctx.workprec(PRECISION):
        if rho == -1:
            return _midpoint(reflected / norm)
        x = arb(rho)
    for count in TERMS:
        energies = hermite_energies(form, input_rms, count)
        with ctx.workprec(PRECISION):
            tail = abs(x) ** count * (norm - sum(energies, arb(0))).upper()
            value = _midpoint((arb_poly(energies)(x) + (arb(0) if rho >= 0 else -tail).union(tail)) / norm)
        if value is not None:
            return value
    return None


def _midpoint(ball) -> float | None:
    """The ball's midpoint where its radius is within TOLERANCE."""
    return float(ball.mid()) if float(ball.rad()) <= TOLERANCE else None
