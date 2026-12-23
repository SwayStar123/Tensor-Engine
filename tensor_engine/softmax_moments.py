"""Certified softmax moments over i.i.d. Gaussian scores.

A row has G Gaussian keys (scores i.i.d. N(0, sigma^2)), C constant keys (score 0, common weight c) and an optional sink
logit b whose weight is dropped, so Z = sum_i e^(s_i) + K with K = C + e^b. For distinct Gaussian keys 1..k and
L = sum_j l_j + e >= 1, Z^-L = Gamma(L)^-1 int_0^inf t^(L-1) e^(-tZ) dt and independence give
    E[q_1^l_1 ... q_k^l_k c^e] = Gamma(L)^-1 int_0^inf t^(L-1) prod_j phi_l_j(t) phi_0(t)^(G-k) e^(-tK) dt,
    phi_l(t) = E exp(l s - t e^s),
a 1-D integral with one Gaussian mean per distinct power, independent of G in number.

The program substitutes t = exp(sigma v), absorbing one factor t per power into each key's kernel.
Gaussian classes of several scales sigma_c (`ClassMoments`) share the outer variable at the smallest scale: a class's
kernel is a function of sigma_c (z + ratio v), ratio = sigma / sigma_c, the ratio `nest-shift` translates by. Keys
with a shared score part a ~ N(0, tau^2) (equicorrelated keys, tau^2 = rho sigma^2) beside constant mass M = C + e^b
(the zero-score keys and the sink) substitute t = u e^-a: the shared part leaves one more Gaussian kernel
    psi_e(u) = E exp(e a' - u M e^a') = phi_e(u M; tau)
at scale tau, and cancels (psi = 1) where there is no constant mass.
The Gamma integral (DLMF 5.2.1) and the small-variance heat expansion are classical, not formalised.
Nest.translated_sound certifies both quadrature levels of the program.

`MehlerSeries` encloses E <F(s), F(t)> for two such rows correlated by rho from the rows' moments (end of module).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache, partial
from statistics import NormalDist

import numpy as np

from .errors import DerivationError
from .gauss_quad import deferrable
from .mehler_tail import correlation, square


def integer_partitions(n: int, largest: int | None = None):
    """Every partition of ``n`` into parts, descending."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in integer_partitions(n - first, first):
            yield (first,) + rest


def _keys(degree: int):
    return [(parts, e) for total in range(degree + 1) for e in range(total + 1)
            for parts in integer_partitions(total - e)]


def homogeneous(powers, gaussian):
    """Raise lower degrees by sum p = 1, grouping new and repeated keys. Only for full Gaussian rows."""
    terms = dict(powers)
    degree = max(map(sum, terms), default=0)
    for d in range(min(map(sum, terms), default=0), degree):
        for parts in [p for p in terms if sum(p) == d]:
            coefficient = terms.pop(parts)
            if not coefficient:
                continue
            for i, power in enumerate(parts):
                raised = tuple(sorted(parts[:i] + (power + 1,) + parts[i + 1:], reverse=True))
                terms[raised] = terms.get(raised, 0) + coefficient
            if len(parts) < gaussian:
                raised = parts + (1,)
                terms[raised] = terms.get(raised, 0) + (gaussian - len(parts)) * coefficient
    return {(k, 0): c for k, c in terms.items() if c}


class _Table:
    """The reads of a lazy row table from its ``enclosure(terms, level)``."""

    def read(self, terms) -> float:
        from .gauss_quad import refined
        return refined(lambda: f"{self}: {terms}", lambda level: self.enclosure(terms, level))

    def enclose(self, terms) -> tuple[Fraction, Fraction]:
        """The first enclosure `checked` within `MOMENT_TOLERANCE`, unread."""
        from .constants import checked
        from .gauss_quad import refined
        return refined(lambda: f"{self}: {terms}", lambda level: self.enclosure(terms, level),
                       read=lambda what, bounds: checked(what, *bounds, 0))


@dataclass(frozen=True)
class Moments(_Table):
    """Lazy row table: (descending powers of distinct Gaussian keys, constant power) → rational endpoints."""
    gaussian: int
    constant: int
    sigma: float
    degree: int
    sink: float | None

    def keys(self):
        return _keys(self.degree)

    def bounds(self, terms, level=0):
        """Enclose a linear combination before making any midpoint read."""
        from .gauss_quad import linear_range, prefetched
        keys = [key for key, coefficient in terms.items() if coefficient]
        entry = partial(_entry, self.gaussian, self.constant, self.sigma, self.sink)
        prefetched(partial(entry, parts, e, level) for parts, e in keys)
        return linear_range((terms[parts, e], entry(parts, e, level)) for parts, e in keys)

    def enclosure(self, terms, level):
        if level and not self.constant and self.sink is None:
            # Use the simplex relation to cancel terms before paying for finer entries.
            raised = homogeneous({p: c for (p, e), c in terms.items() if not e}, self.gaussian)
            if raised.keys() <= terms.keys():
                return self.bounds(raised, level)
        return self.bounds(terms, level)


@lru_cache(maxsize=4096)
def row_moments(gaussian: int, constant: int, sigma: float, degree: int, sink: float | None = None) -> Moments:
    # Limit the size of the exact integers in the inner and outer exponentials.
    varies = gaussian and (gaussian + constant > 1 or sink is not None)
    if (not math.isfinite(sigma) or (varies and abs(sigma) > 128)
            or (sink is not None and (not math.isfinite(sink) or sink > 1024))):
        raise DerivationError(f"softmax RMS {sigma} or sink {sink} exceeds the nested exponential budget")
    return Moments(gaussian, constant, abs(float(sigma)), degree, sink)


@lru_cache(maxsize=32768)
@deferrable
def _entry(g, c, s, sink, parts, e, level):
    if len(parts) > g or (e and not c):
        return Fraction(0), Fraction(0)
    degree = sum(parts) + e
    if not degree:
        return Fraction(1), Fraction(1)
    if sink is not None and sink < -1024:
        # Monotone in sink mass. Bound extremely negative logits without constructing exp(sink).
        return _entry(g, c, s, -1024., parts, e, level)[0], _entry(g, c, s, None, parts, e, level)[1]
    if not s or not g or (g == 1 and not c and sink is None):
        weight = _fixed_weight(g + c, sink)
        return weight[0] ** degree, weight[1] ** degree
    if sink is None and degree == 1:
        # Integrate the smaller class directly. Subtracting its mass from one preserves the simplex
        # without amplifying error in a small residual. Switch sides if the scores outweigh the counts.
        if not c:
            return Fraction(1, g), Fraction(1, g)
        q, fixed = _means(g, c, s, level)
        return q if parts else fixed
    if s <= 1 / 32:
        return _heat(g, c, s, sink, parts, e, level)
    return _laplace(g, c, s, sink, parts, e, level)


@lru_cache(maxsize=4096)
def _means(g, c, s, level):
    integral = _heat if s <= 1 / 32 else _laplace
    gaussian = g < c
    for _ in range(2):
        n, m = (g, c) if gaussian else (c, g)
        lo, hi = integral(g, c, s, None, (1,) if gaussian else (), 0 if gaussian else 1, level)
        other = ((1 - n * hi) / m, (1 - n * lo) / m)
        pair = ((lo, hi), other) if gaussian else (other, (lo, hi))
        if n * lo <= Fraction(1, 2):
            break
        gaussian = not gaussian
    return pair


def _heat(g, c, s, sink, parts, e, level):
    """Gaussian heat expansion at equal scores. For M of degree L, a its Gaussian exponents:
    ΔM = M (sum a² - L sum (2a+1)q + L(L+1) sum q²). Each application raises degree by ≤2
    and costs ≤4L²+2L in the absolute majorant (sum q² ≤ sum q ≤ 1). Taylor's integral
    remainder uses E M(u) ≤ M(0) exp(L²u) at variance u: Jensen on log Z bounds the ratio
    by exp((a-Lp(0))·scores), with squared slope ≤2L².
    """
    from .gauss_quad import linear_range
    variance = Fraction(s) ** 2
    order = (5, 8, 12)[level]
    lo, hi = _fixed_weight(g + c, sink)
    degree = sum(parts) + e
    derivative = {parts: 1}
    coefficients = {}
    factor = Fraction(1)
    cost = 1
    for k in range(order):
        following = {}
        for powers, a in derivative.items():
            total = sum(powers) + e
            coefficients[total] = coefficients.get(total, 0) + factor * a
            if k + 1 == order:
                continue
            following[powers] = following.get(powers, 0) + a * sum(p * p for p in powers)
            for i, p in enumerate(powers + (0,) if len(powers) < g else powers):
                count = 1 if p else g - len(powers)
                for r, b in ((1, -total * (2 * p + 1)), (2, total * (total + 1))):
                    key = tuple(sorted(powers[:i] + (p + r,) + powers[i + 1:], reverse=True))
                    following[key] = following.get(key, 0) + count * a * b
        derivative = following
        limit = degree + 2 * k
        cost *= 4 * limit ** 2 + 2 * limit
        factor *= variance / (2 * (k + 1))
    low, high = linear_range((a, (lo ** j, hi ** j)) for j, a in coefficients.items())
    error = cost * factor * hi ** degree * 2 ** math.ceil(2 * degree ** 2 * variance)
    return low - error, high + error


@lru_cache(maxsize=256)
def _fixed_weight(n, sink):
    if not sink:
        value = Fraction(1, n + int(sink is not None))
        return value, value
    from .certified import Arithmetic, START
    arithmetic = Arithmetic(START)
    mass = tuple(map(Fraction, arithmetic.exp(arithmetic.value(Fraction(sink)))))
    return 1 / (n + mass[1]), 1 / (n + mass[0])


def _boost(g, c, s, sink, parts, e):
    """Bits to move a tiny product up from the core's 2^-64 floor (uniform-weight scale)."""
    mass = max(math.log2(g + c), (sink or 0) / math.log(2))
    if not parts:
        mass = max(mass, s * math.sqrt(2 * math.log(g)) / math.log(2))
    bits = math.ceil((mass - 4) * (sum(parts) + e) - sum(j * (j - 1) for j in parts) * s ** 2 / (2 * math.log(2)))
    if bits <= 24:
        return 0
    return min(128, 2 ** max(2, (bits - 24).bit_length(), (max(parts, default=1) - 1).bit_length()))


def _kernel(j, s, boost, ratio=Fraction(1), shifted=False):
    """The kernel of power ``j`` at scale ``s``: y = s (z + param 0), plus box parameter 0 where ``shifted``."""
    from .gauss_quad import Program, exp_slopes
    b = Program()
    y = b.scaled(s, b.add(b.var(), b.param(0)))
    if shifted:
        y = b.add(y, b.param(1))
    w = b.exp(y)
    if not j:
        return b, b.sub(b.rat(1), b.power(b.exp(b.scaled(Fraction(-1, 4), w)), 4)), 0, 0, 0, ratio
    # Split the outer exp to keep its argument variation within the series rule's radius.
    power = boost or 2 ** max(2, (j - 1).bit_length())
    root = b.exp(b.scaled(Fraction(1, power), b.sub(b.scaled(j, y), w)))
    return b, b.power(b.scaled(2, root) if boost else root, power), *exp_slopes(j, s), ratio


def _program(g, c, s, sink, parts, e):
    from .gauss_quad import Program
    b = Program()
    boost = _boost(g, c, s, sink, parts, e)
    inner = []
    slot = None
    others = g - len(parts)
    for j in sorted(set(parts)) + ([0] if others else []):
        x = b.param(len(inner))
        inner.append(_kernel(j, s, boost if parts and j == parts[0] else 0))
        if not j and others >= 256:
            # (1-x)^n = (1-x²)^n exp(-n log(1+x)); split to avoid rounding a tiny power.
            base = b.sub(b.rat(1), b.sq(x))
            log = b.log1p(x)
            for n in (others // 2, others - others // 2):
                factor = b.exp(b.scaled(-n, log))
                slot = b.mul(factor if slot is None else b.mul(slot, factor), b.power(base, n))
            continue
        factor = b.power(x, parts.count(j)) if j else b.power(b.sub(b.rat(1), x), others)
        slot = factor if slot is None else b.mul(slot, factor)
    if c or sink is not None:
        slot = _constant_mass(b, slot, s, c, sink, e, 0 if parts else boost)
    return dict(inner=inner, outer=b, slot=slot, right=e + 2 if c else 0)


def _constant_mass(b, slot, scale, c, sink, e, boost):
    """``slot`` times the constant mass's factor exp(e y - c e^y - e^(y + sink)), y = ``scale`` var, as one root's power."""
    y = b.scaled(scale, b.var())
    u = b.scaled(e, y)
    if c:
        u = b.sub(u, b.scaled(c, b.exp(y)))
    if sink is not None:
        z = b.add(y, b.rat(sink))
        # The constant class already supplies right-tail decay. Use a zero minorant for a tiny sink.
        mass = b.sq(b.exp(b.scaled(Fraction(1, 2), z))) if c and sink < 0 else b.exp(z)
        u = b.sub(u, mass)
    power = boost or 8
    root = b.exp(b.scaled(Fraction(1, power), u))
    return b.mul(slot, b.power(b.scaled(2, root) if boost else root, power))


def _grid(g, c, s, sink, parts, e, level):
    from .gauss_quad import translated_grid
    if g - len(parts) < 256 and s < 6 and c < 256:
        return translated_grid(s, level)
    # Centre log t near minus the typical log normalizer (sum or maximum regime).
    if c >= 256:
        centre = math.log((sum(parts) + e) / (g + c)) / s
        spread = 1 / s
    elif s < 1:
        centre = math.log((sum(parts) + e) / (g + c)) / s - s / 2
        spread = 1 / s
    else:
        centre = NormalDist().inv_cdf(1 / max(2, g))
        if s < abs(centre):
            centre -= 0.8
        spread = 1 / max(1, abs(centre))
    return translated_grid(s, level, (centre, spread))


def _laplace(g, c, s, sink, parts, e, level):
    from .gauss_quad import nested
    bits = _boost(g, c, s, sink, parts, e) * (parts.count(parts[0]) if parts else 1)
    scale = Fraction(s) / (math.factorial(sum(parts) + e - 1) << bits)
    grid = _grid(g, c, s, sink, parts, e, level)
    lo, hi = nested(**_program(g, c, s, sink, parts, e), **grid)
    return lo * scale, hi * scale


def _compositions(total: int, parts: int):
    """Every ``parts`` nonnegative integers summing to ``total``."""
    if parts <= 1:
        if parts or not total:
            yield (total,)[:parts]
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _class_keys(classes: int, degree: int):
    return [(parts, e) for total in range(degree + 1) for e in range(total + 1)
            for split in _compositions(total - e, classes)
            for parts in itertools.product(*map(integer_partitions, split))]


@dataclass(frozen=True)
class ClassMoments(_Table):
    """Lazy row table over Gaussian classes ``classes`` = ((count, sigma), ...) (a class may hold no key), ``constant``
    keys of score 0 and an optional sink logit; ``common``: the RMS of the score part the Gaussian keys share (0: none, or
    nothing to cancel against). Entries are keyed ((descending powers of the distinct keys of each class), constant
    power) → rational endpoints."""
    classes: tuple
    constant: int
    degree: int
    sink: float | None
    common: float

    @property
    def _single(self) -> Moments | None:
        """The one-scale table where the keys are exchangeable: one class holds them, or every score is 0."""
        present = [(n, s) for n, s in self.classes if n]
        if self.common or not (len(present) <= 1 or not any(s for _, s in present)):
            return None
        return row_moments(sum(n for n, _ in present), self.constant, max((s for _, s in present), default=0.0),
                           self.degree, self.sink)

    def _merged(self, terms) -> dict:
        """``terms`` over the exchangeable keys: each class's powers together, the terms that need more keys than a
        class has dropped."""
        merged = {}
        for (parts, e), coefficient in terms.items():
            if coefficient and not any(len(p) > n for p, (n, _) in zip(parts, self.classes)):
                key = tuple(sorted((j for p in parts for j in p), reverse=True)), e
                merged[key] = merged.get(key, 0) + coefficient
        return merged

    def keys(self):
        return _class_keys(len(self.classes), self.degree)

    def bounds(self, terms, level=0):
        if (single := self._single) is not None:
            return single.bounds(self._merged(terms), level)
        from .gauss_quad import linear_range, prefetched
        keys = [key for key, coefficient in terms.items() if coefficient]
        entry = partial(_class_entry, self.classes, self.constant, self.sink, self.common)
        prefetched(partial(entry, parts, e, level) for parts, e in keys)
        return linear_range((terms[parts, e], entry(parts, e, level)) for parts, e in keys)

    def enclosure(self, terms, level):
        if (single := self._single) is not None:
            return single.enclosure(self._merged(terms), level)
        return self.bounds(terms, level)


def class_moments(classes: tuple, constant: int, degree: int, sink: float | None = None,
                  common: float = 0.0) -> ClassMoments:
    """The `ClassMoments` of a row; ``common`` is dropped where it cancels (no constant keys and no sink)."""
    classes = tuple((count, abs(float(sigma))) for count, sigma in classes)
    scales = [sigma for _, sigma in classes if sigma]
    if len(set(scales)) < len(scales):
        raise ValueError(f"score classes {classes} must be at distinct scales")
    return ClassMoments(classes, constant, degree, sink, abs(float(common)) if constant or sink is not None else 0.0)


@lru_cache(maxsize=32768)
@deferrable
def _class_entry(classes, c, sink, common, parts, e, level):
    degree = sum(map(sum, parts)) + e
    if not degree:
        return Fraction(1), Fraction(1)
    if any(len(p) > n for p, (n, _) in zip(parts, classes)) or (e and not c):
        return Fraction(0), Fraction(0)
    live = [(cls, p) for cls, p in zip(classes, parts) if cls[0]]
    classes, parts = tuple(cls for cls, _ in live), tuple(p for _, p in live)
    scales = [s for _, s in classes] + ([common] if common else [])
    if not all(1 / 32 <= s < 6 for s in scales):
        raise DerivationError(f"the nested integral of a row of several score scales reads RMS {scales} in [1/32, 6): "
                              "the translated grid starts at 1/32 (smaller scales use "
                              "the single-class heat series) and, unlike the single-class rule's, has no "
                              "peak-centred grid for scales from 6")
    others = sum(n - len(p) for p, (n, _) in zip(parts, classes))
    if others >= 256 or c >= 256 or _boost(sum(n for n, _ in classes), c, max(scales), sink,
                                          tuple(j for p in parts for j in p), e):
        raise DerivationError(f"the nested integral of a row of several score scales reads at most 255 other keys "
                              f"and 255 constant keys, got {others} and {c} (or a product too small for the core's 2^-64 "
                              "floor, which the single-class rule boosts and this program does not)")
    from .gauss_quad import nested, translated_grid
    ref = min(scales)
    kernels = tuple((s, float(Fraction(ref) / Fraction(s))) for s in scales)
    lo, hi = nested(**_class_program(classes, c, sink, common, parts, e, ref),
                    **translated_grid(ref, level, None, kernels))
    scale = Fraction(ref) / math.factorial(degree - 1)
    return lo * scale, hi * scale


def _log_mass(c, sink):
    """An enclosure of log(C + e^b), the constant mass of the zero-score keys and the sink."""
    from .certified import Arithmetic, START
    arithmetic = Arithmetic(START)
    if sink is None:
        lo = hi = Fraction(c)
    else:
        lo, hi = map(Fraction, arithmetic.exp(arithmetic.value(Fraction(sink))))
        lo, hi = c + lo, c + hi
    return _outward(arithmetic.ln(lo)[0], -1), _outward(arithmetic.ln(hi)[1], 1)


with localcontext() as _exact:
    _exact.prec = 200
    _TINY = Decimal(2) ** -200      # exact: 5^200 10^-200


def _outward(x, side: int) -> Fraction:
    """``x`` as a Fraction; a Decimal within 2^-200 of 0 (ln 1's widening, whose exact value has 10^18 digits) rounds
    outward to 0 or +-2^-200 on ``side``."""
    if not x or abs(x) > _TINY:
        return Fraction(x)
    return Fraction(0) if (x > 0) == (side < 0) else Fraction(side, 1 << 200)


def _class_program(classes, c, sink, common, parts, e, ref):
    from .gauss_quad import Program
    b = Program()
    inner = []
    slot = None
    for (n, s), p in zip(classes, parts):
        others = n - len(p)
        for j in sorted(set(p)) + ([0] if others else []):
            x = b.param(len(inner))
            inner.append(_kernel(j, s, 0, Fraction(ref) / Fraction(s)))
            factor = b.power(x, p.count(j)) if j else b.power(b.sub(b.rat(1), x), others)
            slot = factor if slot is None else b.mul(slot, factor)
    if common:
        # u = y + log M: psi_e(u) = M^-e phi_e at scale common in u, phi_0 = 1 - the j = 0 kernel's mean
        x = b.param(len(inner))
        inner.append(_kernel(e, common, 0, Fraction(ref) / Fraction(common), shifted=True))
        factor = b.mul(x, b.exp(b.scaled(-e, b.param(len(inner))))) if e else b.sub(b.rat(1), x)
        return dict(inner=inner, outer=b, slot=b.mul(slot, factor), right=0, box=(_log_mass(c, sink),))
    if c or sink is not None:
        slot = _constant_mass(b, slot, ref, c, sink, e, 0)
    return dict(inner=inner, outer=b, slot=slot, right=e + 2 if c else 0, box=())


def set_partitions(items: tuple):
    """Every set partition of ``items``, as tuples of blocks."""
    if not items:
        yield ()
        return
    for rest in set_partitions(items[1:]):
        for i, block in enumerate(rest):
            yield rest[:i] + ((items[0],) + block,) + rest[i + 1:]
        yield ((items[0],),) + rest


def mobius(groups) -> int:
    """mu(pi, sigma) on the partition lattice: prod over ``groups`` (the pi blocks each sigma block holds) of
    (-1)^(k - 1) (k - 1)!, k the group's size."""
    return math.prod((-1) ** (len(g) - 1) * math.factorial(len(g) - 1) for g in groups)


class KeyPoly:
    """A polynomial in one key's weight p (and a per-key weight v) times products of row sums sum_k v_k^j p_k^r: the
    claims' fixed-weight formulas run on it unchanged (`KEY`, `VARIANCE`), and `expect` encloses a summed one.
    Terms are keyed ((r, j) of the key's p^r v^j, sorted (r, j) of each row sum)."""

    __array_ufunc__ = None      # numpy scalars defer to the reflected operators

    def __init__(self, terms: dict):
        self.terms = {k: c for k, c in terms.items() if c}

    def _lift(self, other) -> KeyPoly:
        return other if isinstance(other, KeyPoly) else KeyPoly({((0, 0), ()): float(other)})

    def __add__(self, other):
        terms = dict(self.terms)
        for k, c in self._lift(other).terms.items():
            terms[k] = terms.get(k, 0.0) + c
        return KeyPoly(terms)

    __radd__ = __add__

    def __neg__(self):
        return KeyPoly({k: -c for k, c in self.terms.items()})

    def __sub__(self, other):
        return self + -self._lift(other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        terms = {}
        for ((r, j), sums), c in self.terms.items():
            for ((r2, j2), sums2), c2 in self._lift(other).terms.items():
                key = ((r + r2, j + j2), tuple(sorted(sums + sums2)))
                terms[key] = terms.get(key, 0.0) + c * c2
        return KeyPoly(terms)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        return math.prod([self] * n, start=KeyPoly({((0, 0), ()): 1.0}))

    def sum(self, axis=-1, keepdims=False) -> KeyPoly:
        """Summed over the keys: the key's factor becomes a row sum."""
        return KeyPoly({((0, 0), tuple(sorted(sums + (key,)))): c for (key, sums), c in self.terms.items()})


KEY = KeyPoly({((1, 0), ()): 1.0})
VARIANCE = KeyPoly({((0, 1), ()): 1.0})


def expect(poly: KeyPoly, gaussian: int, constant: int, sigma: float, sink: float | None = None,
           v: np.ndarray | None = None) -> float:
    """Read the expectation of a summed polynomial after cancellation."""
    if not poly.terms:
        return 0.0
    terms = coefficients(poly, (gaussian,), constant, v)
    return _row(terms, gaussian, constant, sigma, sink).read(terms)


def enclose(poly: KeyPoly, gaussian: int, constant: int, sigma: float) -> tuple[Fraction, Fraction]:
    """`expect`'s certified enclosure, for callers that propagate it before their own read."""
    terms = coefficients(poly, (gaussian,), constant)
    return _row(terms, gaussian, constant, sigma, None).enclose(terms)


def _row(terms, gaussian, constant, sigma, sink) -> ClassMoments:
    return class_moments(((gaussian, sigma),), constant, max((sum(map(sum, parts)) + e for parts, e in terms), default=0),
                         sink)


def coefficients(poly: KeyPoly, sizes: tuple, constant: int, v=None) -> dict:
    """Distinct-key coefficients of a summed polynomial over Gaussian classes of ``sizes`` keys and ``constant`` keys, keyed
    like `ClassMoments`. Each class's keys precede the next's, the constant keys last, in ``v``."""
    offsets = (0, *itertools.accumulate(sizes))

    @lru_cache(maxsize=None)
    def power_sum(klass, j):
        count = constant if klass < 0 else sizes[klass]
        if not j or v is None:
            return count
        values = v[offsets[-1]:] if klass < 0 else v[offsets[klass]:offsets[klass + 1]]
        return sum(Fraction(float(x)) ** j for x in values)

    @lru_cache(maxsize=None)
    def injective(powers, klass):
        # Möbius inversion over coarsenings; exact even when large terms cancel.
        return sum(mobius(partition) * math.prod(power_sum(klass, sum(powers[i] for i in block))
                                                  for block in partition)
                   for partition in set_partitions(tuple(range(len(powers)))))

    if any(key[0] != (0, 0) for key in poly.terms):
        raise ValueError("expect reads a polynomial summed over the keys")
    terms = {}
    choices = [k for k, n in enumerate(sizes) if n] + ([-1] if constant else [])
    for key, coefficient in poly.terms.items():
        sums = key[1]
        for blocks in set_partitions(tuple(range(len(sums)))):
            for classes in itertools.product(choices, repeat=len(blocks)):
                merged = [(sum(sums[i][0] for i in b), sum(sums[i][1] for i in b), c) for b, c in zip(blocks, classes)]
                parts = tuple(tuple(sorted((r for r, _, c in merged if c == k and r), reverse=True))
                              for k in range(len(sizes)))
                e = sum(r for r, _, c in merged if c < 0)
                count = math.prod(injective(tuple(j for _, j, c in merged if c == k), k) for k in (*range(len(sizes)), -1))
                if count:
                    terms[parts, e] = terms.get((parts, e), 0) + Fraction(coefficient) * count
    return terms


Interval = tuple[Fraction, Fraction]


@dataclass(frozen=True)
class Component:
    """One entry of F, a polynomial in the weights of ``letters`` distinct keys ({exponents per letter: coefficient}),
    its index pattern repeated over every ordered choice of distinct keys."""
    letters: int
    poly: tuple


FORWARD = (Component(1, (((1,), 1),)),)
BACKWARD = (Component(1, (((1,), 1), ((2,), -1))), Component(2, (((1, 1), -1),)))     # diag(p) - p p^T


def _stein(poly: dict, letter: int) -> dict:
    """d_j p_i = p_i (delta_ij - p_j): d_j of a monomial M of degree |a| is M (a_j - |a| p_j)."""
    out = {}
    for exponents, c in poly.items():
        if exponents[letter]:
            out[exponents] = out.get(exponents, 0) + c * exponents[letter]
        raised = exponents[:letter] + (exponents[letter] + 1,) + exponents[letter + 1:]
        out[raised] = out.get(raised, 0) - c * sum(exponents)
    return {m: c for m, c in out.items() if c}


def _patterns(n: int, letters: int, order: int):
    """(weight, derivative count of each key) for each equality pattern of an ``order``-tuple of keys against ``letters``
    distinct keys: some positions equal a letter, the rest form blocks (an integer partition) on other keys. The weight
    is the number of such tuples per key choice over order!: falling(n - letters, blocks) / (prod m_i! prod lambda_r!
    prod mult!)."""
    for used in range(order + 1):
        for taken in _compositions(used, letters):
            for rest in integer_partitions(order - used):
                if len(rest) <= n - letters:
                    multiplicity = math.prod(math.factorial(rest.count(size)) for size in set(rest))
                    yield (Fraction(math.perm(n - letters, len(rest)),
                                    math.prod(map(math.factorial, taken + rest)) * multiplicity), taken + rest)


def _energy(n: int, components, order: int, moments, level, squared: bool) -> Interval:
    """sum over the components' keys and the ``order``-tuples of keys of (E d^order F_comp)^2 / order! (``squared``
    False: E (d^order F_comp)^2). The expectations are row moments after homogenising by sum p = 1: unraised pure
    powers can nearly cancel."""
    def read(poly):
        terms = {}
        for exponents, c in poly.items():
            key = tuple(sorted((e for e in exponents if e), reverse=True))
            terms[key] = terms.get(key, 0) + c
        return moments.bounds(homogeneous(terms, moments.gaussian), level)

    from .gauss_quad import prefetched
    reads = []
    for component in components:
        for weight, counts in _patterns(n, component.letters, order):
            poly = {exponents + (0,) * (len(counts) - component.letters): c for exponents, c in component.poly}
            for letter, count in enumerate(counts):
                for _ in range(count):
                    poly = _stein(poly, letter)
            if not squared:
                product = {}
                for x, c in poly.items():
                    for y, d in poly.items():
                        key = tuple(map(sum, zip(x, y)))
                        product[key] = product.get(key, 0) + c * d
                poly = product
            reads.append((weight * math.perm(n, component.letters), poly))
    prefetched(partial(read, poly) for _, poly in reads)
    low = high = Fraction(0)
    for scale, poly in reads:
        lo, hi = square(read(poly)) if squared else read(poly)
        low, high = low + scale * lo, high + scale * hi
    return low, high


class MehlerSeries:
    """The coefficient intervals a_k of h(rho) = E <F(s), F(t)> for two softmax rows of n i.i.d. N(0, sigma^2) logits
    correlated by rho, F a vector or matrix of polynomials in p = softmax (`Component`s), extended on demand, with
    h(1) = `unit` and sum_k k a_k = `slope` (sigma^2 E sum_j |d_j F|^2).

    Mehler's formula and Stein's lemma give h(rho) = sum_k a_k rho^k, a_k >= 0 (Hermite basis; cited, univariate in
    Lean: `HermiteGauss.hasSum_mehler`), a_k = sigma^(2k) / k! sum_(j_1..j_k) sum_components (E d_j1..jk F_comp)^2.
    Every derivative is a polynomial in p (`_stein`), its expectation an enclosed row moment; the sum over the n^k
    index tuples is grouped by exchangeability (`_patterns`). Parseval gives the totals bounding the tail
    (`mehler_tail`): sum_k a_k = E |F|^2, sum_k k a_k = sigma^2 E sum_j |d_j F|^2 (the multivariate identity; external
    to the core, like the Gamma identity)."""

    def __init__(self, n: int, sigma: float, components: tuple, level=1):
        self.level = level
        self.n, self.sigma, self.components = n, sigma, components
        self.variance = Fraction(sigma) ** 2
        self.top = max(sum(e) for c in components for e, _ in c.poly)         # F's degree in the weights
        self.coefficients: list[Interval] = []
        from .gauss_quad import prefetched
        moments = row_moments(n, 0, sigma, 2 * (self.top + 1))
        prefetched(partial(_energy, n, components, order, moments, self.level, squared=False) for order in (0, 1))
        self.unit = _energy(n, components, 0, moments, self.level, squared=False)
        slope = _energy(n, components, 1, moments, self.level, squared=False)
        self.slope = (self.variance * slope[0], self.variance * slope[1])
        if self.unit[0] <= 0:
            raise DerivationError(f"E |F|^2 of two softmax rows of {n} logits at RMS {sigma:g} is not certified positive: "
                                  "the correlation map is undefined")

    def extend(self, degree: int):
        """The coefficients through ``degree``."""
        if len(self.coefficients) > degree:
            return
        from .gauss_quad import prefetched
        moments = row_moments(self.n, 0, self.sigma, max(2 * (self.top + 1), self.top + degree))
        orders = range(len(self.coefficients), degree + 1)
        prefetched(partial(_energy, self.n, self.components, k, moments, self.level, squared=True) for k in orders)
        for k in orders:
            lo, hi = _energy(self.n, self.components, k, moments, self.level, squared=True)
            self.coefficients.append((self.variance ** k * lo, self.variance ** k * hi))

    def correlation(self, rho: Fraction, degree: int) -> Interval:
        """E <F(s), F(t)> / E |F|^2 (`mehler_tail.correlation`) at the leading ``degree`` + 1 coefficients."""
        self.extend(degree)
        return correlation(self.coefficients[:degree + 1], (self.unit, self.slope), rho)

    def at_one(self, rho: Fraction) -> Interval:
        """For 0 <= rho <= 1 bound rho^k by the cubic and quartic Taylor sums at one, summing the falling factorials
        against a_k by Parseval on the differentiated components."""
        delta = 1 - rho
        from .gauss_quad import prefetched
        moments = row_moments(self.n, 0, self.sigma, 2 * (self.top + 4))
        prefetched(partial(_energy, self.n, self.components, j, moments, self.level, squared=False) for j in (2, 3, 4))
        low, high = -delta * self.slope[1], -delta * self.slope[0]
        for j in (2, 3, 4):
            a, b = _energy(self.n, self.components, j, moments, self.level, squared=False)
            factor = (-delta * self.variance) ** j
            if j < 4:
                low += min(a * factor, b * factor)
            high += max(a * factor, b * factor)
        return 1 + low / self.unit[0], min(Fraction(1), 1 + high / self.unit[1])
