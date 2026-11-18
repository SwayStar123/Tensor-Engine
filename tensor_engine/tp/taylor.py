"""Certified 1-D quadrature by Taylor models in interval arithmetic.

On a piece [l, r] with midpoint m, f(m + t) = sum_(k <= n) f_k(m) t^k + f_(n+1)(xi) t^(n+1) (Lagrange, xi in [l, r]):
the integral is sum_k f_k(m) int t^k plus at most sup_[l, r] |f_(n+1)| int |t|^(n+1). The coefficients f_k(m) come
from a jet at the point m, sup |f_(n+1)| from the jet over the whole interval [l, r]; both by automatic Taylor
arithmetic on intervals (`Jet`), so the bound needs only f's formula, no derivative bound by hand and no analyticity
strip (`expectation`'s trapezoid needs both per integrand; here the integrands are piecewise, with kinks and algebraic
ends). A piece next to a singular end (a kink, a density's algebraic edge) is graded geometrically toward it; the last
sliver is bounded by its width times sup |f| (f bounded there). Pieces whose bound is too large are halved.

Rounding: +, -, *, / and sqrt are correctly rounded, so one ulp outward encloses them; numpy's and mpmath's library
functions (powers, atan, special functions) are widened by `LIBRARY_ULPS`, assumed accurate to that (as `expectation`
assumes of its callables); sums carry the recursive-summation bound, and the error bound covers the returned
midpoint's own rounding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..errors import KernelRefused

LIBRARY_ULPS = 4
ORDER = 14          # Taylor order n per piece
GRADE = 0.5         # toward a singular end, each piece is GRADE of its distance to it
_EPS = np.finfo(float).eps


def _down(x, ulps=1):
    for _ in range(ulps):
        x = np.nextafter(x, -np.inf)
    return x


def _up(x, ulps=1):
    for _ in range(ulps):
        x = np.nextafter(x, np.inf)
    return x


class Iv:
    """Arrays of intervals [lo, hi], outward rounded; nan (0 * inf) widens to the whole line."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = np.asarray(lo, dtype=float)
        hi = lo if hi is None else np.asarray(hi, dtype=float)
        bad = np.isnan(lo) | np.isnan(hi)
        self.lo, self.hi = np.where(bad, -np.inf, lo), np.where(bad, np.inf, hi)

    def __getitem__(self, i):
        return Iv(self.lo[i], self.hi[i])

    def __add__(self, o):
        o = iv(o)
        return Iv(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + -iv(o)

    def __rsub__(self, o):
        return iv(o) + -self

    def __mul__(self, o):
        o = iv(o)
        with np.errstate(invalid="ignore"):
            p = np.stack(np.broadcast_arrays(self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi))
        bad = np.isnan(p).any(0)
        return Iv(np.where(bad, -np.inf, _down(np.nanmin(p, 0))), np.where(bad, np.inf, _up(np.nanmax(p, 0))))

    __rmul__ = __mul__

    def recip(self):
        """1 / x, the whole line where x may be 0."""
        ok = (self.lo > 0) | (self.hi < 0)
        with np.errstate(divide="ignore"):
            return Iv(np.where(ok, _down(1 / self.hi), -np.inf), np.where(ok, _up(1 / self.lo), np.inf))

    def __truediv__(self, o):
        return self * iv(o).recip()

    def mag(self):
        """sup |x|."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def monotone(self, fn, increasing=True):
        """fn over the interval, fn monotone there (a library function: widened by `LIBRARY_ULPS`)."""
        a, b = fn(self.lo), fn(self.hi)
        lo, hi = (a, b) if increasing else (b, a)
        return Iv(_down(lo, LIBRARY_ULPS), _up(hi, LIBRARY_ULPS))

    def sqrt(self):
        if np.any(self.lo < 0):
            raise ValueError("sqrt of an interval reaching below 0")
        return Iv(_down(np.sqrt(self.lo)), _up(np.sqrt(self.hi)))

    def power(self, r: float | Fraction):
        """x^r for x >= 0 (r > 0: an enclosure reaching below 0 by rounding is clipped, x^r being defined only on
        x >= 0) or x > 0 (r <= 0; else the whole line). A `Fraction` r not exact in float64 is evaluated at float(r) and
        widened by the exponent's error: x^r / x^float(r) = exp(d ln x), |d| = |r - float(r)| (2 |d ln x| bounds
        |exp(.) - 1| while |d ln x| <= 1, always so in float64)."""
        f = float(r)
        lo = np.maximum(self.lo, 0.0) if f > 0 else np.where(self.lo > 0, self.lo, np.nan)
        ok = lo >= 0
        with np.errstate(invalid="ignore", divide="ignore"):
            out = Iv(np.where(ok, lo, 0.0), np.where(ok, self.hi, 0.0)).monotone(lambda x: x ** f, f > 0)
            d = abs(Fraction(r) - Fraction(f))
            if d:       # an endpoint at 0 or inf stays there: its log is not read (|ln x| <= 745 keeps w tiny)
                ends = [np.where(ok & (x > 0) & np.isfinite(x), x, 1.0) for x in (lo, self.hi)]
                w = _up(2 * _up(float(d)) * _up(np.maximum(*(np.abs(np.log(x)) for x in ends)), LIBRARY_ULPS), 2)
                out = out * Iv(_down(1 - w), _up(1 + w))
        return Iv(np.where(ok, out.lo, -np.inf), np.where(ok, out.hi, np.inf))


def iv(x) -> Iv:
    return x if isinstance(x, Iv) else Iv(x)


def real(x: float, ulps: int = LIBRARY_ULPS) -> Iv:
    """A real constant computed in floating point (within ``ulps`` of it), as an enclosure."""
    return Iv(_down(np.float64(x), ulps), _up(np.float64(x), ulps))


def _reciprocals(n: int, ndim: int) -> Iv:
    """1/1 .. 1/n enclosed, shaped to broadcast against coefficients over ``ndim`` piece axes."""
    k = np.arange(1, n + 1, dtype=float).reshape((-1,) + (1,) * ndim)
    return Iv(k).recip()


def _isum(x: Iv, axis: int) -> Iv:
    """The sum along ``axis`` with the recursive-summation rounding bound."""
    count = x.lo.shape[axis]
    lo, hi = x.lo.sum(axis), x.hi.sum(axis)
    with np.errstate(invalid="ignore"):
        slack_lo = count * _EPS * np.abs(x.lo).sum(axis)
        slack_hi = count * _EPS * np.abs(x.hi).sum(axis)
    return Iv(_down(lo - slack_lo), _up(hi + slack_hi))


class Jet:
    """Taylor coefficients c_0..c_n of f(x0 + t), each an interval array over pieces (shape (n + 1, *pieces)). Over a
    point x0 they are f's; over an interval x0 they enclose f^(k)(xi) / k! for every xi in it."""
    __slots__ = ("c",)

    def __init__(self, c: Iv):
        self.c = c

    @property
    def n(self) -> int:
        return self.c.lo.shape[0] - 1

    @staticmethod
    def variable(x0: Iv, n: int) -> Jet:
        lo = np.zeros((n + 1,) + x0.lo.shape)
        hi = np.zeros_like(lo)
        lo[0], hi[0] = x0.lo, x0.hi
        if n:
            lo[1] = hi[1] = 1.0
        return Jet(Iv(lo, hi))

    def const(self, value) -> Jet:
        """The constant ``value`` (an interval or float, broadcast over pieces) at this jet's order."""
        value = iv(value)
        lo = np.zeros_like(self.c.lo)
        hi = np.zeros_like(lo)
        lo[0], hi[0] = np.broadcast_to(value.lo, lo[0].shape), np.broadcast_to(value.hi, lo[0].shape)
        return Jet(Iv(lo, hi))

    def __getitem__(self, k) -> Iv:
        return self.c[k]

    def _lift(self, o) -> Jet:
        return o if isinstance(o, Jet) else self.const(o)

    def __add__(self, o):
        return Jet(self.c + self._lift(o).c)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.c)

    def __sub__(self, o):
        return self + -self._lift(o)

    def __rsub__(self, o):
        return self._lift(o) + -self

    def __mul__(self, o):
        if not isinstance(o, Jet):     # a constant scales every coefficient
            o = iv(o)
            shape = self.c.lo.shape[1:]
            return Jet(self.c * Iv(np.broadcast_to(o.lo, shape), np.broadcast_to(o.hi, shape)))
        n = self.n
        prod = Iv(self.c.lo[:, None], self.c.hi[:, None]) * Iv(o.c.lo[None], o.c.hi[None])
        out = [_isum(prod[(np.arange(k + 1), k - np.arange(k + 1))], 0) for k in range(n + 1)]
        return Jet(Iv(np.stack([x.lo for x in out]), np.stack([x.hi for x in out])))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * self._lift(o).recip()

    def __rtruediv__(self, o):
        return self._lift(o) * self.recip()

    def recip(self) -> Jet:
        """1 / f: q_0 = 1 / f_0, q_k = -sum_(j=1..k) f_j q_(k-j) / f_0."""
        inv0 = self[0].recip()
        q = [inv0]
        for k in range(1, self.n + 1):
            q.append(-_isum(self._head(k) * _rows(q[k - j] for j in range(1, k + 1)), 0) * inv0)
        return _stack(q)

    def _head(self, k: int) -> Iv:
        """Coefficients 1..k stacked."""
        return self.c[1:k + 1]

    def ipow(self, m: int) -> Jet:
        out, base = self.const(1.0), self
        while m:
            if m & 1:
                out = out * base
            m >>= 1
            if m:
                base = base * base
        return out

    def power(self, r: float) -> Jet:
        """f^r for f_0 > 0 (r = 0: exactly 1): p_k = sum_(j=1..k) (r j - (k - j)) f_j p_(k-j) / (k f_0)."""
        if r == 0:
            return self.const(1.0)
        p = [self[0].power(r)]
        inv0 = self[0].recip()
        for k in range(1, self.n + 1):
            j = np.arange(1, k + 1, dtype=float).reshape((-1,) + (1,) * self.c.lo[0].ndim)
            w = Iv(r) * Iv(j) - Iv(k - j)
            terms = self._head(k) * _rows(p[k - i] for i in range(1, k + 1)) * w
            p.append(_isum(terms, 0) * inv0 * Iv(float(k)).recip())
        return _stack(p)

    def sqrt(self) -> Jet:
        return self.power(0.5)

    def derivative(self) -> Jet:
        """f' at one order less."""
        k = np.arange(1, self.n + 1, dtype=float).reshape((-1,) + (1,) * self.c.lo[0].ndim)
        return Jet(self.c[1:] * Iv(k))

    def compose(self, value: Iv, slope) -> Jet:
        """g(f) with g(f_0) enclosed by ``value`` and g' given as a function of a jet (``slope(f)`` = g'(f)): from
        (g o f)' = g'(f) f', g_k = (g'(f) f')_(k-1) / k."""
        if self.n == 0:
            return _stack([value])
        rest = (slope(Jet(self.c[:-1])) * self.derivative()).c * _reciprocals(self.n, self.c.lo[0].ndim)
        return Jet(Iv(np.concatenate([value.lo[None], rest.lo]), np.concatenate([value.hi[None], rest.hi])))

    def solve(self, value: Iv, slope) -> Jet:
        """g(f) where g' = G(f, g) (``slope(f, g)`` its jet), g(f_0) enclosed by ``value``:
        g_k = (G(f, g) f')_(k-1) / k, order by order."""
        g, d = [value], self.derivative()
        for k in range(1, self.n + 1):
            g.append((slope(Jet(self.c[:k]), _stack(g)) * Jet(d.c[:k]))[k - 1] * Iv(float(k)).recip())
        return _stack(g)


def _rows(items) -> Iv:
    """Intervals stacked along a new first axis."""
    items = list(items)
    return Iv(np.stack([x.lo for x in items]), np.stack([x.hi for x in items]))


def _stack(items) -> Jet:
    return Jet(_rows(items))


@dataclass(frozen=True)
class Segment:
    """int_l^r f, ``f`` a function of the variable's `Jet` (vectorised over pieces); ``singular``: whether f fails to
    be analytic at the left and right ends (a kink, an algebraic edge), where the pieces are graded toward it;
    ``sliver``: bounded as a whole by its width times sup |f| (f an enclosure there, e.g. across an enclosed switch)."""
    f: object
    l: float
    r: float
    singular: tuple[bool, bool] = (False, False)
    sliver: bool = False


def _graded(seg: Segment, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(left ends, right ends, sliver flags) of the segment's initial pieces: geometric toward each singular end
    (GRADE^j of the distance to the far end or the midpoint), down to a sliver of width ``floor`` relative to the
    segment's scale (below which float64 no longer separates the pieces)."""
    l, r = seg.l, seg.r
    if seg.sliver:
        return np.array([l]), np.array([r]), np.array([True])
    left, right = seg.singular
    mid = (l + r) / 2 if left and right else (r if left else l)
    width = floor * max(abs(l), abs(r), r - l)
    pieces = []
    for end, other, on in ((l, mid, left), (r, mid, right)):
        if not on:
            continue
        cuts = [other]
        while abs(cuts[-1] - end) * GRADE > width:
            cuts.append(end + (cuts[-1] - end) * GRADE)
        pieces += [(min(a, b), max(a, b), False) for a, b in zip(cuts[:-1], cuts[1:])]
        pieces.append((min(end, cuts[-1]), max(end, cuts[-1]), True))
    if not (left or right):
        pieces.append((l, r, False))
    lo, hi, flag = (np.array(x) for x in zip(*pieces))
    return lo, hi, flag.astype(bool)


def _pieces(f, lo: np.ndarray, hi: np.ndarray, sliver: np.ndarray) -> tuple[Iv, np.ndarray]:
    """Per piece, an enclosure of the Taylor polynomial's integral and the remainder bound (a sliver: width times
    sup |f|, no polynomial)."""
    out_lo, out_hi, rem = np.zeros(lo.shape), np.zeros(lo.shape), np.zeros(lo.shape)
    if sliver.any():
        width = Iv(hi[sliver]) - Iv(lo[sliver])
        value = f(Jet.variable(Iv(lo[sliver], hi[sliver]), 0))[0] * width
        out_lo[sliver], out_hi[sliver] = value.lo, value.hi
    taylor = ~sliver
    if taylor.any():
        a, b = lo[taylor], hi[taylor]
        m = (a + b) / 2
        dl, dr = Iv(a) - Iv(m), Iv(b) - Iv(m)
        coef = f(Jet.variable(Iv(m), ORDER))
        top = f(Jet.variable(Iv(a, b), ORDER + 1))[ORDER + 1].mag()
        k = np.arange(ORDER + 1, dtype=float)[:, None]
        moments = (_ipow_rows(dr, ORDER + 1) - _ipow_rows(dl, ORDER + 1)) * Iv(k + 1).recip()
        value = _isum(coef.c * moments, 0)
        out_lo[taylor], out_hi[taylor] = value.lo, value.hi
        span = _ipow_rows(Iv(np.abs(dr.hi)), ORDER + 2)[ORDER + 1] + _ipow_rows(Iv(np.abs(dl.lo)), ORDER + 2)[ORDER + 1]
        rem[taylor] = _up(top * span.hi / (ORDER + 2), 2)
    return Iv(out_lo, out_hi), rem


def _ipow_rows(x: Iv, count: int) -> Iv:
    """x^1 .. x^count stacked (row j is x^(j+1))."""
    rows = [x]
    for _ in range(count - 1):
        rows.append(rows[-1] * x)
    return Iv(np.stack([r.lo for r in rows]), np.stack([r.hi for r in rows]))


def integrate(segments, rel: float = 1e-12, floor: float = 2.0 ** -40, rounds: int = 60) -> tuple[float, float]:
    """(sum of the segments' integrals, a bound on its error): Taylor models (module docstring), halving the pieces
    whose bound exceeds their share until the total is within ``rel`` of the value, a round no longer halves it (the
    pieces' rounding dominates) or ``rounds`` run out: the bound stays rigorous, only larger. Refused where a piece
    stays unbounded down to ``floor`` of its scale (a singular point no breakpoint grades)."""
    state = []
    for seg in segments:
        lo, hi, flag = _graded(seg, floor)
        value, rem = _pieces(seg.f, lo, hi, flag)
        state.append([lo, hi, flag, value.lo, value.hi, rem])
    previous = math.inf
    for _ in range(rounds):
        value = _isum(Iv(np.concatenate([x[3] for x in state]), np.concatenate([x[4] for x in state])), 0)
        mid = float((value.lo + value.hi) / 2)
        rem = _isum(Iv(np.concatenate([x[5] for x in state])), 0).hi
        total = float(_up(rem + np.maximum(_up(value.hi - mid), _up(mid - value.lo))))
        if math.isfinite(total) and (total <= rel * abs(mid) or total > previous / 2):
            break       # within rel, or halving no longer halves the bound (rounding-limited)
        previous = total
        share = rel * abs(mid) / (2 * sum(len(x[0]) for x in state)) if math.isfinite(total) else math.inf
        splits = [~item[2] & ~(item[5] + (item[4] - item[3]) / 2 <= share) for item in state]
        if not any(split.any() for split in splits):
            break       # every piece over its share is a sliver: halving cannot help
        for seg, item, split in zip(segments, state, splits):
            lo, hi, flag, vlo, vhi, rem = item
            if np.any(split & (hi - lo <= floor * np.maximum(np.abs(lo), np.abs(hi)))):
                raise KernelRefused("certified quadrature: an integrand stays unbounded on a piece narrower than "
                                    f"{floor:g} of its scale (a singular point no breakpoint grades)")
            cut = (lo[split] + hi[split]) / 2
            new_lo, new_hi = np.concatenate([lo[split], cut]), np.concatenate([cut, hi[split]])
            new_flag = np.zeros(new_lo.shape, dtype=bool)
            value, new_rem = _pieces(seg.f, new_lo, new_hi, new_flag)
            keep = ~split
            item[:] = (np.concatenate([lo[keep], new_lo]), np.concatenate([hi[keep], new_hi]),
                       np.concatenate([flag[keep], new_flag]), np.concatenate([vlo[keep], value.lo]),
                       np.concatenate([vhi[keep], value.hi]), np.concatenate([rem[keep], new_rem]))
    if not math.isfinite(total):
        raise KernelRefused("certified quadrature: an integrand is unbounded on a piece after every round")
    return mid, total
