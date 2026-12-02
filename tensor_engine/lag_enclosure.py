"""Certified enclosures of the lag lift (`calculus.LAG_LIFT`) and of where a lifted count meets a fixed one.

A filter h's history of t lags at q = 1 / R (R directions per lag) lifts the first step's count by
L_t(q) = sum_{k<t} v_k A(q v_k) / A(q), v_k = h_k^2 / sum_{j<t} h_j^2, A(u) = p(sqrt u)^2 / u for p the map of one
normalised singular value (L_1 = 1). Vectors run on numpy float intervals, each operation widened one ulp outward and
each sum correctly rounded then widened; scalars on `intervals` (Decimal); so every enclosure holds for the exact
reals, for the filter's float coefficients as given.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Callable, NamedTuple

import numpy as np

from .errors import DerivationError
from .intervals import INF, ONE, ZERO, I, divide, exp, exp_bounds, ln_bounds, power
from .linear_filter import Filter

_TAIL = 2.0 ** -30      # the stationary sum runs until the filter energy left is below this (its spread is ~its square)
_LAGS = 1 << 17         # the longest history `_history` encloses (Muon at momentum 0.9999 needs all of it)
_ROWS = 32              # partial histories enclosed one by one before the monotone-tail certificate
_ROWS_MAX = 1024        # past this many (t0^2 / 2 weights) every longer history is enclosed at once (`_enclose`)
_BINS = 8               # `_ranges` bins per octave of u, from u = 2 down to 2^-_OCTAVES
_OCTAVES = 64
_SPLIT = 64             # boxes per `_ranges` bin
_SETTLED = 2.0 ** -40   # past this q a meeting is bounded by A's range over (0, q] (`meetings`)
_BOX = 2.0 ** -7        # the log-q width below which a cell's own enclosure is read (`meetings`)
_WIDTH = 2.0 ** -40     # a meeting's log-ratio box is not refined below this relative width
_CELLS = 1 << 15        # the cells `meetings` bisects before it refuses


# --- float intervals: pairs (lo, hi) of numpy arrays ---

def _out(lo, hi):
    """One ulp outward; a NaN (0 * inf or inf - inf: an unbounded operand) stays NaN until `_finite`."""
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def _finite(x):
    """NaN ends read as unbounded."""
    return np.where(np.isnan(x[0]), -np.inf, x[0]), np.where(np.isnan(x[1]), np.inf, x[1])


def _add(x, y):
    return _out(x[0] + y[0], x[1] + y[1])


def _sub(x, y):
    return _out(x[0] - y[1], x[1] - y[0])


def _mul(x, y):
    a, b, c, d = x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]
    return _out(np.minimum(np.minimum(a, b), np.minimum(c, d)), np.maximum(np.maximum(a, b), np.maximum(c, d)))


def _div(x, y):
    """x / y; unbounded where y may vanish."""
    away = (y[0] > 0) | (y[1] < 0)
    out = _mul(x, _out(1 / y[1], 1 / y[0]))
    return np.where(away, out[0], -np.inf), np.where(away, out[1], np.inf)


def _square(x):
    lo2, hi2 = x[0] * x[0], x[1] * x[1]
    lo, hi = _out(np.where((x[0] <= 0) & (x[1] >= 0), 0.0, np.minimum(lo2, hi2)), np.maximum(lo2, hi2))
    return np.maximum(lo, 0.0), hi


def _meet(x, y):
    return np.maximum(x[0], y[0]), np.minimum(x[1], y[1])


def _running(y) -> np.ndarray:
    """sum y[:t] for t = 0 .. len(y), each correctly rounded (Shewchuk's exact partials, as `math.fsum`)."""
    partials, out = [], [0.0]
    for v in y.tolist():
        i = 0
        for p in partials:
            if abs(v) < abs(p):
                v, p = p, v
            high = v + p
            low = p - (high - v)
            if low:
                partials[i] = low
                i += 1
            v = high
        partials[i:] = [v]
        out.append(math.fsum(partials))
    return np.array(out)


def _prefix(x, ends):
    """sum x[:end] per end, each correctly rounded and widened one ulp."""
    return _out(*(_running(y)[ends] for y in x))


def _stack(xs):
    return np.array([x[0] for x in xs], dtype=float).ravel(), np.array([x[1] for x in xs], dtype=float).ravel()


def _point(x: Fraction | float):
    """The tightest float interval holding ``x``."""
    near = float(x)
    exact = Fraction(near)
    low = near if exact <= x else math.nextafter(near, -math.inf)
    return low, near if exact >= x else math.nextafter(near, math.inf)


def float_bound(value: Decimal, upper: bool) -> float:
    """The float nearest ``value`` on the side ``upper`` (above) or below."""
    near = float(value)
    if math.isfinite(near) and (Decimal(near) < value if upper else Decimal(near) > value):
        return math.nextafter(near, math.inf if upper else -math.inf)
    return near


# --- the spectral energy of an iterated odd polynomial ---

def _horner(coefficients, z):
    """f(z) = sum_j c_j z^j and f'(z)."""
    f, df = (np.full_like(z[0], coefficients[-1]),) * 2, (np.zeros_like(z[0]),) * 2
    for c in reversed(coefficients[:-1]):
        df = _add(_mul(df, z), f)
        f = _add(_mul(f, z), (np.full_like(z[0], c),) * 2)
    return f, df


def odd_polynomial_energy(coefficients: tuple[float, ...], steps: int, u):
    """(A, dA/du) at ``u`` for p the ``steps``-fold s -> s f(s^2), f(z) = sum_j c_j z^j: A(u) = (p(s) / s)^2 at s^2 = u
    is prod_i f(z_i)^2 over z_0 = u, z_(i+1) = z_i f(z_i)^2. f and z f^2 are also enclosed in mean-value form about the
    midpoint (natural extension alone overestimates by the dependency on z)."""
    ones = np.ones_like(u[0])
    z, dz, a, da = u, (ones, ones), (ones, ones), (0 * ones, 0 * ones)
    for _ in range(steps):
        mid = (z[0] + z[1]) / 2
        offset = _sub(z, (mid, mid))
        f_mid = _horner(coefficients, (mid, mid))[0]
        f, df = _horner(coefficients, z)
        f = _meet(f, _add(f_mid, _mul(df, offset)))
        f2 = _square(f)
        twice = _mul((2 * ones, 2 * ones), _mul(f, df))         # d(f^2)/dz
        slope = _add(f2, _mul(z, twice))                        # d(z f^2)/dz
        z_next = _meet(_mul(z, f2), _add(_mul((mid, mid), _square(f_mid)), _mul(slope, offset)))
        da, a, dz, z = (_add(_mul(da, f2), _mul(_mul(a, twice), dz)), _mul(a, f2), _mul(slope, dz),
                        (np.maximum(z_next[0], 0.0), z_next[1]))
    return _finite(a), _finite(da)


@functools.lru_cache(maxsize=8)
@np.errstate(all="ignore")
def _ranges(energy: Callable):
    """Bin tops t_j = 2^(1 - j / _BINS) and, per j, ranges over (0, t_j] of eta = u A'(u) / A(u) (inf, sup), A' (sup), A
    (inf, sup) and u A' (inf, sup), from `_SPLIT` boxes per bin."""
    edges = 2.0 ** (1 - np.arange(_BINS * (_OCTAVES + 1) * _SPLIT + 1) / (_BINS * _SPLIT))
    u = (np.append(edges[1:], 0.0), np.append(edges[:-1], edges[-1]))         # contiguous boxes, then [0, last]
    a, da = energy(u)
    ua = _mul(u, da)
    eta = _div(ua, a)

    def below(x, pick):            # per bin, then over it and every bin below
        per_bin = np.append(pick.reduce(x[:-1].reshape(-1, _SPLIT), axis=1), x[-1])
        return pick.accumulate(per_bin[::-1])[::-1][:-1]
    return edges[::_SPLIT][:-1], tuple(below(x, pick) for x, pick in (
        (eta[0], np.minimum), (eta[1], np.maximum), (da[1], np.maximum), (a[0], np.minimum), (a[1], np.maximum),
        (ua[0], np.minimum), (ua[1], np.maximum)))


def _range(energy: Callable, q: float) -> tuple[float, ...]:
    """`_ranges` over (0, q] (q <= 2)."""
    tops, ranges = _ranges(energy)
    if not q <= tops[0]:
        raise ValueError(f"q = {q} is past the energy table's top {tops[0]}")
    j = int(np.searchsorted(-tops, -q, side="right")) - 1       # the last bin whose top is at least q
    return tuple(float(x[j]) for x in ranges)


# --- the lag lift ---

@functools.lru_cache(maxsize=64)
def _history(filt: Filter):
    """Float intervals of w_k = h_k^2 / sum h^2 (k < T), W_t = sum_{k<t} w_k and eps_t = 1 - W_t (t <= T), T the
    first power of two from the taps on with eps_T <= `_TAIL` (refused past `_LAGS`); and whether every |h_k| is at
    most the one before (the head checked, the tails past it nonnegative geometric)."""
    if filt.taps[0] == 0:
        raise ValueError(f"filter {filt}: the lag lift needs a nonzero first step")
    c, r = ([_point(x[i]) for x in filt.tails] for i in (0, 1))
    pairs = [(_mul(ci, cj), _sub((1.0, 1.0), _mul(ri, rj))) for ci, ri in zip(c, r) for cj, rj in zip(c, r)]
    powers, h, rest = [[(1.0, 1.0)] * len(r)], [], []       # r_i^k; h_k; from the taps on sum_{j>=k} h_j^2

    def tail(k):            # sum_i c_i r_i^k
        return functools.reduce(_add, (_mul(ci, p) for ci, p in zip(c, powers[k])), (0.0, 0.0))

    while True:
        k = len(h)
        h.append(_add(_point(filt.taps[k] if k < len(filt.taps) else 0.0), tail(k) if k else (0.0, 0.0)))
        powers.append([_mul(p, ri) for p, ri in zip(powers[k], r)])
        k += 1
        if k >= len(filt.taps):     # sum_ij c_i c_j (r_i r_j)^k / (1 - r_i r_j)
            products = [_mul(pi, pj) for pi in powers[k] for pj in powers[k]]
            rest.append(functools.reduce(_add, (_div(_mul(cc, p), gap) for (cc, gap), p in zip(pairs, products)),
                                         (0.0, 0.0)))
            if k & (k - 1) == 0 and _div(rest[-1], _add(_prefix(_square(_stack(h)), k), rest[-1]))[1] <= _TAIL:
                break
            if k >= _LAGS:
                raise DerivationError(f"filter {filt}: its energy past {_LAGS} lags is above {_TAIL} (no lag lift)")
    squares = _square(_stack(h))
    total = _add(_prefix(squares, k), rest[-1])
    prefix = _prefix(squares, np.arange(k + 1))
    within = len(filt.taps)             # eps_t up to the taps by subtraction, from them on in closed form
    suffix = _sub(total, prefix)
    suffix = (np.concatenate((np.maximum(suffix[0][:within], 0.0), _stack(rest)[0])),
              np.concatenate((suffix[1][:within], _stack(rest)[1])))
    decreasing = (bool(np.all(np.append(squares[1][1:], _square(tail(k))[1]) <= squares[0]))
                  and all(x >= 0 for pair in filt.tails for x in pair))
    return _div(squares, total), _div((np.maximum(prefix[0], 0.0), prefix[1]), total), _div(suffix, total), decreasing


class Lift(NamedTuple):
    """Float enclosures (lo, hi) over a q box: the ends min(1, inf_t L_t) and sup_t L_t of the partial lifts, bounds on
    d log / d log q of each end, and the stationary L."""
    low: tuple[float, float]
    high: tuple[float, float]
    low_slope: tuple[float, float]
    high_slope: tuple[float, float]
    stationary: tuple[float, float]


@dataclass(frozen=True)
class LagLift:
    """The lag lift of the spectral ``energy`` (u -> (A, dA/du) on float intervals) over ``filt``'s lags (its float
    coefficients as given: `linear_filter` rounds them once from the declared momentum);
    ``single_direction``: derived at one direction per lag (R = 1) only."""
    filt: Filter
    energy: Callable | None
    single_direction: bool = False

    @property
    def constant(self) -> bool:
        """One lag: L = 1 exactly."""
        return len(self.filt.taps) == 1 and not self.filt.tails

    def enclose(self, q_lo: float, q_hi: float) -> Lift:
        """The lift over q in [q_lo, q_hi] (0 <= q_lo <= q_hi <= 2)."""
        return Lift((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0)) if self.constant else _enclose(
            self, q_lo, q_hi)

    def lipschitz(self, q: float) -> float:
        """A bound on |d log L_t / d log q| at every t over (0, q] (q <= 2): it is E[eta(q v)] - eta(q), eta =
        d log A / d log u, so within the range of eta there."""
        if self.constant:
            return 0.0
        lo, hi = _range(self.energy, q)[:2]
        return float(_sub((hi, hi), (lo, lo))[1])

    def settled(self, q: float) -> tuple[float, float]:
        """Bounds on every L_t over (0, q]: L_t is a mean of A over (0, q] divided by A(q)."""
        if self.constant:
            return 1.0, 1.0
        lo, hi = _range(self.energy, q)[3:5]
        return float(_div((lo, lo), (hi, hi))[0]), float(_div((hi, hi), (lo, lo))[1])


def _slot_sums(index, x) -> np.ndarray:
    """sum x per slot of ``index``, each correctly rounded (`math.fsum`)."""
    order = np.argsort(index, kind="stable")
    cuts = np.searchsorted(index[order], np.arange(1, index.max() + 1))
    return np.array([math.fsum(part) for part in np.split(x[order], cuts)])


def _sums(lift: LagLift, q, pieces):
    """Per piece (slot index per weight, weight intervals v): sum v A(q v) and sum v (q v) A'(q v) into each slot, from
    one energy call."""
    v = tuple(np.concatenate([np.ravel(piece[1][i]) for piece in pieces]) for i in (0, 1))
    u = _mul(q, v)
    a, da = lift.energy(u)
    terms, out, start = (_mul(v, a), _mul(v, _mul(u, da))), [], 0
    for index, _ in pieces:
        part = slice(start, start + len(index))
        out.append(tuple(_out(*(_slot_sums(index, x[part]) for x in term)) for term in terms))
        start += len(index)
    return out


def _spread(lift: LagLift, q_hi: float, weight: tuple[float, float]):
    """`_sums` over lags of total weight within ``weight``, each at most its upper end, at q <= ``q_hi``."""
    _, _, _, a_lo, a_hi, ua_lo, ua_hi = _range(lift.energy, float(_mul((q_hi, q_hi), (weight[1], weight[1]))[1]))
    return _mul(weight, (a_lo, a_hi)), _mul(weight, (ua_lo, ua_hi))


def _weights(w, W, t0: int, single: bool = False):
    """Weight arrays for `_sums`: partial histories t = 2 .. t0 (v_k = w_k / W_t, k < t) and, for every t >= t0,
    v_k in [w_k, w_k / W_t0] (k < t0); ``single`` puts the one-lag and stationary histories first."""
    t, k = np.tril_indices(t0)
    t, k = t[t > 0], k[t > 0]           # row t - 1 is the history of t + 1 lags
    v = _div((w[0][k], w[1][k]), (W[0][t + 1], W[1][t + 1]))
    coarse = np.zeros(t0, dtype=int), (w[0][:t0], np.minimum(_div((w[1][:t0],) * 2, (W[0][t0],) * 2)[1], 1.0))
    whole = [(np.zeros(1, dtype=int), (np.ones(1), np.ones(1))), (np.zeros(len(w[0]), dtype=int), w)]
    return (whole if single else []) + [(t - 1, v), coarse]


def _floats(x):
    return float(np.min(x[0])), float(np.max(x[1]))


@functools.lru_cache(maxsize=1 << 15)
@np.errstate(all="ignore")
def _enclose(lift: LagLift, q_lo: float, q_hi: float) -> Lift:
    """`LagLift.enclose`: partial histories one by one up to t0, then the monotone-tail certificate (t0 doubling until
    it holds) or, failing it at the last t0 (at most `_ROWS_MAX`), every longer history at once."""
    w, W, eps, decreasing = _history(lift.filt)
    total = len(w[0])
    q = (np.array([q_lo]), np.array([q_hi]))
    rows = _ROWS
    t0 = min(rows, total)
    (a_q, ua_q), head, partial_sums, coarse_sums = _sums(lift, q, _weights(w, W, t0, single=True))
    eta = _div(ua_q, a_q)          # d log A / d log q at q

    def lifted(n, d):           # (L, d log L / d log q) from the sums
        return _div(n, a_q), _sub(_div(d, n), eta)

    rest = _spread(lift, q_hi, (float(eps[0][total]), float(eps[1][total])))
    stationary = lifted(_add(head[0], rest[0]), _add(head[1], rest[1]))
    if decreasing and _range(lift.energy, q_hi)[2] <= 0:
        # A nonincreasing on (0, q] and |h_k| nonincreasing: each new lag's weight is at most every earlier one's, at an
        # A at least their mean, so L_t is nondecreasing from L_1 = 1 to the stationary L
        value, slope = _floats(stationary[0]), _floats(stationary[1])
        return Lift((1.0, 1.0), value, (0.0, 0.0), slope, value)
    while True:
        partial = lifted(*partial_sums)
        mass = float(_div((eps[1][t0], eps[1][t0]), (W[0][t0], W[0][t0]))[1])     # >= w_t / W_t for t >= t0
        cap = min(mass, 1.0)            # a lag's weight in a history, and the weight past t0, are at most 1
        head, rest = coarse_sums, _spread(lift, q_hi, (0.0, cap))
        n, d = _add(head[0], rest[0]), _add(head[1], rest[1])
        # N_(t+1) - N_t = (w_t / W_(t+1)) [A(q w_t / W_(t+1)) - kappa S], kappa = W_(t+1) log(W_(t+1) / W_t) / w_t in
        # [1, 1 + w_t / W_t], S a value of sum v (A + u A')(q v) over the history so far: one sign makes L_t monotone
        newest = _range(lift.energy, float(_mul((q_hi, q_hi), (cap, cap))[1]))[3:5]
        step = _sub(newest, _mul((1.0, _add((1.0, 1.0), (mass, mass))[1]), _add(n, d)))
        step = step[0].item(), step[1].item()
        if mass == 0 or step[0] > 0 or step[1] < 0 or t0 == total or rows >= _ROWS_MAX:
            break
        rows *= 2
        t0 = min(rows, total)
        partial_sums, coarse_sums = _sums(lift, q, _weights(w, W, t0))
    one = ((np.ones(1), np.ones(1)), (np.zeros(1), np.zeros(1)))
    low, high = [one, partial], [one, partial]
    if mass == 0:               # a finite filter: every longer history is the stationary one
        low.append(stationary)
        high.append(stationary)
    elif step[0] > 0:           # increasing from t0 on: L_t0 the inf, the stationary L the sup
        high.append(stationary)
    elif step[1] < 0:
        low.append(stationary)
    else:
        low.append(lifted(n, d))
        high.append(lifted(n, d))

    def envelope(rows, pick):     # the extremum's enclosure, and the slopes of the rows that may attain it
        lo, hi, s_lo, s_hi = (np.concatenate([np.ravel(row[i][j]) for row in rows]) for i in (0, 1) for j in (0, 1))
        bound = pick(lo), pick(hi)
        reach = hi >= bound[0] if pick is np.max else lo <= bound[1]
        return (float(bound[0]), float(bound[1])), (float(s_lo[reach].min()), float(s_hi[reach].max()))

    (low, low_slope), (high, high_slope) = envelope(low, np.min), envelope(high, np.max)
    return Lift(low, high, low_slope, high_slope, _floats(stationary[0]))


# --- where a lifted count meets a fixed one ---

def _log(x: float) -> I:
    """ln over a float enclosure's end, -inf at or below zero."""
    return ln_bounds(Decimal(x)) if x > 0 else I(-INF, -INF)


def _ln(x: Fraction) -> I:
    """ln of a positive rational (a count may be an exact mean, e.g. a routed member's k / N of its uses)."""
    x = Fraction(x)
    return ln_bounds(Decimal(x.numerator)) - ln_bounds(Decimal(x.denominator))


def _log_range(value: tuple[float, float]) -> I:
    return I(_log(value[0]).lo, _log(value[1]).hi)


def meetings(lift: LagLift, high: bool, base: Fraction, exponent: Fraction, other_base: Fraction,
             other_exponent: Fraction, end: I | None) -> list[I]:
    """Ratio boxes covering every ratio in [1, ``end``] (None: unbounded) where R L = base ratio^exponent L, L the
    ``high`` (else low) end of ``lift`` at that R, may meet other_base ratio^other_exponent (a different exponent: a
    term of R's own exponent never changes the min's). Over log ratios s the gap
    h = log(R L / other) is bisected: a cell is dropped where h at its midpoint exceeds its Lipschitz bound times the
    half width, or, once narrow, where its own enclosure excludes zero; where h' excludes zero it is narrowed by
    interval Newton; a narrow cell over which L is one value is decided in closed form (`linear`); a cell still holding
    zero at relative width `_WIDTH` is kept. Refused past `_CELLS` cells."""
    sigma = exponent - other_exponent
    log_base = _ln(base)
    c = log_base - _ln(other_base)
    limit = end.hi if end is not None else INF

    def clipped(box):
        return [I(max(ONE, box.lo), min(limit, box.hi))] if box.hi >= ONE and box.lo <= limit else []

    def ends(e):
        return (e.high, e.high_slope) if high else (e.low, e.low_slope)

    if lift.constant or exponent == 0:          # L fixed along the axis: one closed-form meeting
        q = _point(Fraction(1, base))
        value = ends(lift.enclose(*q))[0]
        lifted = I.of(base) * I(Decimal(value[0]), Decimal(value[1]))
        return clipped(power(divide(I.of(other_base), lifted), 1 / sigma))

    def q_of(s: I) -> tuple[float, float]:
        q = exp(-(log_base + I.of(exponent) * s))
        return float_bound(q.lo, False), float_bound(q.hi, True)

    def at(sa: float, sb: float) -> tuple[I, I]:            # h and dh/ds over log ratios [sa, sb]
        s = I(Decimal(sa), Decimal(sb))
        value, slope = ends(lift.enclose(*q_of(s)))
        return (c + _log_range(value) + I.of(sigma) * s,
                I.of(sigma) - I.of(exponent) * I(Decimal(slope[0]), Decimal(slope[1])))

    def linear(a: float, b: float) -> list[I] | None:
        """Where L is one value v over log ratios [a, b], h is linear there: its meeting in closed form; None where L
        varies."""
        value = ends(lift.enclose(*q_of(I(Decimal(a), Decimal(b)))))[0]
        if value[0] != value[1]:
            return None
        box = I(exp_bounds(Decimal(a)).lo, exp_bounds(Decimal(b)).hi)
        root = power(divide(I.of(other_base), I.of(Fraction(base) * Fraction(value[0]))), 1 / sigma)
        return [I(max(root.lo, box.lo), min(root.hi, box.hi))] if root.lo <= box.hi and box.lo <= root.hi else []

    def kept(a: float, b: float) -> list[I]:      # a meeting's ratio box over log ratios [a, b]
        closed = linear(a, b)
        return [I(exp_bounds(Decimal(a)).lo, exp_bounds(Decimal(b)).hi)] if closed is None else closed

    found = []
    if end is not None:
        top = float_bound(ln_bounds(end.hi).hi, True)
    else:   # past q = _SETTLED, every L_t is within `LagLift.settled`
        start = max(ZERO, divide(ln_bounds(Decimal(1 / _SETTLED)) - log_base, I.of(exponent)).hi)
        top = float_bound(start, True)
        gap = c + _log_range(lift.settled(q_of(I(start, start))[1]))
        roots = divide(-gap, I.of(sigma))       # past ``start`` h lies within gap + sigma s
        top = max(top, float_bound(roots.hi, True)) if roots.hi >= start else top
    if not math.isfinite(top):
        raise DerivationError(f"lifted meeting of {base} x^{exponent} L: the lift's range is unbounded (no last "
                              "meeting)")
    cells, visited = [(0.0, top)], 0
    while cells:
        a, b = cells.pop()
        visited += 1
        if visited > _CELLS:
            raise DerivationError(f"lifted meeting of {base} x^{exponent} L with {other_base} x^{other_exponent}: "
                                  f"undecided after {_CELLS} cells (a near-tie over a long stretch)")
        m = (a + b) / 2
        h_m = at(m, m)[0]
        near = Decimal(a if exponent > 0 else b)        # the cell's largest q
        reach = max(Fraction(m) - Fraction(a), Fraction(b) - Fraction(m))     # exact: m is only near the middle
        lipschitz = lift.lipschitz(q_of(I(near, near))[1])
        if not math.isfinite(lipschitz):
            raise DerivationError(f"lifted meeting of {base} x^{exponent} L: d log L / d log q is unbounded (the "
                                  "spectral energy may vanish)")
        radius = reach * (abs(sigma) + abs(exponent) * Fraction(lipschitz))
        if h_m.lo > radius or h_m.hi < -radius:
            continue
        if (b - a) * abs(exponent) <= _BOX:
            closed = linear(a, b)
            if closed is not None:
                found += closed
                continue
            h, dh = at(a, b)
            if h.lo > 0 or h.hi < 0:
                continue
            if dh.lo > 0 or dh.hi < 0:      # one root at most: interval Newton from the midpoint
                newton = I(Decimal(m), Decimal(m)) - divide(h_m, dh)
                lo, hi = max(a, float_bound(newton.lo, False)), min(b, float_bound(newton.hi, True))
                if lo > hi:
                    continue
                if hi - lo <= (b - a) / 2:
                    if hi - lo <= _WIDTH * max(1.0, abs(hi)):
                        found += kept(lo, hi)
                    else:
                        cells.append((lo, hi))
                    continue
        if b - a <= _WIDTH * max(1.0, abs(b)) or m in (a, b):
            found += kept(a, b)
        else:
            cells += [(m, b), (a, m)]
    boxes = []
    for box in sorted(found):
        if boxes and boxes[-1].hi >= box.lo:
            boxes[-1] = I(boxes[-1].lo, max(boxes[-1].hi, box.hi))
        else:
            boxes.append(box)
    return [b for box in boxes for b in clipped(box)]
