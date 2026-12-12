"""Enclosures of the lag lift (`calculus.LAG_LIFT`) and of where a lifted count meets a fixed one.

A filter h's history of t lags at q = 1 / R (R directions per lag) lifts the first step's count by
L_t(q) = sum_{k<t} v_k A(q v_k) / A(q), v_k = h_k^2 / sum_{j<t} h_j^2, A(u) = p(sqrt u)^2 / u for p the map of one
normalised singular value (L_1 = 1). For a constant or geometric filter L_t has a closed form in 1 / (1 - eps_t), the
tail weight eps_t; `_pieces` splits t >= 1 into monotone ranges, so sup_t and inf_t are read at range ends or at t =
infinity. At small q the core instead bounds both ends over every history at once (`Lag.check_sound`).
Vectors run on numpy float intervals (one ulp outward per operation, each sum correctly rounded then
widened), scalars on `intervals` (Decimal). The enclosures hold in real arithmetic for the filter's and p's float64
coefficients as given, not at the executed precision.
"""
from __future__ import annotations

import functools
import itertools
import math
import sys
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Callable, NamedTuple

import numpy as np

from . import certified, core
from .errors import DerivationError
from .intervals import INF, ONE, ZERO, I, divide, exp, exp_bounds, ln_bounds
from .linear_filter import Filter

_TAIL = 2.0 ** -40      # a sum runs over the lags until the weight left is at most this (then A's range)
_LAGS = 1 << 21         # the most lags a sum encloses (refused past it: momentum above about 0.99999)
_CHUNK = 1 << 14        # lags per energy call
_NODES = 1 << 12        # the step ranges `_pieces` splits before it refuses
_BINS = 8               # energy bins per octave, starting at u = 2
_ENERGY_OCTAVES = 65     # below the last octave, enclose down to zero in one box
_SPLIT = 64             # boxes per `_ranges` bin
_SETTLED = 2.0 ** -40   # use the secant certificate on boxes up to here (also the ray tail in `meetings`)
_BOX = 2.0 ** -7        # the log-q width below which a cell's own enclosure is read (`meetings`)
_WIDTH = 2.0 ** -40     # a meeting's log-ratio box is not refined below this relative width
_CELLS = 1 << 15        # the cells `meetings` bisects before it refuses


# --- float intervals: pairs (lo, hi) of numpy arrays ---

def _out(lo, hi):
    """One ulp outward; undefined endpoint arithmetic stays NaN for the caller to handle."""
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def _finite(x):
    """NaN ends read as unbounded."""
    return np.where(np.isnan(x[0]), -np.inf, x[0]), np.where(np.isnan(x[1]), np.inf, x[1])


def _add(x, y):
    return _out(x[0] + y[0], x[1] + y[1])


def _sub(x, y):
    return _out(x[0] - y[1], x[1] - y[0])


def _mul(x, y):
    def bounds(a, b, c, d):
        return np.minimum(np.minimum(a, b), np.minimum(c, d)), np.maximum(np.maximum(a, b), np.maximum(c, d))

    a, b, c, d = x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]
    lo, hi = bounds(a, b, c, d)
    if np.any(np.isnan(lo)):
        def product(v, w, p):
            # Infinity is a bound, not a value: the zero factor contributes zero to the hull.
            return np.where(((v == 0) & np.isinf(w)) | ((w == 0) & np.isinf(v)), 0.0, p)
        lo, hi = bounds(product(x[0], y[0], a), product(x[0], y[1], b),
                        product(x[1], y[0], c), product(x[1], y[1], d))
    return _out(lo, hi)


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


def _point(x: Fraction | float):
    """The tightest float interval holding ``x``."""
    near = float(x)
    exact = Fraction(near)
    low = near if exact <= x else math.nextafter(near, -math.inf)
    return low, near if exact >= x else math.nextafter(near, math.inf)


def float_bound(value: Decimal, upper: bool) -> float:
    """The float nearest ``value`` on the side ``upper`` (above) or below; past the largest finite float on the other
    side, that float."""
    near = float(value)
    if not math.isfinite(near):
        return near if value.is_infinite() or (near > 0) == upper else math.copysign(sys.float_info.max, near)
    if Decimal(near) < value if upper else Decimal(near) > value:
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


@dataclass(frozen=True)
class OddEnergy:
    """One polynomial descriptor for the float search and the core's secant certificate."""
    coefficients: tuple[float, ...]
    steps: int

    def __call__(self, u):
        """(A, dA/du) for iterated s -> s f(s²), f(z) = sum_j c_j z^j. A(u) is prod_i f(z_i)² over
        z_0 = u, z_(i+1) = z_i f(z_i)². Also enclose f and z f² in mean-value form about the midpoint."""
        coefficients, steps = self.coefficients, self.steps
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
    (inf, sup), u A' (inf, sup), and A' (inf), from `_SPLIT` boxes per bin."""
    edges = 2.0 ** (1 - np.arange(_BINS * _ENERGY_OCTAVES * _SPLIT + 1) / (_BINS * _SPLIT))
    u = (np.append(edges[1:], 0.0), np.append(edges[:-1], edges[-1]))         # contiguous boxes, then [0, last]
    a, da = energy(u)
    ua = _mul(u, da)
    eta = _div(ua, a)

    def below(x, pick):            # per bin, then over it and every bin below
        per_bin = np.append(pick.reduce(x[:-1].reshape(-1, _SPLIT), axis=1), x[-1])
        return pick.accumulate(per_bin[::-1])[::-1][:-1]
    return edges[::_SPLIT][:-1], tuple(below(x, pick) for x, pick in (
        (eta[0], np.minimum), (eta[1], np.maximum), (da[1], np.maximum), (a[0], np.minimum), (a[1], np.maximum),
        (ua[0], np.minimum), (ua[1], np.maximum), (da[0], np.minimum)))


def _range(energy: Callable, q: float) -> tuple[float, ...]:
    """`_ranges` over (0, q] (q <= 2)."""
    tops, ranges = _ranges(energy)
    if not q <= tops[0]:
        raise ValueError(f"q = {q} is past the energy table's top {tops[0]}")
    j = int(np.searchsorted(-tops, -q, side="right")) - 1       # the last bin whose top is at least q
    return tuple(float(x[j]) for x in ranges)


# --- the lag lift of a geometric filter ---

class _Lags(NamedTuple):
    """h_0 = a, h_k = c r^k (k >= 1): weights w_0 = a^2 / sum h^2, w_k = w_1 rho^(k-1) (rho = r^2), the energy past
    step one e1 = 1 - w_0; float intervals of rho, w_0, w_1 (w_1 = e1 (1 - rho)), e1, w_k (k < K) and eps_t = e1
    rho^(t-1) = sum_(k>=t) w_k (t = 1 .. K; eps_0 = 1), K the first t with eps_t <= `_TAIL`."""
    rho: tuple[float, float]
    w0: tuple[float, float]
    w1: tuple[float, float]
    w: tuple[np.ndarray, np.ndarray]
    eps: tuple[np.ndarray, np.ndarray]
    power: tuple[float, float]        # sum of squared lag weights
    tail_power: tuple[float, float]   # sum of squared unit-mass geometric weights


def _powers(x, n: int):
    """x^0 .. x^(n-1) for a float interval x in [0, 1], by doubling (one ulp outward per level)."""
    lo, hi = np.ones(1), np.ones(1)
    while len(lo) < n:
        more = _mul((lo, hi), _mul(x, (lo[-1], hi[-1])))
        lo, hi = np.concatenate((lo, np.maximum(more[0], 0.0))), np.concatenate((hi, more[1]))
    return lo[:n], hi[:n]


def _geometric(filt: Filter) -> tuple[float, float, float]:
    if len(filt.taps) != 1 or len(filt.tails) != 1 or filt.taps[0] == 0:
        raise DerivationError(f"filter {filt}: the lag lift is derived for a nonzero first step and one geometric "
                              "tail (EMA, heavy ball or Nesterov momentum) only")
    (a,), ((c, r),) = filt.taps, filt.tails
    return a, c, r


@functools.lru_cache(maxsize=64)
def _lags(filt: Filter) -> _Lags:
    """The weights of a geometric filter, from its float coefficients as exact rationals; refused for any other filter
    and past `_LAGS` lags."""
    a, c, r = _geometric(filt)
    rho = Fraction(r) ** 2
    tail = Fraction(c) ** 2 * rho / (1 - rho)           # sum_(k>=1) h_k^2
    w0, e1 = Fraction(a) ** 2 / (Fraction(a) ** 2 + tail), tail / (Fraction(a) ** 2 + tail)
    lags = 1 if e1 <= _TAIL else 2 + math.ceil(math.log(_TAIL / float(e1)) / math.log(float(rho)))
    if lags > _LAGS:
        raise DerivationError(f"filter {filt} (momentum {r}): its weight past {_LAGS} lags is above {_TAIL}; the "
                              "lag lift is refused (bounded work)")
    rho_i, e1_i = _point(rho), _point(e1)
    w1 = _mul(e1_i, _sub((1.0, 1.0), rho_i))
    powers = _powers(rho_i, lags)
    rest, eps = _mul(w1, powers), _mul(e1_i, powers)
    tail_power = (1 - rho) / (1 + rho)
    return _Lags(rho_i, _point(w0), w1, (np.append(_point(w0)[0], rest[0][:-1]), np.append(_point(w0)[1],
                 rest[1][:-1])), (np.append(1.0, eps[0]), np.append(1.0, eps[1])),
                 _point(w0 ** 2 + e1 ** 2 * tail_power), _point(tail_power))


def _energy(lift: LagLift, u):
    """(A, dA/du) at the boxes ``u``, `_CHUNK` per call."""
    parts = [lift.energy((u[0][i:i + _CHUNK], u[1][i:i + _CHUNK])) for i in range(0, len(u[0]), _CHUNK)]
    return tuple(tuple(np.concatenate([part[j][i] for part in parts]) for i in (0, 1)) for j in (0, 1))


def _no_nan(box: tuple[float, float]) -> tuple[float, float]:
    if any(map(math.isnan, box)):
        raise DerivationError("the lag lift interval has a NaN endpoint")
    return box


def _total(x) -> tuple[float, float]:
    """Sum each end (`math.fsum`) and widen by one ulp."""
    try:
        ends = math.nextafter(math.fsum(x[0].tolist()), -math.inf), math.nextafter(math.fsum(x[1].tolist()), math.inf)
    except (OverflowError, ValueError) as error:
        raise DerivationError("the lag lift interval sum overflowed") from error
    return _no_nan(ends)


def _box(x):
    return np.array([x[0]], dtype=float), np.array([x[1]], dtype=float)


def _sums(lift: LagLift, q, lam, t: int | None, share=(1.0, 1.0)):
    """N = sum_(k<t) v_k A(q v_k) and D = sum_(k<t) v_k (u A')(q v_k), v_k = lam w_k (t at most K; None: every lag,
    ``share`` of the weight from K on within A's range below its largest u)."""
    lags = _lags(lift.filt)
    count = len(lags.w[0]) if t is None else t
    v = _mul(lam, (lags.w[0][:count], lags.w[1][:count]))
    u = _mul(q, v)
    a, da = _energy(lift, u)
    n, d = _total(_mul(v, a)), _total(_mul(v, _mul(u, da)))
    if t is not None:
        return n, d
    left = lags.eps[0][count], lags.eps[1][count]
    top = float(_mul(_mul(q, lam), _mul(left, _sub((1.0, 1.0), lags.rho)))[1])     # q lam w_K
    _, _, _, a_lo, a_hi, ua_lo, ua_hi, _ = _range(lift.energy, top)
    mass = _mul(lam, _mul(left, share))
    return _no_nan(_add(n, _mul(mass, (a_lo, a_hi)))), _no_nan(_add(d, _mul(mass, (ua_lo, ua_hi))))


class _Means(NamedTuple):
    """Bins of y (ascending, from below 2^-24 up to 2) with ranges of B = (u A)' and of Q(y) = (1 - rho) sum_j
    rho^j B(y rho^j) over each, and B's range over (0, the lowest bin] below them."""
    lo: np.ndarray
    hi: np.ndarray
    b: tuple[np.ndarray, np.ndarray]
    mean: tuple[np.ndarray, np.ndarray]
    floor: tuple[float, float]


def _b_range(lift: LagLift, y: float) -> tuple[float, float]:
    """B's range over (0, y]."""
    _, _, _, a_lo, a_hi, ua_lo, ua_hi, _ = _range(lift.energy, y)
    return _add((a_lo, a_hi), (ua_lo, ua_hi))


@functools.lru_cache(maxsize=8)
@np.errstate(all="ignore")
def _means(lift: LagLift) -> _Means:
    """`_Means` in O(lags) energy calls: bins aligned to rho^n (s bins per n lags, log bin width about log(2)/4096) give
    Q(bin) within (1 - rho) sum_(j<n) rho^j B(bin rho^j) + rho^n Q(bin rho^n), bin rho^n the bin s places lower."""
    lags = _lags(lift.filt)
    step = -math.log(lags.rho[1])
    width = math.log(2) / 4096
    n, s = (max(1, int(width / step)), 1) if step <= width else (1, math.ceil(step / width))
    powers = _powers(lags.rho, n + 1)
    shift, weights = (powers[0][n], powers[1][n]), _mul(_sub((1.0, 1.0), lags.rho), (powers[0][:n], powers[1][:n]))
    top = [2.0 * lags.rho[1] ** (n * i / s) for i in range(s)] + [float(_mul((2.0, 2.0), shift)[0])]
    levels = [(np.array(top[1:]), np.array(top[:-1]))]
    while levels[-1][1][-1] > 2.0 ** -24:
        levels.append(_mul(levels[-1], shift))
    lo, hi = np.concatenate([x[0] for x in levels]), np.concatenate([x[1] for x in levels])
    u = _mul((lo[:, None], hi[:, None]), (powers[0][None, :n], powers[1][None, :n]))
    u = u[0].ravel(), u[1].ravel()
    a, da = _energy(lift, u)
    b = _add(a, _mul(u, da))
    bins = b[0].reshape(-1, n)[:, 0], b[1].reshape(-1, n)[:, 0]
    b = _mul(b, (np.tile(weights[0], len(lo)), np.tile(weights[1], len(lo))))
    rows = zip(b[0].reshape(-1, n), b[1].reshape(-1, n), strict=True)
    lo_sum, hi_sum = zip(*map(_total, rows), strict=True)
    sums = np.asarray(lo_sum), np.asarray(hi_sum)
    mean = np.empty(len(lo)), np.empty(len(lo))
    below = _b_range(lift, float(hi[-s]))
    mean[0][-s:], mean[1][-s:] = below
    for i in range(len(lo) - 2 * s, -1, -s):
        part = slice(i, i + s)
        nxt = _mul(shift, (mean[0][i + s:i + 2 * s], mean[1][i + s:i + 2 * s]))
        mean[0][part], mean[1][part] = _add((sums[0][part], sums[1][part]), nxt)
    flip = slice(None, None, -1)        # outward rounding is monotone, so the bins stay sorted
    return _Means(lo[flip], hi[flip], (bins[0][flip], bins[1][flip]), (mean[0][flip], mean[1][flip]),
                  _b_range(lift, float(lo[-1])))


def _mean(means: _Means, y, table=None) -> tuple[float, float]:
    """Q's (or ``table``'s, default Q) range over the box ``y``."""
    _no_nan(y)
    if y[1] > means.hi[-1]:
        raise DerivationError(f"y = {y[1]} is past the mean table's top {means.hi[-1]}")
    table = means.mean if table is None else table
    over = slice(np.searchsorted(means.hi, y[0]), np.searchsorted(means.lo, y[1], "right"))
    lo, hi = (float(table[0][over].min()), float(table[1][over].max())) if over.start < over.stop else (math.inf,
                                                                                                        -math.inf)
    if y[0] < means.lo[0]:
        lo, hi = min(lo, means.floor[0]), max(hi, means.floor[1])
    return _no_nan((lo, hi))


@np.errstate(all="ignore")       # an unbounded operand overflows to inf: outward, so sound
def _slope(lift: LagLift, q, ta: int, tb: int | None, cut: int) -> tuple[float, float]:
    """dPhi/dlam over [lam_(tb+1), lam_ta]: sum w_k B(q lam w_k) minus the removed tail's Q.
    The sum from `cut` on is eps_cut Q(q lam eps_cut (1 - rho))."""
    lags, means = _lags(lift.filt), _means(lift)
    end = (0.0, 0.0) if tb is None else (lags.eps[0][tb + 1], lags.eps[1][tb + 1])
    eps = end[0], lags.eps[1][ta]
    lam = _div((1.0, 1.0), _sub((1.0, 1.0), eps))
    if cut == 1:
        head = _mul(lags.w0, _mean(means, _mul(q, _mul(lam, lags.w0)), means.b))
    else:
        w = lags.w[0][:cut], lags.w[1][:cut]
        u = _mul(q, _mul(lam, w))
        a, da = _energy(lift, u)
        head = _total(_mul(w, _add(a, _mul(u, da))))
    rest, gap = (lags.eps[0][cut], lags.eps[1][cut]), _sub((1.0, 1.0), lags.rho)
    later = _mul(rest, _mean(means, _mul(q, _mul(lam, _mul(rest, gap)))))
    return _sub(_add(head, later), _mean(means, _mul(q, _mul(_mul(lam, eps), gap))))


def _slope_near_zero(lift: LagLift, q, ta: int, tb: int | None):
    """Cancel A(0) before subtraction: B(u) - A(0) lies in 2u times the range of A' below u."""
    lags = _lags(lift.filt)
    eps = 0.0 if tb is None else lags.eps[0][tb + 1], lags.eps[1][ta]
    factor = _div(q, _sub((1.0, 1.0), eps))
    peak = max(lags.w0[1], lags.w1[1])
    top = float(_mul(factor, (peak, peak))[1])
    if not top <= 2:
        return -math.inf, math.inf
    bounds = _range(lift.energy, top)
    derivative = _mul((2.0, 2.0), (bounds[-1], bounds[2]))
    sums = _mul(derivative, lags.power)
    removed = _mul(derivative, _mul(eps, lags.tail_power))
    return _mul(factor, _sub(sums, removed))


def _trend(lift: LagLift, q, ta: int, tb: int | None) -> int:
    """Sign of the lift's change over ta .. tb, or 0 if undecided. Phi(lam) is the infinite sum minus the geometric
    tail of mass lam - 1, and lam decreases as t increases. Include tb + 1 so equal trends can merge."""
    lags, means = _lags(lift.filt), _means(lift)
    lam = _div((1.0, 1.0), _sub((1.0, 1.0), (0.0, lags.eps[1][ta])))          # up to lam_ta
    # Only the tail can exceed the table: lam_ta * w0 <= 1.
    if _mul(q, _mul(lam, lags.w1))[1] > means.hi[-1]:
        return 0
    slope = _slope_near_zero(lift, q, ta, tb)
    if slope[1] < 0 or slope[0] > 0:
        return 1 if slope[1] < 0 else -1
    for cut in (1, ta) if ta > 1 else (1,):
        slope = _slope(lift, q, ta, tb, cut)
        if slope[1] < 0 or slope[0] > 0:
            return 1 if slope[1] < 0 else -1
    return 0


@np.errstate(all="ignore")       # an unbounded operand overflows to inf: outward, so sound
def _pieces(lift: LagLift, q) -> list[tuple[int, int | None, int]]:
    """Step ranges [t_a, t_b] (None: unbounded) covering t >= 1, each a single step, with its `_trend` (adjacent ranges
    of one trend merged) or, from K lags on, undecided (trend 0); refused past `_NODES` ranges."""
    lags = _lags(lift.filt)
    count, pending, out = len(lags.w[0]), [(1, None)], []
    for visited in itertools.count(1):
        if not pending:
            break
        if visited > _NODES:
            raise DerivationError(f"lag lift of {lift.filt}: the partial lifts' trend is undecided after {_NODES} "
                                  "step ranges")
        ta, tb = pending.pop()
        trend = _trend(lift, q, ta, tb)
        if trend or ta == tb:
            if out and trend and out[-1][2] == trend:
                out[-1] = (out[-1][0], tb, trend)
            else:
                out.append((ta, tb, trend))
        elif tb is not None:
            pending += [((ta + tb) // 2 + 1, tb), (ta, (ta + tb) // 2)]
        elif ta < count:
            pending += [(min(2 * ta, count), None), (ta, min(2 * ta, count) - 1)]
        else:           # past K lags: enclosed as one box (`_enclose`)
            out.append((ta, None, 0))
    return out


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
    """The lag lift of the spectral ``energy`` (u -> (A, dA/du) on float intervals) over ``filt``'s lags;
    ``single_direction``: derived at one direction per lag (R = 1) only. Enclosed for a constant or geometric filter
    (`_lags`), in real arithmetic on the filter's and the energy's float coefficients as given (`linear_filter` rounds
    the filter's once from the declared momentum), not at the executed precision."""
    filt: Filter
    energy: OddEnergy | None
    single_direction: bool = False

    @property
    def constant(self) -> bool:
        """One lag: L = 1 exactly."""
        return len(self.filt.taps) == 1 and not self.filt.tails

    def enclose(self, q_lo: float, q_hi: float) -> Lift:
        """The lift and its log slopes over 0 <= q_lo <= q_hi <= 1."""
        if self.constant:
            return Lift((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0))
        if q_hi > _SETTLED:
            return _enclose(self, q_lo, q_hi)
        low, high, stationary = self._secant(q_lo, q_hi)
        bound = self.lipschitz(q_hi)
        return Lift(low, high, (-bound, bound), (-bound, bound), stationary)

    def _secant(self, lo: float, hi: float):
        """One q cell and the entire lag tail, with no lag budget."""
        a, c, r = _geometric(self.filt)
        ends = core.lag_ends(a, c, r, self.energy.coefficients, self.energy.steps, lo, hi)
        if ends is None:
            reason = "spectral energy not certified positive" if core.available() else core.UNAVAILABLE.name
            raise DerivationError(f"no lag lift enclosure over [{lo}, {hi}]: {reason}")
        return tuple((_point(l)[0], _point(h)[1]) for l, h in ends)

    def lipschitz(self, q: float) -> float:
        """A bound on |d log L_t / d log q| at every t over (0, q] (q <= 2): it is E[eta(q v)] - eta(q), eta =
        d log A / d log u, so within the range of eta there."""
        if self.constant:
            return 0.0
        lo, hi = _range(self.energy, q)[:2]
        return float(_sub((hi, hi), (lo, lo))[1])

    def settled(self, q: float) -> tuple[float, float]:
        """Outer bounds for every history on the unbounded search tail."""
        if self.constant:
            return 1.0, 1.0
        low, high, _ = self._secant(0, q)
        return low[0], high[1]


@functools.lru_cache(maxsize=1 << 15)
@np.errstate(all="ignore")
def _enclose(lift: LagLift, q_lo: float, q_hi: float) -> Lift:
    """`LagLift.enclose`: each `_pieces` range's extremes are its end steps (the stationary L for an unbounded one),
    each evaluated over the lags (`_sums`)."""
    lags, q = _lags(lift.filt), (q_lo, q_hi)
    a_q, da_q = lift.energy(_box(q))
    eta = _div(_mul(_box(q), da_q), a_q)
    rows = {}

    def row(t, past=False):     # (L_t, d log L_t / d log q); t None: the stationary L; ``past``: every L_s, s >= t
        if t == 1 and not past:
            return (1.0, 1.0), (0.0, 0.0)
        if (t, past) not in rows:
            lam = (1.0, 1.0) if t is None else _div((1.0, 1.0), _sub((1.0, 1.0), (lags.eps[0][t], lags.eps[1][t])))
            n, d = _sums(lift, q, (1.0, lam[1]), None, (0.0, 1.0)) if past else _sums(lift, q, lam, t)
            value, slope = _div(_box(n), a_q), _sub(_div(_box(d), _box(n)), eta)
            rows[t, past] = (_no_nan((float(value[0][0]), float(value[1][0]))),
                              _no_nan((float(slope[0][0]), float(slope[1][0]))))
        return rows[t, past]

    low, high = [row(1)], [row(1)]
    for ta, tb, trend in _pieces(lift, q):
        first, last = (row(ta), row(tb)) if trend or tb is not None else (row(ta, True),) * 2
        high.append(first if trend < 0 else last)
        low.append(first if trend > 0 else last)

    def envelope(ends, pick):     # the extremum's enclosure, and the slopes of the rows that may attain it
        bound = pick(e[0][0] for e in ends), pick(e[0][1] for e in ends)
        reach = [e for e in ends if (e[0][1] >= bound[0] if pick is max else e[0][0] <= bound[1])]
        return bound, (min(e[1][0] for e in reach), max(e[1][1] for e in reach))

    (low, low_slope), (high, high_slope) = envelope(low, min), envelope(high, max)
    return Lift(low, high, low_slope, high_slope, row(None)[0])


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


class Meeting(NamedTuple):
    """A ratio box of `meetings`: ``isolated``, it holds exactly one meeting; else unresolved (none, one or several)."""
    box: I
    isolated: bool


def meetings(lift: LagLift, high: bool, base: Fraction, exponent: Fraction, other_base: Fraction,
             other_exponent: Fraction, end: I | None) -> list[Meeting]:
    """Ratio boxes covering every ratio in [1, ``end``] (None: unbounded) where R L = base ratio^exponent L, L the
    ``high`` (else low) lift end, may meet other_base ratio^other_exponent. The log gap is bisected, excluding cells by
    Lipschitz or interval bounds and narrowing them by interval Newton. A closed-form root inside a cell or a strict
    Newton inclusion certifies isolation; other retained boxes are unresolved. Refused past `_CELLS` cells."""
    if exponent < 0 and end is None:
        raise ValueError(f"lifted meeting of {base} x^{exponent} L: a shrinking R's ratios end at R = 1 (``end``)")
    sigma = exponent - other_exponent
    log_base = _ln(base)
    c = log_base - _ln(other_base)
    limit = end.hi if end is not None else INF

    def clipped(meeting: Meeting) -> list[Meeting]:      # within [1, limit]; a cut box may have lost its meeting
        box = meeting.box
        if box.hi < ONE or box.lo > limit:
            return []
        inside = I(max(ONE, box.lo), min(limit, box.hi))
        return [Meeting(inside, meeting.isolated and inside == box)]

    def ends(e):
        return (e.high, e.high_slope) if high else (e.low, e.low_slope)

    def root(value: tuple[float, float]) -> I:        # (other_base / (base L))^(1 / sigma) over L in ``value``
        bounds = [certified.bound([(Fraction(other_base), 1 / sigma), (Fraction(base), -1 / sigma),
                                   (Fraction(v), -1 / sigma)], up) for v in value for up in (False, True)]
        return I(Decimal(min(bounds)), Decimal(max(bounds)))

    if lift.constant or exponent == 0:          # L fixed along the axis: h is linear in s, one meeting
        return clipped(Meeting(root(ends(lift.enclose(*_point(1 / Fraction(base))))[0]), True))

    def q_of(s: I) -> tuple[float, float]:
        q = exp(-(log_base + I.of(exponent) * s))
        return float_bound(q.lo, False), float_bound(q.hi, True)

    def at(sa: float, sb: float) -> tuple[I, I]:            # h and dh/ds over log ratios [sa, sb]
        s = I(Decimal(sa), Decimal(sb))
        value, slope = ends(lift.enclose(*q_of(s)))
        return (c + _log_range(value) + I.of(sigma) * s,
                I.of(sigma) - I.of(exponent) * I(Decimal(slope[0]), Decimal(slope[1])))

    def linear(a: float, b: float) -> tuple[list[I], bool] | None:
        """Where L is one value v over log ratios [a, b], h is linear there: its meeting in closed form, and whether
        it lies inside the cell (exactly one there); None where L varies."""
        value = ends(lift.enclose(*q_of(I(Decimal(a), Decimal(b)))))[0]
        if value[0] != value[1]:
            return None
        start, stop = exp_bounds(Decimal(a)), exp_bounds(Decimal(b))
        box, meet = I(start.lo, stop.hi), root(value)
        found = [I(max(meet.lo, box.lo), min(meet.hi, box.hi))] if meet.lo <= box.hi and box.lo <= meet.hi else []
        inside = (start.hi < meet.lo or a == 0 and start.hi == meet.lo) and meet.hi < stop.lo     # no cell below 0
        return found, inside

    def kept(a: float, b: float, home) -> list[tuple[I, tuple[float, float] | None]]:
        """A meeting's ratio boxes over log ratios [a, b], each with the cell holding exactly one meeting it lies in
        (``home``, else [a, b] where its closed form is inside it) or None."""
        closed = linear(a, b)
        if closed is None:
            return [(I(exp_bounds(Decimal(a)).lo, exp_bounds(Decimal(b)).hi), home)]
        return [(box, home or ((a, b) if closed[1] else None)) for box in closed[0]]

    found = []      # `kept`'s pairs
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
    cells, visited = [(0.0, top, None)], 0
    while cells:
        a, b, home = cells.pop()
        visited += 1
        if visited > _CELLS:
            raise DerivationError(f"lifted meeting of {base} x^{exponent} L with {other_base} x^{other_exponent} "
                                  f"over {lift.filt}: undecided after {_CELLS} cells (a near-tie over a long stretch)")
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
            if linear(a, b) is not None:
                found += kept(a, b, home)
                continue
            h, dh = at(a, b)
            offset = I.of(Fraction(a) - Fraction(m)).lo, I.of(Fraction(b) - Fraction(m)).hi
            mean = h_m + dh * I(*offset)
            if h.lo > 0 or h.hi < 0 or mean.lo > 0 or mean.hi < 0:
                continue
            if dh.lo > 0 or dh.hi < 0:      # one root at most: interval Newton from the midpoint
                newton = I(Decimal(m), Decimal(m)) - divide(h_m, dh)
                lo, hi = max(a, float_bound(newton.lo, False)), min(b, float_bound(newton.hi, True))
                if lo > hi:
                    continue
                if Decimal(a) < newton.lo and newton.hi < Decimal(b):       # strictly inside: h changes sign
                    home = home or (a, b)
                if hi - lo <= (b - a) / 2:
                    if hi - lo <= _WIDTH * max(1.0, abs(hi)):
                        found += kept(lo, hi, home)
                    else:
                        cells.append((lo, hi, home))
                    continue
            elif h_m.hi - h_m.lo >= max(-dh.lo, dh.hi) * Decimal(b - a) / 2:
                found += kept(a, b, home)       # halving cannot tighten the mean-value form past h(m)'s own width
                continue
        if b - a <= _WIDTH * max(1.0, abs(b)) or m in (a, b):
            found += kept(a, b, home)
        else:
            cells += [(m, b, home), (a, m, home)]
    homes, parts = {}, []
    for box, home in found:
        if home is None:
            parts.append(Meeting(box, False))
        else:
            homes.setdefault(home, []).append(box)
    parts += [Meeting(I(min(x.lo for x in boxes), max(x.hi for x in boxes)), True) for boxes in homes.values()]
    merged = []
    for part in sorted(parts):
        if merged and part.box.lo <= merged[-1].box.hi:
            merged[-1] = Meeting(I(merged[-1].box.lo, max(merged[-1].box.hi, part.box.hi)), False)
        else:
            merged.append(part)
    return [m for part in merged for m in clipped(part)]
