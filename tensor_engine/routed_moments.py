"""Exact first-step moments of a top-k route at init: P123 §6 (softmax over all members, unnormalised top-k) and P121
§12 (top-k over an entrywise score map, normalised or not), in one operator.

The members' ranking entries z_e are i.i.d. N(0, sigma^2) (at two positions: pairs of correlation rho); the k largest
are selected (I_e); the route's weights are a_e = I_e u(z_e) / D with u the scores' entrywise numerator (u = h for an
entrywise score map, e^g for a softmax over the members) and D = 1, the selected sum A1 or the whole sum W. Every
statistic is E of a sum over distinct members of products of per-member factors (`Mark`) times D^-q: conditioning on
the k-th largest entry (the threshold; at two positions one per position) leaves the other members independent, each
above or below it, and D^-q is a Laplace integral (P123 (6.3), (6.12), P121 (97), (105)). Square roots: sqrt(A2) by
(1 / (2 sqrt pi)) int (1 - e^(-lam A2)) lam^-3/2 (P123 (6.5)); sqrt(T^2 + U) with 0 <= U <= T^2 by the Chebyshev
interpolant of sqrt(1 + x) on [0, 1] (relative error below `ROOT_ERROR`), T^(1 - 2j) by a Laplace integral and U^j as a
formal series. Every integral is a trapezoid in log variables or composite Gauss-Legendre in z: each Laplace and
square-root integral against its rule at twice the step (its grid's ends are set by bounds, not checked), and every
statistic against the ranking entries' grid refined by `REFINE` until they agree to `GRID_TOLERANCE`, else refused.
"""
from __future__ import annotations

import functools
import itertools
import math
from collections import Counter
from dataclasses import astuple, dataclass
from typing import Callable

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from scipy.special import bdtr, gammaln, loggamma, ndtr, ndtri, roots_legendre

from .errors import FirstStepRefused

SPANS = (8.5, 12.0, 16.0, 20.0)  # the ranking entries' quadrature ranges tried, in sigma (`Route._resolved`)
PANEL = 0.4             # the threshold spacing, in sigma
NODES = 6               # Gauss-Legendre nodes per panel
LAPLACE_ERROR = 1e-8    # the trapezoid error of int t^(p-1) e^(-t D) dt in log t each step is chosen for (`step`)
SELECTED, ALL = "selected", "all"
REFINE, GRID_TOLERANCE, REFINEMENTS = 0.7, 1e-5, 4     # the ranking grid's refinement factor, agreement and attempts
RHO_REACH = 0.9         # the largest |rho| two positions are integrated at (within `PAIR_BUDGET`, which may refuse
                        # sooner): the kernel's width sqrt(1 - rho^2) sets the grid
ROOT_DEGREE = 16
# Chebyshev interpolation of f(x) = sqrt(1 + x) on [0, 1]: f is analytic inside the Bernstein ellipse of rho = 5 (its
# branch point x = -1 lies at rho = 3 + 2 sqrt 2) with |f| <= sqrt(3.6) there, so the error is at most
# 4 |f| rho^-n / (rho - 1); f >= 1 makes it relative
ROOT_ERROR = 4 * math.sqrt(3.6) * 5.0 ** -ROOT_DEGREE / 4
ROOT = Chebyshev.interpolate(lambda x: np.sqrt(1 + x), ROOT_DEGREE, domain=[0, 1]).convert(kind=Polynomial).coef


@dataclass(frozen=True)
class Mark:
    """A per-member factor at one position: u^power d^derivative (its absolute value if ``absolute``), times I if
    ``status`` is True, 1 - I if False."""
    status: bool | None = None
    power: int = 0
    derivative: int = 0
    absolute: bool = False

    def __mul__(self, other: "Mark") -> "Mark | None":
        if None not in (self.status, other.status) and self.status != other.status:
            return None
        return Mark(self.status if other.status is None else other.status, self.power + other.power,
                    self.derivative + other.derivative, self.absolute or other.absolute)


ONE = Mark()
SEL = Mark(status=True)


def value(mark: Mark, point, selected: bool) -> np.ndarray:
    """``mark`` at ``point`` = (z, u, d) for a member of status ``selected``."""
    z, u, d = point
    if mark.status is not None and mark.status != selected:
        return np.zeros_like(z)
    out = u ** mark.power if mark.power else np.ones_like(z)
    if mark.derivative:
        out = out * d ** mark.derivative
    return np.abs(out) if mark.absolute else out


def expand(sums: list, apart: frozenset = frozenset(), one=ONE) -> Counter:
    """prod_i (sum over the members of sums[i]) as sums over distinct members: {tuple of merged factors: count};
    ``apart``: index pairs whose members differ. Index 0's merged factor stays first, the rest sorted."""
    out = Counter()
    for part in _partitions(list(range(len(sums)))):
        if any(a in block and b in block for a, b in apart for block in part):
            continue
        merged = []
        for block in part:
            mark = one
            for i in block:
                mark = None if mark is None else mark * sums[i]
            merged.append(mark)
        if None not in merged:
            out[tuple(merged[:1]) + tuple(sorted(merged[1:], key=repr))] += 1
    return out


def _partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


# ----- truncated power series in one formal variable (axis 0) -------------------------------------------------------

def _mul(a, b):
    if a.shape[0] == 1 or b.shape[0] == 1:
        return a * b
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape))
    for i in range(a.shape[0]):
        out[i:] += a[i] * b[:a.shape[0] - i]
    return out


def _add(a, b):
    if a is None:
        return b
    if a.shape[0] < b.shape[0]:
        a, b = b, a
    out = np.array(np.broadcast_to(a, np.broadcast_shapes(a.shape, (a.shape[0],) + b.shape[1:])))
    out[:b.shape[0]] += b
    return out


def _pow(a, n: int):
    out = None
    while n:
        if n & 1:
            out = a if out is None else _mul(out, a)
        n >>= 1
        if n:
            a = _mul(a, a)
    return np.ones((1,) * a.ndim) if out is None else out


def _edges(n: int, k: int, everywhere: bool, refine: float, span: float):
    """The panel edges in sigma units, the indices of the threshold's edges and their spacing: uniform at most the
    sd of the threshold (the k-th largest of n entries) over its window, where its log density is within log 1e16 of
    the peak; `PANEL` outside it; both times ``refine``. ``everywhere``: the fine spacing over the whole range (an
    unbounded score map's moments may sit outside the window)."""
    x = np.linspace(-span, span, 20001)
    log_f = (-x * x / 2 + (k - 1) * np.log(np.maximum(ndtr(-x), 1e-300))
             + (n - k) * np.log(np.maximum(ndtr(x), 1e-300)))
    peak = int(np.argmax(log_f))
    h = x[1] - x[0]
    curvature = -(log_f[peak + 1] - 2 * log_f[peak] + log_f[peak - 1]) / (h * h)
    fine, coarse = min(PANEL, 1 / math.sqrt(curvature)) * refine, PANEL * refine
    window = x[log_f >= log_f[peak] - math.log(1e16)]
    lo, hi = (-span, span) if everywhere else (window[0], window[-1])
    inside = lo + fine * np.arange(int(math.ceil((hi - lo) / fine)) + 1)
    below = np.linspace(-span, lo, max(int(math.ceil((lo + span) / coarse)), 1) + 1)[:-1] if lo > -span else []
    above = np.linspace(inside[-1], max(span, inside[-1]), max(int(math.ceil((span - inside[-1]) / coarse)), 1)
                        + 1)[1:] if inside[-1] < span else []
    edges = np.concatenate([below, inside, above])
    return edges, np.arange(len(below), len(below) + len(inside)), fine


def _phi(z, sigma):
    return np.exp(-z * z / (2 * sigma * sigma)) / (sigma * math.sqrt(2 * math.pi))


def _coarse_error(p: float) -> float:
    """The trapezoid's relative error bound on Gamma(p) at twice `step`(p)."""
    return 2 * math.exp((loggamma(p + 1j * math.pi / step(p)) - loggamma(p)).real)


def _checked(fine: float, coarse: float, what: str, powers) -> float:
    """``fine``, refused unless the rule at twice the step errs within twice the bound for its Laplace ``powers``:
    the error model that sets each step holds, so the fine rule errs by about `LAPLACE_ERROR` per variable."""
    if not abs(fine - coarse) <= 2 * sum(map(_coarse_error, powers)) * abs(fine) + 1e-300:
        raise FirstStepRefused(f"routed moments: {what} is not resolved by the quadrature ({fine:.6g} against "
                              f"{coarse:.6g} at twice the step)")
    return fine


@functools.cache
def step(p: float) -> float:
    """The log-grid step h at which the trapezoid of int t^(p-1) e^(-t D) dt = Gamma(p) D^-p errs by at most
    `LAPLACE_ERROR` relative: its error is 2 |Gamma(p + 2 pi i / h)| / Gamma(p) (Poisson summation)."""
    h = 0.5
    while 2 * math.exp((loggamma(p + 2j * math.pi / h) - loggamma(p)).real) > LAPLACE_ERROR:
        h *= 0.95
    return h


def _trapezoid(values: np.ndarray, weights: np.ndarray, h: float, stride: int) -> np.ndarray:
    """Trapezoid over axis 0, nodes ``h`` apart, at every ``stride``-th node."""
    v = (values * weights.reshape((-1,) + (1,) * (values.ndim - 1)))[::stride]
    return h * stride * (v.sum(0) - (v[0] + v[-1]) / 2)


def _laplace(values: np.ndarray, s: np.ndarray, q: int, stride: int) -> np.ndarray:
    """(1 / Gamma(q)) int t^(q-1) F(t) dt over axis 0: ``values`` F at t = 0 then at e^s; the trapezoid in s plus the
    head F(0) t_0^q / q below the grid (its error O(t_0^(q+1) E[D F]))."""
    head = values[0] * math.exp(q * s[0]) / q
    return (head + _trapezoid(values[1:], np.exp(q * s), s[1] - s[0], stride)) / math.exp(gammaln(q))


class Route:
    """A top-k route at init: ``n`` members, ``k`` selected, ranking entries N(0, ``sigma``^2), the scores' numerator
    ``u`` (vectorised) and the divisor (None, `SELECTED` or `ALL`) of its weights."""

    def __init__(self, n: int, k: int, sigma: float, u: Callable, divisor: str | None, refine: float = 1.0):
        self.n, self.k, self.sigma, self.u, self.divisor, self.refine = n, k, sigma, u, divisor, refine
        span = next((span for span in SPANS if self._resolved(span)), None)
        if span is None:
            raise FirstStepRefused("the score map's " + ("inverse selected-sum" if divisor is not None else "fourth")
                                   + f" moment is infinite or not resolved within {SPANS[-1]} sigma")
        edges, self.keep, self.spacing = _edges(n, k, divisor is None, refine, span)
        edges, self.spacing = edges * sigma, self.spacing * sigma
        signs = np.sign(u(edges))
        self.signed = bool(signs[0] != signs[-1])
        if self.signed:                      # a signed score map: its zero is an edge (|u| kinks there)
            lo, hi = edges[0], edges[-1]
            for _ in range(200):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.sign(u(np.array([mid]))[0]) == signs[0] else (lo, mid)
            at = int(np.searchsorted(edges, lo))
            edges = np.insert(edges, at, lo)
            self.keep = np.where(self.keep >= at, self.keep + 1, self.keep)
        self.edges = edges
        self.panels = len(self.edges) - 1
        x, w = roots_legendre(NODES)
        widths = np.diff(self.edges)
        self.z = ((self.edges[:-1] + self.edges[1:])[:, None] / 2 + widths[:, None] / 2 * x).ravel()
        self.gl = (widths[:, None] / 2 * w).ravel()                          # Gauss-Legendre weights, no density
        self.weights = self.gl * _phi(self.z, sigma)
        trapezoid = np.zeros(len(self.edges))
        trapezoid[self.keep] = self.spacing
        trapezoid[self.keep[[0, -1]]] /= 2
        self.threshold_weights = trapezoid * _phi(self.edges, sigma)
        self.u_nodes, self.u_edges = u(self.z), u(self.edges)
        self.delta = Mark(status=True if divisor == SELECTED else None)     # membership of the divisor's sum
        typical = u(np.array([ndtri(1 - 1 / (2 * n)) * sigma]))[0]
        self.low = u(np.array([ndtri(1e-14 ** (1 / n)) * sigma]))[0]       # the largest score's 1e-14 quantile
        self.typical = (n if divisor == ALL else k) * max(typical, self.low)

    def refined(self, factor: float) -> "Route":
        return Route(self.n, self.k, self.sigma, self.u, self.divisor, self.refine * factor)

    def _resolved(self, span: float) -> bool:
        """Whether ``span`` carries the moments: normalised weights over scores taking negative values are refused (E
        y^2 is infinite, P121 (86)); else the integrand bounding them, the threshold's density times u^-4 (with a
        divisor: the inverse selected-sum moments) or a member's density times u^4 (without), must be negligible at the
        range's ends."""
        x = np.linspace(-span, span, 4001)
        u = self.u(x * self.sigma)
        if self.divisor is not None and np.any(u < 0):
            raise FirstStepRefused("normalised top-k weights over scores taking negative values: E y^2 is infinite "
                                   "(P121 (86))")
        log_f = -x * x / 2                     # a selected member's density bound: u^4 there
        if self.divisor is not None:           # A1 >= k u(threshold): u^-4 at the threshold's density
            log_f = (log_f + (self.k - 1) * np.log(np.maximum(ndtr(-x), 1e-300))
                     + (self.n - self.k) * np.log(np.maximum(ndtr(x), 1e-300)))
        with np.errstate(divide="ignore"):
            tail = log_f + (-4 if self.divisor is not None else 4) * np.log(np.abs(u))
        finite = np.isfinite(tail[[0, -1]]).all() and (self.divisor is None or np.all(np.isfinite(tail)))
        return bool(finite and max(tail[0], tail[-1]) <= tail.max() - math.log(1e12))

    def laplace(self, p: float, lowest: float | None = None) -> np.ndarray:
        """The log-grid of a Laplace variable for the divisor's powers up to ``p`` (`step`) and down to ``lowest``
        (default ``p``): from where t^lowest D^lowest is below `LAPLACE_ERROR` (the trapezoid's endpoint error) to
        e^(-t D) below e^-30."""
        h = step(p)
        start = math.log(LAPLACE_ERROR ** (1 / (lowest or p)) / self.typical)
        return np.arange(start, math.log(30.0 / self.low) + h, h)

    def points(self, d: Callable | None):
        """(nodes, edges), each (z, u, d) for the derivative ``d`` (None: none)."""
        return ((self.z, self.u_nodes, None if d is None else d(self.z)),
                (self.edges, self.u_edges, None if d is None else d(self.edges)))

    def sides(self, values: np.ndarray):
        """Node values (..., Z) -> (below, above) each edge (..., E): density-weighted forward and reverse sums."""
        pan = (values * self.weights).reshape(*values.shape[:-1], self.panels, NODES).sum(-1)
        zero = np.zeros(pan.shape[:-1] + (1,))
        return (np.concatenate([zero, np.cumsum(pan, -1)], -1),
                np.concatenate([np.cumsum(pan[..., ::-1], -1)[..., ::-1], zero], -1))


# ----- one position ------------------------------------------------------------------------------------------------

def threshold(route: Route, back: Callable, marks: list[Callable], d: Callable | None = None) -> np.ndarray:
    """E sum over distinct ordered members m_i of prod_i marks[i](m_i) times prod over the others back(m), weights
    being callables (point, selected) -> (S, *params, points), S a series axis; the threshold (the k-th largest entry,
    selected) has exactly k - 1 other members above it."""
    n, k, l = route.n, route.k, len(marks)
    nodes, edges = route.points(d)

    def split(f):
        return route.sides(f(nodes, False))[0], route.sides(f(nodes, True))[1]
    below, above = split(back)
    lines = [split(f) for f in marks]
    cache = {}

    def power(which, m):
        if (which, m) not in cache:
            cache[which, m] = _pow(above if which else below, m)
        return cache[which, m]

    def count(others: int, rest):
        total = None
        for up in itertools.product((0, 1), repeat=len(rest)):
            j = k - 1 - sum(up)
            if 0 <= j <= others:
                term = math.comb(others, j) * _mul(power(1, j), power(0, others - j))
                for (lo, hi), s in zip(rest, up):
                    term = _mul(term, hi if s else lo)
                total = _add(total, term)
        return total
    out = None
    for i in range(-1, l):           # the threshold: an unmarked member (i = -1), else mark i
        if i < 0 and n == l:
            continue
        c = count(n - l - (i < 0), lines if i < 0 else lines[:i] + lines[i + 1:])
        if c is not None:
            w = (n - l) * back(edges, True) if i < 0 else marks[i](edges, True)
            out = _add(out, _mul(w, c))
    if out is None or l > n:
        return np.zeros(1)
    return math.perm(n, l) * (out * route.threshold_weights).sum(-1)


def _unit(point, selected):
    return np.ones((1, 1, len(point[0])))


def _marked(mark, back: Callable = _unit):
    def f(point, selected):
        return value(mark, point, selected) * back(point, selected)
    return f


class Moments:
    """Exact moments of ``route``: E of distinct-member sums of `Mark` products over powers of its divisor."""

    def __init__(self, route: Route):
        self.route = route

    def _laplace_back(self, t, psi: int):
        """e^(-t D) per member, times e^(-mu u) as a series in mu (to order ``psi``) for W^psi."""
        delta, order = self.route.delta, np.arange(psi + 1).reshape((-1,) + (1,) * t.ndim)
        series = (-1.0) ** order / np.vectorize(math.factorial)(order)

        def back(point, selected):
            out = np.exp(-t * value(delta, point, selected) * point[1])[None]
            return out * series * point[1] ** order if psi else out
        return back

    def ratio(self, terms: Counter, q: int, d: Callable | None = None, psi: int = 0) -> float:
        """sum over ``terms`` (`expand`) of count * E[sum over distinct members of prod marks * W^psi / D^q]."""
        route = self.route
        laplace = q > 0 and route.divisor is not None
        if not laplace and not psi and all(len(marks) == 1 for marks in terms):
            return sum(c * self.tagged(marks[0], d) for marks, c in terms.items())
        s = route.laplace(q) if laplace else np.zeros(0)
        t = np.concatenate([[0.0], np.exp(s)])[:, None] if laplace else np.zeros((1, 1))
        back = self._laplace_back(t, psi)
        total = 0.0
        for marks, c in terms.items():
            val = threshold(route, back, [_marked(m, back) for m in marks], d)
            total = total + c * (val[psi] if len(val) > psi else 0.0)
        total = total * (-1) ** psi * math.factorial(psi)
        if not laplace:
            return float(total[0])
        return _checked(float(_laplace(total, s, q, 1)), float(_laplace(total, s, q, 2)), f"a moment over D^{q}",
                        [q])

    def tagged(self, mark: Mark, d: Callable | None) -> float:
        """E sum_e mark(e) = N int phi(z) [mark(z, 1) H(z) + mark(z, 0) (1 - H(z))] dz, H(z) the probability that
        fewer than k of the other n - 1 entries exceed z (P121 (94))."""
        route = self.route
        nodes = route.points(d)[0]
        selected = bdtr(route.k - 1, route.n - 1, ndtr(-route.z / route.sigma))
        return route.n * float(np.sum(route.weights * (value(mark, nodes, True) * selected
                                                         + value(mark, nodes, False) * (1 - selected))))

    def expectation(self, sums: list[Mark], q: int, apart=frozenset(), d=None, psi: int = 0) -> float:
        return self.ratio(expand(sums, apart), q, d, psi)

    def root(self, sums: list[Mark], q: int, d: Callable | None = None) -> float:
        """E[prod_i (sum over the members of sums[i]) * sqrt(A2) / D^q], A2 = sum_S u^2: P123 (6.5)'s Laplace form
        of the root written without its cancellation, sqrt(A2) = A2 (1 / Gamma(1/2)) int lam^-1/2 e^(-lam A2)."""
        route = self.route
        a2_typ = (route.typical / (route.n if route.divisor == ALL else route.k)) ** 2
        a2_low = route.low ** 2                 # A2 >= the largest score's square (positive scores)
        h = step(0.5)
        y = np.arange(math.log(1e-16 / (route.k * a2_typ)), math.log(30.0 / a2_low) + h, h)
        laplace = q > 0 and route.divisor is not None
        s = route.laplace(q) if laplace else np.zeros(0)
        t = (np.concatenate([[0.0], np.exp(s)]) if laplace else np.zeros(1))[:, None, None]
        lam = np.concatenate([[0.0], np.exp(y)])[None, :, None]
        a2, delta = Mark(status=True, power=2), route.delta

        def back(point, sel):
            return np.exp(-lam * value(a2, point, sel) - t * value(delta, point, sel) * point[1])[None]
        val = 0.0
        for marks, c in expand(sums + [a2]).items():
            val = val + c * threshold(route, back, [_marked(m, back) for m in marks], d)[0]   # (1 + T, 1 + L)

        def rule(stride):
            v = _laplace(val, s, q, stride) if laplace else val[0]
            return float(_laplace(v, y, 0.5, stride))
        fine = rule(1)
        end = (_laplace(val, s, q, 1) if laplace else val[0])[-1] * math.exp(y[-1] / 2) * h / math.sqrt(math.pi)
        if not abs(end) <= 1e-9 * abs(fine):
            raise FirstStepRefused(f"routed moments: a square root's moment is not resolved by its range (its last "
                                   f"node carries {end / fine:.3g} of it)")
        return _checked(fine, rule(2), "a square root's moment", [0.5] + ([q] if laplace else []))

    def gap_root(self, sums: list[Mark], d: Callable) -> float:
        """E[sum over distinct e (factor sums[0], selected), times prod_i (sum over the members of sums[i]), of
        sqrt(T_e^2 + U_e) / D^2]: T_e the divisor's sum over the members but e, U_e the selected others' sum of u^2
        (U_e <= T_e^2), by sqrt(T^2 + U) = T sum_j ROOT_j (U / T^2)^j: the j = 0 term a moment, the others
        (1 / Gamma(2j-1)) int int t tau^(2j-2) E[e^(-t D - tau T) U^j] with U^j = (-1)^j j! [lam^j] e^(-lam U)."""
        route = self.route
        s, r = route.laplace(2), route.laplace(2 * ROOT_DEGREE - 1, 1)
        tau = np.exp(r)[None, :, None]
        order = np.arange(ROOT_DEGREE + 1).reshape(-1, 1, 1, 1)
        series = (-1.0) ** order / np.vectorize(math.factorial)(order)
        delta, own_sel = route.delta, Mark(status=True)
        terms = expand([sums[0] * own_sel] + sums[1:])
        weights = {stride: (np.exp(2 * s) * (s[1] - s[0]) * stride,
                            [None] + [np.exp((2 * j - 1) * r) * (r[1] - r[0]) * stride / math.exp(gammaln(2 * j - 1))
                                      for j in range(1, ROOT_DEGREE + 1)]) for stride in (1, 2)}
        rules = {1: 0.0, 2: 0.0}
        block = max(2, 2 * int(GAP_ROOT_BUDGET // (2 * series.size * len(r) * len(route.z))))
        for start in range(0, len(s), block):           # even starts: the stride-2 rule reads even nodes
            t = np.exp(s[start:start + block])[:, None, None]

            def back(point, sel):
                out = np.exp(-(t + tau) * value(delta, point, sel) * point[1])[None]
                return out * series * point[1] ** (2 * order) if sel else out
            val = 0.0
            for (own, *others), c in terms.items():
                def own_weight(point, sel, own=own):
                    return (value(own, point, sel) * np.exp(-t * point[1]) + 0 * tau)[None]
                val = val + c * threshold(route, back, [own_weight] + [_marked(m, back) for m in others], d)
            for stride, (wt, wtau) in weights.items():
                v = val[:, ::stride, ::stride]
                for j in range(1, ROOT_DEGREE + 1):
                    rules[stride] += ROOT[j] * (-1) ** j * math.factorial(j) * float(
                        wt[start:start + block][::stride] @ v[j] @ wtau[j][::stride])

        def rule(stride):
            return rules[stride]
        body = _checked(rule(1), rule(2), "a derivative's absolute moment", [2, 2 * ROOT_DEGREE - 1])
        others = Mark(status=route.delta.status, power=1)
        head = self.expectation([sums[0] * own_sel, others] + sums[1:], 2, frozenset({(0, 1)}), d)
        return ROOT[0] * head + body


# ----- two positions -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Pair:
    """A per-member factor at two positions."""
    a: Mark = ONE
    b: Mark = ONE

    def __mul__(self, other: "Pair") -> "Pair | None":
        a, b = self.a * other.a, self.b * other.b
        return None if a is None or b is None else Pair(a, b)


def _density2(za, zb, sigma, rho):
    za, zb = za[:, None] / sigma, zb[None, :] / sigma
    c = 1.0 / (2 * math.pi * sigma * sigma * math.sqrt(1 - rho * rho))
    return c * np.exp(-(za * za - 2 * rho * za * zb + zb * zb) / (2 * (1 - rho * rho)))


class _PairGrid:
    """The quadrant integrals of `pair_ratio` at one chunk of the first position's Laplace grid: per member weight (a
    pair of callables (point, selected) -> (params, points)), Q[I, J] (Ta, E, Tb, E') the members below / above the
    thresholds at a (I) and b (J), and the threshold members' integrals at a (z = theta) and b."""

    def __init__(self, route: Route, rho: float, d: Callable | None):
        self.route, self.m, self.keep = route, route.panels, route.keep
        self.nodes, self.edges = route.points(d)
        z, e = self.nodes[0], self.edges[0][self.keep]
        self.knn = _density2(z, z, route.sigma, rho) * route.gl[:, None] * route.gl[None, :]
        self.ken = _density2(e, z, route.sigma, rho) * route.gl[None, :]
        self.kee = _density2(e, e, route.sigma, rho)

    def cumulate(self, pan, axis):
        """Panel sums along ``axis`` -> (below, above) each kept edge."""
        pan = np.moveaxis(pan, axis, -1)
        zero = np.zeros(pan.shape[:-1] + (1,))
        below = np.concatenate([zero, np.cumsum(pan, -1)], -1)[..., self.keep]
        above = np.concatenate([np.cumsum(pan[..., ::-1], -1)[..., ::-1], zero], -1)[..., self.keep]
        return np.moveaxis(below, -1, axis), np.moveaxis(above, -1, axis)

    def sides(self, kernel, f):
        """sum over z' of kernel[x, z'] f[t, z'] on each side of every kept edge: (X, T, E'), by panels."""
        m = self.m
        pan = np.einsum("xpn,tpn->xtp", kernel.reshape(kernel.shape[0], m, NODES), f.reshape(f.shape[0], m, NODES))
        return self.cumulate(pan, -1)

    def b_side(self, fb):
        """For the second position: the kernel integrated over b's side J of its threshold, (Z, Tb, E') and
        (E, Tb, E') for a threshold member at a."""
        return {J: (self.sides(self.knn, fb(self.nodes, J))[J], self.sides(self.ken, fb(self.nodes, J))[J])
                for J in (0, 1)}

    def member(self, fa, fb, b_side):
        """(Q, at a, at b) for a member of weights (fa, fb)."""
        m, q, at_a, at_b = self.m, {}, {}, {}
        edges = (self.edges[0][self.keep], self.edges[1][self.keep], None if self.edges[2] is None
                 else self.edges[2][self.keep])
        for I in (0, 1):
            a = fa(self.nodes, I)                                                    # (Ta, Z)
            for J in (0, 1):
                gj = b_side[J][0]
                h = np.einsum("tpn,pnx->tpx", a.reshape(a.shape[0], m, NODES), gj.reshape(m, NODES, -1))
                q[I, J] = self.cumulate(h, 1)[I].reshape(a.shape[0], len(self.keep), gj.shape[1], len(self.keep))
            g = self.sides(self.ken, a)[I]                                           # (E', Ta, E)
            at_b[I] = np.transpose(g, (1, 2, 0))[:, :, None, :] * fb(edges, 1)[None, None]
        for J in (0, 1):
            at_a[J] = fa(edges, 1)[:, :, None, None] * b_side[J][1][None]
        return q, at_a, at_b, (fa(edges, 1)[:, :, None, None] * fb(edges, 1)[None, None] *
                               self.kee[None, :, None, :])


GAP_ROOT_BUDGET = 3e7   # the entries of `gap_root`'s series by Laplace nodes by ranking nodes held at once
PAIR_BUDGET = 5e7       # the entries `pair_ratio`'s (Ta, E, Tb, E') arrays are sized to (a 2.5 GB peak, measured)


def pair_ratio(route: Route, terms: Counter, q: tuple[int, int], rho: float, d: Callable | None) -> float:
    """sum over ``terms`` (`expand` of `Pair` factors) of count * E[sum over distinct members of prod factors /
    (D_a^q_a D_b^q_b)] for two positions whose ranking entries correlate ``rho`` (|rho| < 1): `threshold` with a
    threshold per position (the k-th largest entry there), one member or two."""
    n, k = route.n, route.k
    # the two positions' kernel has width sqrt(1 - rho^2) across its diagonal: the grids shrink with it
    route = route.refined(min(1.0, math.sqrt(1 - rho * rho)))
    s = (route.laplace(max(q), min(qi for qi in q if qi > 0)) if any(q) and route.divisor is not None
         else np.zeros(0))
    grids = [np.concatenate([[0.0], np.exp(s)]) if qi > 0 and route.divisor is not None else np.zeros(1) for qi in q]

    def back(t):
        return lambda point, selected: np.exp(-t[:, None] * value(route.delta, point, selected) * point[1])
    grid = _PairGrid(route, rho, d)
    fb = back(grids[1])
    b_side = grid.b_side(fb)
    marks = sorted({mark for term in terms for mark in term}, key=repr)
    second = {mark: (lambda p, sel, m=mark: value(m.b, p, sel)[None] * fb(p, sel)) for mark in marks}
    b_sides = {mark: grid.b_side(f) for mark, f in second.items()}
    # per first-position Laplace node: nine arrays per member (quadrants, threshold members) and as many again of
    # counting caches
    row = 18 * (1 + len(marks)) * len(route.keep) ** 2 * len(grids[1])
    if row > PAIR_BUDGET:
        raise FirstStepRefused(f"routed moments: a two-position integral at rho = {rho:.6g} needs {row:.3g} entries "
                               f"per Laplace node, beyond its budget {PAIR_BUDGET:.3g}")
    chunk = int(PAIR_BUDGET // row)
    rows = []
    for i in range(0, len(grids[0]), chunk):
        fa = back(grids[0][i:i + chunk])
        members = {None: grid.member(fa, fb, b_side)}
        for mark in marks:
            ma = (lambda p, sel, m=mark: value(m.a, p, sel)[None] * fa(p, sel))
            members[mark] = grid.member(ma, second[mark], b_sides[mark])
        q0 = members[None][0]
        coefficients, polynomials = {}, {}

        def coefficient(others, a, b):
            """[x^a y^b] (Q00 + x Q10 + y Q01 + x y Q11)^others."""
            if (others, a, b) not in coefficients:
                total = 0.0
                for n11 in range(max(0, a + b - others), min(a, b) + 1):
                    n10, n01, n00 = a - n11, b - n11, others - a - b + n11
                    c = math.exp(gammaln(others + 1) - gammaln(n00 + 1) - gammaln(n10 + 1) - gammaln(n01 + 1)
                                 - gammaln(n11 + 1))
                    total = total + c * q0[0, 0] ** n00 * q0[1, 0] ** n10 * q0[0, 1] ** n01 * q0[1, 1] ** n11
                coefficients[others, a, b] = total
            return coefficients[others, a, b]

        def polynomial(rest):
            """prod over the marks ``rest`` of their (Q00 + x Q10 + y Q01 + x y Q11): {(i, j): coefficient}."""
            if rest not in polynomials:
                poly = {(0, 0): 1.0}
                for mark in rest:
                    out = {}
                    for (i, j), c in poly.items():
                        for (I, J), qm in members[mark][0].items():
                            out[i + I, j + J] = out.get((i + I, j + J), 0.0) + c * qm
                    poly = out
                polynomials[rest] = poly
            return polynomials[rest]

        def count(others, rest, a, b):
            """[x^a y^b] of the unmarked others' and the marks' polynomials."""
            total = 0.0
            for (i, j), c in polynomial(tuple(rest)).items():
                if a - i >= 0 and b - j >= 0 and a - i + b - j <= 2 * others:
                    total = total + coefficient(others, a - i, b - j) * c
            return total
        chunk_total = 0.0
        for term, c in terms.items():
            l = len(term)
            if l > n:
                continue
            listed = list(enumerate(term))
            total = 0.0
            for t in [None] + listed:                       # one member is both thresholds: unmarked or mark t
                if t is None and n == l:
                    continue
                rest = [mk for j, mk in listed if t is None or j != t[0]]
                w = members[None if t is None else t[1]][3]
                total = total + ((n - l) if t is None else 1) * w * count(n - l - (t is None), rest, k - 1, k - 1)
            for ta, tb in itertools.product([None] + listed, repeat=2):
                if ta is not None and tb is not None and ta[0] == tb[0]:
                    continue
                unmarked = (ta is None) + (tb is None)
                if n - l < unmarked:
                    continue
                rest = [mk for j, mk in listed if j not in {x[0] for x in (ta, tb) if x is not None}]
                for J, I in itertools.product((0, 1), repeat=2):
                    at_a = members[None if ta is None else ta[1]][1][J]
                    at_b = members[None if tb is None else tb[1]][2][I]
                    total = total + math.perm(n - l, unmarked) * at_a * at_b * count(n - l - unmarked, rest, k - 1 - I,
                                                                                     k - 1 - J)
            chunk_total = chunk_total + c * math.perm(n, l) * np.sum(total, axis=(1, 3)) * route.spacing ** 2
        rows.append(chunk_total)
    total = np.concatenate(rows, 0)

    def rule(stride):
        v = total
        for qi in q:
            v = _laplace(v, s, qi, stride) if len(v) > 1 else v[0]
        return float(v)
    return _checked(rule(1), rule(2), "a two-position moment", [qi for qi in q if qi > 0])


GAUSSIAN_ABS = math.sqrt(2 / math.pi)


@dataclass(frozen=True)
class Stats:
    """A per-member factor's (or the routed sum's) E f^2, E|f| and kurtosis per unit route scale and expert variance."""
    ms: float
    abs: float
    kurt: float


@dataclass(frozen=True)
class Path:
    """The derivative factor of the routed sum at one tensor of the scores' path: f_e = psi_e (I_e Y_e - eps_e y),
    psi_e = W^psi d(z_e) / D; ``divisor`` None (eps = 0, D = 1) or the route's (eps_e = 1, or I_e for `SELECTED`)."""
    d: Callable | None
    divisor: str | None
    psi: int = 0


def converged(compute: Callable, route: Route):
    """``compute``(route) at the ranking grid refined by `REFINE` until two agree to `GRID_TOLERANCE` (each component),
    else refused: the trapezoid over thresholds converges geometrically, at a rate the score map's analyticity sets."""
    def components(x):
        return np.atleast_1d(astuple(x) if isinstance(x, Stats) else x)
    value = compute(route)
    for _ in range(REFINEMENTS):
        route = route.refined(REFINE)
        finer = compute(route)
        if np.allclose(components(finer), components(value), rtol=GRID_TOLERANCE, atol=0.0):
            return finer
        value = finer
    raise FirstStepRefused(f"routed moments: the ranking grid does not converge (refined {REFINEMENTS} times)")


def _output(moments: Moments) -> Stats:
    """y = sum_S a_e Y_e: E y^2 = E Q2, E y^4 = 3 E Q2^2, E|y| = sqrt(2 / pi) E sqrt(Q2) (P123 (6.1), (6.2), P121 (88));
    where the largest score reaches zero, sqrt(A2) = |u| at k = 1, refused at k >= 2 (the threshold grid does not
    resolve the root of A2 near zero)."""
    route = moments.route
    q2 = Mark(status=True, power=2)
    ms = moments.expectation([q2], 2)
    if route.low > 0:                     # the largest score positive but in 1e-14 of draws: A2 >= low^2
        root = moments.root([], 1)
    elif route.k == 1:
        root = moments.expectation([Mark(status=True, power=1, absolute=True)], 0)
    else:
        raise FirstStepRefused("routed moments: E|y| over signed scores with k >= 2 whose largest reaches zero is not "
                               "derived")
    return Stats(ms, GAUSSIAN_ABS * root, 3 * moments.expectation([q2, q2], 4) / ms ** 2)


def _values(moments: Moments) -> Stats:
    """The values' factor a_e: E Q2 / N, E Q1 / N and N E Q4 / (E Q2)^2 (P123 §8 of its referee, P121 (89))."""
    n = moments.route.n
    ms = moments.expectation([Mark(status=True, power=2)], 2) / n
    return Stats(ms, moments.expectation([Mark(status=True, power=1, absolute=True)], 1) / n,
                 moments.expectation([Mark(status=True, power=4)], 4) / n / ms ** 2)


def _path(moments: Moments, factor: Path) -> Stats:
    """A path factor's moments: given z it is Gaussian with variance psi^2 V, V = I (eps = 0) or eps (I T^2 + U) / D^2
    with T the divisor's sum over the other members and U the selected others' sum of u^2 (P123 (6.9), (6.10), P121
    (90)-(92))."""
    n, d = moments.route.n, factor.d
    if factor.divisor is None:
        def moment(power, absolute=False):
            return moments.expectation([Mark(status=True, derivative=power, absolute=absolute)], 0, d=d) / n
        ms = moment(2)
        return Stats(ms, GAUSSIAN_ABS * moment(1, True), 3 * moment(4) / ms ** 2)
    if factor.divisor == SELECTED and moments.route.k == 1:   # normalised weights over one member: identically 1
        return Stats(0.0, 0.0, 0.0)
    eps = Mark(status=True if factor.divisor == SELECTED else None)
    t, u = Mark(status=moments.route.delta.status, power=1), Mark(status=True, power=2)
    own = Mark(status=True)

    def moment(m, sums):
        """E sum_e (own / eps) d^m [the products ``sums`` of T and U over the others] W^(psi m) / D^(2m)."""
        e = (own if t in sums else eps) * Mark(derivative=m)
        return moments.expectation([e] + sums, 2 * m, frozenset((0, i) for i in range(1, len(sums) + 1)), d,
                                   factor.psi * m)
    ms = (moment(2, [t, t]) + moment(2, [u])) / n
    m4 = 3 * (moment(4, [t, t, t, t]) + 2 * moment(4, [t, t, u]) + moment(4, [u, u])) / n
    w = [Mark(power=1)] * factor.psi
    absolute = moments.gap_root([Mark(derivative=1, absolute=True)] + w, d)
    if factor.divisor == ALL:
        absolute += moments.root([Mark(status=False, derivative=1, absolute=True)], 2, d)
    return Stats(ms, GAUSSIAN_ABS * absolute / n, m4 / ms ** 2)


def output(route: Route) -> Stats:
    return converged(lambda r: _output(Moments(r)), route)


def values(route: Route) -> Stats:
    return converged(lambda r: _values(Moments(r)), route)


def path(route: Route, factor: Path) -> Stats:
    return converged(lambda r: _path(Moments(r), factor), route)


def correlation(route: Route, factor: Path | None, rho: float, ms: float) -> float:
    """E[f_e f'_e] / ``ms`` (the factor's E f_e^2) for one member at two positions whose ranking entries correlate
    ``rho``, the experts' Y shared (None: the values' factor; P123 (6.12), P121 (103)-(105)); refused beyond
    `RHO_REACH`."""
    if rho >= 1.0:
        return 1.0
    if not abs(rho) <= RHO_REACH:
        raise FirstStepRefused(f"routed moments: two positions whose ranking entries correlate {rho:.6g} (beyond "
                               f"+-{RHO_REACH}) are not integrated")
    return converged(lambda r: _numerator(r, factor, rho), route) / (ms * route.n)


def _numerator(route: Route, factor: Path | None, rho: float) -> float:
    """sum_e E[f_e f'_e]; at rho = 0 the positions are independent and f_e = sum_i kappa_ei Y_i, so it is
    sum_e sum_i (E kappa_ei)^2 = S_own^2 / N + S_others^2 / (N (N - 1)) by exchangeability (P123 (6.12) at rho = 0)."""
    sel = Mark(status=True)
    if not rho:                           # independent positions (`mapped_uses` reads h at an exact 0)
        n, m = route.n, Moments(route)
        if factor is None:
            return m.expectation([Mark(status=True, power=1)], 1) ** 2 / n
        if factor.divisor is None:
            return m.expectation([sel * Mark(derivative=1)], 0, d=factor.d) ** 2 / n
        eps = Mark(status=True if factor.divisor == SELECTED else None, derivative=1)
        t = Mark(status=route.delta.status, power=1)
        own = m.expectation([sel * Mark(derivative=1), t], 2, frozenset({(0, 1)}), factor.d, factor.psi)
        others = m.expectation([eps, Mark(status=True, power=1)], 2, frozenset({(0, 1)}), factor.d, factor.psi)
        return own ** 2 / n + others ** 2 / (n * (n - 1))
    if factor is None:
        a = Mark(status=True, power=1)
        return pair_ratio(route, expand([Pair(a, a)], one=Pair()), (1, 1), rho, None)
    d = factor.d
    if factor.divisor is None:
        e = sel * Mark(derivative=1)
        return pair_ratio(route, expand([Pair(e, e)], one=Pair()), (0, 0), rho, d)
    eps = Mark(status=True if factor.divisor == SELECTED else None, derivative=1)
    t = Mark(status=route.delta.status, power=1)
    w = [Pair(Mark(power=1), ONE), Pair(ONE, Mark(power=1))] * factor.psi
    own = sel * Mark(derivative=1)
    both = expand([Pair(own, own), Pair(t, ONE), Pair(ONE, t)] + w, frozenset({(0, 1), (0, 2)}), Pair())
    shared = expand([Pair(eps, eps), Pair(Mark(status=True, power=1), Mark(status=True, power=1))] + w,
                    frozenset({(0, 1)}), Pair())
    return pair_ratio(route, both, (2, 2), rho, d) + pair_ratio(route, shared, (2, 2), rho, d)
