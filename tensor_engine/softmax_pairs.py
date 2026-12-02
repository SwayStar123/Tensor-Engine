"""Exact moments of two softmax rows p, q of n entries whose logits are i.i.d. N(0, sigma^2) along each row and correlated
rho entry by entry, enclosed: the forward overlap E Sum_e p_e q_e and the backward cross moment E Sum_e p_e q_e (1 - p_e -
q_e + <p, q>) = E Sum_e p_e q_e (2 Sum_{f != e} p_f q_f + Sum_{f != g, both != e} p_f q_g), a positive combination.

Route: the Gamma identity once per row, Z_p^-A Z_q^-B = (Gamma(A) Gamma(B))^-1 int int t^(A-1) t'^(B-1) e^(-t Z_p - t'
Z_q) dt dt', factorises over the entries into chi_ij(t, t') = E[x^i x'^j e^(-t x - t' x')] (x = e^(sigma s), x' = e^(sigma
s')), and Mehler's expansion chi_ij = Sum_k rho^k / k! h_ik(t) h_jk(t'), h_ik(t) = E[x^i e^(-t x) He_k(s)], separates the
correlation from tables of sigma alone (`_PairLattice`). The terms past K are at most |rho|^(K+1) sqrt(R_i(t) R_j(t')),
R_i = E[x^2i e^(-2tx)] - Sum_{k <= K} h_ik^2 / k! (Cauchy-Schwarz and Parseval). Each h_ik is a trapezoid sum (Trefethen &
Weideman 2014, Thm 5.1) whose strip majorant is, by Cauchy-Schwarz, e^(d^2/2) sqrt(E|f(s + i d)|^2 E|He_k(s + i d)|^2)
with E|x^i e^(-tx)|^2 at s + i d <= phi_2i(2t (1 - sigma^2 d^2 / 2)) (cos x >= 1 - x^2/2) and E|He_k(s + i d)|^2 = k!
Sum_m C(k, m) d^2m / m!; its left-out nodes lie under tangent lines of the log-concave majorant phi(s) x^i e^(-tx) (|s| +
nu_k)^k (|He_k(s)| = |E (s + iW)^k| <= (|s| + nu_k)^k, nu_k = (E|W|^k)^(1/k) by Minkowski). The outer double integral is
a product trapezoid (each variable with the single row's strip bound, (1 - d^2 / 2)^-A); its left-out nodes lie under the
product majorant chi_ab(t, t') <= sqrt(phi_2a(2t) phi_2b(2t')) (Cauchy-Schwarz). All in `float_intervals`."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .errors import QuadratureRefused
from .float_intervals import PI, Box, matmul, positive_sum, signed_sum, up, where
from .softmax_moments import (INNER, LOG_ROOT_2PI, MAX_NODES, NODES, TAIL, Certified, Row, _log_sum,
                              _relative_strip, _tail, _tilted, _upper_log_f, power_sum)

TERMS = 64                          # Mehler terms kept (k <= TERMS)
# a two-row coefficient is read to a part per million: the Mehler truncation at |rho| near 1 is what limits it
PAIR_TOLERANCE = 1e-6
STEP = 1 / 4                        # the outer lattice's step in u = log t (strip bound below 1e-11)
LN2 = Box.of(2.0).log()
FACTORIAL = [Box.of(float(math.factorial(k))) for k in range(TERMS + 1)]       # exact below 2^53 up to 18!, else boxed
FACTORIAL = [f if k <= 18 else Box.rational(math.factorial(k)) for k, f in enumerate(FACTORIAL)]
LOG_FACTORIAL = [f.log() for f in FACTORIAL]


def _log_abs_moment(k: int) -> Box:
    """log E|W|^k, W standard normal: (k - 1)!! for even k, sqrt(2 / pi) 2^((k-1)/2) ((k-1)/2)! for odd k."""
    if k % 2 == 0:
        return Box.rational(math.prod(range(k - 1, 0, -2))).log()
    return (LN2 - PI.log()) * 0.5 + LN2 * float((k - 1) // 2) + Box.rational(math.factorial((k - 1) // 2)).log()


@lru_cache(maxsize=None)
def _log_hermite_energy(d: float, terms: int) -> list[Box]:
    """log E|He_k(s + i d)|^2 = log(k! Sum_m C(k, m) d^2m / m!) for k <= ``terms``."""
    out = []
    for k in range(terms + 1):
        total, term = Box.of(1.0), Box.of(1.0)
        for m in range(1, k + 1):
            term = term * (Box.of(d) * d) * float(k - m + 1) / float(m * m)
            total = total + term
        out.append(LOG_FACTORIAL[k] + total.log())
    return out


def _hermite(sigma: float, u: np.ndarray, i: int, terms: int | None = None) -> tuple[Box, np.ndarray]:
    """(h_ik(e^u) for k <= ``terms`` (rows u, columns k; None: up to `TERMS`, stopping once the Parseval rest is within the
    integral's width), an upper bound on R_i(e^u) at that order), enclosed (module docstring)."""
    s_box = Box.of(sigma)
    rows = len(u)
    natural = _tilted(sigma, u, 2 * i, LN2)                       # log E[x^2i e^(-2tx)]
    own = _tilted(sigma, u, i)                                    # log phi_i(t) = log h_i0
    # each h_ik to INNER of h_i0 sqrt(k!), the scale its error enters chi with
    target = [own + LOG_FACTORIAL[k] * 0.5 for k in range(TERMS + 1)]
    best_h = np.zeros(rows)
    best_d = np.zeros(rows)
    best_log_m = [Box.of(np.zeros(rows)) for _ in range(TERMS + 1)]
    for theta in (0.25, 0.5, 0.8, 1.1):
        d = min(theta / sigma, 2.0)
        floor = 1.0 - (s_box * d).square() * 0.5                  # <= cos(sigma d)
        shifted = _tilted(sigma, u, 2 * i, (Box.of(2.0) * floor).log())
        log_m = [Box.of(d).square() * 0.5 + (shifted + energy) * 0.5 for energy in _log_hermite_energy(d, TERMS)]
        excess = np.max([(m - target[k]).hi for k, m in enumerate(log_m)], axis=0)
        h = 2 * math.pi * d / (excess + math.log(2 / INNER + 1))
        better = h > best_h
        best_h, best_d = np.where(better, h, best_h), np.where(better, d, best_d)
        best_log_m = [where(better, m, old) for m, old in zip(log_m, best_log_m)]
    h, d = best_h, best_d
    strips = [2.0 * m.exp() / ((Box.of(2.0 * d) * PI / h).exp() - 1.0) for m in best_log_m]
    log_sizes = [target[k].lo for k in range(TERMS + 1)]
    centre = np.zeros(rows)
    for _ in range(30):                     # the mode of phi(s) x^i e^(-tx): -s + i sigma - sigma t x = 0
        grow = np.exp(np.minimum(u + sigma * centre, 700.0))
        centre = centre + (-centre + i * sigma - sigma * grow) / (1 + sigma * sigma * grow)
    nus = [Box.of(1.0)] + [(_log_abs_moment(k) * (1.0 / k)).exp() for k in range(1, TERMS + 1)]
    pull = Box.of(float(i)) * s_box
    full = natural.exp()
    # enough nodes that every row's window reaches across 0 (the tails' majorant reads |s| on each side)
    count = max(NODES + 8 * int(math.sqrt(TERMS)), int(np.max(np.abs(centre) / h)) + 16)
    while True:
        s = Box.of(centre[:, None]) + Box.of(np.arange(-count, count + 1, dtype=float)) * Box.of(h[:, None])
        grow = (Box.of(u[:, None]) + s_box * s).exp()
        log_weight = -(s.square() * 0.5) - LOG_ROOT_2PI + s * pull - grow
        weight = log_weight.exp()
        slope = -s + pull - s_box * grow                          # d log(weight) / ds
        left, right = s[:, 0], s[:, -1]
        # |s| at the ends (only read where they straddle 0; elsewhere the nodes are refused below)
        left_size, right_size = (-left).clamped(), right.clamped()
        totals, parseval = [], Box.of(np.zeros(rows))
        he_prev, he = Box.of(np.zeros_like(s.lo)), Box.of(np.ones_like(s.lo))
        for k in range(TERMS + 1 if terms is None else terms + 1):
            if k:
                he_prev, he = he, s * he - he_prev * float(k - 1)
            totals.append(signed_sum(weight * he) * Box.of(h))
            parseval = parseval + totals[-1].square().clamped() / FACTORIAL[k]
            # enough orders once the Parseval rest is within the integral's own width (a choice, not a bound)
            if terms is None and k >= 2 and np.all((full - parseval).hi <= 1e-12 * full.lo):
                break
        orders = np.arange(len(totals), dtype=float)[:, None]
        nu = Box(np.array([n.lo for n in nus[:len(totals)]])[:, None], np.array([n.hi for n in nus[:len(totals)]])[:, None])
        out_left = _tail(log_weight[:, 0] + (left_size + nu).log() * orders,
                         (-(slope[:, 0] - Box.of(orders) / (left_size + nu))).hi, h)
        out_right = _tail(log_weight[:, -1] + (right_size + nu).log() * orders,
                          (slope[:, -1] + Box.of(orders) / (right_size + nu)).hi, h)
        # the majorant reads |s| as -s on the left end and s on the right: only where they straddle 0
        log_outside = np.where((left.hi < 0) & (right.lo > 0), _log_sum(out_left, out_right), np.inf)
        with np.errstate(divide="ignore"):
            fits = bool(np.all(log_outside + np.log(h) <= math.log(TAIL) + np.array(log_sizes[:len(totals)])))
        # wider windows only while affordable: a row left short keeps its (enclosed) tail in its error
        if fits or count * 4 > MAX_NODES:
            break
        count *= 2
    outside = up(Box.of(log_outside).exp().hi * h)
    values = []
    parseval = Box.of(np.zeros(rows))
    for k, total in enumerate(totals):
        error = up(strips[k].hi + outside[k])
        values.append(Box(total.lo - error, total.hi + error))
        parseval = parseval + values[-1].square().clamped() / FACTORIAL[k]
    rest = np.maximum((full - parseval).hi, 0.0)
    table = Box(np.stack([v.lo for v in values], axis=1), np.stack([v.hi for v in values], axis=1))
    return table, rest


class _PairLattice:
    """Per logit RMS, on the outer lattice u = k `STEP`: h_ik with R_i (i = 0, 1) and log phi_l(2 e^u) (l = 0, 2, the
    tails' product majorant), extended on demand."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.parts: dict = {}
        self.order: int | None = None           # the Mehler order the first table stopped at, kept for every table

    def _compute(self, key, ks) -> list:
        u = ks * STEP
        kind, index = key
        if kind == "h":
            table, rest = _hermite(self.sigma, u, index, self.order)
            self.order = table.lo.shape[1] - 1
            return [table.lo, table.hi, rest]
        found = _tilted(self.sigma, u, index, LN2)
        return [found.lo, found.hi]

    def read(self, key, lo: int, hi: int) -> list:
        """The arrays of ``key`` at lattice indices lo..hi."""
        if key not in self.parts:
            self.parts[key] = (lo, self._compute(key, np.arange(lo, hi + 1)))
        start, arrays = self.parts[key]
        end = start + len(arrays[0]) - 1
        if lo < start or hi > end:
            pieces = [self._compute(key, np.arange(lo, start))] if lo < start else []
            pieces.append(arrays)
            if hi > end:
                pieces.append(self._compute(key, np.arange(end + 1, hi + 1)))
            start = min(lo, start)
            arrays = [np.concatenate([p[j] for p in pieces]) for j in range(len(arrays))]
            self.parts[key] = (start, arrays)
        return [a[lo - start:hi - start + 1] for a in arrays]


@lru_cache(maxsize=None)
def _pair_lattice(sigma: float) -> _PairLattice:
    return _PairLattice(sigma)


def _chi(lattice: _PairLattice, rho: float, i: int, j: int, lo: int, hi: int) -> Box:
    """chi_ij(e^u, e^u') on the grid of lattice indices lo..hi (rows u, columns u'), enclosed (> 0)."""
    hi_lo, hi_hi, rest_i = lattice.read(("h", i), lo, hi)
    hj_lo, hj_hi, rest_j = lattice.read(("h", j), lo, hi)
    order = hi_lo.shape[1] - 1
    coefficients = [Box.of(rho) ** k / FACTORIAL[k] for k in range(order + 1)]
    weights = Box(np.array([c.lo for c in coefficients], dtype=float), np.array([c.hi for c in coefficients], dtype=float))
    found = matmul(Box(hi_lo, hi_hi) * Box(weights.lo[None, :], weights.hi[None, :]), Box(hj_lo.T, hj_hi.T))
    bound = up((Box.of(abs(rho)) ** (order + 1)).hi * Box.of(np.outer(rest_i, rest_j)).sqrt().hi)
    return Box(np.maximum(found.lo - bound, 0.0), up(found.hi + bound))


@lru_cache(maxsize=None)
def pair_moment(n: int, sigma: float, rho: float, pattern: tuple) -> Certified:
    """E[prod_e p_e^a_e q_e^b_e] over len(``pattern``) distinct entries, ``pattern`` the (a_e, b_e) in {0, 1}^2, A = Sum a,
    B = Sum b >= 1, enclosed (module docstring)."""
    if not (0 < sigma < math.inf and -1 <= rho <= 1 and len(pattern) <= n):
        raise ValueError(f"pair moment of {pattern} over {n} entries at logit RMS {sigma} and correlation {rho}")
    big_a, big_b = sum(a for a, _ in pattern), sum(b for _, b in pattern)
    rest = n - len(pattern)
    lattice = _pair_lattice(sigma)
    constant = -(LOG_FACTORIAL[big_a - 1] + LOG_FACTORIAL[big_b - 1])

    def grid(lo, hi) -> Box:
        u = Box.of(np.arange(lo, hi + 1) * STEP)
        value = (constant + u[:, None] * float(big_a) + u[None, :] * float(big_b)).exp()
        for a, b in pattern:
            value = value * _chi(lattice, rho, a, b, lo, hi)
        return value * _chi(lattice, rho, 0, 0, lo, hi) ** rest if rest else value

    def majorant(lo, hi, power) -> tuple[float, float, float]:
        """(log of the in-grid sum, of the sum below, of the sum above) of G(u) = e^(power u) / (power - 1)! prod_e
        sqrt(phi_2a(2t)) sqrt(phi_0(2t))^rest, the product majorant's factor for the variable of total power ``power``."""
        own = [a for a, _ in pattern] if power == big_a else [b for _, b in pattern]
        u = Box.of(np.arange(lo, hi + 1) * STEP)
        log_g = u * float(power) - LOG_FACTORIAL[power - 1]
        for c in own + [0] * rest:
            found = lattice.read(("phi", 2 * c), lo, hi)
            log_g = log_g + Box(found[0], found[1]) * 0.5
        top = float(np.max(log_g.hi))
        inside = float((positive_sum((log_g - top).exp()).log() + top).hi)
        squares = Box.of(sigma).square()
        level = -LOG_FACTORIAL[power - 1] + Box.of(float(lo * STEP * power))
        for c in own:
            level = level + squares * float(c * c)                 # sqrt(E x^2c) = e^(c^2 sigma^2)
        below = float(_tail(level, np.array(-float(power)), STEP))
        u_hi = hi * STEP
        level, slope = -LOG_FACTORIAL[power - 1] + Box.of(u_hi * power), float(power)
        for c in own + [0] * rest:
            # log phi_2c(2t) <= 2 c^2 sigma^2 + log F(u + ln 2 + 2 c sigma^2), F's tangent bound decreasing in its point
            point = float((Box.of(u_hi) + LN2 + squares * float(2 * c)).lo)
            bound, rate = _upper_log_f(point, sigma)
            level = level + (squares * float(2 * c * c) + bound) * 0.5
            slope = up(slope + rate / 2)
        above = float(_tail(level, np.array(slope), STEP))
        return inside, below, above

    centre = round(-math.log(n * math.exp(sigma ** 2 / 2)) / STEP)
    lo, hi = centre - 100, centre + 60
    while True:
        value = grid(lo, hi)
        floor = 2 * math.log(STEP) + math.log(max(float(np.max(value.lo)), 1e-300))
        (in_a, below_a, above_a), (in_b, below_b, above_b) = majorant(lo, hi, big_a), majorant(lo, hi, big_b)
        out_a, out_b = _log_sum(below_a, above_a), _log_sum(below_b, above_b)
        outside = _log_sum(up(out_a + float(_log_sum(in_b, out_b))), up(in_a + out_b))
        if float(outside) + 2 * math.log(STEP) <= math.log(TAIL) + floor:
            break
        grow = max(32, (hi - lo) // 2)
        if below_a > above_a or below_b > above_b:
            lo -= grow
        else:
            hi += grow
        if hi - lo > 1 << 10 or hi * STEP > 700:
            raise QuadratureRefused(f"pair moment {pattern} over {n} entries: no decaying majorant of the outer tails")
    d = 1.2
    strip = _relative_strip((1.0 / (1.0 - Box.of(d).square() * 0.5)).log() * float(max(big_a, big_b)), d, STEP)
    s = up(2 * strip.hi + strip.hi * strip.hi)
    total = positive_sum(Box(np.maximum(value.lo, 0.0).ravel(), value.hi.ravel())) * (Box.of(STEP) * STEP)
    extra = up(Box.of(float(outside)).exp().hi * STEP * STEP)
    if not s < 1:
        raise QuadratureRefused("pair moments: an outer strip bound of 1 or more")
    low = max(float((total / (1.0 + Box.of(s))).lo), 0.0)
    return Certified(low, float(((total + extra) / (1.0 - Box.of(s))).hi))


OVERLAP = ((1, 1),)
SAME = ((1, 1), (1, 1))
SPREAD = ((1, 1), (1, 0), (0, 1))


@lru_cache(maxsize=None)
def pair_moments(n: int, sigma: float, rho: float) -> tuple[float, float]:
    """(E Sum_e p_e q_e, E Sum_e p_e q_e (1 - p_e - q_e + <p, q>)): n E[p_1 q_1] and 2 n (n - 1) E[p_1 q_1 p_2 q_2] + n (n -
    1) (n - 2) E[p_1 q_1 p_2 q_3]. At rho = 1 (q = p) the single row's E Sum p^2 and E Sum p^2 (1 - 2p + Sum p^2); at
    logit RMS 0 the uniform rows' 1/n and (n - 1)/n^2."""
    if sigma == 0:
        return 1.0 / n, (n - 1) / n ** 2
    if rho == 1:
        row = Row(n, 0, sigma)
        energy = power_sum(2) - 2 * power_sum(3) + power_sum(2) * power_sum(2)
        return power_sum(2).expect(row).checked(f"E Sum p^2 of {row}"), energy.expect(row).checked(f"energy of {row}")
    what = (f"pair moments over {n} entries at logit RMS {sigma:g}, correlation {rho:g} (the Mehler truncation: |rho| "
            "near 1 at large logit RMS)")
    overlap = Box.of(float(n)) * _box(pair_moment(n, sigma, rho, OVERLAP))
    cross = Box.of(0.0)
    if n >= 2:
        cross = cross + Box.of(float(2 * n * (n - 1))) * _box(pair_moment(n, sigma, rho, SAME))
    if n >= 3:
        cross = cross + Box.of(float(n * (n - 1) * (n - 2))) * _box(pair_moment(n, sigma, rho, SPREAD))
    return (Certified(float(overlap.lo), float(overlap.hi)).checked(what, PAIR_TOLERANCE),
            Certified(float(cross.lo), float(cross.hi)).checked(what, PAIR_TOLERANCE) if n >= 2 else 0.0)


def _box(found: Certified) -> Box:
    return Box(np.array(found.lo), np.array(found.hi))


