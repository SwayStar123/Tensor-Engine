"""Exact moments of two softmax rows p, q of n entries whose logits are i.i.d. N(0, sigma^2) along each row and correlated
rho entry by entry, enclosed: the forward overlap E Sum_e p_e q_e and the backward cross moment E Sum_e p_e q_e (1 - p_e -
q_e + <p, q>) = E Sum_e p_e q_e (2 Sum_{f != e} p_f q_f + Sum_{f != g, both != e} p_f q_g), a positive combination.

Route: s_e = a c_e + b z_e, s'_e = +-a c_e + b z'_e (a = sigma sqrt|rho|, b = sigma sqrt(1 - |rho|), the sign rho's; c,
z, z' independent standard normals). The Gamma identity once per row, Z_p^-A Z_q^-B = (Gamma(A) Gamma(B))^-1 int int
e^(A u + B u' - e^u Z_p - e^u' Z_q) du du', factorises over the entries into X_ij(u, u') = E[(e^u x)^i e^(-e^u x) (e^u'
x')^j e^(-e^u' x')] (x = e^s, x' = e^s'), and given c the rows are independent: X_ij = E_c[Psi_i(u + a c) Psi_j(u' +- a
c)], Psi_i(w) = e^(i w) phi_i(e^w) the single row's inner integral at score RMS b (`softmax_moments.inner`). The
c-integral is a trapezoid sum whose nodes a c_k fall on one lattice with the outer nodes (`_c_rule`), so X is a product
of tabulated matrices (`positive_inner`). In the strip |Im c| < eta, cos(a eta) >= e^-D, D = `DROP` (Trefethen &
Weideman 2014, Thm 5.1, s = 2 / (e^(2 pi eta / h_c) - 1)): |Psi_i(w)| <= e^(i D) Psi_i(Re w - D), so (Cauchy-Schwarz,
Jensen) X_ij is within s e^(eta^2/2 + (i + j) D) sqrt(P_i(u - D) P_j(u' - D)) of the full trapezoid sum, P_i(v) = E[(e^v
Y)^2i e^(-2 e^v Y)], Y = e^(sigma z); and 1 - X_00 = E_c[q(u + a c) + q(u' +- a c) F(u + a c)] (q = 1 - F) within 4
e^(eta^2/2) s / (1 - 1/e) of itself, as |q(w)| <= 2 q(Re w) / (1 - 1/e) and |F(w)| <= 1 there, and 1 - X_00 is at least
either row's own 1 - F. The c-nodes left out lie under Psi_i <= min((i/e)^i, e^(i w + i^2 b^2 / 2)) and q <= min(1, e^(w
+ b^2/2)): Gaussian tails (`_gaussian_tail`). The outer double integral is a product trapezoid (each variable with the
single row's strip bound, (1 - d^2 / 2)^-A); its left-out nodes lie under the product majorant X_ab(u, u') <=
sqrt(P_a(u) P_b(u')). All in `float_intervals`."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .errors import QuadratureRefused
from .float_intervals import PI, Box, LOG1P_REACH, down, log_one_minus, one_minus_exp, positive_inner, positive_sum, up
from .softmax_moments import (INNER, MAX_RMS, TAIL, Certified, Row, Table, _complement, _log_sum, _relative_strip,
                              _tail, _tilted, _upper_log_f, flat, inner, power_sum)

STEP = 1 / 4                        # the outer lattice's step in u = log t (strip bound below 1e-11)
DROP = 8                            # the c-strip's majorant read D = DROP outer steps below (cos(a eta) >= e^-2)
ETA = 10.0                          # the c-strip's half-width where a is small (e^(eta^2/2) against e^(2 pi eta / h_c))
REACH = 10.0                        # c-nodes kept to |c| <= 2 a + REACH: the tails below e^-50 of their tilted law's
LN2 = Box.of(2.0).log()
LOG_FACTORIAL = [Box.of(float(math.factorial(k))).log() for k in range(19)]
ONE_MINUS_E = 1.0 - Box.of(-1.0).exp()


@dataclass(frozen=True)
class _CRule:
    """The c-integral's trapezoid rule: nodes c_k = k h_c, |k| <= ``count``, a c_k = k ``multiple`` lattice units of
    `STEP` / ``divide``; weights h_c phi(c_k); the strip factor s at half-width ``eta``; ``tails`` G(t) >= Sum_{|k| >
    count} h_c phi(c_k) e^(t c_k) at t = 0, a, 2a."""
    divide: int
    multiple: int
    count: int
    weights: Box
    strip: float
    eta: float
    tails: tuple

    @property
    def unit(self) -> float:
        return STEP / self.divide


def _gaussian_tail(h: Box, first: Box, t: Box) -> Box:
    """Sum_{k >= 0} h phi(c_k) e^(t c_k) over c_k = first + k h (first > t) and over c_k = -first - k h (there e^(t c_k)
    <= 1, t >= 0): log-concave terms under geometric sums."""
    def side(start: Box) -> Box:
        return h * (-(start.square() * 0.5)).exp() / (2.0 * PI).sqrt() / one_minus_exp(h * start)
    return (t.square() * 0.5).exp() * side(first - t) + side(first)


@lru_cache(maxsize=64)
def _c_rule(sigma: float, rho: float) -> _CRule:
    if rho == 0:                        # independent rows: X_ij = Psi_i(u) Psi_j(u') exactly
        return _CRule(1, 1, 0, Box.of(np.ones(1)), 0.0, 0.0, (Box.of(0.0),) * 3)
    shared = Box.of(sigma).square() * abs(rho)
    if not shared.lo > 0:
        raise QuadratureRefused(f"pair moments at logit RMS {sigma:g}, correlation {rho:g}: the shared variance "
                                "sigma^2 |rho| underflows, so the c-integral's lattice has no step")
    a = shared.sqrt()
    # eta with cos(a eta) >= 1 - (a eta)^2 / 2 >= e^-D; the step for a strip factor near INNER (a choice)
    eta = min(ETA, 0.999 * math.sqrt(2 * (1 - math.exp(-DROP * STEP))) / float(a.hi))
    while not (1.0 - (a * eta).square() * 0.5).lo >= Box.of(-DROP * STEP).exp().hi:
        eta *= 0.999
    h_max = 2 * math.pi * eta / (eta ** 2 / 2 + 2 * DROP * STEP + math.log(16 / 0.632 / INNER + 1))
    ratio = float(a.lo) * h_max / STEP
    divide = 1 if ratio >= 1 else 2 ** math.ceil(math.log2(1 / ratio))
    multiple = math.floor(ratio) if ratio >= 1 else 1
    h = Box.of(multiple * STEP / divide) / a
    count = math.ceil((2 * float(a.hi) + REACH) / float(h.lo))
    nodes = Box.of(np.arange(-count, count + 1, dtype=float)) * h
    weights = h * (-(nodes.square() * 0.5)).exp() / (2.0 * PI).sqrt()
    first = Box.of(float(count + 1)) * h
    tails = tuple(_gaussian_tail(h, first, a * float(k)) for k in range(3))
    return _CRule(divide, multiple, count, weights, float(_relative_strip(Box.of(0.0), eta, h).hi), eta, tails)


def _independent_variance(sigma: float, rho: float) -> Box:
    """b^2 = sigma^2 (1 - |rho|), enclosed (1 - |rho| exact from |rho| = 1/2 on, Sterbenz: b = 0 exactly at |rho| =
    1)."""
    if abs(rho) == 1:
        return Box.of(0.0)
    rest = Box.of(1.0 - abs(rho)) if abs(rho) >= 0.5 else 1.0 - Box.of(abs(rho))
    return Box.of(sigma).square() * rest


@lru_cache(maxsize=16)
def _inner_table(sigma: float, rho: float, unit: float) -> Table:
    """Psi_l (l = 0, 1) and, at l = -1, q = 1 - F at score RMS b, on the lattice w = index ``unit``."""
    b = _independent_variance(sigma, rho).sqrt()

    def compute(l, w):
        return (_complement(b, w) if l < 0 else inner(b, w, l) + Box.of(w) * float(l)).exp()
    return Table(compute, unit)


@lru_cache(maxsize=16)
def _outer_table(sigma: float) -> Table:
    """log phi_l(2 e^u) at score RMS sigma on the outer lattice: the tails' and the c-strip's majorants."""
    return Table(lambda l, u: _tilted(sigma, u, l, LN2), STEP)


@lru_cache(maxsize=4)    # four rows x columns boxes, 16 B a cell: 43 MB at logit RMS 8, under 2 MB at 1
def _cross(sigma: float, rho: float, lo: int, hi: int) -> dict:
    """log X_ij on the outer grid lo..hi (rows u, columns u') for (i, j) in {0, 1}^2, enclosed (module docstring)."""
    rule = _c_rule(sigma, rho)
    table, outer = _inner_table(sigma, rho, rule.unit), _outer_table(sigma)
    if max(-lo, hi) * rule.divide + rule.count * rule.multiple >= 2 ** 53:
        raise QuadratureRefused(f"pair moments at logit RMS {sigma:g}, correlation {rho:g}: the c-lattice's indices "
                                "pass 2^53, where they are no longer exact")
    j = np.arange(lo, hi + 1)
    k = np.arange(-rule.count, rule.count + 1)
    own = j[:, None] * rule.divide + k[None, :] * rule.multiple
    other = j[:, None] * rule.divide + int(np.sign(rho)) * k[None, :] * rule.multiple if rho else own
    weights = Box(rule.weights.lo[None, :], rule.weights.hi[None, :])
    u = Box.of(j * STEP)
    b2 = _independent_variance(sigma, rho)
    # sqrt P_i at v = u - D: P_i(v) = e^(2 i v) phi_2i(2 e^v)
    below = j - DROP
    root = {i: ((outer.read(2 * i, below) + Box.of(below * STEP) * float(2 * i)) * 0.5).exp() for i in (0, 1)}
    half_eta = Box.of(rule.eta).square() * 0.5
    found = {}
    for i in (0, 1):
        for jj in (0, 1):
            total = positive_inner(table.read(i, own) * weights, table.read(jj, other))
            strip = (Box.of(rule.strip) * (half_eta + float((i + jj) * DROP) * STEP).exp()
                     * root[i][:, None] * root[jj][None, :]).hi
            crude = rule.tails[0] * Box.of(-float(i + jj)).exp() if i or jj else rule.tails[0]       # e^-i e^-j
            tilt = i + jj if rho >= 0 else abs(i - jj)
            scaled = (u[:, None] * float(i) + u[None, :] * float(jj) + b2 * float((i + jj) / 2)).exp() \
                * rule.tails[tilt]
            left_out = np.minimum(crude.hi, scaled.hi)
            found[i, jj] = Box(np.maximum(down(total.lo - strip), 0.0), up(up(total.hi + strip) + left_out)).log()
    # 1 - X_00 by its positive complement, accurate where X_00 is near 1
    single = positive_sum(table.read(-1, own) * weights)
    complement = positive_inner(table.read(0, own) * weights, table.read(-1, other)) \
        + Box(single.lo[:, None], single.hi[:, None])
    left_out = np.minimum(rule.tails[0].hi, ((u + b2 * 0.5).exp() * rule.tails[1]).hi)
    s_q = Box.of(rule.strip) * 4.0 * half_eta.exp() / ONE_MINUS_E
    if not s_q.hi < 1:
        raise QuadratureRefused(f"pair moments at logit RMS {sigma:g}, correlation {rho:g}: a c-strip bound of 1 or "
                                "more")
    spill = Box.of(left_out)[:, None] + Box.of(left_out)[None, :]
    complement = Box((complement / (1.0 + Box.of(s_q.hi))).lo, ((complement + spill) / (1.0 - Box.of(s_q.hi))).hi)
    small = complement.hi <= LOG1P_REACH
    via = log_one_minus(Box(np.where(small, complement.lo, 0.0), np.where(small, complement.hi, 0.0)))
    direct = found[0, 0]
    found[0, 0] = Box(np.where(small, np.maximum(via.lo, direct.lo), direct.lo),
                      np.where(small, np.minimum(via.hi, direct.hi), direct.hi))
    return found


@lru_cache(maxsize=None)
def pair_moment(n: int, sigma: float, rho: float, pattern: tuple) -> Certified:
    """E[prod_e p_e^a_e q_e^b_e] over len(``pattern``) distinct entries, ``pattern`` the (a_e, b_e) in {0, 1}^2, A = Sum a,
    B = Sum b >= 1, enclosed (module docstring)."""
    big_a, big_b = sum(a for a, _ in pattern), sum(b for _, b in pattern)
    if not (0 < sigma < math.inf and -1 <= rho <= 1 and len(pattern) <= n and big_a >= 1 and big_b >= 1
            and set(pattern) <= {(0, 0), (0, 1), (1, 0), (1, 1)}):
        raise ValueError(f"pair moment of {pattern} over {n} entries at logit RMS {sigma} and correlation {rho}")
    # log of the product moves by a_e - A p_e (b_e - B q_e), at most A (B), per logit; Hoelder over the two rows
    near = flat(1.0 / Box.of(float(n)) ** (big_a + big_b), n * (big_a + big_b), n * (big_a ** 2 + big_b ** 2), sigma)
    if near is not None:
        return near
    if sigma > MAX_RMS or max(big_a, big_b) > 18:
        raise QuadratureRefused(f"pair moment {pattern} at logit RMS {sigma:g}: beyond the quadrature's reach (RMS "
                                f"{MAX_RMS:g}, 18 weights of a row)")
    rest = n - len(pattern)
    outer = _outer_table(sigma)
    constant = -(LOG_FACTORIAL[big_a - 1] + LOG_FACTORIAL[big_b - 1])

    def grid(lo, hi) -> Box:
        cross = _cross(sigma, rho, lo, hi)
        value = cross[0, 0] * float(rest) + constant
        for a, b in pattern:
            value = value + cross[a, b]
        return value.exp()

    def majorant(lo, hi, power) -> tuple[float, float, float]:
        """(log of the in-grid sum, of the sum below, of the sum above) of G(u) = e^(power u) / (power - 1)! prod_e
        sqrt(phi_2a(2t)) sqrt(phi_0(2t))^rest, the product majorant's factor for the variable of total power ``power``."""
        own = [a for a, _ in pattern] if power == big_a else [b for _, b in pattern]
        u = Box.of(np.arange(lo, hi + 1) * STEP)
        log_g = u * float(power) - LOG_FACTORIAL[power - 1]
        for c in own + [0] * rest:
            log_g = log_g + outer.read(2 * c, np.arange(lo, hi + 1)) * 0.5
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

    centre = round(-(math.log(n) + sigma ** 2 / 2) / STEP)
    lo, hi = centre - 100, centre + 60
    while True:
        value = grid(lo, hi)
        floor = 2 * math.log(STEP) + math.log(max(float(np.max(value.lo)), 1e-300))
        (in_a, below_a, above_a), (in_b, below_b, above_b) = majorant(lo, hi, big_a), majorant(lo, hi, big_b)
        out_a, out_b = _log_sum(below_a, above_a), _log_sum(below_b, above_b)
        outside = _log_sum(up(out_a + float(_log_sum(in_b, out_b))), up(in_a + out_b))
        excess = float(outside) + 2 * math.log(STEP) - math.log(TAIL) - floor
        if excess <= 0:
            break
        if below_a > above_a or below_b > above_b:      # the lower tails fall like e^(power u): step to their end
            lo -= max(16, math.ceil(excess / (min(big_a, big_b) * STEP)) + 1)
        else:
            hi += 32
        if hi - lo > 1 << 10 or hi * STEP > 700:
            raise QuadratureRefused(f"pair moment {pattern} over {n} entries: no decaying majorant of the outer tails")
    d = 1.2
    strip = _relative_strip((1.0 / (1.0 - Box.of(d).square() * 0.5)).log() * float(max(big_a, big_b)), d, STEP)
    s = (Box.of(strip.hi) * (2.0 + Box.of(strip.hi))).hi
    # by rows, then their sums: (rows + columns) u of roundoff, not rows x columns
    total = positive_sum(positive_sum(Box(np.maximum(value.lo, 0.0), value.hi))) * (Box.of(STEP) * STEP)
    extra = (Box.of(float(outside)).exp() * (STEP * STEP)).hi
    if not s < 1:
        raise QuadratureRefused("pair moments: an outer strip bound of 1 or more")
    low = max(float((total / (1.0 + Box.of(s))).lo), 0.0)
    return Certified(low, float(((total + extra) / (1.0 - Box.of(s))).hi))


OVERLAP = ((1, 1),)
SAME = ((1, 1), (1, 1))
SPREAD = ((1, 1), (1, 0), (0, 1))


@lru_cache(maxsize=None)
def pair_moments(n: int, sigma: float, rho: float) -> tuple[Certified, Certified]:
    """(E Sum_e p_e q_e, E Sum_e p_e q_e (1 - p_e - q_e + <p, q>)), enclosed: n E[p_1 q_1] and 2 n (n - 1) E[p_1 q_1 p_2
    q_2] + n (n - 1) (n - 2) E[p_1 q_1 p_2 q_3]. At rho = 1 (q = p) the single row's E Sum p^2 and E Sum p^2 (1 - 2p +
    Sum p^2); at logit RMS 0 the uniform rows' 1/n and (n - 1)/n^2."""
    if sigma == 0:
        return tuple(Certified(float(box.lo), float(box.hi))
                     for box in (Box.rational(Fraction(1, n)), Box.rational(Fraction(n - 1, n ** 2))))
    if rho == 1:
        energy = power_sum(2) - 2 * power_sum(3) + power_sum(2) * power_sum(2)
        return power_sum(2).expect(Row(n, 0, sigma)), energy.expect(Row(n, 0, sigma))
    overlap = Box.of(float(n)) * pair_moment(n, sigma, rho, OVERLAP).box()
    cross = Box.of(0.0)
    if n >= 2:
        cross = cross + Box.of(float(2 * n * (n - 1))) * pair_moment(n, sigma, rho, SAME).box()
    if n >= 3:
        cross = cross + Box.of(float(n * (n - 1) * (n - 2))) * pair_moment(n, sigma, rho, SPREAD).box()
    return Certified(float(overlap.lo), float(overlap.hi)), Certified(float(cross.lo), float(cross.hi))
