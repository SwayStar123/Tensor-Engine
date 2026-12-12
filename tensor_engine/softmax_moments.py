"""Exact moments of softmax weights over i.i.d. Gaussian scores, with an error bound.

A row has G Gaussian keys (scores i.i.d. N(0, sigma^2)), C constant keys (score 0, common weight c) and an optional sink
logit b whose weight is dropped, so Z = sum_i e^(s_i) + K with K = C + e^b. For distinct Gaussian keys 1..k and
L = sum_j l_j + e >= 1, Z^-L = Gamma(L)^-1 int_0^inf t^(L-1) e^(-tZ) dt and independence give
    E[q_1^l_1 ... q_k^l_k c^e] = Gamma(L)^-1 int_0^inf t^(L-1) prod_j phi_l_j(t) phi_0(t)^(G-k) e^(-tK) dt,
    phi_l(t) = E exp(l s - t e^s),
a 1-D integral of 1-D Gaussian integrals whose cost does not grow with G.

With t = e^v the integrand is e^(e v - K t) prod_j E g_l_j(s + v) (1 - psi(v))^(G-k) / Gamma(L), g_l(x) = e^(l x - e^x)
and psi(v) = E[1 - exp(-e^(s + v))]. Both levels are trapezoid sums on R, whose error for an integrand analytic in the
strip |Im| < a is at most 2 M / (e^(2 pi a / h) - 1), M bounding its L1 norm on the strip lines (Trefethen and
Weideman, SIAM Rev. 56 (2014), Thm 5.1): inside (`_inner`) g_l is analytic for |Im x| < pi / 2; outside,
|phi_l(t)| <= phi_l(Re t) bounds a strip line by cos(b)^-L times the moment. Explicit tail bounds cover
the truncations, the inner errors carry through each node's product as an interval, and float64 roundoff enters as
(n + 8) u per sum of n terms plus u |argument| per exp, which assumes libm's exp / expm1 / log1p within one ulp.
`Moments.bound` is the sum.

`pair_overlap` and `mean_root_energy` use the same log Gamma transform, with uniform discretisation and
tail bounds for the whole sum rather than per entry. Those bounds (in real arithmetic) exclude roundoff.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import binom, exp1, gammainc, gammaincc, gammaln, hyp1f1, log_ndtr, ndtr

from .errors import DerivationError

U = 2.0 ** -53
TOLERANCE = 1e-10       # relative bound each entry must reach
REFINEMENTS = 4         # step halvings and range widenings before refusing
INNER_STRIP = 1.0       # the inner strip's half-width in score units (cos 1 > 0)
OUTER_STRIP = math.pi / 3
SCORE_RMS_LIMIT = 48.0
SINK_LIMIT = 30.0        # the largest sink logit the quadrature's range covers


@dataclass(frozen=True)
class Moments:
    """E[q_1^l_1 ... q_k^l_k c^e] keyed (l descending, e) up to `degree`, each within `bound` of the exact value."""
    table: dict
    bound: dict
    degree: int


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


def _log_tail(x):
    """log P(N(0, 1) > x)."""
    return log_ndtr(-np.asarray(x, dtype=float))


def _tail(x):
    return np.exp(_log_tail(x))


@lru_cache(maxsize=64)
def _inner(sigma: float, degree: int, lo: int, hi: int, h_v: float, sharp: int):
    """On the nodes v = k h_v (lo <= k <= hi): psi(v) = E[1 - exp(-e^(s + v))] and, for l = 1..degree,
    E g_l(s + v) with g_l(x) = exp(l x - e^x) (= e^(l v) phi_l(e^v), at most (l / e)^l), with absolute error bounds:
    (values (degree + 1, nodes), bounds (degree + 1, nodes)), row 0 holding psi.

    Each is a trapezoid sum in z = (x - v) / sigma over |z| <= zt and x in [x_lo, x_hi] (one node at least). g_l is
    analytic for |Im x| < 1 with |g_l(x + iy)| <= exp(l x - e^x cos y); psi is Phi(v / sqrt(1 + sigma^2)) (the smoothed
    probit step Phi(x)) plus the sum over r(x) = 1 - exp(-e^x) - Phi(x), with |r| <= 3 + e^(y^2/2) on the strip. A
    discarded side's nodes sum to at most sup |integrand| times the Gaussian mass beyond the edge node (plus one node's
    worth past the mode), or, where the integrand is monotone there, the integral beyond the edge."""
    a_z = min(INNER_STRIP / sigma, 6.0)             # the strip in z: |Im x| = sigma |Im z| <= INNER_STRIP
    h_z = 2 * math.pi * a_z / (120.0 * 2 ** sharp + a_z * a_z / 2)
    width = math.ceil(min(70.0 + 22 * sharp, 2 * sigma * (12.0 + 4 * sharp)) / (sigma * h_z)) + 1   # most nodes a row reads
    rows = max(1, (1 << 22) // width)
    blocks = [_inner_rows(np.arange(k, min(k + rows, hi + 1))[:, None] * h_v, sigma, degree, sharp, a_z, h_z)
              for k in range(lo, hi + 1, rows)]
    return np.concatenate([b[0] for b in blocks], axis=1), np.concatenate([b[1] for b in blocks], axis=1)


def _inner_rows(v, sigma, degree, sharp, a_z, h_z):
    a_x = sigma * a_z
    x_lo, x_hi, zt = -60.0 - 20 * sharp, 10.0 + 2 * sharp, 12.0 + 4 * sharp
    start = np.maximum(-zt, (x_lo - v) / sigma)
    count = np.floor(np.maximum(np.minimum(zt, (x_hi - v) / sigma) - start, 0.0) / h_z).astype(int) + 1
    z = start + np.arange(int(count.max())) * h_z
    inside = np.arange(z.shape[1]) < count
    last = start + (count - 1) * h_z
    a_edge, b_edge = sigma * start + v, sigma * last + v
    x = sigma * z + v
    weight = np.where(inside, h_z * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi), 0.0)
    gauss = math.exp(a_z * a_z / 2) * 2.0 * math.exp(-2 * math.pi * a_z / h_z) / -math.expm1(-2 * math.pi * a_z / h_z)
    lead = 1.0 / (sigma * math.sqrt(2 * math.pi))       # sup of the density of x
    mode = h_z / math.sqrt(2 * math.pi)
    left_mass = ndtr(start) + np.where(start > 0, mode, 0.0)
    right_mass = _tail(last) + np.where(last < 0, mode, 0.0)
    n = count[:, 0]
    values, bounds = np.zeros((degree + 1, len(v))), np.zeros((degree + 1, len(v)))
    with np.errstate(over="ignore"):
        rise = -np.expm1(-np.exp(x))
    step = ndtr(x)
    terms = weight * (rise - step)
    left = np.minimum(1.0, np.exp(np.minimum(a_edge, 0.0)) + ndtr(a_edge)) * left_mass
    right = np.minimum(1.0, np.exp(-np.exp(np.minimum(b_edge, 700.0))) + _tail(b_edge)) * right_mass
    with np.errstate(invalid="ignore"):
        left = np.minimum(left, np.where(a_edge <= 0, lead * (np.exp(a_edge) + np.exp(-a_edge * a_edge / 2) / math.sqrt(
            2 * math.pi) + a_edge * ndtr(a_edge)), np.inf))
        right = np.minimum(right, np.where(b_edge >= 0, lead * (exp1(np.exp(np.minimum(b_edge, 700.0))) + np.exp(
            -b_edge * b_edge / 2) / math.sqrt(2 * math.pi) - b_edge * _tail(b_edge)), np.inf))
    smooth = ndtr(v / math.sqrt(1 + sigma * sigma))[:, 0]
    psi = smooth + terms.sum(axis=1)
    values[0] = np.clip(psi, 0.0, 1.0)
    # relative to each part, so the cancellation in r costs u times its parts, not times psi
    rounding = (n + 8) * U * (weight * (rise + step + np.abs(rise - step))).sum(axis=1) + 4 * U * smooth
    bounds[0] = gauss * (3 + math.exp(a_x * a_x / 2)) + (left + right)[:, 0] + rounding
    for l in range(1, degree + 1):
        with np.errstate(over="ignore"):
            exponent = l * x - np.exp(x)
        terms = weight * np.exp(exponent)
        crest = math.log(l)                         # g_l rises below it, falls above
        peak_strip = l * math.log(l / (math.e * math.cos(a_x)))
        strip = gauss * np.exp(np.minimum(peak_strip, l * v + l * l * sigma * sigma / 2))
        left_sup = l * np.minimum(a_edge, crest) - np.exp(np.minimum(a_edge, crest))
        right_sup = l * np.maximum(b_edge, crest) - np.exp(np.minimum(np.maximum(b_edge, crest), 700.0))
        left = np.exp(left_sup) * left_mass
        left = np.minimum(left, np.where(a_edge <= crest, lead * math.gamma(l) * gammainc(l, np.exp(a_edge)), np.inf))
        right = np.exp(right_sup) * right_mass
        right = np.minimum(right, np.where(b_edge >= crest, lead * math.gamma(l) * gammaincc(
            l, np.exp(np.minimum(b_edge, 700.0))), np.inf))
        values[l] = terms.sum(axis=1)
        rounding = (n + 8) * U * values[l] + U * (terms * (np.abs(exponent) + 8)).sum(axis=1)
        bounds[l] = strip[:, 0] + (left + right)[:, 0] + rounding
    return values, bounds


def _upper_tail(parts, e, others, constant_mass, sigma, v_hi):
    """A bound on int_(v_hi)^inf of the outer integrand (Gamma(L) times it)."""
    t_hi = math.exp(v_hi)
    # phi_l(t) <= (m / (e t))^m e^((l - m)^2 sigma^2 / 2) for every m >= 0
    log_c0 = sum(l * math.log(l / math.e) for l in parts)
    best = math.inf             # the log of the bound
    if constant_mass > 0:       # t^e e^(-K t) <= (2e / (e K))^e e^(-K t / 2)
        log_shift = e * math.log(2 * e / (math.e * constant_mass)) if e else 0.0
        y = constant_mass * t_hi / 2            # E1(y) <= e^-y log(1 + 1 / y)
        decay = math.log1p(1 / y)
        best = log_c0 + log_shift - y + math.log(decay) if decay > 0 else -math.inf
    for delta in (0.25, 0.5, 1.0, 2.0, 4.0):
        if others:              # each of the G - k other keys' phi_0 gives t^-delta
            log_c = log_c0 + others * (delta * math.log(delta / math.e) + delta * delta * sigma * sigma / 2)
            decay = others * delta - e
        elif parts:             # key 1's phi_l raised to m = l + delta
            l = parts[0]
            log_c = (log_c0 - l * math.log(l / math.e) + (l + delta) * math.log((l + delta) / math.e)
                     + delta * delta * sigma * sigma / 2)
            decay = delta - e
        else:
            continue
        if decay > 0:
            best = min(best, log_c - decay * v_hi - math.log(decay))
    return math.exp(min(best, 700.0))


def _attempt(gaussian: int, constant: int, constant_mass: float, sigma: float, degree: int, sharp: int):
    h_v = 2 * math.pi * OUTER_STRIP / (45.0 * 2 ** sharp + degree * math.log(2))
    v_lo = -(degree * sigma * sigma / 2 + 45.0 + math.log(gaussian + constant_mass + 1)) - 40.0 * sharp
    v_hi = min(40.0 + 12 * sigma + 40.0 * sharp, 700.0)    # t = e^v stays finite
    lo, hi = math.floor(v_lo / h_v / 64) * 64, math.ceil(v_hi / h_v / 64) * 64
    v = np.arange(lo, hi + 1) * h_v
    t = np.exp(v)
    g, delta = _inner(sigma, degree, lo, hi, h_v, sharp)
    with np.errstate(divide="ignore"):
        logs = [(np.log1p(-g[0]), np.log1p(-np.maximum(g[0] - delta[0], 0.0)),
                 np.log1p(-np.minimum(g[0] + delta[0], 1.0)))]
        logs += [(np.log(g[l]), np.log(g[l] + delta[l]), np.log(np.maximum(g[l] - delta[l], 0.0)))
                 for l in range(1, degree + 1)]
    table, bound = {}, {}
    for parts, e in _keys(degree):
        if len(parts) > gaussian or (e and not constant):
            table[parts, e], bound[parts, e] = 0.0, 0.0
            continue
        total = sum(parts) + e
        if total == 0:
            table[parts, e], bound[parts, e] = 1.0, 0.0
            continue
        others = gaussian - len(parts)
        base = e * v - constant_mass * t - gammaln(total)
        log_f, log_hi, log_lo = (base + sum(logs[l][i] for l in parts) + (others * logs[0][i] if others else 0.0)
                                 for i in range(3))
        f = np.exp(log_f)
        value = h_v * f.sum()
        carried = h_v * np.maximum(np.exp(log_hi) - f, f - np.exp(log_lo)).sum()
        scale = np.abs(base) + sum(np.abs(logs[l][0]) for l in parts) + (others * np.abs(logs[0][0]) if others else 0.0)
        with np.errstate(invalid="ignore"):
            roundoff = (len(v) + 8) * U * value + h_v * np.nan_to_num((16 + scale) * U * f).sum()
        lower = math.exp(total * v[0] + sigma * sigma * sum(l * l for l in parts) / 2) / (total * math.gamma(total))
        upper = _upper_tail(parts, e, others, constant_mass, sigma, v[-1] - h_v) / math.gamma(total)
        rest = lower + upper + carried + roundoff
        strip = 2.0 * math.cos(OUTER_STRIP) ** -total * math.exp(-2 * math.pi * OUTER_STRIP / h_v) / -math.expm1(
            -2 * math.pi * OUTER_STRIP / h_v)
        table[parts, e], bound[parts, e] = value, rest + strip * (value + rest) / (1 - strip)
    return table, bound


@lru_cache(maxsize=4096)
def row_moments(gaussian: int, constant: int, sigma: float, degree: int, sink: float | None = None) -> Moments:
    """The `Moments` of a row of ``gaussian`` N(0, sigma^2) scores, ``constant`` zero scores and a dropped ``sink``
    logit; refused above `SCORE_RMS_LIMIT` (the cost grows like sigma^2) or where the bound does not reach `TOLERANCE`."""
    if not sigma <= SCORE_RMS_LIMIT or (sink is not None and sink > SINK_LIMIT):
        raise DerivationError(f"softmax moments at score RMS {sigma:.4g}, sink {sink}: beyond the exact quadrature's "
                              f"range (score RMS <= {SCORE_RMS_LIMIT:g}, sink logit <= {SINK_LIMIT:g})")
    mass = constant + (math.exp(sink) if sink is not None else 0.0)
    if sigma == 0 or gaussian == 0 or gaussian + mass == 1:      # equal scores, or one key: p fixed
        weight = 1.0 / (gaussian + mass) if gaussian + mass else 0.0
        table = {(parts, e): (0.0 if len(parts) > gaussian or (e and not constant) else weight ** (sum(parts) + e))
                 for parts, e in _keys(degree)}
        return Moments(table, dict.fromkeys(table, 0.0), degree)
    for sharp in range(REFINEMENTS):
        table, bound = _attempt(gaussian, constant, mass, sigma, degree, sharp)
        if all(bound[k] <= TOLERANCE * table[k] for k in table if table[k] or bound[k]):
            return Moments(table, bound, degree)
    worst = max(table, key=lambda k: bound[k] - TOLERANCE * table[k])
    raise DerivationError(f"softmax moment {worst} of {gaussian} + {constant} keys at score RMS {sigma}: bound "
                          f"{bound[worst]:.3g} on {table[worst]:.3g} after {REFINEMENTS} refinements")


# Product laws: discretise each independent normal *before* factoring over keys. This gives one error bound
# for a whole positive moment, without estimating tiny bivariate Laplace transforms to fixed absolute precision.
_ROOT_DEGREE = 18


def _spacing(n, scale, degree, residual=0.0):
    """Trapezoid step in logit units. Moving one logit by i theta multiplies the absolute value of any
    softmax weight by at most sec(theta/2) (rotate the denominator by -theta/2). Hence the strip theorem
    above gives relative error <= 2 exp(b^2/2) sec(theta/2)^degree / expm1(2 pi b scale / step),
    b = theta/scale in standard normals. For a common normal one can instead write the conditional
    expectation with both residual densities centred at the shifted means (entire continuation):
    replace b^2 by b^2 (1 + 2 scale^2/residual^2), theta by zero.
    Both steps give < 3 exp(-38)/n. Integrate common normals first, while residuals are still Gaussian."""
    theta = 2.45 if degree <= 4 else 1.6
    shift = min(theta, 8 * scale)
    cost = 38 + math.log(n)
    step = 2 * math.pi * shift / (cost + (shift / scale) ** 2 / 2 - degree * math.log(math.cos(shift / 2)))
    if residual:
        smooth = scale * residual / math.hypot(residual, math.sqrt(2) * scale)
        step = max(step, 2 * math.pi * smooth / math.sqrt(2 * cost))
    return step


def _normal(n, scale, step, tail):
    """Normalised lattice. Normalisation costs another < 3 exp(-38)/n; discarding the two decreasing
    tails costs <= 2 exp(-tail)/n^2 absolute for a [0,1] integrand. Telescope over <= 3n normals."""
    radius = math.ceil(math.sqrt(2 * tail + 4 * math.log(n)) * scale / step)
    z = np.arange(-radius, radius + 1) * (step / scale)
    w = np.exp(-0.5 * z ** 2)
    return w / w.sum()


def _gamma_grid(n, sigma, degree, tail=40):
    """Log Gamma nodes for shapes 1..degree. Relative strip error <= 2 sec(a)^degree / expm1(2 pi a/h)
    (< 3e-14 per axis at a=1.48 for degree 2, a=0.9 for 37). Conditional on scores the kernel is a
    Gamma density in log coordinates, rate between R (m keys) and S (n keys). Lattice normals remain
    sub-Gaussian: completing the square shifts a Gaussian lattice sum, maximal at zero by Poisson summation;
    symmetric truncation only decreases E cosh. Thus except on mass <= 2 exp(-tail)/n, max score <= high
    and every leave-one-out (or full) mean >= low. Use R >= m exp(low), S <= n exp(high). The omitted decreasing tails
    are bounded by Gamma CDFs at exp(-tail)/n and 80 + 2(tail + log n) (upper via E exp(G/2) <= 2^37)."""
    h = 0.25 if degree == 2 else 0.105
    m = n if degree == 2 else n - 1
    high = sigma * math.sqrt(2 * tail + 4 * math.log(n))
    low = -high / math.sqrt(m)
    lo = math.floor((-tail - 2 * math.log(n) - high) / h)
    hi = math.ceil((math.log((80 + 2 * (tail + math.log(n))) / m) - low) / h)
    return np.arange(lo, hi + 1) * h, h


def _tilts(n, sigma, v, h, degree, tail=40):
    """The one-key functions on v + score and the operator taking their expectations. Align the normal
    lattice with the Gamma grid for a convolution when possible; otherwise the normal is narrow."""
    if not sigma:
        return v, lambda f: f
    step = _spacing(n, sigma, degree)
    if step < h:
        w = _normal(n, sigma, step, tail)
        x = v[:, None] + (np.arange(len(w)) - len(w) // 2) * step
        return x, lambda f: f @ w
    w = _normal(n, sigma, h, tail)
    x = v[0] + np.arange(-(len(w) // 2), len(v) + len(w) // 2) * h
    return x, lambda f: np.convolve(f, w, "valid")


def _pair_factors(n, sigma, rho, v, h, tail):
    """Given the common normal z, the rows are independent, with logit shifts +/- alpha z. Tabulate
    E[g_0], E[g_1], E[1-g_0] over the residual once, then shift the table for each common node."""
    alpha, beta = sigma * math.sqrt(abs(rho)), sigma * math.sqrt(1 - abs(rho))
    step = _spacing(n, alpha, 4, beta) if alpha else 0
    stride = math.floor(step / h)
    step = stride * h if stride else step
    w = _normal(n, alpha, step, tail) if alpha else np.ones(1)
    shifts = (np.arange(len(w)) - len(w) // 2) * step

    def factors(grid):
        x, mean = _tilts(n, beta, grid, h, 2, tail)
        t = np.exp(np.minimum(x, 10))
        return mean(np.exp(-t)), mean(np.exp(x - t)), mean(-np.expm1(-t))

    if not stride:
        return w, shifts, np.stack([factors(v + shift) for shift in shifts], axis=2)
    pad = stride * (len(w) // 2)
    grid = v[0] + np.arange(-pad, len(v) + pad) * h
    table = np.array(factors(grid))
    windows = np.lib.stride_tricks.sliding_window_view(table, len(v), axis=1)
    return w, shifts, windows[:, ::stride].transpose(0, 2, 1)


def _log_phi(phi, psi):
    """log E g_0, using E(1 - g_0) near one: the n-th power then costs O(n psi), not O(n), ulps."""
    with np.errstate(divide="ignore"):
        return np.where(psi < 0.5, np.log1p(-np.minimum(psi, 1)), np.log(phi))


def pair_overlap(n: int, sigma: float, rho: float, tail: float = 40) -> tuple[float, float]:
    """Overlap and Jacobian inner product. With A_ij = E g_i(u+a) g_j(v+b), phi=A_00, integrate
    n A_11 phi^(n-1) and n(n-1) A_11 [2 A_11 phi^(n-2) + (n-2) A_10 A_01 phi^(n-3)] over log rates.
    Indeed the Jacobian diagonal gives p_i q_i (1-p_i)(1-q_i), splitting the remaining two indices
    into equal or distinct; off-diagonal adds another equal pair. Gamma shapes (1,1) and (2,2), no subtraction.
    Telescope the strip bounds above on positive sums <= 1: two Gamma axes cost < 6e-14 relative,
    normals < 18 exp(-38) relative; normal tails, exceptional scores, Gamma tails and tile omissions
    together < 40 exp(-tail)/n absolute. Use 1e-13 relative to the result + 50 exp(-tail)/n absolute.
    This is real arithmetic: accumulation, special functions and float roundoff are not certified."""
    v, h = _gamma_grid(n, sigma, 2, tail)
    w, shifts, (zero, one, loss) = _pair_factors(n, sigma, rho, v, h, tail)
    direction = 1 if rho > 0 else -1
    # A_11 is negligible away from the diagonal (anti-diagonal at negative rho): g1(x)g1(y)
    # <= exp(-|x +/- y|). Allow both residuals their full range and bound all discarded terms
    # by 3 n^3 (h len(v))^2 exp(-cut) <= exp(-tail)/n.
    band_tail = tail
    if rho < 0:
        # Keep the pilot band wide enough to see the overlap: Jensen gives E <p,q> >=
        # exp(-2 E max score)/n >= exp(-2 sigma sqrt(2 log n))/n (logsumexp bound).
        band_tail = max(tail, 40 + 2 * sigma * math.sqrt(2 * math.log(n)))
    cut = band_tail + math.log(3 * (h * len(v)) ** 2) + 4 * math.log(n)
    radius = sigma * math.sqrt(1 - abs(rho)) * (math.sqrt(2 * tail + 4 * math.log(n)) + 1)
    band = cut + 2 * radius
    # phi^(n-3) <= exp(-(n-3) E[1-g0]) in either coordinate: the same cutoff applies.
    if n > 3:
        v = v[:np.searchsorted((loss @ w) * (n - 3), cut)]
    forward = backward = 0.0
    # Block the outer product to bound workspace at high score RMS.
    for i in range(0, len(v), 128):
        block = slice(i, min(i + 128, len(v)))
        low, high = sorted((direction * v[i], direction * v[block][-1]))
        start, stop = v.searchsorted([low - band, high + band], side="left")
        if stop <= start:
            continue
        # Skip common shifts saturating the whole tile. If either argument >= 10 the factors
        # underflow; if both <= -c each differs from its limit by <= exp(-c). Products have
        # <= 2n factors, so c = cut + log(2n) gives the same integrated error bound.
        high_x = shifts + v[block][-1] + radius
        high_y = direction * shifts + v[stop - 1] + radius
        unit = np.maximum(high_x, high_y) < -cut - math.log(2 * n)
        extinct = np.maximum(shifts + v[i], direction * shifts + v[start]) > 10 + radius
        keep = ~(unit | extinct)
        q0, q1, loss_q = (f[start:stop, ::direction][:, keep].T for f in (zero, one, loss))
        weighted = zero[block, keep] * w[keep]
        phi = weighted @ q0 + w[unit].sum()
        psi = (loss[block, keep] @ w[keep])[:, None] + weighted @ loss_q + w[extinct].sum()
        log_phi = _log_phi(phi, psi)
        a = one[block, keep] * w[keep]
        both = a @ q1
        forward += (both * np.exp((n - 1) * log_phi)).sum()
        if n == 2:
            backward += (2 * both ** 2).sum()
        else:
            left = a @ q0
            right = weighted @ q1
            rest = np.exp((n - 3) * log_phi) if n > 3 else 1
            backward += (both * (2 * both * phi + (n - 2) * left * right) * rest).sum()
    return float(n * h ** 2 * forward), float(n * (n - 1) * h ** 2 * backward)


@lru_cache(maxsize=4096)
def pair_estimate(n, sigma, rho):
    """Both overlaps and their absolute errors. Scale the discarded mass to the smaller integral:
    if the default floor 50 exp(-40)/n costs > 1e-8 relative, widen the grid. The new grid's
    bound is independent of the pilot's accuracy (including when the estimated scale is capped)."""
    tail = 40
    values = pair_overlap(n, sigma, rho, tail)
    scale = n * min(values)
    if 50 * math.exp(-tail) > 1e-8 * scale:
        tail -= math.log(max(scale, 1e-250))
        values = pair_overlap(n, sigma, rho, tail)
    return values, tuple(1e-13 * v + 50 * math.exp(-tail) / n for v in values)


_PANEL_SIZE = 24


@lru_cache(maxsize=256)
def _panel(n, sigma, center, radius):
    """Both overlaps at Chebyshev roots. Hermite orthogonality (Mehler) gives h(r)=sum a_k r^k,
    a_k >= 0, sum a_k = h(1) <= 1. On r=c+d x, the absolute Chebyshev coefficients are majorised
    by those at |c|+d x (powers of cos have nonnegative cosine coefficients). At x=(4+1/4)/2,
    |c|+d x <= 1 and T_j(x) >= 4^j/2, so the coefficient tail from m is <= 2/4^m. Interpolation
    aliases each higher cosine to zero or a signed lower cosine, hence error <= 4/4^m. Discrete
    orthogonality bounds the node-error multiplier by sqrt(2m-1) (Cauchy-Schwarz on the normalised
    basis 1, sqrt(2)T_j). As for the nodes themselves these bounds exclude float roundoff."""
    m = _PANEL_SIZE
    orders = np.arange(m)
    angles = math.pi * (orders + 0.5) / m
    nodes = center + radius * np.cos(angles)
    values, errors = zip(*(pair_estimate(n, sigma, float(r)) for r in nodes))
    coefficients = (2 / m) * np.cos(orders[:, None] * angles) @ values
    coefficients[0] /= 2
    return coefficients, 4 / 4 ** m + math.sqrt(2 * m - 1) * np.max(errors, axis=0)


def interpolated_pairs(n, sigma, rhos, backward):
    """For many distinct inputs, share one panel per dyadic distance to ±1, evaluating at each
    original correlation. Sparse panels and endpoints stay on direct quadrature."""
    if len(rhos) <= _PANEL_SIZE:
        return {}
    panels = {}
    for r in rhos:
        if 0 < abs(r) < 1:
            # 1-|r| in [width, 2 width], so 1-|center| = 3 radius.
            width = min(0.5, 2.0 ** (math.frexp(1 - abs(r))[1] - 1))
            center = math.copysign(1 - 1.5 * width, r)
            panels.setdefault((center, width / 2), []).append(r)
    estimates = {}
    for (center, radius), inputs in panels.items():
        if len(inputs) > _PANEL_SIZE:
            coefficients, error = _panel(n, sigma, center, radius)
            x = (np.asarray(inputs) - center) / radius
            values = np.polynomial.chebyshev.chebval(x, coefficients[:, int(backward)])
            estimates.update((r, (v, error[int(backward)])) for r, v in zip(inputs, values))
    return estimates


def _square_sums(m, log_phi, terms):
    """Coefficients of (phi + sum_{j>=1} terms[j-1] z^j)^m by number of distinguished keys.
    Positive convolutions, with undistinguished keys carried in logs as in _attempt."""
    degree = len(terms)
    sums = np.zeros_like(terms)
    power = terms
    for r in range(1, min(m, degree) + 1):
        mass = np.exp((m - r) * log_phi) if m > r else 1
        sums[r - 1:] += float(math.comb(m, r)) * mass * power
        following = np.zeros_like(power[1:])
        for j in range(len(following)):
            following[j:] += terms[j] * power[:len(following) - j]
        power = following
    return sums


def mean_root_energy(n: int, sigma: float) -> tuple[float, float]:
    """Write X=e^s for key i, R=sum X_j and Q=sum X_j^2 over the other keys. Then sqrt(w_i) =
    p_i(1-p_i) sqrt(1+D), D=Q/R^2 in [0,1]. Expand around D=1/2: |(2D-1)/3| <= 1/3, tail after
    degree 18 <= sqrt(1.5) |binom(1/2,19)| 3^-19 * 1.5 < 5.5e-12 relative. The monomial coefficients
    have l1 norm <= 2 sqrt(1.5). Each moment below adds < 1e-13 relative + 1e-15/n absolute quadrature
    error (_spacing, _gamma_grid; before roundoff). Each is <= the root mean, so rounding up
    the combined bound (including conversion to computed-value scale) gives the returned error.

    For k>=1, p_i(1-p_i) D^k = X Q^k / (S^2 R^(2k-1)). Combine Gamma rates t y, t(1-y) for S,R.
    Integrate y in [0,1] exactly: t X times the Beta(2,2k-1) Laplace transform (Kummer's integral).
    The other factor is E[(t^2 Q)^k exp(-tR)]/(2k)!, by multiplying exponential generating functions."""
    if n == 1:
        return 0.0, 0.0
    if not sigma:
        return math.sqrt(1 - 1 / n), 0.0
    d = _ROOT_DEGREE
    v, h = _gamma_grid(n, sigma, 2 * d + 1)
    x, mean = _tilts(n, sigma, v, h, 2 * d + 2)
    t = np.exp(np.minimum(x, 45))
    log_phi = _log_phi(mean(np.exp(-t)), mean(-np.expm1(-t)))
    # k=0: sum_{i!=j} p_i p_j, without subtracting nearly equal moments at high score RMS.
    other = np.exp((n - 2) * log_phi) if n > 2 else 1
    base = n * (n - 1) * h * (mean(np.exp(x - t)) ** 2 * other).sum()
    if n == 2:
        return float(math.sqrt(2) * base), 2e-13 * base + 2e-15 / n
    terms = np.array([mean(np.exp(2 * k * x - t - gammaln(k + 1))) for k in range(1, d + 1)])
    sums = _square_sums(n - 1, log_phi, terms)
    moments = [base]
    for k, row in enumerate(sums, 1):
        # For z > exp(45) use the leading integral to infinity: 0 <= 1-(1-y)_+^(2k-2) <= (2k-2)y
        # on [0,1] and <= (2k-1)y beyond. Relative correction <= 2(2k-1)/z < 3e-18.
        tail = 2 * k * (2 * k - 1) * np.exp(-np.maximum(x, 45))
        key = mean(np.where(x > 45, tail, t * hyp1f1(2, 2 * k + 1, -t)))
        moments.append(n * h * math.factorial(k) / math.factorial(2 * k) * (key @ row))
    poly = np.polynomial.Polynomial([-1 / 3, 2 / 3])
    series = sum(binom(0.5, k) * poly ** k for k in range(d + 1))
    value = float(math.sqrt(1.5) * (series.coef @ moments))
    return value, 6e-12 * value + 3e-15 / n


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
    claims' fixed-weight formulas run on it unchanged (`KEY`, `VARIANCE`), and `expect` averages a summed one exactly.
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
           v: np.ndarray | None = None) -> tuple[float, float]:
    """(E, its bound) of a summed `KeyPoly` over a row of ``gaussian`` N(0, sigma^2) keys then ``constant`` zero keys
    (per-key ``v``, ones if None)."""
    keys = gaussian + constant
    v = np.ones(keys) if v is None else np.asarray(v, dtype=float)
    if any(key[0] != (0, 0) for key in poly.terms):
        raise ValueError("expect reads a polynomial summed over the keys")
    degree = max((sum(factor[0] for factor in key[1]) for key in poly.terms), default=0)
    moments = row_moments(gaussian, constant, sigma, degree, sink)
    value = error = 0.0
    for key, coefficient in poly.terms.items():
        sums = key[1]
        for blocks in set_partitions(tuple(range(len(sums)))):
            for classes in itertools.product((False, True), repeat=len(blocks)):
                merged = [(sum(sums[i][0] for i in b), sum(sums[i][1] for i in b), c) for b, c in zip(blocks, classes)]
                parts = tuple(sorted((r for r, _, c in merged if not c and r), reverse=True))
                e = sum(r for r, _, c in merged if c)
                count = (_injective([j for _, j, c in merged if not c], v[:gaussian])
                         * _injective([j for _, j, c in merged if c], v[gaussian:]))
                if count:
                    value += coefficient * count * moments.table[parts, e]
                    error += abs(coefficient * count) * moments.bound[parts, e]
    return value, error


def _injective(powers, v) -> float:
    """Sum over injective maps of blocks to the keys of prod over blocks of v^power at the block's key (Moebius
    inversion over coarsenings)."""
    total = 0.0
    for merged in set_partitions(tuple(range(len(powers)))):
        total += mobius(merged) * math.prod(float((v ** sum(powers[i] for i in m)).sum()) for m in merged)
    return total
