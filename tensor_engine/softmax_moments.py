"""Exact softmax moments under i.i.d. Gaussian scores, each certified to `RTOL` relative.

A row's weights are p_k = e^{s_k} / Z, Z = sum_k e^{s_k} + C + B: Gaussian scores s ~ N(0, sigma^2) i.i.d., C constant
keys (score 0, common weight c = 1 / Z) and an optional sink B = e^beta (in Z, its weight dropped); D = C + B. With
1 / Z^m = Gamma(m)^-1 int_0^inf t^{m-1} e^{-tZ} dt and independence,

    E[q_1^l_1 .. q_s^l_s c^e] = Gamma(m)^-1 int_R e^{mu - e^u D} prod_i F_l_i(e^u) F_0(e^u)^{n-s} du,

m = sum l + e, F_a(t) = E e^{a s - t e^s}: a 1-D outer integral of powers of 1-D Gaussian integrals (`row_moments`).
Two rows whose logits are rho-correlated entry by entry give a 2-D outer integral (`overlap`).

Certificate: every returned bound holds |value - exact| and is <= `RTOL` |value|; a moment that cannot be certified so
(an invalid, negative or non-finite bound included) raises `DerivationError`. Equation numbers are those of the refereed
answer `pro_answers/p120.txt`. Strip lemma (Trefethen & Weideman 2014, Thm 5.1): the trapezoid rule's error on R is
<= 2M / (e^{2 pi b / h} - 1) for f analytic on |Im| < b with int |f(x + iy)| dx <= M there.
* Inner (`row_moments`): per key the trapezoid in z = s / sigma, step k (a power of 2) with per-factor bound
  delta = 2 e^{b^2/2} / (e^{2 pi b / k} - 1) <= cos(THETA)^m RTOL / (16 n), b = min(THETA / sigma, 2 pi / k) (on
  |Im s| <= THETA, Re Z >= cos THETA Z), nodes on [-T_-, T_+] with mass t outside, normalised. Discretisation (21):
  relative alpha = cos(THETA)^-m ((1 + delta)^n - 1) on the infinite lattice; normalisation: each key's kept lattice
  mass lies in [1 - delta - t, 1 + delta]. Truncation, the tighter valid one of: relative, per key given the others
  (`_tails`: (24) and (26), the latter extended to a key with exponent l > 0), summed over keys; or absolute (22),
  (sum t) (1 + delta)^{n-1} (the integrand is <= 1). Base nodes: |z| <= max(`REACH`, the z leaving mass
  RTOL / (16 n^{degree+1})). A moment they do not certify is redone with its selected keys' factors on nodes reaching
  l sigma past the right margin (24), if that grid has at most `BUDGET` cells; otherwise it raises.
* Outer: the inner-discretised integrand is a positive combination of e^{mu - e^u Z(w)}, so on |Im u| <= `BETA` its
  modulus is <= cos(BETA)^-m times itself shifted: relative 2 cos(BETA)^-m / (e^{2 pi BETA / h} - 1) (27). Every Z(w)
  lies in [sum e^{-sigma T_-} + D, sum e^{sigma T_+} + D], so the cut nodes cost, relative per configuration, a
  regularised incomplete gamma function on either side (28, `TAIL` each).
* `overlap`: per entry a shared w (n keys, each moving both rows) and private y, y' (2n keys), strips sequential: the
  y rule at real w gives alpha_y = cos(THETA)^-2 ((1 + delta_y)^{2n} - 1), the w rule on those positive sums
  alpha_w = cos(THETA)^-2 ((1 + delta_w)^n - 1), together (1 + alpha_w)(1 + alpha_y) - 1, each strip within THETA;
  truncation absolute (22) (sum_e p_e p'_e <= 1); outer (43) on two coordinates, the cut relative; the K tables carry
  relative errors up to `CAP` and the rest absolutely; a cell whose log error reaches 1 counts by an upper bound.
* Rounding: a node score is j times an exact step (one rounding, read as an argument error); each term's relative
  rounding error is bounded from its arguments' sizes (float64, elementary functions accurate to 1 ulp: not checked);
  a sum of N positive terms adds (16 + log2 N) eps (numpy's pairwise sum), a matrix product (N + 2) eps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import erfc, erfcinv, erfcx, gammainc, gammaincc, gammaln, logsumexp

from .errors import DerivationError

RTOL = 1e-10        # what every moment must certify, relative
THETA = 1.0         # inner strip half-width in score units: each key's exponential scaled by cos THETA there
BETA = 1.2          # outer strip half-width in u = ln t
STEP = 3 / 16       # outer step in u (exact in binary)
REACH = 14.0        # `row_moments`' base inner nodes |z| <= REACH
TAIL = RTOL / 64    # outer truncation bound per side, relative
BUDGET = 1 << 31    # the most grid cells a widened `row_moments` pass may cost
REFINE = 64         # the finest outer-lattice refinement `overlap` aligns its shared nodes to
RHO_SLACK = 1e-12   # how far a correlation may pass 1 by rounding
EPS = np.finfo(float).eps
TINY = np.finfo(float).tiny


@dataclass(frozen=True)
class Certified:
    """A value and a bound on its distance to the exact one."""
    value: float
    bound: float


def _certify(what: str, value: float, bound: float) -> Certified:
    if not (math.isfinite(bound) and 0 <= bound <= RTOL * abs(value)):
        raise DerivationError(f"{what}: the quadrature certifies only {bound:.3g} about {value:.6g}")
    return Certified(value, bound)


def _gamma(z):
    """A sum of ``z`` positive terms' rounding: (16 + log2 z) eps."""
    return (16 + math.log2(max(z, 2))) * EPS


def _tolerance(count: int, m: int) -> float:
    """The per-factor discretisation bound for ``count`` keys of a degree-m moment: alpha <= ~RTOL / 16."""
    return math.cos(THETA) ** m * RTOL / (16 * count)


def _reach(tail: float) -> float:
    """The z with erfc(z / sqrt 2) = ``tail``: nodes to |z| <= it leave mass <= tail outside."""
    return math.sqrt(2) * float(erfcinv(max(tail, TINY)))


@dataclass(frozen=True)
class _Inner:
    """A normalised trapezoid rule for E f(sigma z), z ~ N(0, 1): the nodes' scores sigma z_j, log nu_j and a bound on
    its rounding, the per-factor discretisation bound d, the node reach (T_-, T_+) in z and the mass t beyond it."""
    scaled: np.ndarray
    log_nu: np.ndarray
    log_nu_err: np.ndarray
    d: float
    reach: tuple
    tail: float


POINT = _Inner(np.zeros(1), np.zeros(1), np.zeros(1), 0.0, (math.inf, math.inf), 0.0)    # sigma = 0: exact


def _discretisation(sigma: float, k: float) -> float:
    """d for step k in z at score RMS sigma: strip b = min(THETA / sigma, 2 pi / k) (the Gaussian's growth balanced)."""
    b = min(THETA / sigma, 2 * math.pi / k)
    return 2 * math.exp(b * b / 2) / math.expm1(2 * math.pi * b / k)


def _rule(k: float, scaled_step: float, d: float, left: float, right: float) -> _Inner:
    """Nodes z_j = j k on [-left, right] (outward to the lattice), with scores j ``scaled_step`` (exact: a power of 2 times
    an exact step)."""
    index = np.arange(-math.ceil(left / k), math.ceil(right / k) + 1)
    z = k * index
    log_s = float(logsumexp(-z * z / 2))
    err = 2 * EPS * (z * z / 2 + abs(log_s) + 1) + _gamma(len(z))
    lo, hi = -float(z[0]), float(z[-1])
    tail = float(erfc(lo / math.sqrt(2)) + erfc(hi / math.sqrt(2))) / 2
    return _Inner(scaled_step * index, -z * z / 2 - log_s, err, d, (lo, hi), tail)


def _step(sigma: float, tol: float) -> float:
    """The largest power-of-2 step in z with d <= ``tol``."""
    k = 1.0
    while _discretisation(sigma, k) > tol:
        k /= 2
    return k


@lru_cache(maxsize=None)
def _inner(sigma: float, tol: float, left: float, right: float) -> _Inner:
    """The rule at score RMS sigma with d <= ``tol`` on [-left, right]."""
    if sigma == 0:
        return POINT
    k = _step(sigma, tol)
    return _rule(k, sigma * k, _discretisation(sigma, k), left, right)      # sigma k: exact (k a power of 2)


CHUNK = 1 << 21     # grid entries per block


def _blocks(rows: int, columns: int):
    size = max(1, CHUNK // columns)
    return (slice(i, min(i + size, rows)) for i in range(0, rows, size))


def _factors(inner: _Inner, u: np.ndarray, powers, hat: bool = False) -> dict:
    """{a: (log F_a(e^u), bound on its rounding)} for a in ``powers``, F_a(t) = sum_j nu_j e^{a s_j - t e^{s_j}} (``hat``:
    times t^a, i.e. e^{a v - e^v} at v = u + s_j); F_0 as log1p(-H), H = sum nu (1 - e^{-e^v}) a positive sum, where
    H <= 1/2, else the direct log-sum."""
    s = inner.scaled
    out = {a: (np.empty(len(u)), np.empty(len(u))) for a in powers}
    nu = np.exp(inner.log_nu)
    for b in _blocks(len(u), len(s)):
        ub = u[b]
        v = np.minimum(ub[:, None] + s[None, :], 600.0)     # beyond, e^{-e^v} underflows: the term is 0 either way
        ev = np.exp(v)
        # an argument's rounding: log nu, a s (or a v), e^v (relative eps (|v| + 1))
        base = inner.log_nu_err + EPS * ev * (np.abs(ub)[:, None] + 2 * np.abs(s) + 2)
        for a in powers:
            shift = a * (v if hat else s[None, :])
            arg = inner.log_nu[None, :] + shift - ev
            err = base + EPS * (np.abs(shift) * 2 + 3 * np.abs(arg)) + EPS
            top = arg.max(axis=1, keepdims=True)
            w = np.exp(arg - top)
            total = w.sum(axis=1)
            # an underflowed term is below 1e-300 of the largest
            out[a][0][b] = np.log(total) + top[:, 0]
            out[a][1][b] = (w * err).sum(axis=1) / total + _gamma(len(s)) + 2 * EPS + len(s) * 1e-300
        if 0 not in powers:
            continue
        term = nu[None, :] * -np.expm1(-ev)
        h = term.sum(axis=1)
        # relative rounding of the positive sum H, and its underflowed terms (each below TINY) as an absolute part
        rho = (term * (inner.log_nu_err + EPS * (np.abs(v) + 4))).sum(axis=1) / np.where(h > 0, h, 1.0) + _gamma(len(s))
        small = h <= 0.5
        clipped = np.minimum(h, 0.5)
        log_h = np.log1p(-clipped)
        loss = (rho * clipped + len(s) * TINY) / (1 - clipped) + EPS * (np.abs(log_h) + clipped)
        out[0][0][b] = np.where(small, log_h, out[0][0][b])
        out[0][1][b] = np.where(small, loss, out[0][1][b])
    return out


def _span(log_inf: float, log_sup: float, m: int) -> tuple[int, int, float]:
    """(first, last outer node index, the cut nodes' relative bound) for degree-m moments of rows whose Z lies in
    [e^log_inf, e^log_sup]."""
    # left: P(m, e^u Z_sup) <= (e^u Z_sup)^m / m!, also within the rising part (e^u Z_sup <= m)
    x = min(math.exp((math.log(TAIL) + gammaln(m + 1)) / m), float(m))
    first = math.floor((math.log(x) - log_sup) / STEP)
    # right: Q(m, e^u Z_inf), within the falling part
    y = float(m)
    while gammaincc(m, y) > TAIL:
        y *= 1.25
    last = math.ceil((math.log(y) - log_inf) / STEP)
    left = gammainc(m, math.exp(first * STEP + log_sup))
    right = gammaincc(m, math.exp(last * STEP + log_inf))
    return first, last, float(left + right)


def _outer_bound(m: int) -> float:
    return 2 * math.cos(BETA) ** -m / math.expm1(2 * math.pi * BETA / STEP)


def _close(value: float, rounding: float, outer: float, rel: float, absolute: float) -> float:
    """The total bound from the computed sum's rounding, the outer relative error (discretisation and cut nodes) and the
    inner one (relative and absolute parts); infinite unless outer, rel < 1."""
    if not (0 <= outer < 1 and 0 <= rel < 1 and absolute >= 0):
        return math.inf
    exact_inner = (value + rounding) / (1 - outer)                  # bounds the inner-discretised integral
    exact = (exact_inner + absolute) / (1 - rel)                    # bounds the moment
    return rounding + outer * exact_inner + rel * exact + absolute


def _inner_error(alpha: float, low: float, high: float, gamma: float, eta: float) -> list[tuple[float, float]]:
    """The (relative, absolute) inner errors of a normalised tensor rule: discretisation alpha, total kept mass in
    [e^low, e^high] (logs), relative truncation gamma or absolute eta; one pair per valid truncation bound."""
    if not alpha < 1:
        return [(math.inf, math.inf)]
    rise = math.expm1(math.log1p(alpha) - low)
    out = [(max(rise, -math.expm1(math.log1p(-alpha) - high)), eta * math.exp(-high))]
    if gamma < 1:
        out.append((max(rise, -math.expm1(math.log1p(-gamma) + math.log1p(-alpha) - high)), 0.0))
    return out


def _tail(reach: float, shift: float) -> float:
    """One-sided tail beyond ``reach`` of the lattice normal shifted ``shift`` toward it, before / (1 - d)."""
    return float(erfc((reach - shift) / math.sqrt(2))) / 2 if reach >= shift else math.inf


def _tails(lo: float, hi: float, a: int, m: int, flat: float, sigma: float) -> float:
    """A key's tilted mass outside [-lo, hi] given the other keys, f(z) = e^{a sigma z} / (A + e^{sigma z})^m, A >= D:
    right, f e^{-a sigma z} decreases (24); left, the tighter of f e^{(m - a) sigma z} increasing (24) and, on z <= 0,
    f within (1 + 1/D)^m of e^{a sigma z} A^-m: lattice sums against Gaussian integrals give
    (1 + 1/D)^m erfc((lo + a sigma) / sqrt 2) / erfc(a sigma / sqrt 2) ((26) at a = 0)."""
    left = _tail(lo, (m - a) * sigma)
    if flat:
        x0, x1 = a * sigma / math.sqrt(2), (lo + a * sigma) / math.sqrt(2)
        ratio = math.exp(m * math.log1p(1 / flat) + math.log(erfcx(x1) / erfcx(x0)) + x0 * x0 - x1 * x1)
        left = min(left, max(ratio, TINY))                          # an underflowed ratio is below TINY
    return _tail(hi, a * sigma) + left


def _truncation(base: _Inner, wide: dict, n: int, parts: tuple, m: int, flat: float, sigma: float) -> float:
    """gamma of (24), (26): the tilted law's mass beyond the nodes, summed over keys (``wide``: a selected key's rule
    by exponent)."""
    total = (n - len(parts)) * _tails(*base.reach, 0, m, flat, sigma)
    total += sum(_tails(*wide[a].reach, a, m, flat, sigma) for a in parts)
    return total / (1 - base.d)


def _row_bounds(base: _Inner, wide: dict, n: int, parts: tuple, m: int, flat: float, sigma: float):
    """The inner errors of one moment (`_inner_error`), and its configurations' Z range (logs)."""
    d, s = base.d, len(parts)
    rules = [wide[a] for a in parts]
    alpha = math.cos(THETA) ** -m * math.expm1(n * math.log1p(d))
    low = (n - s) * math.log1p(-d - base.tail) + sum(math.log1p(-d - r.tail) for r in rules)
    high = n * math.log1p(d)
    eta = ((n - s) * base.tail + sum(r.tail for r in rules)) * math.exp((n - 1) * math.log1p(d))
    errors = _inner_error(alpha, low, high, _truncation(base, wide, n, parts, m, flat, sigma), eta)
    flat_log = [math.log(flat)] if flat else []
    rest = [math.log(n - s)] if n > s else []
    log_inf = float(np.logaddexp.reduce([x - base.reach[0] * sigma for x in rest]
                                        + [-r.reach[0] * sigma for r in rules] + flat_log))
    log_sup = float(np.logaddexp.reduce([x + base.reach[1] * sigma for x in rest]
                                        + [r.reach[1] * sigma for r in rules] + flat_log))
    return errors, log_inf, log_sup


def _row_pass(n: int, flat: float, sigma: float, live: list, base: _Inner, wide: dict) -> dict:
    """{(parts, e): (value, bound)} for ``live`` moments: F_0 on ``base``, F_a (a >= 1) on ``wide[a]``; raises past
    `BUDGET` grid cells."""
    bounds = {}
    for parts, e in live:
        m = sum(parts) + e
        errors, log_inf, log_sup = _row_bounds(base, wide, n, parts, m, flat, sigma)
        bounds[parts, e] = (errors, _span(log_inf, log_sup, m))
    first = min(span[0] for _, span in bounds.values())
    last = max(span[1] for _, span in bounds.values())
    u = STEP * np.arange(first, last + 1)
    groups = {}
    for a in sorted({a for parts, _ in live for a in parts}):
        groups.setdefault(id(wide[a]), (wide[a], []))[1].append(a)
    cells = len(u) * (len(base.scaled) + sum(len(rule.scaled) for rule, _ in groups.values()))
    if cells > BUDGET:
        raise DerivationError(f"softmax moments {live} of {n} keys at score RMS {sigma}: certifying them needs "
                              f"{cells:.3g} grid cells (budget {BUDGET})")
    logs = _factors(base, u, [0])
    for rule, powers in groups.values():
        logs.update(_factors(rule, u, powers))
    spread = np.exp(np.minimum(u, 700.0)) * flat if flat else np.zeros_like(u)   # e^u (C + B); u > 700 only when flat = 0
    out = {}
    for (parts, e), (errors, (_, _, cut)) in bounds.items():
        m, rest = sum(parts) + e, n - len(parts)
        log_w = m * u - spread - gammaln(m) + rest * logs[0][0]
        err = rest * logs[0][1] + EPS * (m * np.abs(u) + 2 * spread + 2 * abs(gammaln(m)) + 4 * np.abs(log_w))
        for a in parts:
            log_w = log_w + logs[a][0]
            err = err + logs[a][1] + EPS * np.abs(logs[a][0])
        top = log_w.max()
        w = np.exp(log_w - top)
        value = math.exp(top) * STEP * float(w.sum())
        rounding = math.exp(top) * STEP * float((w * np.expm1(np.minimum(err, 700.0))).sum()) + _gamma(len(u)) * value
        outer = _outer_bound(m) + cut
        out[parts, e] = (value, min(_close(value, rounding, outer, rel, absolute) for rel, absolute in errors))
    return out


def _partitions(n: int, largest: int | None = None):
    """Every partition of ``n`` into parts, descending."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in _partitions(n - first, first):
            yield (first,) + rest


@lru_cache(maxsize=None)
def row_moments(gaussian: int, constant: int, score_rms: float, degree: int,
                sink: float | None = None) -> dict:
    """{(l descending, e): Certified E[q_1^l_1 .. q_s^l_s c^e]} up to ``degree``: q the weights of distinct Gaussian keys,
    c the constant keys' common weight; 0 where the row has fewer than s Gaussian keys or no constant key."""
    if not (gaussian >= 0 and constant >= 0 and score_rms >= 0 and math.isfinite(score_rms)):
        raise DerivationError(f"softmax moments: {gaussian} + {constant} keys at score RMS {score_rms}")
    if sink is not None and sink > 700:
        raise DerivationError(f"softmax moments: a sink logit {sink} overflows e^sink")
    flat = constant + (0.0 if sink is None else math.exp(sink))
    keys = [(parts, e) for total in range(degree + 1) for e in range(total + 1) for parts in _partitions(total - e)]
    out = {}
    live = []
    for parts, e in keys:
        if len(parts) > gaussian or (e and not constant):
            out[parts, e] = Certified(0.0, 0.0)
        elif not parts and not e:
            out[parts, e] = Certified(1.0, 0.0)
        elif score_rms == 0 or gaussian == 1 and not flat:       # uniform weights, or one weight 1
            z = gaussian + flat
            value = z ** -(sum(parts) + e)
            out[parts, e] = Certified(value, 8 * EPS * value)
        else:
            live.append((parts, e))
    if not live:
        return out
    if gaussian == 0:       # no Gaussian key: c = 1 / (C + B) exactly
        for parts, e in live:
            value = flat ** -e
            out[parts, e] = Certified(value, 8 * EPS * value)
        return out
    sigma = float(score_rms)
    # (22) at most RTOL / 16 of a moment as small as n^-degree
    reach = max(REACH, _reach(math.exp(math.log(RTOL / 16) - (degree + 1) * math.log(gaussian))))
    base = _inner(sigma, _tolerance(gaussian, degree), reach, reach)
    results = _row_pass(gaussian, flat, sigma, live, base, dict.fromkeys(range(1, degree + 1), base))
    redo = [(p, e) for (p, e), (value, bound) in results.items() if p and not bound <= RTOL * value]
    if redo:
        # (24) for the selected keys' right tails (exponent a: dominated a sigma out), their left ones as `_tails` allows;
        # each of <= degree selected keys' shifted tails RTOL / (32 degree), the left D-bound RTOL / (64 degree)
        margin = _reach(RTOL / (32 * degree))
        k = _step(sigma, _tolerance(gaussian, degree))
        wide = {}
        for a in range(1, degree + 1):
            left = reach if _tails(reach, math.inf, a, degree, flat, sigma) <= RTOL / (64 * degree) else \
                (degree - a) * sigma + margin
            wide[a] = _rule(k, sigma * k, base.d, left, a * sigma + margin)
        results.update(_row_pass(gaussian, flat, sigma, redo, base, wide))
    for key, (value, bound) in results.items():
        out[key] = _certify(f"softmax moment {key} of {gaussian} + {constant} keys at score RMS {score_rms}",
                            value, bound)
    return out


def sum_p2(keys: int, score_rms: float) -> Certified:
    """E sum_k p_k^2 over a row of ``keys`` i.i.d. Gaussian scores."""
    m = row_moments(keys, 0, score_rms, 2)[(2,), 0]
    return Certified(keys * m.value, keys * m.bound)


def _shared_rule(sigma: float, tol: float, reach: float) -> _Inner:
    """The shared coordinate's rule: nodes on the outer lattice STEP / M (M a power of 2 up to `REFINE`) when that
    meets ``tol``, so every u + node score is a lattice point; else `_inner`'s."""
    if sigma == 0:
        return POINT
    for refine in (2 ** i for i in range(REFINE.bit_length())):
        k = STEP / (refine * sigma)
        if _discretisation(sigma, k) <= tol:
            return _rule(k, STEP / refine, _discretisation(sigma, k), reach, reach)
    return _inner(sigma, tol, reach, reach)


CAP = 2.0 ** -40     # `overlap`'s table errors: relative up to CAP, the rest absolute


def _table(x: np.ndarray, miss: np.ndarray) -> tuple:
    """(values, relative errors <= `CAP`, absolute rest) of a table with error bounds ``miss``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(x > 0, np.minimum(miss / x, CAP), 0.0)
    return x, r, miss - r * x


def _contract(a: tuple, b: tuple, nu: np.ndarray):
    """sum_j nu_j a_ij b_kj and a bound on its error. a, b: gathered tables (values in [0, 1], as their exact ones;
    relative error by row; sum_j nu_j of the absolute rest by row; largest value by row). With |a~ - a| <= r a + g:
    |a~ b~ - a b| <= a b ((1 + r_a)(1 + r_b) - 1) + g_a + a (1 + r_a) g_b, so the rests enter by row sums."""
    (x, rx, gx, mx), (y, ry, gy, _) = a, b
    value = (x * nu) @ y.T
    rel = (1 + rx[:, None]) * (1 + ry[None, :]) * (1 + (x.shape[1] + 2) * EPS) - 1
    return value, rel * value + gx[:, None] + (1 + rx[:, None]) * mx[:, None] * gy[None, :]


def _overlap_sum(n: int, sw: float, sy: float, sign: int, reach: float):
    """(value, bound) of E sum_e p_e p'_e with inner nodes |z| <= ``reach``. Inner error, sequentially: the y rule at real
    w (a moment of 2n keys at real shared scores: alpha_y), then the w rule on the resulting positive y sums (n keys,
    each shift moving both rows' scores: alpha_w); the two compose to (1 + alpha_w)(1 + alpha_y) - 1, so each strip
    alone stays within THETA."""
    shared = _shared_rule(sw, _tolerance(n, 2), reach)
    own = _inner(sy, _tolerance(2 * n, 2), reach, reach)
    radius = float(np.abs(shared.scaled).max() + np.abs(own.scaled).max())
    first, last, cut = _span(math.log(n) - radius, math.log(n) + radius, 1)
    u = STEP * np.arange(first, last + 1)
    s = shared.scaled
    points = np.unique(np.concatenate([np.unique(np.add.outer(u[b], t * s)) for t in {1, sign}
                                       for b in _blocks(len(u), len(s))]))
    tables = _factors(own, points, [0, 1], hat=True)                # log B_0 and log of e^v B_1 at v = u + w score
    # a point off the outer lattice STEP / REFINE (the shared rule unaligned) is u + w score rounded once, an argument
    # error eps |v| moving log B_a by at most (1 + e^{v + max own score}) times it
    grid = STEP / REFINE
    off = np.round(points / grid) * grid != points
    shift = np.where(off, EPS * np.abs(points) * (1 + np.exp(np.minimum(points + float(np.abs(own.scaled).max()),
                                                                          700.0))), 0.0)
    tables = {a: (log, err + shift) for a, (log, err) in tables.items()}
    # each table's error from its log's bound (B's also from the exp's rounding; H_B = 1 - B_0 = -expm1(log B_0) is not
    # rounded by it); where the log's bound passes 1/2 (e^{-e^v} at huge e^v), the value or its exact bound at the
    # lowest node v_min; underflow below TINY
    v_min = np.minimum(points - float(np.abs(own.scaled).max()), 700.0)
    upper = (np.exp(-np.exp(v_min)), np.where(v_min >= 1, np.exp(v_min - np.exp(v_min)), 1.0))
    (log_b0, err_b0), (log_b1, err_b1) = tables[0], tables[1]
    e0 = -np.expm1(log_b0)

    def error(x, err, top, rounded):
        coarse = ~(err < 0.5)
        return np.where(coarse, np.maximum(x, top), x * np.expm1(np.where(coarse, 0.0, err) + rounded)) + 2 * TINY

    b0, b1 = np.exp(log_b0), np.exp(log_b1)
    tabs = (_table(b1, error(b1, err_b1, upper[1], 2 * EPS)), _table(b0, error(b0, err_b0, upper[0], 2 * EPS)),
            _table(e0, error(b0, err_b0, upper[0], 0.0) + EPS * e0))
    nu = np.exp(shared.log_nu)

    def gather(rows, t):
        index = np.searchsorted(points, np.add.outer(u[rows], t * s))
        return [(x[index], r[index].max(axis=1), (g[index] * nu).sum(axis=1), x[index].max(axis=1))
                for x, r, g in tabs]

    blocks = list(_blocks(len(u), max(len(s), math.isqrt(CHUNK))))     # gathers and products: <= CHUNK entries each
    parts = []          # per block: (scale, sum, error), cells off by a factor e or more counted by their upper bound
    for i in blocks:
        b1i, b0i, e0i = gather(i, 1)
        mass = (e0i[0] * nu).sum(axis=1)[:, None]
        mass_err = mass * (e0i[1][:, None] + _gamma(len(nu))) + e0i[2][:, None]
        for k in blocks:
            b1k, b0k, e0k = gather(k, sign)
            hat, hat_err = _contract(b1i, b1k, nu)                               # e^{u + v} K_1
            cross, cross_err = _contract(b0i, e0k, nu)
            h_k = mass + cross                                                   # 1 - K_0, a positive sum
            h_err = mass_err + cross_err + EPS * h_k
            direct, direct_err = _contract(b0i, b0k, nu)
            small = h_k <= 0.25
            clipped = np.minimum(h_k, 0.25)
            k0_up = np.minimum(1.0, np.where(small, 1 - np.maximum(h_k - h_err, 0.0), direct + direct_err))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                log_k0 = np.where(small, np.log1p(-clipped), np.log(direct))
                rel_k0 = np.where(small, h_err / (1 - clipped - np.minimum(h_err, 0.5)), _loss(direct_err / direct))
                log_w = np.log(hat) + (n - 1) * log_k0
                err = _loss(hat_err / hat) + (n - 1) * (rel_k0 + EPS * np.abs(log_k0)) + 4 * EPS * np.abs(log_w)
                ceiling = np.log(hat + hat_err) + (n - 1) * np.log(k0_up)       # the cell's exact value at most
                ceiling += 4 * EPS * np.abs(ceiling)
            fine = np.isfinite(log_w) & (err < 1)
            top = float(np.max(np.where(fine, log_w, ceiling)))
            if math.isnan(top):
                raise DerivationError(f"softmax overlap of {n} logits: a cell's bound is not a number")
            if top > -np.inf:
                w = np.exp(np.where(fine, log_w - top, -np.inf))
                miss = np.where(fine, w * np.expm1(np.where(fine, err, 0.0)), np.exp(ceiling - top))
                parts.append((top, float(w.sum()), float(miss.sum())))
    if not parts:
        raise DerivationError(f"softmax overlap of {n} logits: every cell underflows")
    top = max(p[0] for p in parts)
    scale = math.exp(top) * STEP * STEP
    value = scale * sum(math.exp(t - top) * v for t, v, _ in parts)
    rounding = scale * sum(math.exp(t - top) * r for t, _, r in parts) + (_gamma(len(u) ** 2) + 2 * EPS) * value
    alpha_w = math.cos(THETA) ** -2 * math.expm1(n * math.log1p(shared.d))
    alpha_y = math.cos(THETA) ** -2 * math.expm1(2 * n * math.log1p(own.d))
    low = n * math.log1p(-shared.d - shared.tail) + 2 * n * math.log1p(-own.d - own.tail)
    high = n * math.log1p(shared.d) + 2 * n * math.log1p(own.d)
    # (22) over the 3n keys: one key's outside mass times the others' full lattice mass
    eta = (n * shared.tail / (1 + shared.d) + 2 * n * own.tail / (1 + own.d)) * math.exp(high)
    (rel, absolute), = _inner_error((1 + alpha_w) * (1 + alpha_y) - 1, low, high, math.inf, eta)
    one = _outer_bound(1)
    outer = one * (2 + one) + 2 * (1 + STEP / math.e) * cut          # (43); a cut side times the other's full sum
    return n * value, n * _close(value, rounding, outer, rel, absolute / n)  # eta bounds sum_e p_e p'_e


def _loss(r):
    """A bound on |log x - log x~| when |x - x~| <= r x~ (infinite at r >= 1)."""
    return np.where(r < 1, -np.log1p(-np.minimum(r, 1 - EPS)), np.inf)


@lru_cache(maxsize=None)
def overlap(n: int, score_rms: float, rho: float) -> Certified:
    """E sum_e p_e p'_e for two rows of n Gaussian logits of RMS ``score_rms`` correlated ``rho`` entry by entry: logits
    sigma_w w + sigma_y y and sign(rho) sigma_w w + sigma_y y' (sigma_w^2 = |rho| sigma^2, sigma_y^2 = (1 - |rho|) sigma^2),
    w shared per entry. Per entry, K_a(t, t') = E_w[B_a(t e^{sigma_w w}) B_a(t' e^{sign sigma_w w})] with B_a 1-D in y,
    tabulated once at the distinct u + w scores (few when the w nodes' scores lie on the outer lattice), so K is a
    blocked matrix product (p120 3.2: cubic in the node counts), memory bounded by `CHUNK`. The nodes' reach is set for
    the absolute truncation (22) at a value of 1 / n (a lower bound for rho >= 0, p120 eq. 58), redone once for the
    value found when that does not certify. |rho| may pass 1 by `RHO_SLACK` (rounding)."""
    if not (n >= 1 and score_rms >= 0 and math.isfinite(score_rms)):
        raise DerivationError(f"softmax overlap: {n} logits at RMS {score_rms}")
    if not abs(rho) <= 1 + RHO_SLACK:
        raise DerivationError(f"softmax overlap: correlation {rho} is not in [-1, 1]")
    rho = max(-1.0, min(1.0, rho))
    if n == 1:
        return Certified(1.0, 0.0)
    if score_rms == 0:
        return Certified(1.0 / n, EPS / n)
    sw, sy = score_rms * math.sqrt(abs(rho)), score_rms * math.sqrt(1.0 - abs(rho))
    sign = 1 if rho >= 0 else -1
    # (22) over 3n keys at most RTOL / 64 of the value 1 / n; on the retry RTOL / 128 of the value found
    value, bound = _overlap_sum(n, sw, sy, sign, _reach(RTOL / (64 * 3 * n * n)))
    if not bound <= RTOL * value and 0 < value < 1 / n:
        value, bound = _overlap_sum(n, sw, sy, sign, _reach(RTOL * value / (128 * 3 * n)))
    return _certify(f"softmax overlap of {n} logits at RMS {score_rms}, correlation {rho}", value, bound)
