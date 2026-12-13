"""The share of a weighted sum of rank-one maps that an isotropic gradient off their sum sees, over independent
uniform keys: an exact value enclosed with a certified bound (results/pro_answers/P473, refereed).

Keys u_1..u_n i.i.d. uniform on S^(N-1), weights r_s > 0, A = sum r^2, B = sum r, M = sum r_s u_s u_s^T,
h = sum r_s u_s:
    share = E[tr M^2 - |M h|^2 / |h|^2] / A = (T - Q) / A,  T = A + (B^2 - A) / N,
    Q = T / N + a sum_i r_i^2 [B K_i({i}) - d sum_(j != i) r_j K_i({i, j})],  a = (N - 1) / N, d = (N - 2) / N,
    K_i(J) = r_i / (N + 2) int_0^inf t phi_(N+4)(r_i t) prod_(l != i) phi_(N + 2 [l in J])(r_l t) dt,
phi_D(t) = 0F1(; D/2; -t^2/4), the first coordinate's characteristic function on S^(D-1) (answer, (2) and (4)).

Each integral is split at T. The tail uses Landau's |J_v(x)| <= 0.785746 x^(-1/3) (v >= 0; J. London Math. Soc. 61
(2000) 197-215), so |phi_D(t)| <= Gamma(D/2) 2^v 0.7858 t^(-v-1/3), v = D/2 - 1. [0, T] uses Gauss-Legendre on float
nodes: the integrand is entire and, by E X^(2k) <= (2k-1)!! / D^k on the sphere, bounded on the Bernstein ellipse by
|z| exp(sum_l r_l^2 Im(z)^2 / (2 D_l)); its Chebyshev coefficients are at most 2 M rho^-k, and the float rule's defect
on each T_k below 2m is computed exactly (rationals), so its error is the defects' and the truncation's sum (Trefethen,
ATAP Thm 8.1). The integrand at each node is the phi's Taylor series in `decimal`, each operation's rounding bounded.
"""
from __future__ import annotations

import math
from decimal import Decimal, getcontext, localcontext
from functools import lru_cache

import numpy as np

from .errors import DerivationError

LANDAU = 0.7858                 # an upper bound on Landau's 0.785746...
TARGET = 1e-13                  # each integral's error budget (relative to its scale)
TOLERANCE = 1e-6                # the share's enclosure width it must reach, relative
CUTOFF_LIMIT = 4000.0           # the largest split point T: beyond it the tail bound is too slow to reach TARGET
NODES_LIMIT = 512


def _tail(rates, cut: float) -> float:
    """A bound on int_cut^inf t prod_l min(1, L_l (r_l t)^-p_l) dt from the factors whose bound is below 1 at cut."""
    log_c, power = 0.0, 0.0
    for r, dim in rates:
        v = dim / 2 - 1
        log_l = math.lgamma(dim / 2) + v * math.log(2) + math.log(LANDAU) - (v + 1 / 3) * math.log(r)
        if log_l - (v + 1 / 3) * math.log(cut) < 0:
            log_c, power = log_c + log_l, power + v + 1 / 3
    return math.inf if power <= 2 else math.exp(log_c + (2 - power) * math.log(cut)) / (power - 2)


@lru_cache(maxsize=None)
def _defects(m: int) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """numpy's m-point Gauss-Legendre nodes and weights on [-1, 1] and an upper bound on |int T_k - sum w T_k(x)| for
    k < 2m, the rule's float nodes and weights read exactly, T_k by its recurrence at 60 digits: |T_k| <= 1 on
    [-1, 1], each step's rounding below 3 10^-59 (k^2 10^-58 over k steps), each product and partial sum one 10^-59."""
    nodes, weights = np.polynomial.legendre.leggauss(m)
    defects = []
    with localcontext() as ctx:
        ctx.prec = 60
        x, w = [Decimal(float(v)) for v in nodes], [Decimal(float(v)) for v in weights]
        weight = sum(abs(v) for v in w)
        prev, cur = [Decimal(1)] * m, list(x)
        for k in range(2 * m):
            t = prev if k == 0 else cur
            exact = Decimal(0) if k % 2 else Decimal(2) / (1 - k * k)
            defect = abs(exact - sum(wi * ti for wi, ti in zip(w, t)))
            defects.append(float(defect + weight * ((k + 1) ** 2 + 2 * m + 2) * Decimal(10) ** -57) * (1 + 1e-15))
            if k >= 1:
                prev, cur = cur, [2 * xi * c - p for xi, c, p in zip(x, cur, prev)]
    return tuple(nodes), tuple(weights), tuple(defects)


def _phi(dim: int, x: Decimal) -> tuple[Decimal, Decimal]:
    """phi_dim(x) by its Taylor series in the current decimal context and a bound on its error: truncated after the
    terms fall below 10^-prec of the largest and below it (alternating, decreasing: the next term bounds the rest), each
    term carrying 3k + 3 roundings of relative 10^(1 - prec)."""
    eps = Decimal(10) ** (1 - getcontext().prec)
    step, term, total, size, error, k = -x * x / 4, Decimal(1), Decimal(0), Decimal(0), Decimal(0), 0
    while True:
        total += term
        size = max(size, abs(term))
        error += abs(term) * (3 * k + 3) * eps
        nxt = term * step / ((Decimal(dim) / 2 + k) * (k + 1))
        if k > float(x) and abs(nxt) < abs(term) and abs(nxt) < size * eps:
            return total, error + abs(nxt) + (k + 2) * size * eps
        term, k = nxt, k + 1


def _quadrature(sets, budget: float):
    """One split point and Gauss-Legendre rule for the integrals int_0^inf t prod_l phi_(D_l)(r_l t) dt over each of
    ``sets`` (tuples of (r_l, D_l), the r's at most 1) within ``budget``: (cut, nodes, weights, the rule's error bound
    on [0, cut] per unit of the ellipse bound, which is common to the sets)."""
    cut = 1.0
    while max(_tail(rates, cut) for rates in sets) > budget / 2:
        cut *= 1.25
        if cut > CUTOFF_LIMIT:
            raise DerivationError(f"key_share: the integrals' tail bound does not reach {budget:g} below t = "
                                  f"{CUTOFF_LIMIT:g} (too few features to decay)")
    quadratic = max(sum(r * r / dim for r, dim in rates) for rates in sets)  # |integrand| <= |z| e^(q Im(z)^2 / 2)
    half = cut / 2
    best = None
    for y in (math.sqrt(2 * s / quadratic) for s in (0.25, 0.5, 1, 2, 4, 8, 16, 32)):
        rho = y / half + math.sqrt(1 + (y / half) ** 2)        # (rho - 1/rho) half / 2 = y
        bound = (half * (rho + 1 / rho) / 2 + half) * math.exp(quadratic * y * y / 2)
        m = max(2, math.ceil(math.log(64 * half * bound / (rho - 1) / budget) / (2 * math.log(rho))))
        floor = 8 * half * bound * 2.0 ** -52 / (1 - 1 / rho)          # the float nodes' defects, roughly
        if m <= NODES_LIMIT and (best is None or (floor, m) < (best[3], best[0])):
            best = (m, rho, bound, floor)
    if best is None:
        raise DerivationError(f"key_share: the integrals need more than {NODES_LIMIT} quadrature nodes")
    m, rho, bound, _ = best
    nodes, weights, defects = _defects(m)
    rule = half * (sum(2 * bound * rho ** -k * d for k, d in enumerate(defects))
                   + 4 * 2 * bound * rho ** (-2 * m) / (1 - 1 / rho))
    return cut, nodes, weights, rule


def _integrals(sets, budget: float) -> list[tuple[float, float]]:
    """Each of ``sets``' integrals (`_quadrature`) and a bound on its error. Each factor is tabulated once at the nodes
    in decimal (its argument r t rounded three times: |phi_D'(s)| <= s / D adds s^2 3 eps / D), then held in float
    with its error; products carry their errors exactly (err' = err (|f| + e) + |value| e) and (n + m + 4) u of the
    weighted absolute sum covers the float products and the sum. Float bounds are rounded up by 1 + 1e-12, which also
    covers underflow (`rule` >= ~1e-56 through the defects' floor; underflow is ~1e-320)."""
    cut, nodes, weights, rule = _quadrature(sets, budget)
    half, u = cut / 2, 2.0 ** -53
    digits = 30 + int(max(r for rates in sets for r, _ in rates) * cut / math.log(10))
    table = {}
    with localcontext() as ctx:
        ctx.prec = digits
        eps = Decimal(10) ** (1 - digits)
        ts = [Decimal(half) * (1 + Decimal(x)) for x in nodes]
        for r, dim in {f for rates in sets for f in rates}:
            values, errors = [], []
            for t in ts:
                arg = Decimal(r) * t
                f, e = _phi(dim, arg)
                values.append(float(f))
                errors.append(float(e + arg * arg * 3 * eps / dim) + abs(float(f)) * u)
            table[r, dim] = np.array(values), np.array(errors) * (1 + 1e-12)
    t = half * (1 + np.asarray(nodes))
    w = np.abs(np.asarray(weights))
    out = []
    for rates in sets:
        value, err = t.copy(), t * 2 * u
        for factor in rates:
            f, e = table[factor]
            value, err = value * f, err * (np.abs(f) + e) + np.abs(value) * e
        total = half * float(np.asarray(weights) @ value)
        bound = half * (w @ err + (len(rates) + len(nodes) + 4) * u * (w @ np.abs(value)))
        out.append((total, (bound + rule + _tail(rates, cut) + abs(total) * u) * (1 + 1e-12)))
    return out


@lru_cache(maxsize=4096)
def enclosure(rms: tuple[float, ...], features: int) -> tuple[float, float]:
    """[low, high] holding the share of ``rms`` (the weights r >= 0; a zero one adds nothing to M or h) over
    ``features`` (N >= 2) independent uniform keys (module docstring). Float sums of the r's and the combination below
    are covered by 8 n^2 u of their terms' absolute sum."""
    if features < 2 or not all(math.isfinite(x) and x >= 0 for x in rms):
        raise DerivationError(f"key_share: weights {rms} over {features} features (the result needs N >= 2, "
                              f"finite r >= 0)")
    present = [x for x in rms if x > 0]
    n = len(present)
    if n <= 1:
        return 0.0, 0.0                 # the projection removes the one source
    r = [math.ldexp(x, -math.frexp(max(present))[1]) for x in present]     # scale-free: exact unless subnormal
    if min(r) < 2.0 ** -1022:
        raise DerivationError(f"key_share: weights {rms} span more than float's normal range")
    N = features
    A, B = sum(x * x for x in r), sum(r)
    total = A + (B * B - A) / N
    a, d = (N - 1) / N, (N - 2) / N
    own = [tuple((r[l], N + 4 if l == i else N) for l in range(n)) for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(n) if j != i]
    paired = [tuple((r[l], N + 4 if l == i else N + 2 if l == j else N) for l in range(n)) for i, j in pairs]
    values = _integrals(own + paired, TARGET * (N + 2) / B)
    q, err = total / N, 0.0
    size = total + abs(q)
    for i, (k, e) in enumerate(values[:n]):
        c = a * r[i] ** 3 * B / (N + 2)
        q, err, size = q + c * k, err + c * e, size + abs(c * k)
    for (i, j), (k, e) in zip(pairs, values[n:]):
        c = a * d * r[i] ** 3 * r[j] / (N + 2)
        q, err, size = q - c * k, err + c * e, size + abs(c * k)
    share = (total - q) / A
    slack = (err / A + 8 * n * n * 2.0 ** -52 * size / A) * (1 + 1e-12)      # float arithmetic above
    return share - slack, share + slack


def key_share(rms, features: int) -> float:
    """The share (module docstring) of weights ``rms`` over ``features`` independent uniform keys: its certified
    enclosure's midpoint, refused where wider than `TOLERANCE` of it (in practice below about 9 features, where the
    Bessel tail decays slowly, or beside a much smaller weight, whose integrals need more nodes: (1, 0.1) at 16
    features, (1, 1e-3) at 256)."""
    low, high = enclosure(tuple(float(x) for x in rms), int(features))
    if not high - low <= TOLERANCE * abs(high + low) / 2:
        raise DerivationError(f"key_share: enclosed only in [{low:.12g}, {high:.12g}]")
    return (low + high) / 2
