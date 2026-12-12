"""E tr(J C J C) for a softmax over m slots whose logits are read through a Gaussian chain of their shared input, as a
certified enclosure: P471's exact reduction (results/pro_answers/P471, refereed) evaluated by P475's certificate
(results/pro_answers/P475, refereed with corrections C1-C4).

Setting (P471): C = L L^T, the slots' normalised Gram through K fresh Gaussian maps of widths w_1..w_K (the source
first), z = sigma L g with g ~ N(0, I), p = softmax(z), J = diag(p) - p p^T.
Reduction (P471 (22)-(27)): E = sum over chi laws d_j = w_j + 2 b_j + 2q of E_t G_d(p), t = sigma prod chi_(d_j) /
sqrt(w_j), each G_d a symmetric polynomial of degree <= 8 with exact rational coefficients (sigma^(2q) and the chi
size-biasing factors folded in). Not P471's compressed (29): its shifts reach 20 at K = 3 (C3).
Certificate (P475 2.2-2.4): each G_d as degree-8 symmetric Bernstein coefficients b (exact, rounded once: C1), E_t G_d =
sum_lam b_lam Pbar_lam over the 22 multinomial patterns, Pbar the pattern probabilities under the chi law: a lattice law
of log t (2.3) mixing conditional probabilities P(T) at its nodes (2.4), one grid per (sigma, K, m) shared by the laws
(C3). Error per law (P475 (1) with C1): 7e-12 B + 2^-52 B + 2^-500, B = max |b|.
Hypotheses (P475 2.1 with C2), refused outside: m <= 16, K <= 3, 4 <= w_j <= 64 (P471's shifts are <= 8, within the
certificate's 16), 0 < sigma <= 4; binary64 round-to-nearest with gradual underflow, the exp kernel (33) and the
binary-tree sums (5.2) as written here. Plain binary64 throughout; directed rounding only at the radius and endpoints.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .errors import FirstStepRefused
from .softmax_moments import integer_partitions

MAX_SLOTS, MAX_MAPS, MIN_WIDTH, MAX_WIDTH, MAX_SIGMA = 16, 3, 4, 64, 4.0
DEGREE = 8
D = Fraction(3, 16)                                 # P475 (15)'s base spacing


# ---- the exp kernel (P475 (33)) and binary-tree sums (5.2) -------------------------------------------------------
def _powers() -> np.ndarray:
    """L_j = 2^(j / 32) correctly rounded, by integer bisection of the 53-bit mantissa (P475 5.1)."""
    out = []
    for j in range(32):
        n = 1 << (j + 52 * 32)                       # (2^(j / 32) 2^52)^32
        lo, hi = 1 << 52, 1 << 53
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if mid ** 32 <= n else (lo, mid)
        out.append(math.ldexp(lo + ((2 * lo + 1) ** 32 < n << 32), -52))
    return np.array(out)


POWERS = _powers()
INV_C = float.fromhex("0x1.71547652b82fep+5")
C_H = float.fromhex("0x1.62e42fc000000p-6")
C_L = float.fromhex("0x1.7d1cf79abc9e4p-33")
HORNER = (1 / 720, 1 / 120, 1 / 24, 1 / 6, 1 / 2, 1.0, 1.0)


def _exp(x):
    """exp within 4u on [-128, 8] (P475 (33)); every caller's argument lies there by construction."""
    x = np.asarray(x, dtype=float)
    assert x.size == 0 or (x.min() >= -128 and x.max() <= 8)
    k = np.rint(x * INV_C)
    r = (x - k * C_H) - k * C_L
    p = np.full_like(r, HORNER[0])
    for c in HORNER[1:]:
        p = c + r * p
    k = k.astype(np.int64)
    return np.ldexp(p * POWERS[k % 32], k // 32)


def _tree_sum(x, axis=-1):
    """Pairwise sum along ``axis`` (zero padding is exact)."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    size = 1 << max(x.shape[-1] - 1, 0).bit_length()
    x = np.concatenate([x, np.zeros(x.shape[:-1] + (size - x.shape[-1],))], axis=-1)
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x[..., 0]


# ---- P471's reduction --------------------------------------------------------------------------------------------
def _add(*polys):
    out = defaultdict(int)
    for p in polys:
        for k, v in p.items():
            out[k] += v
    return {k: v for k, v in out.items() if v}


def _mul(a, b):
    out = defaultdict(int)
    for ka, va in a.items():
        for kb, vb in b.items():
            out[tuple(x + y for x, y in zip(ka, kb))] += va * vb
    return {k: v for k, v in out.items() if v}


def _d(i, poly):
    """The logit derivative D_i p^alpha = alpha_i p^alpha - |alpha| p^(alpha + e_i) (P471 (4))."""
    out = defaultdict(int)
    for k, v in poly.items():
        out[k] += k[i] * v
        up = list(k)
        up[i] += 1
        out[tuple(up)] -= sum(k) * v
    return {k: v for k, v in out.items() if v}


@lru_cache(maxsize=1)
def _statistics() -> dict:
    """{name: {sorted parts: coefficient}} of T^2, U, A, B, Q (P471 (5)) as symmetric polynomials of the softmax
    weights: the coefficient of each canonical monomial, the same at any m (every index they contract carries a p, so
    they are polynomials in power sums), so built at 8 slots, enough for degree 8."""
    m = DEGREE

    def e(*idx):
        return tuple(idx.count(i) for i in range(m))
    J = {(i, j): _add({e(i): 1} if i == j else {}, {e(i, j): -1}) for i in range(m) for j in range(m)}
    J2 = {(i, j): _add(*(_mul(J[i, k], J[k, j]) for k in range(m))) for i in range(m) for j in range(m)}
    T = _add(*(J[i, i] for i in range(m)))
    pairs = list(itertools.product(range(m), repeat=2))
    stats = {"T2": _mul(T, T), "U": _add(*(J2[i, i] for i in range(m))),
             "A": _add(*(_d(i, _d(j, J2[i, j])) for i, j in pairs)),
             "B": _add(*(_d(i, _d(j, _mul(T, J[i, j]))) for i, j in pairs)),
             "Q": _add(*(_d(i, _d(j, _d(k, _d(l, _mul(J[i, j], J[k, l]))))) for (i, j), (k, l)
                         in itertools.product(pairs, repeat=2)))}
    return {name: {tuple(x for x in k if x): v for k, v in poly.items() if list(k) == sorted(k, reverse=True)}
            for name, poly in stats.items()}


# P471 (25): entry r of the polynomial vector at t^(2q), as {statistic: coefficient}
STEIN = {0: ({"T2": 1, "U": 2}, {"U": 1}, {"T2": 1}, {"U": 1}, {"T2": 1}),
         1: ({"B": 2, "A": 4}, {"A": 1}, {"B": 1}, {}, {}),
         2: ({"Q": 1}, {}, {}, {}, {})}


def _transition(w: int) -> dict:
    """M_w(x) of P471 (22): {(row, column): {power of x: coefficient}}."""
    n, f = w - 1, Fraction(1, w * w)
    rows = {(0, 0): {2: 1}, (1, 0): {2: 1}, (1, 1): {1: n}, (2, 0): {2: 1}, (2, 2): {1: n},
            (3, 0): {2: 1}, (3, 1): {1: 2 * n}, (3, 3): {0: n * (n + 1)}, (3, 4): {0: n},
            (4, 0): {2: 1}, (4, 2): {1: 2 * n}, (4, 3): {0: 2 * n}, (4, 4): {0: n * n}}
    return {rc: {power: f * c for power, c in poly.items()} for rc, poly in rows.items()}


def _row_vector(widths: tuple[int, ...]) -> list[dict]:
    """e_4^T M_(w_K)(x_(K-1)) ... M_(w_2)(x_1) M_(w_1)(1) (P471 (24)): five dicts {powers b of x_1..x_K: rational}."""
    K = len(widths)
    vec = [{}, {}, {}, {(0,) * K: Fraction(1)}, {}]
    for layer in range(K - 1, -1, -1):
        new = [defaultdict(Fraction) for _ in range(5)]
        for (r, c), poly in _transition(widths[layer]).items():
            for b, value in vec[r].items():
                for power, coefficient in poly.items():
                    b2 = list(b)
                    if layer:                        # the first factor's x is 1
                        b2[layer - 1] += power
                    new[c][tuple(b2)] += value * coefficient
        vec = [{k: v for k, v in d.items() if v} for d in new]
    return vec


def _rising(d: int, r: int) -> int:
    """mu(d, r) = d (d + 2) ... (d + 2r - 2): E chi_d^(2r) (P471 (9))."""
    return math.prod(d + 2 * i for i in range(r))


def reduction(widths: tuple[int, ...], sigma: float) -> dict:
    """{chi degrees d: {sorted parts: rational coefficient of G_d's canonical monomial}}, E = sum_d E_t G_d (P471
    (27), sigma exact)."""
    stats = _statistics()
    s2 = Fraction(sigma) ** 2
    terms = defaultdict(lambda: defaultdict(Fraction))
    for r, entries in enumerate(_row_vector(widths)):
        for b, rho in entries.items():
            for q, combos in STEIN.items():
                if not combos[r]:
                    continue
                degrees = tuple(w + 2 * bj + 2 * q for w, bj in zip(widths, b))
                factor = rho * s2 ** q * math.prod(Fraction(_rising(w, bj + q), w ** q) for w, bj in zip(widths, b))
                for name, c in combos[r].items():
                    for lam, v in stats[name].items():
                        terms[degrees][lam] += factor * c * v
    return {d: {k: v for k, v in c.items() if v} for d, c in terms.items()}


# ---- P475 2.2: Bernstein compression ---------------------------------------------------------------------------
def _multinomial(parts) -> int:
    return math.factorial(sum(parts)) // math.prod(math.factorial(a) for a in parts)


def _multiplicity(lam, m: int) -> int:
    """M_lam = m! / prod_j n_j!, lam padded with zeros to m parts."""
    counts = [m - len(lam)] + [lam.count(j) for j in range(1, DEGREE + 1)]
    return math.factorial(m) // math.prod(math.factorial(c) for c in counts)


def _patterns(m: int) -> list[tuple[int, ...]]:
    """The partitions of 8 into at most m parts."""
    return [lam for lam in integer_partitions(DEGREE) if len(lam) <= m]


def _bernstein(coefficients: dict, m: int) -> dict:
    """P475 (4) exactly: {pattern: b_lam} of the polynomial whose canonical monomials have ``coefficients``."""
    prev = {(): coefficients.get((), Fraction(0))}
    for r in range(1, DEGREE + 1):
        cur = {}
        for lam in integer_partitions(r):
            if len(lam) > m:
                continue
            value = coefficients.get(lam, Fraction(0)) / _multinomial(lam)
            for part in set(lam):
                child = list(lam)
                child.remove(part)
                child = tuple(sorted([*child, part - 1], reverse=True))
                value += Fraction(lam.count(part) * part, r) * prev[tuple(x for x in child if x)]
            cur[lam] = value
        prev = cur
    return prev


# ---- P475 2.3: the lattice law of log t ------------------------------------------------------------------------
def _outer(K: int) -> tuple[int, Fraction]:
    """(L, h): the lattice step h and the retained congruence L (P475 2.3)."""
    return (1, Fraction(3, 64)) if K == 1 else (4, Fraction(1, 64))


def _nodes(K: int) -> np.ndarray:
    """The retained lattice indices k (log(t / sigma) = k h)."""
    L, h = _outer(K)
    if K == 1:
        return np.arange(math.floor(-9 / h), math.ceil(2 / h) + 1)
    ks = np.arange(math.ceil(-14 / h), math.floor(Fraction(9, 2) / h) + 1)
    return ks[ks % L == 0]


def _outer_weights(degrees, widths) -> tuple[np.ndarray, np.ndarray]:
    """(k, W_k): the normalised lattice weights of log(t / sigma), each log-chi density on v = j h convolved."""
    L, h = _outer(len(widths))
    lo, hi = math.floor(-9 / h), math.ceil(2 / h)
    v = np.arange(lo, hi + 1) * float(h)              # dyadic: exact
    conv = None
    for d, w in zip(degrees, widths):
        beta = d * v - (w / 2) * _exp(2 * v)
        a = np.zeros_like(beta)
        keep = beta >= -128
        a[keep] = _exp(beta[keep])
        if conv is None:
            conv = a
            continue
        idx = np.arange(len(conv) + len(a) - 1)[:, None] - np.arange(len(a))[None, :]
        inside = (idx >= 0) & (idx < len(conv))
        conv = _tree_sum(np.where(inside, conv[np.clip(idx, 0, len(conv) - 1)] * a[None, :], 0.0), axis=1)
    k = len(widths) * lo + np.arange(len(conv))
    keep = np.isin(k, _nodes(len(widths)))
    return k[keep], conv[keep] / _tree_sum(conv[keep])


# ---- P475 2.4: conditional pattern probabilities ---------------------------------------------------------------
def _spacing(T: float) -> tuple[Fraction, Fraction, int, int]:
    """(delta, b, N, J) of P475 (15)."""
    Tq = Fraction(T)
    delta = D
    if Tq < 1:
        delta = D / 2
        while delta > Tq / 2:
            delta /= 2
    b = D * max(1, math.floor(Tq / (Fraction(21, 4) * D)))
    N = math.ceil(9 * Tq / delta)
    return delta, b, N, math.ceil((N * delta + Fraction(9, 2)) / b)


def _uniform(m: int) -> np.ndarray:
    """P475 (18): the pattern probabilities at T = 0."""
    return np.array([_multiplicity(lam, m) * _multinomial(lam) / m ** DEGREE for lam in _patterns(m)])


def _poisson(idx, delta: float, m: int, k: int):
    """f_k at y = idx delta with P475's cutoffs (y < -50 / k, y > 8 or mu > 128: 0)."""
    y = idx * delta
    mu = _exp(np.clip(y, -128, 8)) / m
    f = _exp(-np.minimum(mu, 128))
    for i in range(1, k + 1):
        f = f * mu / i
    return np.where((y > 8) | (mu > 128) | ((k > 0) & (y < -50 / max(k, 1))), 0.0, f)


def _prefix_sums(g: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The sum of g's first n[l] entries for each l, as at most 16 disjoint binary-tree nodes summed pairwise."""
    levels = [np.concatenate([g, np.zeros((1 << (len(g) - 1).bit_length()) - len(g))])]
    while len(levels[-1]) > 1:
        levels.append(levels[-1][0::2] + levels[-1][1::2])
    parts = np.zeros((len(n), len(levels)))
    pos = np.zeros(len(n), np.int64)
    for b in range(len(levels) - 1, -1, -1):
        take = (n >> b) & 1 == 1
        parts[take, b] = levels[b][pos[take] >> b]
        pos[take] += 1 << b
    return _tree_sum(parts, axis=1)


def _conditional(T: float, m: int) -> np.ndarray:
    """P_lam(T) by P475 (15)-(17) with the shortcut (16), normalised."""
    if T < 2.0 ** -30:
        return _uniform(m)
    delta, b, N, J = _spacing(T)
    R, dl = int(b / delta), float(delta)
    weights = _exp(-0.5 * (np.arange(N + 1) * dl / T) ** 2)
    g = np.concatenate([weights[:0:-1], weights])     # j = -N..N
    ls = np.arange(-J, J + 1)
    first, last = math.ceil(-50 / delta), math.floor(8 / delta)     # y >= -50, y <= 8
    u = np.zeros((DEGREE + 1, len(ls)))
    for k in range(DEGREE + 1):
        lo = np.maximum((first if k == 0 else math.ceil(Fraction(-50, k) / delta)) - ls * R, -N)
        hi = np.minimum(last - ls * R, N)
        width = int(max(0, (hi - lo + 1).max()))
        if width == 0:
            continue
        jj = lo[:, None] + np.arange(width)[None, :]
        valid = jj <= hi[:, None]
        f = _poisson(np.where(valid, ls[:, None] * R + jj, 0), dl, m, k)
        u[k] = _tree_sum(np.where(valid, g[np.clip(jj + N, 0, 2 * N)] * f, 0.0), axis=1)
    u[0] = u[0] + _prefix_sums(g, np.clip(first - ls * R + N, 0, 2 * N + 1).astype(np.int64))     # f_0 = 1, y < -50
    Q = []
    for lam in _patterns(m):
        prod = np.ones(len(ls))
        for part in (0,) * (m - len(lam)) + lam:
            prod = prod * u[part]
        Q.append(_multiplicity(lam, m) * _tree_sum(prod))
    return np.array(Q) / _tree_sum(np.array(Q))


# ---- the enclosure ---------------------------------------------------------------------------------------------
def _down(q: Fraction) -> float:
    f = float(q)
    return f if Fraction(f) <= q else math.nextafter(f, -math.inf)


def _up(q: Fraction) -> float:
    f = float(q)
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)


def scope_failure(m: int, widths: tuple[int, ...], sigma: float) -> str | None:
    """Why the certificate does not cover m slots, chain ``widths`` and logit scale ``sigma`` (P475 2.1, C2), or
    None."""
    if not 1 <= m <= MAX_SLOTS:
        return f"{m} slots, beyond the certificate's {MAX_SLOTS} (P475 2.1)"
    if not 1 <= len(widths) <= MAX_MAPS:
        return f"a chain of {len(widths)} widths (source and maps), beyond the certificate's {MAX_MAPS} (P475 2.1)"
    if not all(MIN_WIDTH <= w <= MAX_WIDTH for w in widths):
        return (f"chain widths {widths} outside the certificate's {MIN_WIDTH}..{MAX_WIDTH} (P475 2.1, C2: its "
                "constants need re-deriving there)")
    if not 0 < sigma <= MAX_SIGMA:
        return f"logit RMS {sigma:g} outside the certificate's (0, {MAX_SIGMA:g}] (P475 2.1)"
    return None


@lru_cache(maxsize=256)
def energy(m: int, widths: tuple[int, ...], sigma: float) -> tuple[float, float]:
    """[low, high] holding E tr(J C J C) (module docstring) for m slots, chain ``widths`` and logit scale ``sigma``:
    the laws' midpoints and radii summed exactly, the endpoints rounded outward."""
    if reason := scope_failure(m, widths, sigma):
        raise FirstStepRefused(f"the pool's shared-Gram softmax energy: {reason}")
    ks = _nodes(len(widths))
    _, h = _outer(len(widths))
    inner = np.array([_conditional(float(t), m) for t in sigma * _exp(ks * float(h))])
    row = {int(k): i for i, k in enumerate(ks)}
    patterns = _patterns(m)
    mid, radius = Fraction(0), Fraction(0)
    for degrees, coefficients in reduction(widths, sigma).items():
        b = _bernstein(coefficients, m)
        bv = np.array([float(b[lam]) for lam in patterns])
        k, W = _outer_weights(degrees, widths)
        P = _tree_sum(W[:, None] * inner[[row[int(x)] for x in k]], axis=0)
        bound = Fraction(np.abs(bv).max())
        mid += Fraction(float(_tree_sum(bv * P)))
        radius += (Fraction(7, 10 ** 12) + Fraction(1, 2 ** 52)) * bound + Fraction(1, 2 ** 500)
    return _down(mid - radius), _up(mid + radius)
