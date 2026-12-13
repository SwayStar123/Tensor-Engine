"""Moments of a softmax over m slots whose values and logits are read through a Gaussian chain of their shared input,
as certified enclosures: P476's exact reduction (results/pro_answers/P476, refereed: F1) evaluated by P475's
certificate (results/pro_answers/P475, refereed with corrections C1-C4).

Setting (P471, P476): C = L L^T, the slots' normalised Gram through K fresh Gaussian maps of widths w_1..w_K (the source
first); logits z = sigma L u, values v = L nu (u, nu ~ N(0, I) fresh), p = softmax(z), J = diag(p) - p p^T.
Reduction (P476 (6), (22), (31); Q = P471's): rotating onto the logit direction and integrating the Wishart residuals
leaves x-polynomial coefficients (x_j ~ chi^2_(w_j)) times softmax statistics of p = softmax(t a), a ~ N(0, I_m),
t = sigma prod sqrt(x_j / w_j); Gaussian integration by parts in a (P476 (25)) turns each into powers of t times
symmetric polynomials of p of degree <= 8, and size-biasing absorbs t^(2q) into chi degrees d_j = w_j + 2 b_j + 2q
(shifts <= 8). Each moment is summed into one polynomial per chi law before its enclosure (F1).
Certificate (P475 2.2-2.4): each G_d as degree-8 symmetric Bernstein coefficients b (exact, rounded once: C1), E_t G_d =
sum_lam b_lam Pbar_lam over the 22 multinomial patterns, Pbar the pattern probabilities under the chi law: a lattice law
of log t (2.3) mixing conditional probabilities P(T) at its nodes (2.4), one grid per (sigma, K, m) shared by the laws
(C3). Error per law (P475 (1) with C1): 7e-12 B + 2^-52 B + 2^-500, B = max |b|; absolute, so a reader checks the
width it can use (F1).
Hypotheses (P475 2.1 with C2), refused outside: m <= 16, K <= 3, 4 <= w_j <= 64, 0 < sigma <= 4; binary64
round-to-nearest with gradual underflow, the exp kernel (33) and the binary-tree sums (5.2) as written here. Plain
binary64 throughout; directed rounding only at the radius and endpoints.
"""
from __future__ import annotations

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


# ---- P476's reduction: Stein sums of softmax statistics over the chain's chi laws --------------------------------
# Polynomials are {exponent tuple: Fraction}; in (a, p) the tuple is a's exponents then p's over SLOTS slots (every
# statistic contracts each index with a p, so its canonical coefficients are the same at any m: built at 8 slots, enough
# for degree 8); in the chain's x = (x_1..x_K) it is x's.
SLOTS = DEGREE


def _add(*polys, scale=None):
    out = defaultdict(Fraction)
    for i, poly in enumerate(polys):
        for k, v in poly.items():
            out[k] += v if scale is None else scale[i] * v
    return {k: v for k, v in out.items() if v}


def _mul(*polys):
    out = {(0,) * len(next(iter(polys[0]))): Fraction(1)} if polys[0] else {}
    for poly in polys:
        new = defaultdict(Fraction)
        for ka, va in out.items():
            for kb, vb in poly.items():
                new[tuple(x + y for x, y in zip(ka, kb))] += va * vb
        out = {k: v for k, v in new.items() if v}
    return out


def _monomial(a=(), p=()) -> dict:
    """a_(i in a) p_(j in p) as an (a, p) polynomial."""
    return {tuple(a.count(i) for i in range(SLOTS)) + tuple(p.count(i) for i in range(SLOTS)): Fraction(1)}


@lru_cache(maxsize=1)
def _statistics() -> dict:
    """P476's softmax statistics of p = softmax(t a), J = diag(p) - p p^T, as (a, p) polynomials."""
    s = range(SLOTS)
    P = _add(*(_monomial(p=(i, i)) for i in s))
    b = _add(*(_monomial((i,), (i,)) for i in s))
    Ja = [_add(_monomial((i,), (i,)), _mul(_monomial(p=(i,)), b), scale=(1, -1)) for i in s]
    T = _add(*(_monomial(p=(i,)) for i in s), P, scale=(1,) * SLOTS + (-1,))
    A = _add(*(_mul(_monomial((i,)), Ja[i]) for i in s))
    U = _add(P, *(_monomial(p=(i, i, i)) for i in s), _mul(P, P), scale=(1,) + (-2,) * SLOTS + (1,))
    b2 = _mul(b, b)
    return {"P": P, "b2": b2, "Z": _add(*(_mul(_monomial(p=(i,)), Ja[i]) for i in s)), "bA": _mul(b, A),
            "R": _add(*(_mul(Ja[i], Ja[i]) for i in s)), "A2": _mul(A, A), "AT": _mul(A, T), "U": U,
            "T2": _mul(T, T), "Pb2": _mul(P, b2), "b4": _mul(b2, b2), "P2": _mul(P, P)}


def _derivative(i: int, eta: tuple) -> dict:
    """D_i p^eta = eta_i p^eta - |eta| p_i p^eta (P476 (26))."""
    up = list(eta)
    up[i] += 1
    return _add({eta: Fraction(eta[i])}, {tuple(up): Fraction(sum(eta))}, scale=(1, -1))


@lru_cache(maxsize=None)
def _integrate(indices: tuple, eta: tuple) -> dict:
    """E_a a_indices p^eta as {(power of t, p's exponents): coefficient}, by Gaussian integration by parts in a_i
    (P476 (25)): t D_i on p^eta plus the pairings of a_i with the other indices."""
    if not indices:
        return {(0, eta): Fraction(1)}
    i, rest = indices[0], indices[1:]
    out = defaultdict(Fraction)
    for eta2, c in _derivative(i, eta).items():
        for (k, eta3), v in _integrate(rest, eta2).items():
            out[k + 1, eta3] += c * v
    for j, r in enumerate(rest):
        if r == i:
            for key, v in _integrate(rest[:j] + rest[j + 1:], eta).items():
                out[key] += v
    return {k: v for k, v in out.items() if v}


@lru_cache(maxsize=None)
def stein(name: str) -> dict:
    """<S(f)> for statistic ``name``: {power of t: {canonical partition: coefficient}}, E_a f = sum_k t^k <H_k>_t."""
    out = defaultdict(lambda: defaultdict(Fraction))
    for key, c in _statistics()[name].items():
        indices = tuple(i for i in range(SLOTS) for _ in range(key[i]))
        for (k, eta), v in _integrate(indices, key[SLOTS:]).items():
            if list(eta) == sorted(eta, reverse=True):
                out[k][tuple(x for x in eta if x)] += c * v
    return {k: {lam: v for lam, v in d.items() if v} for k, d in out.items()}


def _transition(w: int) -> dict:
    """M_w(x) of P471 (22): {(row, column): {power of x: coefficient}}."""
    n, f = w - 1, Fraction(1, w * w)
    rows = {(0, 0): {2: 1}, (1, 0): {2: 1}, (1, 1): {1: n}, (2, 0): {2: 1}, (2, 2): {1: n},
            (3, 0): {2: 1}, (3, 1): {1: 2 * n}, (3, 3): {0: n * (n + 1)}, (3, 4): {0: n},
            (4, 0): {2: 1}, (4, 2): {1: 2 * n}, (4, 3): {0: 2 * n}, (4, 4): {0: n * n}}
    return {rc: {power: f * c for power, c in poly.items()} for rc, poly in rows.items()}


def _row_vector(widths: tuple[int, ...], row: int, K: int) -> list[dict]:
    """Row ``row`` of M_(w_j)(x_(j-1)) ... M_(w_2)(x_1) M_(w_1)(1) over ``widths`` = (w_1..w_j) (P476 (13)): five
    x-polynomials in K variables."""
    vec = [{}] * 5
    vec[row] = {(0,) * K: Fraction(1)}
    for layer in range(len(widths) - 1, -1, -1):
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


F = ("A2", "R", "AT", "U", "T2")                    # P476 (14)'s statistics, in M_w's order


@lru_cache(maxsize=64)
def quantities(widths: tuple[int, ...]) -> dict:
    """P476's moments of one channel as terms (x-polynomial coefficient, explicit power of t, explicit power of
    sigma^2, statistic): ``V`` = E p^T C p (6), ``W`` = E (p^T C p)^2 (31), ``Q`` = E tr(J C J C) (15), ``E<l>`` =
    E tr(Delta_l^T C_(l-1) Delta_l) (22), l = 1..K."""
    K = len(widths)

    def const(c):
        return {(0,) * K: Fraction(c)}

    def rho(*layers):           # prod rho_i over 1-based ``layers``
        return {tuple(int(i + 1 in layers) for i in range(K)): Fraction(1, math.prod(widths[i - 1] for i in layers))}

    lam = [Fraction(w - 1, w) for w in widths]
    beta = [const(math.prod(lam[:l])) for l in range(K + 1)]
    alpha = [_add(*(_mul(const(Fraction(1, widths[j - 1]) * math.prod(lam[j:l])), rho(*range(1, j)))
                    for j in range(1, l + 1)))
             for l in range(K + 1)]
    q = [_row_vector(widths[:j], 3, K) if j else [{}, {}, {}, const(1), {}] for j in range(K + 1)]
    s = _row_vector(widths, 4, K)
    out = {"V": [(beta[K], 0, 0, "P"), (alpha[K], 0, 0, "b2")], "Q": list(zip(q[K], (0,) * 5, (0,) * 5, F)),
           "W": [(s[0], 0, 0, "b4"), (_add(s[1], s[2]), 0, 0, "Pb2"), (_add(s[3], s[4]), 0, 0, "P2")]}
    for l in range(1, K + 1):
        e = const((widths[l - 1] - 1) * math.prod(lam[l:]))
        d = _add(const(math.prod(lam[l:])), *(_mul(const(Fraction(widths[l - 1], widths[j - 1]) * math.prod(lam[j:])),
                                                    rho(*range(l, j))) for j in range(l + 1, K + 1)))
        a, b = alpha[l - 1], beta[l - 1]
        de, r2 = _add(d, e), rho(*range(l, K + 1))
        out[f"E{l}"] = [(_mul(de, b), 0, 0, "P"), (_mul(de, a), 0, 0, "b2"),                 # values
                        (_mul(const(2), d, b), 1, 0, "Z"), (_mul(const(2), d, a), 1, 0, "bA"),  # cross
                        (_mul(d, b), 2, 0, "R"), (_mul(d, a), 2, 0, "A2"),                     # parallel logits
                        *((_mul(r2, e, f), 0, 1, name) for f, name in zip(q[l - 1], F))]      # perpendicular
    return out


def _rising(d: int, r: int) -> int:
    """mu(d, r) = d (d + 2) ... (d + 2r - 2): E chi_d^(2r) (P471 (9))."""
    return math.prod(d + 2 * i for i in range(r))


def reduction(terms, widths: tuple[int, ...], sigma: float) -> dict:
    """{chi degrees d: {canonical partition: rational coefficient}}: ``terms`` (`quantities`) summed into one collected
    polynomial per chi law, each t^(2q) absorbed by size-biasing (P476 (11)), so E = sum_d E_t G_d (sigma exact)."""
    s2 = Fraction(sigma) ** 2
    out = defaultdict(lambda: defaultdict(Fraction))
    for coefficient, power, extra, name in terms:
        for k, poly in stein(name).items():
            q, odd = divmod(power + k, 2)
            assert not odd, (name, power, k)
            for b, c in coefficient.items():
                degrees = tuple(w + 2 * bj + 2 * q for w, bj in zip(widths, b))
                factor = c * s2 ** (q + extra) * math.prod(Fraction(_rising(w, bj + q), w ** q)
                                                         for w, bj in zip(widths, b))
                for lam, v in poly.items():
                    out[degrees][lam] += factor * v
    return {d: kept for d, c in out.items() if (kept := {k: v for k, v in c.items() if v})}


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


@lru_cache(maxsize=16)
def _inner(m: int, K: int, sigma: float) -> tuple[np.ndarray, dict]:
    """The conditional pattern probabilities at every retained node, one grid per (sigma, K, m) (C3), and each node's
    row."""
    ks = _nodes(K)
    _, h = _outer(K)
    return (np.array([_conditional(float(t), m) for t in sigma * _exp(ks * float(h))]),
            {int(k): i for i, k in enumerate(ks)})


@lru_cache(maxsize=256)
def moment(name: str, m: int, widths: tuple[int, ...], sigma: float) -> tuple[float, float]:
    """[low, high] holding `quantities`' moment ``name`` for m slots, chain ``widths`` and logit scale ``sigma``: each
    chi law's collected polynomial (F1) enclosed (P475 (1)), the laws' midpoints and radii summed exactly, the
    endpoints rounded outward. Absolute: the caller checks the width it can use."""
    if reason := scope_failure(m, widths, sigma):
        raise FirstStepRefused(f"the pool's shared-Gram softmax moments: {reason}")
    inner, row = _inner(m, len(widths), sigma)
    patterns = _patterns(m)
    mid, radius = Fraction(0), Fraction(0)
    for degrees, coefficients in reduction(quantities(widths)[name], widths, sigma).items():
        b = _bernstein(coefficients, m)
        bv = np.array([float(b[lam]) for lam in patterns])
        k, W = _outer_weights(degrees, widths)
        P = _tree_sum(W[:, None] * inner[[row[int(x)] for x in k]], axis=0)
        mid += Fraction(float(_tree_sum(bv * P)))
        radius += (Fraction(7, 10 ** 12) + Fraction(1, 2 ** 52)) * Fraction(np.abs(bv).max()) + Fraction(1, 2 ** 500)
    return _down(mid - radius), _up(mid + radius)
