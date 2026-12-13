"""Certified small-sigma enclosures of the executed Sinkhorn map's (`torch_ops.sinkhorn`) moments over i.i.d.
N(0, sigma^2) logits, n = 4 (results/pro_answers/P474 as refereed: corrections C1-C7 and its "Engine needs").

Each moment is sum_(k <= 5) c_k sigma^(2k) + R. The c_k are exact: the integer-node cubature E p_2k = D^k p(0) /
(2^k k!) over the 225 orbit representatives of the row-centred Gaussian (P474 4.1, (21)) on interval Taylor jets of the
executed map and its Jacobian (4.2); k <= 1 are P472 2.1's sigma^0 and sigma^2 coefficients. |R| is at most the degree
>= 12 tail of the majorant series on t = ||Z H||_F <= R* (3.3-3.5 with (19)'s allowance for every T >= 20; 4.4 with
the angular L2 improvement (27)-(30)) plus the Gaussian complement t > R* (4.5: C4's global Jacobian bound, C5's
(t / R*)^4), added linearly, at the actual sigma. A cotangent second-moment matrix S enters exactly in the c_k
(E[J_ca J_db] by the same cubature, contracted with S: the referee's (a)) and through ||S||_2 and the linear term
||S G0 e_b|| in R. Arithmetic is arb (python-flint, outward rounded). Whether an enclosure is accepted
(`step_constants.ENCLOSURE_TOLERANCE` of the whole moment) is decided here in Python, like `key_share`'s; it would
belong in the verified core with its arithmetic, which is not ported there.
"""
from __future__ import annotations

import functools
import math
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, permutations, product

import numpy as np
from flint import arb, arb_mat, arb_series, ctx

from .checks import Passed
from .errors import FirstStepRefused

STREAMS = 4         # n: the cubature (row-centred R^(4 x 3), 225 orbits) and P474 3's constants are n = 4
MIN_ITERS = 20      # (19): one majorant for every T >= 20
EPS_MAX = 1e-6      # (17)'s 1.1e-6 bounds the column defect eps / (m + eps) up to it
SIGMA_MAX = 0.05    # P474's certified range at R* = 0.65
PREC, DEGREE, ORDER = 128, 10, 5    # arb bits (the jets' radii stay near 1e-23); top cubature degree 2 ORDER
CELLS = STREAMS * STREAMS
SERIES = 120        # majorant series length (P474 4.4 sums to degree 48, then the value at R*)


@contextmanager
def _arb():
    saved = ctx.prec, ctx.cap
    ctx.prec, ctx.cap = PREC, DEGREE + 1
    try:
        yield
    finally:
        ctx.prec, ctx.cap = saved


def premises(iters: int, eps: float, sigma: float) -> None:
    """Refuses an executed map or logit RMS outside P474's certificate."""
    if iters < MIN_ITERS:
        raise FirstStepRefused(f"sinkhorn moments: {iters} iterations; the refereed majorant is uniform from "
                               f"{MIN_ITERS}")
    if not 0.0 <= eps <= EPS_MAX:
        raise FirstStepRefused(f"sinkhorn moments: eps {eps:g} outside [0, {EPS_MAX:g}] "
                               "(the certificate's defect bound)")
    if not 0.0 <= sigma <= SIGMA_MAX:
        raise FirstStepRefused(f"sinkhorn moments: logit RMS {sigma:g} outside the certified [0, {SIGMA_MAX:g}]")


# ----- cubature (P474 4.1) --------------------------------------------------------------------------------------------
def _canonical(x):
    return min(tuple(sorted((s[0] * r[p[0]], s[1] * r[p[1]], s[2] * r[p[2]]) for r in x))
               for p in permutations(range(3)) for s in product((-1, 1), repeat=3))


@functools.cache
def _orbits() -> tuple[dict, ...]:
    """weights[k]: orbit representative -> the integer weight of D^k delta_0 on its orbit, k <= ORDER."""
    weights = [{((0, 0, 0),) * STREAMS: 1}]
    for _ in range(ORDER):
        new = defaultdict(int)
        for x, a in weights[-1].items():
            new[x] -= 24 * a
            for i, j, sign in product(range(STREAMS), range(3), (-1, 1)):
                y = [list(r) for r in x]
                y[i][j] += sign
                new[_canonical(tuple(map(tuple, y)))] += a
        weights.append({k: v for k, v in new.items() if v})
    return tuple(weights)


def _pattern(items) -> tuple:
    seen = {}
    return tuple(seen.setdefault(i, len(seen)) for i in items)


@functools.cache
def _classes(slots: int) -> tuple[np.ndarray, int]:
    """Each tuple of ``slots`` cells' orbit under the same row and column permutation on every slot (their rows' and
    columns' equality patterns), as an index array over the tuples (row-major) and the number of orbits."""
    keys, ids = {}, []
    for cells in product(range(CELLS), repeat=slots):
        key = (_pattern(c // STREAMS for c in cells), _pattern(c % STREAMS for c in cells))
        ids.append(keys.setdefault(key, len(keys)))
    return np.array(ids), len(keys)


def _twirl(values: list, slots: int) -> list:
    """Each entry replaced by its orbit's mean: the expectation of an equivariant tensor from orbit representatives."""
    ids, n = _classes(slots)
    sums, counts = [arb(0)] * n, np.bincount(ids, minlength=n)
    for i, v in zip(ids, values):
        sums[i] += v
    return [sums[i] / int(counts[i]) for i in ids]


# ----- jets (P474 4.2) ------------------------------------------------------------------------------------------------
def _coeffs(s, n: int = DEGREE + 1) -> list:
    c = s.coeffs()
    return [c[k] if k < len(c) else arb(0) for k in range(n)]


def _toeplitz(c) -> arb_mat:
    """Right multiplication of a row of series coefficients by the series ``c``."""
    n = DEGREE + 1
    return arb_mat(n, n, [c[j - i] if j >= i else 0 for i in range(n) for j in range(n)])


HADAMARD = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))     # U = HADAMARD / 2: orthonormal, orthogonal to 1


def _jet(x, iters: int, eps: arb):
    """B(s z) at z = x U^T to degree 10 through the executed map (row softmax + eps, then 2 iters - 1 divisions by
    (sum + eps), columns first and last): per entry (row-major) its series and the (12 x 11) coefficients of its
    derivatives in the row-centred coordinates x (x_ik at 3 i + k; the map ignores row constants)."""
    z = [[arb(sum(x[i][k] * HADAMARD[j][k] for k in range(3))) / 2 for j in range(STREAMS)] for i in range(STREAMS)]
    values, derivs = [None] * CELLS, [None] * CELLS
    for i in range(STREAMS):
        e = [arb_series([0, z[i][j]]).exp() for j in range(STREAMS)]
        total = e[0] + e[1] + e[2] + e[3]
        p = [v / total for v in e]
        centre = [sum((p[j] * HADAMARD[j][k] for j in range(STREAMS)), arb_series([0])) / 2 for k in range(3)]
        for j in range(STREAMS):
            rows = [[0] * (DEGREE + 1)] * 12
            for k in range(3):              # d p_ij / d x_ik = p_ij (U_jk - sum_l p_il U_lk)
                rows[3 * i + k] = _coeffs(p[j] * (arb(HADAMARD[j][k]) / 2 - centre[k]))
            values[i * STREAMS + j] = p[j] + eps
            derivs[i * STREAMS + j] = arb_mat(12, DEGREE + 1, [c for r in rows for c in r])
    for step in range(2 * iters - 1):
        for line in range(STREAMS):
            cells = ([i * STREAMS + line for i in range(STREAMS)] if step % 2 == 0
                     else [line * STREAMS + j for j in range(STREAMS)])
            inv = 1 / (sum((values[c] for c in cells[1:]), values[cells[0]]) + eps)
            summed = derivs[cells[0]] + derivs[cells[1]] + derivs[cells[2]] + derivs[cells[3]]
            right = _toeplitz(_coeffs(inv))
            for c in cells:
                values[c] = values[c] * inv
                derivs[c] = (derivs[c] - summed * _toeplitz(_coeffs(values[c]))) * right
    return values, derivs


def _jacobian(derivs, degree: int) -> arb_mat:
    """The degree's coefficient of dB/dZ (16 x 16, output by logit): dB/dZ_ij = sum_k dB/dx_ik U_jk."""
    lift = arb_mat(12, CELLS, [arb(HADAMARD[j][k]) / 2 if i == r else 0 for i in range(STREAMS) for k in range(3)
                               for r in range(STREAMS) for j in range(STREAMS)])
    return arb_mat(CELLS, 12, [derivs[c][d, degree] for c in range(CELLS) for d in range(12)]) * lift


# ----- the cubature's coefficients ------------------------------------------------------------------------------------
@dataclass
class _Coefficients:
    """Per moment its coefficients c_0..c_order of sigma^(2k), in units b (entries: v = B / b - 1) and sqrt(g)
    (Jacobian columns: G = J / sqrt(g)); ``phi[k]`` maps vec(S) to vec of E[G^T S G]'s c_k, ``phi1[k]`` vec(S) to
    E tr(G_1^T S G) / 16's, ``mean_jacobian[k]`` E G's; ``roots`` per representative its cubature weights and per
    column b of G the series (G^T S G)_bb for S the indicator of the same cell, column, row and of any pair."""
    order: int
    b: arb
    g: arb
    g0: arb_mat
    scalars: dict
    phi: list
    phi1: list
    mean_jacobian: list
    roots: list


@functools.cache
def _coefficients(iters: int, eps: float, order: int) -> _Coefficients:
    """The exact c_k, k <= ``order`` (0: the zero-logit values alone)."""
    eps_ = arb(eps)
    weights = _orbits()[:order + 1]
    reps = sorted(set().union(*weights))
    zero = ((0, 0, 0),) * STREAMS
    at_zero = _jet(zero, iters, eps_)
    b = _coeffs(at_zero[0][0])[0]
    j0 = _jacobian(at_zero[1], 0)
    g = sum((j0[c, 0] ** 2 for c in range(CELLS)), arb(0))     # |J(0) e_b|^2
    root = g.sqrt()
    scalars = defaultdict(lambda: [arb(0)] * (order + 1))
    rows = [[] for _ in range(2 * order + 1)]
    roots = []
    for x in reps:
        values, derivs = at_zero if x == zero else _jet(x, iters, eps_)
        w = [weights[k].get(x, 0) for k in range(order + 1)]

        def add(name, series):
            cs = _coeffs(series)
            for k in range(order + 1):
                if w[k]:
                    scalars[name][k] += w[k] * cs[2 * k]
        v = [s / b - 1 for s in values]
        rows_ = [sum(v[r * STREAMS:(r + 1) * STREAMS], arb_series([0])) for r in range(STREAMS)]
        cols_ = [sum(v[k::STREAMS], arb_series([0])) for k in range(STREAMS)]
        same, total = sum((s * s for s in v), arb_series([0])), sum(rows_, arb_series([0]))
        row_sq, col_sq = sum((s * s for s in rows_), arb_series([0])), sum((s * s for s in cols_), arb_series([0]))
        add("v", total / CELLS)
        for name, s, size in (("v_same", same, 16), ("v_row", row_sq - same, 48), ("v_col", col_sq - same, 48),
                              ("v_other", total * total - row_sq - col_sq + same, 144)):
            add(name, s / size)
        add("v3", sum((s * s * s for s in v), arb_series([0])) / CELLS)
        add("v4", sum(((s * s) * (s * s) for s in v), arb_series([0])) / CELLS)
        linear = [arb_series([0, _coeffs(s)[1]]) for s in v]
        add("E1", sum((a * s for a, s in zip(linear, v)), arb_series([0])) / CELLS)
        for j in range(1, ORDER + 1):
            homog = [arb_series([0] * j + [_coeffs(s)[j]]) for s in v]
            add(f"v_{j}", sum((h * h for h in homog), arb_series([0])) / CELLS)
        jacobian = [_jacobian(derivs, i) / root for i in range(DEGREE + 1)]
        stacked = [[jacobian[i][c, nu] for c in range(CELLS) for nu in range(CELLS)] for i in range(2 * order + 1)]
        for i, r in enumerate(stacked):
            rows[i].append(r)
        for j in range(1, ORDER + 1):
            if j <= order and w[j]:
                scalars[f"G_{j}"][j] += w[j] * sum((e * e for e in stacked[j]), arb(0)) / CELLS
        column = [[arb_series([m[c, nu] for m in jacobian]) for c in range(CELLS)] for nu in range(CELLS)]
        roots.append((w, [_basis_forms(col) for col in column]))
    scale = [arb(2 ** k * math.factorial(k)) for k in range(order + 1)]
    scalars = {name: [c / s for c, s in zip(cs, scale)] for name, cs in scalars.items()}
    phi, phi1, mean = [], [], []
    for k in range(order + 1):
        nodes = [(i, weights[k][x]) for i, x in enumerate(reps) if x in weights[k]]

        def plain(i):
            return arb_mat(len(nodes), CELLS * CELLS, [e for n, _ in nodes for e in rows[i][n]])

        def weighted(i):
            return arb_mat(len(nodes), CELLS * CELLS, [w * e for n, w in nodes for e in rows[i][n]])
        # sum_i G_i (x) G_(2k-i): the pairs i < k and their transposes, then i = k
        half = [plain(i).transpose() * weighted(2 * k - i) for i in range(k + 1)]
        m = (sum((p + p.transpose() for p in half[:k]), half[k]) / scale[k])
        phi.append(_contraction(m))
        phi1.append(_trace_contraction(plain(1).transpose() * weighted(2 * k - 1) / scale[k]) if k else None)
        e = [sum((w * rows[2 * k][n][i] for n, w in nodes), arb(0)) / scale[k] for i in range(CELLS * CELLS)]
        mean.append(arb_mat(CELLS, CELLS, _twirl(e, 2)))
    g0 = arb_mat(CELLS, CELLS, rows[0][reps.index(zero)])
    return _Coefficients(order, b, g, g0, scalars, phi, phi1, mean, roots)


def _basis_forms(column) -> tuple:
    """(G^T S G)_bb for the four invariant S of one column of series (indexed by output cell (row, col))."""
    by_col = [sum(column[k::STREAMS], arb_series([0])) for k in range(STREAMS)]
    by_row = [sum(column[r * STREAMS:(r + 1) * STREAMS], arb_series([0])) for r in range(STREAMS)]
    total = sum(by_col, arb_series([0]))
    return (sum((s * s for s in column), arb_series([0])), sum((s * s for s in by_col), arb_series([0])),
            sum((s * s for s in by_row), arb_series([0])), total * total)


def _contraction(m: arb_mat) -> arb_mat:
    """vec(S) -> vec(E[G^T S G]) from M[(c, a), (d, b)] = sum E G_ca G_db over the representatives (twirled)."""
    n = CELLS * CELLS
    flat = _twirl([m[i, j] for i in range(n) for j in range(n)], 4)        # order (c, a, d, b)
    return arb_mat(n, n, [flat[((c * CELLS + a) * CELLS + d) * CELLS + b] for a in range(CELLS)
                          for b in range(CELLS) for c in range(CELLS) for d in range(CELLS)])


def _trace_contraction(m: arb_mat) -> arb_mat:
    """vec(S) -> E tr(G_1^T S G) / 16 (one row)."""
    n = CELLS * CELLS
    flat = _twirl([m[i, j] for i in range(n) for j in range(n)], 4)
    return arb_mat(1, n, [sum((flat[((c * CELLS + a) * CELLS + d) * CELLS + a] for a in range(CELLS)), arb(0))
                          / CELLS for c in range(CELLS) for d in range(CELLS)])


# ----- majorants (P474 3.3-3.5, 4.4) ----------------------------------------------------------------------------------
def _majorant_step(x, q, p, g, one):
    """(17): one normalisation, n = 4 (0.289 > 1/sqrt(12), 1.1e-6 >= eps / (m + eps))."""
    d = one / (one - g / 4)
    h = arb("0.289") * q + g / 4 + q * q * d / 16
    x = (x + p * q * d / 4) * (one / (one - h))
    p = (p + x * q / 4) * d
    e = arb("1.1e-6") * (q + g) * (one / (one - (q + g) / 2))
    return x, p, e, e


@functools.cache
def _majorant_series():
    """(19)'s w_k (all components, with the 2e-17 allowance at 0.7) and the grand-mean component's, after 39
    normalisations from (16), and W(0.7), G(0.7)."""
    saved = ctx.cap
    ctx.cap = SERIES
    try:
        one, t = arb_series([1]), arb_series([0, 1])
        c = arb("0.578")
        lam = [arb(0), arb(1)]
        for k in range(2, SERIES):             # (15)
            lam.append((c * lam[k - 1] + sum((lam[i] * lam[k - 1 - i] for i in range(1, k - 1)), arb(0)) / 4) / k)
        lam = arb_series(lam)
        state = (lam, (lam + t) / 2, arb_series([0]), arb_series([0]))
        for _ in range(2 * MIN_ITERS - 1):
            state = _majorant_step(*state, one)
        beta = (1 - c ** 2).sqrt()
        lam07 = 2 * (beta * (beta * arb("0.7") / 2 + (c / beta).atan()).tan() - c)
        scalar = (lam07, (lam07 + arb("0.7")) / 2, arb(0), arb(0))
        for _ in range(2 * MIN_ITERS - 1):
            scalar = _majorant_step(*scalar, arb(1))
    finally:
        ctx.cap = saved
    allowance = arb("2e-17")
    total = [sum(cs, arb(0)) for cs in zip(*(_coeffs(s, SERIES) for s in state))]
    pad = [arb(0)] + [allowance / arb("0.7") ** k for k in range(1, SERIES)]
    w = [a + p for a, p in zip(total, pad)]
    mean = [a + p for a, p in zip(_coeffs(state[3], SERIES), pad)]
    return w, mean, sum(scalar, arb(0)) + allowance, scalar[3] + allowance


def _value(a, t, top):
    """sum_k a_k t^k with the coefficients beyond the list bounded by top / 0.7^k (a Cauchy bound at 0.7)."""
    q = t / arb("0.7")
    return sum((c * t ** k for k, c in enumerate(a)), arb(0)) + top * q ** len(a) / (1 - q)


def _chi12_moment(k: int, sigma) -> arb:
    """E t^k, t = sigma chi_12, k even."""
    m = arb(1)
    for j in range(0, k, 2):
        m *= (12 + j) * sigma ** 2
    return m


def _chi12_tail(p: int, lam, r, sigma) -> arb:
    """(32): E[t^p e^(lam t); t > r], infinite where its denominator is not positive."""
    den = r / sigma ** 2 - lam - (11 + p) / r
    if not den > 0:
        return arb("inf")
    return r ** (11 + p) * (-(r ** 2) / (2 * sigma ** 2) + lam * r).exp() / (32 * 120 * sigma ** 12 * den)


def _compositions(k: int, p: int):
    for cuts in combinations(range(1, k), p - 1):
        ends = (0,) + cuts + (k,)
        yield [ends[i + 1] - ends[i] for i in range(p)]


def _power(a, p: int, n: int) -> list:
    out = [arb(1)] + [arb(0)] * (n - 1)
    for _ in range(p):
        out = [sum((out[i] * a[k - i] for i in range(k + 1)), arb(0)) for k in range(n)]
    return out


def _angular(a, ratio: dict, p: int, k: int) -> arb:
    """(29): over the compositions of k into p parts, prod a_j times the two smallest ratios (one for p = 1)."""
    total = arb(0)
    for parts in _compositions(k, p):
        term = arb(1)
        for j in parts:
            term *= a[j]
        for r in sorted((ratio.get(j, arb(1)) for j in parts), key=lambda r: r.upper())[:min(2, p)]:
            term *= r
        total += term
    return total


def _ratios(a, ell: dict) -> dict:
    """(28): r_j = min(1, ell_j / (a_j sqrt(E chi_12^(2j))))."""
    out = {}
    for j, norm in ell.items():
        r = norm / (a[j] * _chi12_moment(2 * j, arb(1)).sqrt())
        out[j] = r if r.upper() < 1 else arb(1)
    return out


class _Bounds:
    """P474 4.4-4.5 at one sigma > 0: majorants scaled by the zero-logit b and g (C1 / C4's Gamma(t))."""

    def __init__(self, c: _Coefficients, eps: float, sigma: float):
        self.s, self.r = arb(sigma), arb("0.65")
        w, mean, w07, g07 = _majorant_series()
        geo = c.b * arb(3).sqrt() / 2 / c.g.sqrt()            # b ||e_b H||_F / sqrt(g) (P474 4.4)
        self.w = w
        self.mean = mean
        self.d = [arb(0)] + [geo * (j + 1) * w[j + 1] for j in range(1, SERIES - 1)]
        q = self.r / arb("0.7")
        top = len(self.d)       # beyond the list D*_j <= geo (j + 1) W(0.7) / 0.7^(j + 1), summed in closed form
        self.d_r = (sum((x * self.r ** k for k, x in enumerate(self.d)), arb(0))
                    + geo * w07 / arb("0.7") * q ** top * (top + 1 - top * q) / (1 - q) ** 2)
        self.w_r = _value(w, self.r, w07)
        self.mean_r = _value(mean, self.r, g07)
        root = c.g.sqrt()
        delta = arb(eps) / arb("0.99")
        self.gam = [12 / root, 16 / root, 32 * delta / root, 16 * delta ** 2 / root]   # C4, in y = e^(4t)
        self.vmax = 1 / c.b - 1
        ell = lambda name: {j: c.scalars[f"{name}_{j}"][j].sqrt() for j in range(1, ORDER + 1)}
        self.ell_g = ell("G")
        self.r_g = _ratios(self.d, self.ell_g)
        self.r_v = _ratios(w, ell("v"))
        self.ell_v1 = ell("v")[1]

    def moment(self, k: int) -> arb:
        return _chi12_moment(k, self.s)

    def out_poly(self, a) -> arb:
        """E[(t / R*)^4 sum_(1 <= k <= 10) a_k t^k; t > R*]."""
        return sum((a[k] * _chi12_tail(4 + k, arb(0), self.r, self.s) for k in range(1, min(DEGREE + 1, len(a)))),
                   arb(0)) / self.r ** 4

    def out_const(self, value) -> arb:
        return value * _chi12_tail(4, arb(0), self.r, self.s) / self.r ** 4

    def out_gamma(self, p: int) -> arb:
        """E[(t / R*)^4 Gamma(t)^p; t > R*]."""
        poly = [arb(1)]
        for _ in range(p):
            new = [arb(0)] * (len(poly) + 3)
            for i, x in enumerate(poly):
                for j, y in enumerate(self.gam):
                    new[i + j] += x * y
            poly = new
        return sum((cf * _chi12_tail(4, arb(4 * m), self.r, self.s) for m, cf in enumerate(poly)), arb(0)) / self.r ** 4

    def tail(self, a, ratio, p: int, a_r) -> arb:
        """(29)-(31): the even degrees >= 12 of (series a)^p on t <= R* (angular to 24, scalar to 48, then a(R*))."""
        total = sum((self.moment(k) * _angular(a, ratio, p, k) for k in range(12, 25, 2)), arb(0))
        powered = _power(a, p, 49)
        total += sum((self.moment(k) * powered[k] for k in range(26, 49, 2)), arb(0))
        return total + a_r ** p * self.moment(50) / self.r ** 50

    def v_power(self, p: int) -> tuple[arb, arb]:
        """(tail, complement) of an entry product of p factors v (|v| <= max(1, 1 / b - 1))."""
        return (self.tail(self.w, self.r_v, p, self.w_r),
                self.out_const(self.vmax ** p) + self.out_poly(_power(self.w, p, DEGREE + 1)))

    def v_mean(self) -> arb:
        """A bound on |E v - sum_k c_k sigma^(2k)|: E v reads only the grand-mean component of v (every degree >= 4,
        its series majorised by ``mean``)."""
        inner = self.mean_r / 4 * self.moment(4) / self.r ** 4
        return inner + self.out_const(self.vmax) + self.out_poly([arb(0)] + [x / 4 for x in self.mean[1:DEGREE + 1]])

    def u_series(self, lin) -> list:
        """(26) with the linear term scaled: u's coefficient majorant 2 lin D* + D*^2."""
        square = _power(self.d, 2, SERIES - 1)
        return [2 * lin * x + y for x, y in zip(self.d, square)]

    def u_power(self, p: int, lin, ell: dict | None) -> tuple[arb, arb]:
        """(tail, complement) of u^p, u = (q - q0) / ||S||: (30) for p = 1, (29) with u's own ratios above;
        |u|^p <= Gamma^2p + 1 (q / ||S|| <= Gamma^2, q0 / ||S|| <= 1)."""
        u = self.u_series(lin)
        u_r = 2 * lin * self.d_r + self.d_r ** 2
        if p == 1:
            square = _power(self.d, 2, 49)
            tail = sum((self.moment(k) * (2 * lin * self.d[k] + _angular(self.d, self.r_g, 2, k))
                        for k in range(12, 25, 2)), arb(0))
            tail += sum((self.moment(k) * (2 * lin * self.d[k] + square[k]) for k in range(26, 49, 2)), arb(0))
            tail += u_r * self.moment(50) / self.r ** 50
        else:
            tail = self.tail(u, _ratios(u, ell), p, u_r)
        return tail, self.out_gamma(2 * p) + self.out_const(arb(1)) + self.out_poly(_power(u, p, DEGREE + 1))


@functools.cache
def _bounds(iters: int, eps: float, sigma: float) -> _Bounds:
    return _Bounds(_coefficients(iters, eps, ORDER), eps, sigma)


def _at(cs, sigma: float) -> arb:
    """sum_k c_k sigma^(2k)."""
    s2 = arb(sigma) ** 2
    return sum((c * s2 ** k for k, c in enumerate(cs)), arb(0))


def _plusminus(x) -> arb:
    return arb(0, x.upper())


def _setup(iters: int, eps: float, sigma: float):
    """(the coefficients, their bounds at sigma or None at sigma = 0)."""
    premises(iters, eps, sigma)
    if sigma <= 0.0:
        return _coefficients(iters, eps, 0), None
    return _coefficients(iters, eps, ORDER), _bounds(iters, eps, sigma)


def accepted(what: str, low: np.ndarray, high: np.ndarray, scale: float) -> np.ndarray:
    """The midpoints of an enclosure, refused where any entry is wider than `step_constants.ENCLOSURE_TOLERANCE` of
    ``scale``: the size of what the rules read from it (a covariance's or a correlation's centred part)."""
    from .step_constants import ENCLOSURE_TOLERANCE
    if not np.all(high - low <= ENCLOSURE_TOLERANCE * scale):          # also a NaN
        worst = np.unravel_index(np.argmax(high - low), np.shape(high))
        raise FirstStepRefused(f"sinkhorn {what} is only enclosed in [{np.asarray(low)[worst]:.9g}, "
                               f"{np.asarray(high)[worst]:.9g}], wider than {ENCLOSURE_TOLERANCE:g} of {scale:.9g}")
    return (low + high) / 2


def _bounds_of(xs) -> tuple[np.ndarray, np.ndarray]:
    xs = np.array(xs, dtype=object)
    return (np.vectorize(lambda x: float(x.lower()), otypes=[float])(xs),
            np.vectorize(lambda x: float(x.upper()), otypes=[float])(xs))


def _scalar(what: str, x: arb) -> float:
    from .step_constants import enclosed_midpoint
    return enclosed_midpoint(f"sinkhorn {what}", float(x.lower()), float(x.upper()))


# ----- entries --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Entries:
    mean: arb       # E v
    square: arb     # E v^2
    pairs: list     # E[v_a v_b], 16 x 16
    fourth: arb     # E (1 + v)^4
    explained: arb  # (E[v_1 v])^2 / E v_1^2: v's projection on its linear part (P474 5.4)


@functools.cache
def _entries(iters: int, eps: float, sigma: float) -> _Entries:
    c, bound = _setup(iters, eps, sigma)
    sc = c.scalars
    if bound is None:
        zero = arb(0)
        return _Entries(zero, zero, [[zero] * CELLS for _ in range(CELLS)], arb(1), zero)
    mean = _at(sc["v"], sigma) + _plusminus(bound.v_mean())
    parts = [bound.v_power(p) for p in (2, 3, 4)]
    pair = {k: _at(sc[f"v_{k}"], sigma) + _plusminus(sum(parts[0], arb(0))) for k in ("same", "row", "col", "other")}
    kinds = [[("same" if a == b else "row" if a // STREAMS == b // STREAMS else "col" if a % STREAMS == b % STREAMS
               else "other") for b in range(CELLS)] for a in range(CELLS)]
    fourth_cs = [6 * x + 4 * y + z for x, y, z in zip(sc["v_same"], sc["v3"], sc["v4"])]
    fourth = (1 + 4 * mean + _at(fourth_cs, sigma)
              + _plusminus(sum((k * (t + o) for k, (t, o) in zip((6, 4, 1), parts)), arb(0))))
    m = bound
    lv1 = m.ell_v1 / arb(12).sqrt()        # v_1's angular L2 norm
    tail = sum((m.moment(k) * lv1 * m.w[k - 1] for k in range(12, 49, 2)), arb(0))
    tail += m.w[1] * m.w_r * m.moment(50) / m.r ** 49
    outer = (m.out_poly([arb(0), arb(0)] + [m.w[1] * m.w[k - 1] for k in range(2, DEGREE + 1)])
             + m.w[1] * m.vmax * _chi12_tail(5, arb(0), m.r, m.s) / m.r ** 4)
    e1 = _at(sc["E1"], sigma) + _plusminus(tail + outer)
    explained = e1 ** 2 / (sc["v_same"][1] * arb(sigma) ** 2)
    return _Entries(mean, pair["same"], [[pair[k] for k in row] for row in kinds], fourth, explained)


@dataclass(frozen=True)
class Forward:
    """The output's moments: E B (every entry), E[B_a B_b] (16 x 16, row-major), E B^4."""
    mean: float
    second: np.ndarray
    fourth: float


def forward(iters: int, eps: float, sigma: float) -> Forward:
    """B's moments at logit RMS ``sigma``, each its accepted enclosure's midpoint: E[B (x) B] relative to its centred
    part b^2 Var(v) (what the covariance along the entries reads), E B within that part over 2 E B (its first-order effect
    on it), E B^4 relative to itself."""
    with _arb():
        e = _entries(iters, eps, sigma)
        b = _coefficients(iters, eps, 0).b
        centred = max(float((b * b * (e.square - e.mean ** 2)).lower()), 0.0)
        # E B moves the covariance read (E[B (x) B] - (E B)^2) by 2 E B dB to first order
        mean_b = b * (1 + e.mean)
        mean = float(accepted("E B", *_bounds_of([mean_b]), centred / (2 * float(mean_b.upper())))[0])
        second = accepted("E[B (x) B]", *_bounds_of([[b * b * (1 + 2 * e.mean + x) for x in row] for row in e.pairs]),
                          centred)
        fourth = _scalar("E B^4", b ** 4 * e.fourth)
    return Forward(mean, second, fourth)


def _correlation_map(what: str, whole: arb, chaos0: arb, explained: arb, rest: arb):
    """The vectorised map c -> E[F(Z) F(Z')] / E F^2, Z' = c Z + sqrt(1 - c^2) Y (Y an independent copy), of a
    functional with E F^2 = ``whole``, chaos-0 energy ``chaos0``, ``explained`` on one first-chaos direction and
    ``rest`` beyond (chaos >= 1): by Mehler (P474 (40)) E F^2 - E F F' = sum_j (1 - c^j) |F^[j]|^2, with 1 - c^j
    exactly 1 - c on the explained part and in [1 - c, 1] (c >= 0) or [1 - |c|, 1 + |c|] (c < 0) on the rest; 1 at
    c = 1. Accepted against the centred part (whole - chaos0) / whole that a fluctuation correlation reads; the
    affine bounds are evaluated in float from the arb parts."""
    (el, eh), (rl, rh), (wl, wh) = ((max(float(x.lower()), 0.0), float(x.upper())) for x in (explained, rest, whole))
    if not wl > 0:
        raise FirstStepRefused(f"sinkhorn {what}: E F^2 is not enclosed away from 0 (in [{wl:.9g}, {wh:.9g}])")
    centred = max(float((whole - chaos0).lower()), 0.0) / wh

    def correlation(c):
        c = np.asarray(c, dtype=float)
        kept = c < 1.0
        lost_low = np.where(kept, (1 - c) * el + (1 - np.abs(c)) * rl, 0.0)
        lost_high = np.where(kept, (1 - c) * eh + (1 - np.minimum(c, 0.0)) * rh, 0.0)
        return accepted(what, 1 - lost_high / wl, 1 - lost_low / wh, centred)
    return correlation


def forward_correlation(iters: int, eps: float, sigma: float):
    """The vectorised map c -> E[B_a(Z) B_a(Z')] / E B_a^2 (`_correlation_map`; v = B / b - 1)."""
    with _arb():
        e = _entries(iters, eps, sigma)
        return _correlation_map("use correlation", 1 + 2 * e.mean + e.square, (1 + e.mean) ** 2, e.explained,
                                e.square - e.mean ** 2 - e.explained)


# ----- the logits' gradient -------------------------------------------------------------------------------------------
def _symmetric(s: np.ndarray) -> np.ndarray:
    """S as read: (S + S^T) / 2, exactly symmetric in float (a rounding asymmetry of the cotangent's moments goes)."""
    s = np.asarray(s, dtype=float)
    return (s + s.T) / 2


@dataclass(frozen=True)
class _Cotangent:
    """S (the cotangent's second moments over the 16 entries) in arb: vec(S), ||S||_2 <= sqrt(||S||_1 ||S||_inf),
    and ``linear`` = max_b |S G0 e_b|, the linear term of R (the referee's (a)); divided by the norm a majorant
    is in."""
    vec: arb_mat
    norm: arb
    linear: arb


def _cotangent(c: _Coefficients, s: tuple) -> _Cotangent:
    m = arb_mat(CELLS, CELLS, list(s))
    rows = max((sum((abs(m[i, j]) for j in range(CELLS)), arb(0)) for i in range(CELLS)), key=lambda x: x.upper())
    norm = arb(rows.upper())            # S symmetric: ||S||_1 = ||S||_inf
    p = m * c.g0
    linear = max(sum((arb(abs(p[i, b]).upper()) ** 2 for i in range(CELLS)), arb(0)).sqrt().upper()
                 for b in range(CELLS))
    return _Cotangent(arb_mat(CELLS * CELLS, 1, list(s)), norm, arb(linear))


def _form(c: _Coefficients, bound: _Bounds | None, cot: _Cotangent, sigma: float) -> list:
    """E[G^T S G] (16 x 16 arb)."""
    values = [c.phi[k] * cot.vec for k in range(c.order + 1)]
    spread = arb(0)
    if bound is not None and cot.norm != 0:      # R is linear in S: exactly 0 at S = 0
        spread = _plusminus(cot.norm * sum(bound.u_power(1, cot.linear / cot.norm, None), arb(0)))
    return [[_at([v[a * CELLS + b, 0] for v in values], sigma) + spread for b in range(CELLS)] for a in range(CELLS)]


def _key(s: np.ndarray) -> tuple:
    return tuple(float(x) for x in _symmetric(s).ravel())


def backward(iters: int, eps: float, sigma: float, s: np.ndarray) -> np.ndarray:
    """E[J^T S J] (16 x 16) for the cotangent's second moments ``s`` over the output's 16 entries (row-major,
    `_symmetric`), each entry within `step_constants.ENCLOSURE_TOLERANCE` of the diagonal's mean."""
    with _arb():
        low, high = _bounds_of(_backward(iters, eps, sigma, _key(s)))
    return accepted("E[J^T S J]", low, high, max(float(np.mean(np.diag(low))), 0.0))


@functools.cache
def _backward(iters: int, eps: float, sigma: float, s: tuple) -> list:
    c, bound = _setup(iters, eps, sigma)
    return [[c.g * x for x in row] for row in _form(c, bound, _cotangent(c, s), sigma)]


def positive_semidefinite(s: np.ndarray) -> Passed:
    """Whether the float matrix ``s`` is symmetric positive semidefinite, decided exactly (LDL^T in rationals)."""
    m = [[Fraction(float(x)) for x in row] for row in np.asarray(s, dtype=float)]
    n = len(m)
    if any(m[i][j] != m[j][i] for i in range(n) for j in range(i)):
        return False
    for k in range(n):
        pivot = m[k][k]
        if pivot < 0 or (pivot == 0 and any(m[k][j] for j in range(k + 1, n))):
            return False
        if pivot:
            for i in range(k + 1, n):
                f = m[i][k] / pivot
                for j in range(k + 1, n):
                    m[i][j] -= f * m[k][j]
    return True


def backward_correlation(iters: int, eps: float, sigma: float, s: np.ndarray):
    """The vectorised map c -> E tr(J(Z)^T S J(Z')) / E tr(J^T S J) (`_correlation_map` in the S semi-inner product:
    chaos 0 is |E G|_S^2, the explained direction G's linear part; P474 5.5 with S)."""
    premises(iters, eps, sigma)
    s = _symmetric(s)
    if not positive_semidefinite(s):
        raise FirstStepRefused("sinkhorn: the cotangent's second moments along the streams are not positive "
                               "semidefinite (the correlation's projections need an inner product)")
    with _arb():
        return _correlation_map("gradient use correlation", *_gradient_parts(iters, eps, sigma, _key(s)))


@functools.cache
def _gradient_parts(iters: int, eps: float, sigma: float, s: tuple) -> tuple[arb, arb, arb, arb]:
    """(E <G, G>_S, |E G|_S^2, |its part on G's linear part G_1|^2, the rest), <A, B>_S = tr(A^T S B) / 16."""
    c, bound = _setup(iters, eps, sigma)
    cot = _cotangent(c, s)
    form = _form(c, bound, cot, sigma)
    whole = sum((form[a][a] for a in range(CELLS)), arb(0)) / CELLS
    m = arb_mat(CELLS, CELLS, list(s))
    mean = arb_mat(CELLS, CELLS, [_at([e[i, j] for e in c.mean_jacobian], sigma) for i in range(CELLS)
                                  for j in range(CELLS)])
    energy = sum(((mean.transpose() * m * mean)[a, a] for a in range(CELLS)), arb(0)) / CELLS
    if bound is None:
        return whole, energy, arb(0), whole - energy
    lg1 = bound.ell_g[1] / arb(12).sqrt()               # G_1's angular L2 norm
    d = bound.d
    # |E G e_b - mean e_b|: G's degree >= 12 tail and its Gaussian complement (G0's |G0 e_b| = 1 included)
    t_a = sum((bound.moment(k) * d[k] for k in range(12, 49, 2)), arb(0)) + bound.d_r * bound.moment(50) / bound.r ** 50
    r = t_a + bound.out_gamma(1) + bound.out_poly(d) + bound.out_const(arb(1))
    column = max(sum((arb(abs(mean[i, 0]).upper()) ** 2 for i in range(CELLS)), arb(0)).sqrt().upper(), 0.0)
    chaos0 = energy + _plusminus(cot.norm * (2 * column * r + r ** 2))     # E G equivariant: its columns alike
    t_d = (sum((bound.moment(k) * lg1 * d[k - 1] for k in range(12, 49, 2)), arb(0))
           + d[1] * bound.d_r * bound.moment(50) / bound.r ** 49)
    o_d = (bound.out_poly([arb(0), arb(0)] + [d[1] * d[k - 1] for k in range(2, DEGREE + 1)])
           + sum((d[1] * cf * _chi12_tail(5, arb(4 * j), bound.r, bound.s) for j, cf in enumerate(bound.gam)), arb(0))
           / bound.r ** 4)
    linear_cs = [arb(0)] + [(row * cot.vec)[0, 0] for row in c.phi1[1:]]
    along_g1 = _at(linear_cs, sigma) + _plusminus(cot.norm * (t_d + o_d))
    explained = along_g1 ** 2 / (linear_cs[1] * arb(sigma) ** 2) if linear_cs[1] > 0 else arb(0)
    return whole, chaos0, explained, whole - chaos0 - explained


def _invariant(s: np.ndarray) -> tuple[Fraction, ...] | None:
    """S's coordinates on the indicators of the same cell, the same column, the same row and any pair (the basis
    `_basis_forms` reads), or None where S is not invariant under the joint row and column permutations."""
    ids, _ = _classes(2)
    values = defaultdict(set)
    for i, x in zip(ids, np.asarray(s, dtype=float).ravel()):
        values[i].add(Fraction(float(x)))
    if any(len(v) != 1 for v in values.values()):
        return None
    same, col, row, other = (values[ids[k]].pop() for k in (0, STREAMS, 1, STREAMS + 1))
    return same - col - row + other, col - other, row - other, other


def backward_roots(iters: int, eps: float, sigma: float, s: np.ndarray) -> tuple[float, float]:
    """(E sqrt(q), E q^2) for q = (J^T S J)_bb (every b alike), S invariant and positive semidefinite (the cubature
    reads permutation-averaged observables; `_symmetric`)."""
    premises(iters, eps, sigma)
    coords = _invariant(_symmetric(s))
    if coords is None:
        raise FirstStepRefused("sinkhorn: E sqrt((J^T S J)_bb) and E (J^T S J)_bb^2 for a cotangent whose second "
                               "moments along the streams are not invariant under the streams' permutations")
    if min(_eigenvalues(coords)) < 0:
        raise FirstStepRefused("sinkhorn: the cotangent's second moments along the streams are not positive "
                               "semidefinite")
    with _arb():
        if not _q0(iters, eps, coords) > 0:
            raise FirstStepRefused("sinkhorn: the cotangent's second moments annihilate J(0) e_b: E sqrt((J^T S J)_bb) "
                                   "is O(sigma) there, not analytic in sigma^2 (outside the certificate), and "
                                   "E (J^T S J)_bb^2 needs its sigma^4 coefficient and a sigma^6 remainder (not derived)")
        root, square = _roots(iters, eps, sigma, coords)
        return _scalar("E sqrt((J^T S J)_bb)", root), _scalar("E (J^T S J)_bb^2", square)


def _eigenvalues(coords: tuple) -> tuple:
    s_i, s_col, s_row, s_j = coords
    return s_i + 4 * s_col + 4 * s_row + 16 * s_j, s_i + 4 * s_col, s_i + 4 * s_row, s_i


def _q0(iters: int, eps: float, coords: tuple) -> arb:
    """(G(0)^T S G(0))_bb (every b alike)."""
    c = _coefficients(iters, eps, 0)
    return sum((_exact(w) * _coeffs(f)[0] for w, f in zip(coords, c.roots[0][1][0])), arb(0))


@functools.cache
def _roots(iters: int, eps: float, sigma: float, coords: tuple) -> tuple[arb, arb]:
    norm = _exact(max(_eigenvalues(coords)))
    weights = [_exact(x) for x in coords]
    c, bound = _setup(iters, eps, sigma)
    q0 = _q0(iters, eps, coords)
    if bound is None:
        return (q0 * c.g).sqrt(), (q0 * c.g) ** 2
    sums = defaultdict(lambda: [arb(0)] * (c.order + 1))
    for w, columns in c.roots:
        obs = defaultdict(lambda: arb_series([0]))
        for forms in columns:
            u = (sum((x * f for x, f in zip(weights, forms)), arb_series([0])) - q0) / norm
            u2 = u * u
            for name, series in (("u", u), ("u2", u2), ("u3", u2 * u), ("u4", u2 * u2)):
                obs[name] += series
            for j in range(1, ORDER + 1):
                h = arb_series([0] * j + [_coeffs(u)[j]])
                obs[f"u_{j}"] += h * h
        for name, series in obs.items():
            cs = _coeffs(series)
            for k in range(c.order + 1):
                if w[k]:
                    sums[name][k] += w[k] * cs[2 * k] / CELLS
    cs = {name: [x / (2 ** k * math.factorial(k)) for k, x in enumerate(v)] for name, v in sums.items()}
    # u = (q - q0) / ||S||_2: its linear coefficient max_b |S G0 e_b| in the same units
    lin = _cotangent(c, tuple(float(_entry(coords, a, b)) for a in range(CELLS) for b in range(CELLS))).linear / norm
    ell = {j: cs[f"u_{j}"][j].sqrt() for j in range(1, ORDER + 1)}
    parts = {p: bound.u_power(p, lin, ell) for p in (1, 2, 3, 4)}
    lam2 = q0 / norm
    square_cs = [2 * lam2 * x + y for x, y in zip(cs["u"], cs["u2"])]
    square = (q0 ** 2 + norm ** 2 * (_at(square_cs, sigma)
                                     + _plusminus(2 * lam2 * sum(parts[1], arb(0)) + sum(parts[2], arb(0))))) * c.g ** 2
    rho = norm / q0                         # u' = q / q0 - 1 = rho u (P474 5.3; the referee's (b))
    u = bound.u_series(lin)
    taylor = [_power(u, p, DEGREE + 1) for p in (1, 2, 3)]
    p3 = [rho * x / 2 - rho ** 2 * y / 8 + rho ** 3 * z / 16 for x, y, z in zip(cs["u"], cs["u2"], cs["u3"])]
    tail = rho * parts[1][0] / 2 + rho ** 2 * parts[2][0] / 8 + rho ** 3 * parts[3][0] / 16
    outer = (rho * bound.out_gamma(2) / 2 + rho ** 2 * bound.out_gamma(4) / 8 + rho ** 3 * bound.out_gamma(6) / 16
             + rho.sqrt() * bound.out_gamma(1) + bound.out_const(arb(2))
             + bound.out_poly([rho * x / 2 + rho ** 2 * y / 8 + rho ** 3 * z / 16 for x, y, z in zip(*taylor)]))
    polynomial = _at(p3, sigma) + _plusminus(tail + outer)
    # sqrt(1 + u') = 1 + P3(u') - R, 0 <= R <= 5 u'^4 / 16 (38); E[u'^4; t <= R*] from u^4's coefficients and tail
    quartic = rho ** 4 * (_at(cs["u4"], sigma) + parts[4][0] + bound.out_poly(_power(u, 4, DEGREE + 1)))
    low = 1 + polynomial.lower() - 5 * quartic.upper() / 16
    root = (q0 * c.g).sqrt() * arb(low).union(arb(1 + polynomial.upper()))
    return root, square


def _exact(x: Fraction) -> arb:
    return arb(x.numerator) / x.denominator


def _entry(coords, a: int, b: int) -> Fraction:
    s_i, s_col, s_row, s_j = coords
    return s_i * (a == b) + s_col * (a % STREAMS == b % STREAMS) + s_row * (a // STREAMS == b // STREAMS) + s_j
