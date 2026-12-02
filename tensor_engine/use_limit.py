"""A matrix step read in the width limit at its uses: deterministic expectations over the uses' Gaussian vectors.

The summed gradient at unit scale is G = Delta X^T over K uses (`step_constants.gradient_ensemble`): row i of Delta is
p_i^(1/2) d_i, row j of X is s_j^(1/2) x_j, all independent, d_i ~ N(0, C_d), x_j ~ N(0, C_x). ``spaces`` gives the use
covariances on their invariant subspaces, ``[(multiplicity, D, S), ...]`` (`use_kernels.Block`: E with multiplicity
B - 1, E + B F once); ``rows`` = p (m entries), ``cols`` = s (n entries). With C_d^(1/2) C_x^(1/2) = P diag(sigma) Q^T,
d = C_d^(1/2) P u and x = C_x^(1/2) Q v (u, v standard) make every form diagonal: d . x = Sum sigma_k u_k v_k,
d^T C_x d = Sum sigma_k^2 u_k^2, x^T C_d x = Sum sigma_k^2 v_k^2, and Sum_use x_use^2 = Sum_kl r_kl v_k v_l with
r = Q^T C_x Q. Each step below is a function of these forms, so its expectations are those of Gaussian quadratic forms
(`quadratic_forms`). ``spaces=None``: independent entries G_ij = (p_i s_j)^(1/2) z_ij (a lookup's columns).

Gains are E <G, U> per unit gradient scale (multiply by k rms(delta) rms(x)); sizes are ||U||_F. A population mean on
G (`GradientLaw.mean`) is not covered: it makes a row's norm noncentral, whose mean over the row's d is no Gaussian
quadratic form's.

A width limit replaces a second moment summed over rows (columns), as a column's C_j = s_j Sum_i p_i (d_i . x_j)^2,
by its mean: given x_j its relative variance is 2 / m_eff, m_eff = (Sum p)^2 / Sum p^2 (n_eff with s for the rows'),
so the limit's error is O(1 / m_eff + 1 / n_eff), not bounded; a limit is refused where that variance is at least 1
(an effective count at most 2, `_concentrates`) unless one row or column is live, a rank-one G read exactly.

The factored and Sinkhorn limits (functions of the coordinates' squares and independent signs) also read non-Gaussian
signals and inputs (``kurt``, the signals' and the inputs' kurtoses): each coordinate's square a Gamma of mean 1 and
variance kurt - 1, i.e. chi^2_dof / dof, dof = 2 / (kurt - 1), so Q = Sum w_k u_k^2 is the Gaussian form of weights
w / dof and counts times dof, E[u_k^2 f(Q)] its E[z_k^2 f(Q)] and E[u_k^4 f(Q)] = kurt E[f] with k's count raised by
4 (a moment match, as `step_constants.gamma_root`; no error bound). Only for independent uses alike on either side
(`_isotropic`), where a coordinate's square sums the uses' own: on correlated uses a coordinate mixes them and its
kurtosis is not the marginal's, refused. Row, column and sign steps read a use sum's law given the other side, which
this does not determine: their readings stay the Gaussian ensemble's.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np

from .errors import FirstStepRefused
from .quadratic_forms import inverse_mean, inverse_root_weights, inverse_weights, root_mean

BLOCKS = ("rows", "columns", "entry")
GAUSSIAN = (3.0, 3.0)       # the signals' and inputs' kurtoses of the Gaussian ensemble


def _root(a: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def coordinates(spaces) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sigma^2, multiplicity, diag r) per whitened coordinate (see the module docstring); D, S clipped to PSD."""
    sigma2, counts, r = [], [], []
    for multiplicity, d, s in spaces:
        d, s = np.atleast_2d(np.asarray(d, dtype=float)), np.atleast_2d(np.asarray(s, dtype=float))
        if d.shape != s.shape or d.shape[0] != d.shape[1] or multiplicity <= 0:
            raise ValueError(f"a use subspace needs square D, S of one shape and a positive multiplicity, got "
                             f"{d.shape}, {s.shape}, {multiplicity}")
        root_s = _root(s)
        _, sv, qt = np.linalg.svd(_root(d) @ root_s)
        sigma2.extend(sv ** 2)
        counts.extend([multiplicity] * len(sv))
        r.extend(np.sum((root_s @ qt.T) ** 2, axis=0))
    return np.array(sigma2), np.array(counts, dtype=float), np.array(r)


def _weights(form: np.ndarray, counts: np.ndarray, kind, dof: float = 1.0) -> np.ndarray:
    """``kind`` (`inverse_weights` or `inverse_root_weights`) of Q = Sum form_k u_k^2, u_k^2 ~ chi^2_dof / dof, at each
    coordinate with form_k > 0 (0 elsewhere: every use below multiplies it by form_k)."""
    out = np.zeros_like(form)
    live = form > 0
    if live.any():
        out[live] = kind(form[live] / dof, counts[live] * dof).value
    return out


def _dof(kurt: float) -> float:
    """2 / (kurt - 1): a coordinate's square as chi^2_dof / dof (1 for a Gaussian's kurtosis, to rounding)."""
    if math.isclose(kurt, 3.0):
        return 1.0
    if kurt <= 1.0:
        raise FirstStepRefused(f"kurtosis {kurt:g}: entries of constant magnitude, whose squares have no Gamma law")
    return 2.0 / (kurt - 1.0)


def _isotropic(spaces) -> bool:
    """Every use subspace's D and S the same multiples of I (to rounding): independent uses alike on either side."""
    blocks = [np.atleast_2d(np.asarray(m, dtype=float)) for _, d, s in spaces for m in (d, s)]
    scales = [m[0, 0] for m in blocks]
    return (all(np.allclose(m, c * np.eye(len(m)), rtol=0.0, atol=1e-9 * abs(c)) for m, c in zip(blocks, scales))
            and all(math.isclose(c, scales[i % 2]) for i, c in enumerate(scales)))


def _forms(spaces, kurt) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """`coordinates` and the signals' and inputs' dof (module docstring); a non-Gaussian side on correlated uses is
    refused."""
    sigma2, counts, r = coordinates(spaces)
    dof_d, dof_x = _dof(kurt[0]), _dof(kurt[1])
    if (dof_d, dof_x) != (1.0, 1.0) and not _isotropic(spaces):
        raise FirstStepRefused(f"kurtoses {kurt[0]:g} (signals), {kurt[1]:g} (inputs) on correlated uses: a whitened "
                               "coordinate mixes uses, so its kurtosis is not theirs (no Gamma-matched reading)")
    return sigma2, counts, r, dof_d, dof_x


def _concentrates(v: np.ndarray, side: str) -> None:
    """Refuses a limit that reads a second moment summed over ``side`` ("rows" or "columns", variances v) as
    deterministic where its relative variance 2 / m_eff (n_eff; module docstring) is at least 1."""
    if v.sum() > 0:
        effective = float(v.sum() ** 2 / np.sum(v ** 2))
        if effective <= 2.0:
            raise FirstStepRefused(f"a width limit over {side} at {'m' if side == 'rows' else 'n'}_eff = "
                                   f"{effective:.3g} <= 2: a second moment over them, read as deterministic, has "
                                   "relative variance >= 1")


def _rank_one(p: np.ndarray, s: np.ndarray) -> bool:
    """One live row or column: G is rank one."""
    return np.count_nonzero(p) == 1 or np.count_nonzero(s) == 1


def _vector(v, name: str) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not v.size or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError(f"{name}: a non-empty vector of variances >= 0")
    return v


def _norm_mean(v: np.ndarray) -> float:
    """E sqrt(Sum v_j z_j^2)."""
    return root_mean(v, np.ones_like(v)).value


def _rank_limit(rank: float, m: int, n: int) -> None:
    """A spectral step's width limit holds its singular vectors to the uses' (or the live columns') only while their
    count stays below min(m, n), the live rows and columns."""
    if rank > min(m, n):
        raise FirstStepRefused(f"a spectral step on {rank:g} uses of a gradient of {m} x {n} live rows and columns: "
                               f"rank {rank:g} exceeds min(rows, cols), so its singular vectors are not the uses' (no "
                               "width limit)")


def _mapped_row_mean(p: np.ndarray, s: np.ndarray, singular_map) -> float:
    """E <G's row, Y's row> / ||Y's row|| per unit row variance for independent entries under a spectral map Y: as
    m -> inf at fixed live columns n', G^T G / Sum p -> Sum p diag(s), so Y -> G diag(w), w_j = p(t_j) / t_j, t_j =
    (s_j / Sum s)^(1/2) (on a repeated s_j the map is one scalar, whatever basis eigh picks): Sum_j s_j w_j E[z_j^2 /
    sqrt(Sum s w^2 z^2)]. A limit as `_coefficients`'s, refused for n' > m or m_eff <= 2."""
    live = s > 0
    _rank_limit(float(np.count_nonzero(live)), np.count_nonzero(p), s.size)
    _concentrates(p, "rows")
    t = np.sqrt(s[live] / s.sum())
    w = np.zeros_like(s)
    w[live] = np.asarray(singular_map(t), dtype=float) / t
    return float(np.sum(s * w * _weights(s * w ** 2, np.ones_like(s), inverse_root_weights)))


def _coefficients(spaces, p: np.ndarray, s: np.ndarray, singular_map):
    """(sigma^2, counts, r, pi): pi_k the coefficient of u_k v_k in the step's argument Y: sigma_k (Y = G), or
    p(sigma_k / ||sigma||) for a spectral map U p(S / ||G||_F) V^T, whose singular vectors and values concentrate on
    the uses' (Y = Delta Psi X^T, Psi deterministic: the uses' Grams over rows and columns read at their means) only
    while the rank K of the uses stays below min(m, n), and m_eff, n_eff exceed 2. The map acts on the nonzero singular
    values only (a direction G does not have stays zero, as a negative power leaves it)."""
    sigma2, counts, r = coordinates(spaces)
    if singular_map is None:
        return sigma2, counts, r, np.sqrt(sigma2)
    live = sigma2 > 0
    _rank_limit(float(counts[live].sum()), np.count_nonzero(p), np.count_nonzero(s))
    _concentrates(p, "rows")
    _concentrates(s, "columns")
    pi = np.zeros_like(sigma2)
    pi[live] = singular_map(np.sqrt(sigma2[live] / float(counts @ sigma2)))
    return sigma2, counts, r, pi


def normalised_step(spaces, rows, cols, block: str, singular_map=None) -> tuple[float, float]:
    """(gain, size) of Y's rows normalised to norm sqrt(n), columns to sqrt(m), or sign(Y) (``block``), Y = G or a
    spectral map of it (``singular_map``: p of `Orthogonal`). Rows: gain = sqrt(n) Sum_i p_i^(1/2) E||s^(1/2) z|| Phi,
    Phi = Sum_k sigma_k pi_k E[u_k^2 / sqrt(Sum pi^2 u^2)] (given d, a row of Y is Gaussian with i.i.d. coordinates and
    G's row its regression on it plus independent noise); columns: transposed; entry: sqrt(2/pi) Sum p^(1/2) Sum s^(1/2)
    Phi. Y = G: exact at every size. A spectral map: a limit m, n -> inf at fixed K, refused for K > min(m, n) or
    m_eff, n_eff <= 2; its error is O(K / min(m, n)) once the map is smooth on the singular values' finite-size spread
    O((K / min)^(1/2)), as the polar factor; Muon's quintic oscillates on that spread, so its gap does not shrink at
    that order over practical sizes (measured at 8 uses, 256 rows: gain 1.7%, action 3.5%; tests/test_use_limit.py).
    Independent entries under a spectral map: Y -> G diag(w) as m -> inf at fixed live columns (`_mapped_row_mean`),
    so the column and entry steps are G's and the rows' read w. A rank-one G (one live row or column) has Y = p(1) G /
    ||G||_F: G's step times the sign of p(1), exactly."""
    if block not in BLOCKS:
        raise ValueError(f"block {block!r}: one of {BLOCKS}")
    p, s = _vector(rows, "rows"), _vector(cols, "cols")
    if singular_map is not None and _rank_one(p, s):
        gain, size = normalised_step(spaces, p, s, block)
        sign = float(np.sign(singular_map(np.ones(1))[0]))
        return sign * gain, abs(sign) * size
    row_mean = _norm_mean(s)
    if spaces is None:
        phi = 1.0
        if singular_map is not None:
            row_mean = _mapped_row_mean(p, s, singular_map)
    else:
        sigma2, counts, _, pi = _coefficients(spaces, p, s, singular_map)
        if singular_map is None:
            phi = root_mean(sigma2, counts).value
        else:
            phi = float(np.sum(counts * np.sqrt(sigma2) * pi * _weights(pi ** 2, counts, inverse_root_weights)))
    live_rows, live_cols = np.count_nonzero(p), np.count_nonzero(s)
    if block == "rows":
        return (math.sqrt(s.size) * np.sqrt(p).sum() * row_mean * phi, math.sqrt(s.size * live_rows))
    if block == "columns":
        return (math.sqrt(p.size) * np.sqrt(s).sum() * _norm_mean(p) * phi, math.sqrt(p.size * live_cols))
    return math.sqrt(2 / math.pi) * np.sqrt(p).sum() * np.sqrt(s).sum() * phi, math.sqrt(live_rows * live_cols)


def normalised_action(spaces, rows, cols, block: str, singular_map=None) -> float:
    """E_u ||U x_u||^2 / (||U||_F^2 E x^2) of `normalised_step`'s U. With Gamma = Sum_k pi_k^2 r_kk E[u_k^2 / Sum pi^2 u^2]
    (the mean over d of |Cov(x, Y_ij)|^2 / Var Y_ij): rows [Gamma (Sum s - t) + t tr C_x] / (tr C_x mean s), t = Sum s_j^2
    E[z_j^2 / Sum s z^2], exact for Y = G (a row's input splits into its regression on Y's row plus independent noise);
    entry [Sum s tr C_x + ((Sum s^(1/2))^2 - Sum s) (2/pi) Gamma] / (n' tr C_x mean s), n' the nonzero columns, exact for
    Y = G; columns the same with Gamma's E[u_k^2 / sqrt(.)]^2 for (2/pi) E[u_k^2 / (.)], a limit m -> inf (two columns'
    cosine read as its limit, O(1 / m_eff), refused for m_eff <= 2; one live row: sign(G) sqrt(m), the entry ratio,
    and one live column has no pair, exact). A spectral map: also its limit (`normalised_step`); on a rank-one G, G's."""
    if block not in BLOCKS:
        raise ValueError(f"block {block!r}: one of {BLOCKS}")
    p, s = _vector(rows, "rows"), _vector(cols, "cols")
    if spaces is None:
        raise FirstStepRefused("action ratio on independent entries: no per-use inputs")
    if singular_map is not None and _rank_one(p, s):
        return normalised_action(spaces, p, s, block)
    if block == "columns" and np.count_nonzero(p) == 1:
        return normalised_action(spaces, p, s, "entry")
    if block == "columns" and np.count_nonzero(s) > 1:
        _concentrates(p, "rows")
    sigma2, counts, r, pi = _coefficients(spaces, p, s, singular_map)
    trace = float(counts @ r)
    if block == "columns":
        gamma = float(np.sum(counts * pi ** 2 * r * _weights(pi ** 2, counts, inverse_root_weights) ** 2))
    else:
        gamma = float(np.sum(counts * pi ** 2 * r * _weights(pi ** 2, counts, inverse_weights)))
    if block == "rows":
        t = float(np.sum(s ** 2 * _weights(s, np.ones_like(s), inverse_weights)))
        return (gamma * (s.sum() - t) + t * trace) / (trace * s.mean())
    coherent = (2 / math.pi if block == "entry" else 1.0) * gamma
    return (s.sum() * trace + (np.sqrt(s).sum() ** 2 - s.sum()) * coherent) / (np.count_nonzero(s) * trace * s.mean())


def transposed(spaces):
    """The spaces of G^T: each use subspace's D and S exchanged (None stays None)."""
    return None if spaces is None else [(multiplicity, s, d) for multiplicity, d, s in spaces]


def factored_step(spaces, rows, cols, kurt=GAUSSIAN) -> tuple[float, float]:
    """(gain, size) of Adafactor's first step g_ij sqrt(Sum R) / sqrt(R_i C_j) (R, C: g^2's row and column sums). In the
    limit R_i -> p_i Sum s d^T C_x d, C_j -> s_j Sum p x^T C_d x, Sum R -> Sum p Sum s tr, so U_ij -> sqrt(tr) d.x /
    sqrt(d^T C_x d x^T C_d x): gain = Sum p^(1/2) Sum s^(1/2) sqrt(tr) Sum_k sigma_k^2 h_k g_k, size^2 = m' n' tr Sum_k
    sigma_k^2 e_k f_k (h, e: E[u_k^2 / sqrt(Q)], E[u_k^2 / Q], Q = Sum sigma^2 u^2 over the signals' coordinates; g, f
    the same over the inputs'; m', n' the nonzero rows and columns). A limit m, n -> inf at any K, error O(1 / m_eff +
    1 / n_eff), refused for m_eff or n_eff <= 2; exact at K = 1. One live row: R_1 C_j = R_1 g_1j^2, so U is sign(G),
    exactly (one live column alike)."""
    p, s = _vector(rows, "rows"), _vector(cols, "cols")
    if _rank_one(p, s):
        return normalised_step(spaces, p, s, "entry")
    _concentrates(p, "rows")
    _concentrates(s, "columns")
    live = np.count_nonzero(p) * np.count_nonzero(s)
    if spaces is None:
        return float(np.sqrt(p).sum() * np.sqrt(s).sum()), math.sqrt(live)
    sigma2, counts, _, dof_d, dof_x = _forms(spaces, kurt)
    trace = float(counts @ sigma2)
    h, g = (_weights(sigma2, counts, inverse_root_weights, dof) for dof in (dof_d, dof_x))
    e, f = (_weights(sigma2, counts, inverse_weights, dof) for dof in (dof_d, dof_x))
    gain = np.sqrt(p).sum() * np.sqrt(s).sum() * math.sqrt(trace) * float(np.sum(counts * sigma2 * h * g))
    return gain, math.sqrt(live * trace * float(np.sum(counts * sigma2 * e * f)))


def factored_action(spaces, rows, cols, kurt=GAUSSIAN) -> float:
    """`normalised_action` of `factored_step`'s limit U: [((Sum s^(1/2))^2 - Sum s) X + Sum s D] / (n' Sum sigma^2 e f
    tr C_x mean s), X = Sum_k sigma_k^2 g_k^2 e_k r_kk (a row's coherent part over its columns), D = E[Sum_k sigma_k^2
    e_k v_k^2 v^T r v / Q(v)] (one entry's), whose fourth moments E[v_k^2 v_l^2 / Q] are E[1 / Q] with the counts of
    k and l raised by 2 (a coordinate's square tilts chi^2_dof to chi^2_(dof + 2); E[v_k^4 / Q] = kurt E[1 / Q] with
    k's raised by 4). The same limit as `factored_step`; free of the rows' variances, which U's limit divides out. One
    live row or column: sign(G)'s (`normalised_action`), exactly."""
    p, s = _vector(rows, "rows"), _vector(cols, "cols")
    if spaces is None:
        raise FirstStepRefused("action ratio on independent entries: no per-use inputs")
    if _rank_one(p, s):
        return normalised_action(spaces, p, s, "entry")
    _concentrates(p, "rows")
    _concentrates(s, "columns")
    sigma2, counts, r, dof_d, dof_x = _forms(spaces, kurt)
    g = _weights(sigma2, counts, inverse_root_weights, dof_x)
    e, f = (_weights(sigma2, counts, inverse_weights, dof) for dof in (dof_d, dof_x))

    @cache
    def tilted(a: float, b: float) -> float:
        return inverse_mean(np.append(sigma2, [a, b]) / dof_x, np.append(counts * dof_x, [2.0, 2.0])).value

    live = sigma2 > 0
    diagonal = sum(counts[k] * sigma2[k] * e[k] * (sum(counts[l] * r[l] * tilted(*sorted((sigma2[k], sigma2[l])))
                                                       for l in range(sigma2.size))
                                                   + 2 / dof_x * r[k] * tilted(sigma2[k], sigma2[k]))
                   for k in np.flatnonzero(live))
    coherent = float(np.sum(counts * sigma2 * g ** 2 * e * r))
    denominator = np.count_nonzero(s) * float(np.sum(counts * sigma2 * e * f)) * float(counts @ r) * s.mean()
    return ((np.sqrt(s).sum() ** 2 - s.sum()) * coherent + s.sum() * diagonal) / denominator


def balanced_step(spaces, rows, cols, iterations: int, tau: float, kurt=GAUSSIAN) -> tuple[float, float]:
    """(gain, size) of `update_norms.Balanced.balance` (side "in"; "out" is the transposed law): alternating row and
    column l2 normalisations, rows first and last, times sqrt(n). In the limit each normalisation divides by a
    deterministic diagonal form, rows by sqrt(Sum a_k u_k^2), columns by sqrt(Sum b_k v_k^2): a = sigma^2 first, then
    b = sigma^2 E[u_k^2 / Sum a u^2] and a = sigma^2 E[v_k^2 / Sum b v^2] in turn, so gain = (n / n')^(1/2) Sum p^(1/2)
    Sum s^(1/2) Sum_k sigma_k^2 E[u_k^2 / sqrt(Sum a u^2)] E[v_k^2 / sqrt(Sum b v^2)] and size = sqrt(m' n) (m', n' the
    nonzero rows and columns). A limit m, n -> inf at any K, error O(1 / m_eff + 1 / n_eff), refused for m_eff or n_eff
    <= 2; one iteration is the exact rows step. From three normalisations a rank-one G (one live row or column) balances
    to sign(G) (n / n')^(1/2) exactly. Rows under ``tau`` times the mean row RMS are zeroed, moving gain and size by
    O(their share): refused where the Gaussian ensemble's bound on that share (`_dropped_rows`) exceeds 1 / min(m, n)."""
    p, s = _vector(rows, "rows"), _vector(cols, "cols")
    if iterations < 1 or iterations % 2 == 0:
        raise ValueError(f"balance iterations {iterations}: an odd number")
    dropped = _dropped_rows(spaces, p, s, tau)
    if dropped > 1 / min(p.size, s.size):
        raise FirstStepRefused(f"a Sinkhorn balance zeroes up to {dropped:.3g} of its rows below tau = {tau:g} times "
                               f"the mean row RMS, more than the width limit's order 1 / min(rows, cols)")
    if iterations == 1:
        return normalised_step(spaces, p, s, "rows")
    scale = math.sqrt(s.size / np.count_nonzero(s))
    size = math.sqrt(np.count_nonzero(p) * s.size)
    if _rank_one(p, s):
        return scale * normalised_step(spaces, p, s, "entry")[0], size
    _concentrates(p, "rows")
    _concentrates(s, "columns")
    functional = 1.0
    if spaces is not None:
        sigma2, counts, _, dof_d, dof_x = _forms(spaces, kurt)
        row_form = sigma2
        for _ in range(iterations // 2):
            col_form = sigma2 * _weights(row_form, counts, inverse_weights, dof_d)
            row_form = sigma2 * _weights(col_form, counts, inverse_weights, dof_x)
        functional = float(np.sum(counts * sigma2 * _weights(row_form, counts, inverse_root_weights, dof_d)
                                  * _weights(col_form, counts, inverse_root_weights, dof_x)))
    return scale * np.sqrt(p).sum() * np.sqrt(s).sum() * functional, size


def _dropped_rows(spaces, p: np.ndarray, s: np.ndarray, tau: float) -> float:
    """An upper bound on the mean probability that a nonzero row's RMS is at most ``tau`` times the rows' mean RMS (read at
    its expectation). Row i's square norm is p_i q W, q = Sum sigma^2 u^2 (1 for independent entries), W = Sum s z^2:
    P(q W <= e) <= P(q <= e / (a Sum s)) + P(W <= a Sum s) for every a in (0, 1), the first <= Prod_k min(1, (2 b /
    (pi sigma_k^2))^(1/2)) (each coordinate must be small), the second by Chernoff, e^(t a Sum s) E e^(-t W)."""
    if tau == 0:
        return 0.0
    sigma2, counts = (np.ones(1), np.ones(1)) if spaces is None else coordinates(spaces)[:2]
    live = sigma2 > 0
    root_q = root_mean(sigma2, counts).value
    mean_rms = np.sqrt(p).sum() / p.size * root_q * _norm_mean(s) / math.sqrt(s.size)
    a = np.geomspace(1e-12, 0.999, 120)
    t = (1 / a - 1) / (2 * s.mean())
    log_w = t * a * s.sum() - 0.5 * np.log1p(2 * np.outer(t, s)).sum(axis=1)
    values, multiplicity = np.unique(p[p > 0], return_counts=True)
    total = 0.0
    for value, count in zip(values, multiplicity):
        b = tau ** 2 * mean_rms ** 2 * s.size / value / (a * s.sum())
        if spaces is None:
            small_q = (b >= 1).astype(float)
        else:
            each = np.minimum(1.0, np.sqrt(2 * b[:, None] / (math.pi * sigma2[live])))
            small_q = np.prod(each ** counts[live], axis=1)
        total += count * float(np.min(small_q + np.exp(log_w)))
    return total / multiplicity.sum()
