"""Adam's steps on pure noise from step 0: the correlations of its unit steps, with the early second moment modelled.

The confinement null (`walk.window_null`) needs E<u_i, u_k> for the optimizer's unit steps on i.i.d. Gaussian
gradients. For Adam, u_k = mhat_k / sqrt(vhat_k) per entry, both bias-corrected EMAs of the same gradients:

    mhat_k = sum_{j <= k} a_kj g_j,   a_kj = (1 - b1) b1^(k-j) / (1 - b1^(k+1)),
    vhat_k = sum_{j <= k} w_kj g_j^2, w_kj = (1 - b2) b2^(k-j) / (1 - b2^(k+1)),   sum_j w_kj = 1.

The stationary rule (`calculus._linear_map`) takes vhat as the constant E g^2 = 1, so the steps are linear in the
gradients and their correlation is the filter's. It fails early: vhat_k averages only k + 1 squared gradients
(Var vhat = 2 sum_j w_kj^2 ~ 2 / (k + 1) for k << 1 / (1 - b2); step 0 is a sign, |u_0| = 1), and u_k is
correlated with its own gradient's size. Measured on pure noise (b1 = 0.9, b2 = 0.99) the window from step 0 moves
1.0% less than the stationary null, from step 5 0.4%, from step 10 0.2%, from step 20 0.08%
(`tests/test_confinement_null.py`).

Derivation (entries i.i.d., so one entry suffices; eps is neglected against the noise):
* *Exact.* With 1 / sqrt(v) = (2 / sqrt(pi)) int_0^inf exp(-x^2 v) dx and Gaussian integrals,
  E[m_i m_k / sqrt(v_i v_k)] = (4 / pi) int int dx dy prod_j (1 + 2 l_j)^(-1/2) sum_j a_ij a_kj / (1 + 2 l_j),
  l_j = x^2 w_ij + y^2 w_kj: a 2-d integral of a smooth function (`exact_pair`, Gauss-Legendre on x = tan theta).
* *Perturbative.* With vhat = 1 + delta, u = mhat (1 - delta / 2 + 3 delta^2 / 8 - ...) and Gaussian moments
  (E g_a g_b (g_j^2 - 1) = 2 d_ab d_aj, E g_a^2 (g_j^2 - 1)(g_l^2 - 1) = 2 d_jl + 8 d_aj d_al),
  to second order in delta, in closed form (geometric sums, `perturbative`):
  E u_i u_k = A (1 + 3/4 (|w_i|^2 + |w_k|^2) + 1/2 w_i.w_k) - (B_ik + B_ki) + 3 (C_ik + C_ki) + 2 D
  with A = sum_j a_ij a_kj, B_ik = sum_j w_ij a_ij a_kj, C_ik = sum_j w_ij^2 a_ij a_kj, D = sum_j w_ij w_kj a_ij a_kj.
  Its normalised correlations err by ~ (Var vhat)^2 times a small constant: 1e-3 at step 12, 3e-4 at 20, 1e-4 at 40
  (measured against the exact value), and by far less in the stationary limit, so the exact value is used for
  steps below `EXACT_STEPS` and the perturbative one beyond (pairs with an index at or above it).
The error left is `remainder`, which the confinement threshold takes as a floor (`walk.confinement_floor`).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

EXACT_STEPS = 40           # steps 0 .. 39 pairwise exact; 40 ~ 4 first-moment memories (b1 = 0.9)
_NODES = 64                # Gauss-Legendre nodes per axis (agrees with Monte Carlo to its 5e-4; 1e-5 vs 128 nodes)


def _bias_corrected(x, beta):
    return (1 - beta) / (1 - beta ** (x + 1.0))


def _geometric(q, n):
    return (1 - q ** n) / (1 - q)


def perturbative(betas, steps) -> np.ndarray:
    """E<u_i, u_k> per entry (unnormalised), steps i, k from the array ``steps``, to second order in the second
    moment's fluctuation (module docstring), in closed form."""
    b1, b2 = betas
    steps = np.asarray(steps, dtype=float)
    lo, hi = np.minimum.outer(steps, steps), np.maximum.outer(steps, steps)
    lag = hi - lo
    a_lo, a_hi = _bias_corrected(lo, b1), _bias_corrected(hi, b1)
    g_lo, g_hi = _bias_corrected(lo, b2), _bias_corrected(hi, b2)
    n = lo + 1
    pair = a_lo * a_hi * b1 ** lag
    norm_lo, norm_hi = g_lo ** 2 * _geometric(b2 ** 2, lo + 1), g_hi ** 2 * _geometric(b2 ** 2, hi + 1)
    cross = g_lo * g_hi * b2 ** lag * _geometric(b2 ** 2, n)
    a_sum = pair * _geometric(b1 ** 2, n)
    b_lo = g_lo * pair * _geometric(b2 * b1 ** 2, n)                    # sum_j w_lo,j a_lo,j a_hi,j
    b_hi = g_hi * pair * b2 ** lag * _geometric(b2 * b1 ** 2, n)        # sum_j w_hi,j a_lo,j a_hi,j
    c_lo = g_lo ** 2 * pair * _geometric(b1 ** 2 * b2 ** 2, n)
    c_hi = g_hi ** 2 * pair * b2 ** (2 * lag) * _geometric(b1 ** 2 * b2 ** 2, n)
    d = g_lo * g_hi * pair * b2 ** lag * _geometric(b1 ** 2 * b2 ** 2, n)
    return a_sum * (1 + 0.75 * (norm_lo + norm_hi) + 0.5 * cross) - (b_lo + b_hi) + 3 * (c_lo + c_hi) + 2 * d


def _rows(betas, count):
    """(a, w): the bias-corrected EMA weights of steps 0 .. count - 1 (rows), zero beyond the step."""
    b1, b2 = betas
    k, j = np.arange(count)[:, None], np.arange(count)[None, :]
    inside = j <= k
    a = np.where(inside, _bias_corrected(k, b1) * b1 ** np.where(inside, k - j, 0), 0.0)
    w = np.where(inside, _bias_corrected(k, b2) * b2 ** np.where(inside, k - j, 0), 0.0)
    return a, w


_NODE_X, _NODE_W = np.polynomial.legendre.leggauss(_NODES)
_THETA = (_NODE_X + 1) * np.pi / 4
_X2 = np.tan(_THETA) ** 2
_JACOBIAN = _NODE_W * np.pi / 4 / np.cos(_THETA) ** 2        # dx = sec^2 theta d theta


def exact_pair(a_i, a_k, w_i, w_k) -> float:
    """E[m_i m_k / sqrt(v_i v_k)] per entry for the weight vectors of steps i and k (same length), exactly, by the
    2-d integral of the module docstring."""
    lam = _X2[:, None, None] * w_i + _X2[None, :, None] * w_k
    den = 1 + 2 * lam
    value = np.exp(-0.5 * np.log(den).sum(-1)) * ((a_i * a_k) / den).sum(-1)
    return 4 / np.pi * float(np.einsum("xy,x,y->", value, _JACOBIAN, _JACOBIAN))


@lru_cache(maxsize=8)
def _exact_gram(betas, count) -> np.ndarray:
    """Normalised correlations of the first ``count`` steps, every pair exact."""
    a, w = _rows(betas, count)
    n = np.zeros((count, count))
    for i in range(count):
        for k in range(i, count):
            j = k + 1
            n[i, k] = n[k, i] = exact_pair(a[i, :j], a[k, :j], w[i, :j], w[k, :j])
    d = np.sqrt(np.diag(n))
    return n / np.outer(d, d)


def step_gram(betas, start: int, stop: int) -> np.ndarray:
    """Correlations E<u_i, u_k> / sqrt(E|u_i|^2 E|u_k|^2) of Adam's steps ``start`` .. ``stop - 1`` (counted from the
    optimizer's first step) on i.i.d. Gaussian gradients: exact below `EXACT_STEPS`, perturbative beyond."""
    betas = (float(betas[0]), float(betas[1]))
    n = perturbative(betas, np.arange(start, stop))
    d = np.sqrt(np.diag(n))
    gram = n / np.outer(d, d)
    if start < EXACT_STEPS:
        count = min(stop, EXACT_STEPS)
        gram[:count - start, :count - start] = _exact_gram(betas, EXACT_STEPS)[start:count, start:count]
    return gram


@lru_cache(maxsize=8)
def remainder(betas) -> float:
    """The largest gap between the exact and the perturbative correlation at the switch (steps `EXACT_STEPS` and
    after, lags 1-5, 10): the error left in the map from there on, which falls like 1 / t^2."""
    betas = (float(betas[0]), float(betas[1]))
    lags = (0, 1, 2, 3, 5, 10)
    count = EXACT_STEPS + max(lags) + 1
    a, w = _rows(betas, count)
    steps = np.arange(EXACT_STEPS, count)
    n = perturbative(betas, steps)
    exact = {}
    for k in range(EXACT_STEPS, count):
        exact[k, k] = exact_pair(a[k, :k + 1], a[k, :k + 1], w[k, :k + 1], w[k, :k + 1])
    gaps = 0.0
    for lag in lags[1:]:
        k = EXACT_STEPS + lag
        pair = exact_pair(a[EXACT_STEPS, :k + 1], a[k, :k + 1], w[EXACT_STEPS, :k + 1], w[k, :k + 1])
        exact_corr = pair / np.sqrt(exact[EXACT_STEPS, EXACT_STEPS] * exact[k, k])
        pert_corr = n[0, lag] / np.sqrt(n[0, 0] * n[lag, lag])
        gaps = max(gaps, abs(exact_corr - pert_corr))
    return gaps
