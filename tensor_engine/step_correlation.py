"""Correlations between an optimizer's successive steps on i.i.d. Gaussian gradients: derived, not simulated.

* ``rho_d``: the lag-d autocorrelation of the momentum filter's output. Each transform states its executed filter
  (`calculus.Transform.momentum_filter`) as leading taps plus geometric tails (`linear_filter.Filter`), whose
  autocorrelation is of the same form (`Filter.autocorrelation`): one tap and tail h_0 = a, h_k = c r^k give
  rho_d = kappa r^d with kappa = (a c + c^2 s) / (a^2 + c^2 s), s = r^2 / (1 - r^2); an EMA (a = c = 1 - beta1) has
  kappa = 1; no first moment: rho_d = 0.
* ``f``: the transform's correlation map (`calculus.Transform.correlation_map`), E<u(A), u(B)> / E|u|^2 for jointly
  Gaussian A, B of entry correlation rho (Mehler: a power series in rho with nonnegative coefficients, f(0) = 0,
  f(1) = 1); each transform states its own, with its approximation. Unavailable maps raise; sampling lives in
  experiments.

The unit steps' correlation at lag d is then f(rho_d). Consumers: the weight-decay equilibrium with correlated steps
(`decay_correlation_factor`, claim `weight_decay_equilibrium` (d)) and the steps' Gram from the first step
(`step_gram`). Preconditioner statistics are taken as constant (Adam's second moment has settled).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .linear_filter import Filter


def filter_gram(filt: Filter, start: int, stop: int) -> np.ndarray:
    """Correlations of the inputs the transform sees at steps start..stop-1 (step 0: the filter's first, its state
    starting at zero), for the filter truncated at the first gradient: step k's input is sum_{j <= k} h_j g_{k-j}, so
    for i <= k = i + d, <in_i, in_k> = sum_{m <= i} h_m h_{m+d} (`Filter.truncated_cross`). Stationary limit: the
    filter's autocorrelation."""
    i = np.arange(start, stop)
    lo = np.minimum.outer(i, i)
    d = np.abs(np.subtract.outer(i, i))
    norm = filt.truncated_cross(i, 0)
    return filt.truncated_cross(lo, d) / np.sqrt(np.outer(norm, norm))


def step_gram(filt: Filter, f: Callable[[np.ndarray], np.ndarray], start: int,
              stop: int) -> np.ndarray:
    """E<u_i, u_k> for the unit steps taken on Gaussian gradients at steps start..stop-1: the correlation map f
    applied to the transform's inputs' correlations (`filter_gram`)."""
    gram = np.array(f(filter_gram(filt, start, stop)), dtype=float)
    np.fill_diagonal(gram, 1.0)
    return gram


def decay_correlation_factor(transform, betas, a: float, rows: int, cols: int) -> float:
    """Correlation inflation ``K_a`` for a decayed stationary update sequence.

    This is ``1 + 2 sum_(d>=1) a^d f(rho_d)`` from claim ``weight_decay_equilibrium`` (d), using the
    transform's stated correlation map at this shape. rho_d is the filter's autocorrelation under white input:
    i.i.d. mean zero gradients (a mean adds a lag-independent rho_d, and K_a grows like 1/(1-a)). It assumes
    stationary steps: claim (d)'s Toeplitz Gram holds from step 0, after any optimizer burn-in. Terms end when
    geometric decay reaches float resolution. Zero lag correlations give K_a = 1 without a direction map.
    """
    if abs(a) >= 1:
        raise ValueError("decay contraction must satisfy |a| < 1")
    if a == 0:
        return 1.0
    rho = transform.momentum_filter(betas).autocorrelation()
    if not rho.tails and not any(rho.taps[1:]):
        return 1.0
    correlation = transform.correlation_map(rows, cols)
    n = math.ceil(math.log(np.finfo(float).eps) / math.log(abs(a)))
    d = np.arange(1, n + 1)
    total = np.sum(a ** d * correlation(rho(d)))
    return 1 + 2 * float(total)
