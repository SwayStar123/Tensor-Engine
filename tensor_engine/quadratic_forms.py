"""Expectations of roots and ratios of a Gaussian quadratic form Q = sum_k a_k z_k^2, a_k >= 0, z_k i.i.d. N(0, 1), by
quadrature with a proved discretisation bound (rounding excluded).

Weights come as distinct values with (possibly huge or effective, non-integer) counts. With the Laplace transform
L(s) = E exp(-s Q) = prod_k (1 + 2 a_k s)^(-count_k / 2), the expectations are one-dimensional integrals (s = e^x):

    E sqrt(Q)          = (1 / (2 sqrt(pi))) int (1 - L(s)) s^(-3/2) ds
    E[z_k^2 / sqrt(Q)] = (1 / sqrt(pi)) int s^(-1/2) L(s) / (1 + 2 a_k s) ds
    E[z_k^2 / Q]       = int L(s) / (1 + 2 a_k s) ds

A coordinate with a_k = 0 gives E[1 / sqrt(Q)] and E[1 / Q]. They are infinite exactly when the counts of the nonzero
weights sum to at most 1 resp. 2 (the integrand's tail exponent is then <= 0), and those cases return ``math.inf``.
When all nonzero weights are equal Q is a scaled chi-square and the closed form is used (relative error 1e-14, the
documented accuracy of `step_constants.gamma_ratio`).

Otherwise the integral is the trapezoid rule in x on a uniform lattice. What is proved and what is not:

* Proved (Trefethen-Weideman, Thm 5.1): for F analytic on |Im x| < d with sup_y int |F(x + iy)| dx <= M, the trapezoid
  sum with step h is within 2M / (exp(2 pi d / h) - 1) of the integral. L is analytic for |Im x| < pi, and
  |1 + r e^{iy}| >= (1 + r) cos(y / 2) gives |L(e^{x+iy})| <= cos(y / 2)^(-C/2) L(e^x), C the total nonzero count, so M is
  a known multiple of the integral (for E sqrt(Q), where 1 - L must stay small at small s, d < pi / 2 and
  |1 - L(s)| <= |s| E Q give M explicitly). d and h are chosen from these bounds.
* Proved: the lattice nodes left out at either end are bounded by explicit geometric series (left: L <= 1, 1 - L <= s E Q;
  right: L(s) <= prod (2 a_k s)^(-count_k / 2)); for E sqrt(Q) the right tail's exact part e^(-x/2) is summed in closed
  form. The range is the one making these bounds <= 1e-13 of a proved lower bound of the integral (Jensen under the
  z_k^2-tilted law, E sqrt(Q) >= sqrt(2 max a / pi)).
* Not covered: floating-point rounding (all summands are positive, in the log domain, so ~1e-15 relative). The error
  bound is proved for the trapezoid rule and the truncations only, exclusive of rounding; it is the sum of the bounds
  above, returned as `Bounded.error` (absolute). A result whose bound exceeds
  `RELATIVE_TOLERANCE` of its value, or that needs more than `NODE_CAP` nodes (a tail exponent near 0), raises
  `QuadratureError`.
"""

import math
from dataclasses import dataclass

import numpy as np

from tensor_engine.step_constants import gamma_ratio

RELATIVE_TOLERANCE = 1e-9
NODE_CAP = 4_000_000
_TARGET = 1e-13  # relative size aimed at for the trapezoid error and each truncation bound
_MAX_HALF_WIDTH = 1.5  # strip half-width d, below pi / 2
_CHUNK = 2048
_CLOSED_FORM_ERROR = 1e-14


class QuadratureError(ArithmeticError):
    """The error bound exceeds the tolerance, or the integral needs too many nodes."""


@dataclass(frozen=True)
class Bounded:
    """A value with an absolute error bound (trapezoid and truncation bounds, exclusive of floating-point rounding) (arrays of one shape for the per-coordinate forms)."""

    value: object
    error: object


@dataclass(frozen=True)
class _Kind:
    u: float  # exponent of s in the integrand's prefactor, per unit x
    left: float  # the integrand is O(exp(left * x)) as x -> -inf
    divergence: float  # E at a zero weight is infinite when the nonzero counts sum to at most this
    scale: float  # expectation = scale * integral


_ROOT = _Kind(u=-0.5, left=0.5, divergence=0.0, scale=0.5 / math.sqrt(math.pi))
_INVERSE_ROOT = _Kind(u=0.5, left=0.5, divergence=1.0, scale=1.0 / math.sqrt(math.pi))
_INVERSE = _Kind(u=1.0, left=1.0, divergence=2.0, scale=1.0)


def _log_laplace(x, log_two_a, counts):
    return -0.5 * (np.logaddexp(0.0, log_two_a + x[:, None]) @ counts)


def _integrand(kind, x, log_two_a, counts, log_two_query):
    log_l = _log_laplace(x, log_two_a, counts)
    if kind is _ROOT:
        return (-np.expm1(log_l) * np.exp(-0.5 * x))[:, None]
    denominator = np.logaddexp(0.0, log_two_query + x[:, None])
    return np.exp(log_l[:, None] + kind.u * x[:, None] - denominator)


def _quadrature(kind, a, c, queries):
    """(value, absolute error) of `kind` at each query weight, for nonzero weights `a` with counts `c`."""
    log_two_a = np.log(2.0 * a)
    total = c.sum()
    mean = c @ a
    ln_kappa = -0.5 * (c @ log_two_a)
    denominator = kind is not _ROOT
    with np.errstate(divide="ignore"):
        log_two_query = np.log(2.0 * queries)
    inverse_query = denominator & (queries > 0)

    exponent = total / 2.0 + 1.0
    half_width = min(_MAX_HALF_WIDTH, 2.0 * math.acos(math.exp(-math.log(2.0 / _TARGET) / exponent)))
    growth = math.exp(-exponent * math.log(math.cos(half_width / 2.0)))
    if denominator:
        second = mean + 2.0 * queries
        lower = math.sqrt(math.pi) / np.sqrt(second) if kind is _INVERSE_ROOT else 1.0 / second
        ratio = growth
        prefactor = np.ones_like(queries)
    else:
        lower = np.full_like(queries, 2.0 * math.sqrt(2.0 * a.max()))
        ratio = math.sqrt(mean / (2.0 * a.max())) * (2.0 + growth)
        prefactor = np.full_like(queries, mean)
    theta = math.log1p(2.0 * ratio / _TARGET)
    h = 2.0 * math.pi * half_width / theta

    x0 = float(np.min(np.log(_TARGET * lower * -np.expm1(-kind.left * h) / prefactor) / kind.left + h))
    decay = total / 2.0 - kind.u + inverse_query
    offset = ln_kappa - np.where(inverse_query, log_two_query, 0.0)
    x1 = float(np.max((offset - np.log(_TARGET * lower * -np.expm1(-decay * h) / h)) / decay))
    nodes = max(math.ceil((x1 - x0) / h), 1)
    if nodes > NODE_CAP:
        raise QuadratureError(f"{nodes} lattice nodes needed (cap {NODE_CAP}): a tail exponent is too close to 0")
    x_first_dropped = x0 + nodes * h

    sums = np.zeros(queries.shape)
    for start in range(0, nodes, _CHUNK):
        x = x0 + h * np.arange(start, min(nodes, start + _CHUNK))
        sums += _integrand(kind, x, log_two_a, c, log_two_query).sum(axis=0)
    sums *= h

    drop_left = prefactor * np.exp(kind.left * (x0 - h)) / -np.expm1(-kind.left * h)
    drop_right = h * np.exp(-decay * x_first_dropped + offset) / -np.expm1(-decay * h)
    drops = drop_left + drop_right
    if denominator:
        trapezoid_ratio = 2.0 * growth / math.expm1(theta)
        trapezoid = trapezoid_ratio * (sums + drops) / (1.0 - trapezoid_ratio)
    else:
        sums = sums + h * math.exp(kind.u * x_first_dropped) / -math.expm1(kind.u * h)
        trapezoid = 2.0 * 2.0 * math.sqrt(mean) * (2.0 + growth) / math.expm1(theta)
    value = kind.scale * sums
    error = kind.scale * (trapezoid + drops)
    if np.any(error > RELATIVE_TOLERANCE * value):
        raise QuadratureError(f"error bound {error} exceeds {RELATIVE_TOLERANCE} of {value}")
    return value, error


def _closed_form(kind, a0, d, queries):
    """Q = a0 chi-square(d): the expectation at each query weight (0 or a0)."""
    if kind is _ROOT:
        return np.array([math.sqrt(a0 * d) * gamma_ratio(d / 2.0)])
    out = np.full(queries.shape, math.inf)
    positive = queries > 0
    if kind is _INVERSE_ROOT:
        out[positive] = gamma_ratio(d / 2.0) / math.sqrt(a0 * d)
        if d > kind.divergence:
            out[~positive] = 1.0 / (math.sqrt(a0 * (d - 1.0)) * gamma_ratio((d - 1.0) / 2.0))
    else:
        out[positive] = 1.0 / (a0 * d)
        if d > kind.divergence:
            out[~positive] = 1.0 / (a0 * (d - 2.0))
    return out


def _evaluate(kind, values, counts, queries):
    values = np.asarray(values, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if values.shape != counts.shape or values.ndim != 1:
        raise ValueError("values and counts must be 1-D of one length")
    if not (np.all(np.isfinite(values)) and np.all(values >= 0) and np.all(np.isfinite(counts)) and np.all(counts > 0)):
        raise ValueError("weights must be finite and >= 0, counts finite and > 0")
    distinct, inverse = np.unique(values, return_inverse=True)
    merged = np.bincount(inverse, weights=counts)
    a = distinct[distinct > 0]
    c = merged[distinct > 0]
    total = float(c.sum())
    queries = np.asarray(queries, dtype=float)
    if a.size == 0:
        return (np.zeros(1), np.zeros(1)) if kind is _ROOT else (np.full(queries.shape, math.inf), np.zeros(queries.shape))
    finite = np.ones(queries.shape, dtype=bool) if kind is _ROOT else (queries > 0) | (total > kind.divergence)
    value = np.full(queries.shape, math.inf)
    error = np.zeros(queries.shape)
    if not finite.any():
        return value, error
    if a.size == 1:
        value[finite] = _closed_form(kind, a[0], total, queries[finite])
        error[finite] = _CLOSED_FORM_ERROR * value[finite]
    else:
        value[finite], error[finite] = _quadrature(kind, a, c, queries[finite])
    return value, error


def root_mean(values, counts):
    """E sqrt(Q)."""
    value, error = _evaluate(_ROOT, values, counts, np.zeros(1))
    return Bounded(float(value[0]), float(error[0]))


def inverse_root_weights(values, counts):
    """E[z_k^2 / sqrt(Q)] for one coordinate of each weight in `values` (E[1 / sqrt(Q)] at a zero weight)."""
    value, error = _evaluate(_INVERSE_ROOT, values, counts, np.asarray(values, dtype=float))
    return Bounded(value, error)


def inverse_weights(values, counts):
    """E[z_k^2 / Q] for one coordinate of each weight in `values` (E[1 / Q] at a zero weight)."""
    value, error = _evaluate(_INVERSE, values, counts, np.asarray(values, dtype=float))
    return Bounded(value, error)


def inverse_mean(values, counts):
    """E[1 / Q]."""
    value, error = _evaluate(_INVERSE, values, counts, np.zeros(1))
    return Bounded(float(value[0]), float(error[0]))
