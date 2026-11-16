"""The √(B/D) rule of a spectral fixed-memory readout: its derived first-order exponent correction and the conditions
it is read under (pro answer P99 (29) with the long-run noise covariance, round-2 Muon referee).

Along the iso-horizon family (mean force ~ D^-1/2) at fixed beta and eps co-scaled with the noise, the SDE limit gives
eta* = sqrt(B/D) G(B/D), so lr ~ B^(1/2 + Delta) D^(-1/2 - Delta) with one Delta = d log G / d log(B/D). The engine
ships Delta = 0 and reports Delta_1, the first order in the filtered initial SNR^2 A = rho^2 ||H x0||^2 / sigma^2:
Delta_1 = A [kappa R E (1 - 2E) / (z0 (1 + E)) - H(z0) / (2 d R z0 (1 + E)) + nu (4 - z0) tanh(z0 / 2) / R],
E = e^-z0, R = e^z0 + z0 - 1, with kappa and nu the readout's (`cubic_response`) and z0 the exact linear surrogate's
realised contraction (`linear_lag.contraction`), which carries the long-run covariance P99's one-step R lacks.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .assumptions import Stated
from .cubic_response import CUBIC_RESPONSE, CubicResponse, cubic_response
from .linear_filter import Filter
from .linear_lag import (LINEAR_RESPONSE_QUADRATIC, SLOPE_TOLERANCE, contraction, gain, numeric, passing_from,
                         stationary_snr)

VALIDITY = 0.3              # kappa A_max past which first order overshoots (0.6 gave +40%, referee): an upper estimate

FIRST_ORDER_CORRECTION = Stated(
    "first-order nonlinear slope correction",
    "The √(B/D) exponent's correction Delta_1 is P99 (29) at first order in the filtered initial SNR^2 A = A_1 "
    "||H x0||^2 / sigma^2, A_1 = c^2 / v the filter's first-chaos multiplier (`Filter.amplification` squared; claim "
    "nesterov_hermite_multiplier for Nesterov), its R and z0 "
    "read off the exact linear surrogate's contraction (long-run noise covariance; P99's one-step R is ~rho^2 too "
    "large), its kappa at the structural extreme over tau in [1/h, 1] at the base shape, not at the mean gradient's "
    "own spectrum (rank one is the worst at square shapes, the sign flips on tall ones; `validate` reads the actual "
    "one). On the harness quadratic (8x8, per-entry A / sigma 0.1 at B = 1, B = 1, 2, 4, z0 at B = 1, kappa at its "
    "offset's purity) at beta 0.95 it gives +0.097 / +0.073 / +0.045 at K0 = 512 / 2048 / 32768 along fixed_tokens "
    "and -0.019 at K0 = 2048 along fixed_batch (measured against the shipped optimizer: findings 2026-11-16; first "
    "order overshoots at K0 = 512). Second order in A is not derived.", entails=(CUBIC_RESPONSE, LINEAR_RESPONSE_QUADRATIC))


def first_order(amplitude: float, z0: float, kappa: float, nu: float, size: int) -> float:
    """Delta_1 (module docstring) at A = ``amplitude``, d = ``size``."""
    big_r, e = math.exp(z0) + z0 - 1, math.exp(-z0)
    h = -2 * z0 * z0 + 8 * z0 - 2 + e * (2 * z0 * z0 - 12 * z0 + 4) - 2 * (z0 - 1) ** 2 * e * e
    return amplitude * (kappa * big_r * e * (1 - 2 * e) / (z0 * (1 + e)) - h / (2 * size * big_r * z0 * (1 + e))
                        + nu * (4 - z0) * math.tanh(z0 / 2) / big_r)


def exponent_shift(delta1: float, factors=(1, 2, 4)) -> float:
    """The fitted exponent over B/D moved by ``factors`` from where Delta_1 is read: the least-squares slope of
    log2(1 + Delta_1 f) on log2 f (Delta_1 is linear in A ~ B/D at a fixed contraction)."""
    return float(np.polyfit(np.log2(factors), [math.log2(1 + delta1 * f) for f in factors], 1)[0])


@dataclass(frozen=True)
class ResponseCondition:
    """One condition of the √(B/D) rule's reading; ``holds`` None: not evaluated (its statement says why)."""
    stated: Stated
    holds: bool | None


def _corners(training) -> list[tuple[float, float, float]]:
    """(D, per-sample per-entry A / sigma, shortest run D / B_max) at each corner of ``training``'s ranges with
    B = B_max."""
    ranges = {axis: (low, high) for axis, low, high in training.axis_ranges}
    gap, top = training.mean_gradient - training.token_noise, ranges["batch"][1]
    out = []
    for point in itertools.product(*(ranges[a] for a in sorted(ranges))):
        corner = dict(zip(sorted(ranges), point))
        if corner["batch"] == top:
            out.append((corner["tokens"], training.mean_noise_ratio * gap.value({**corner, "batch": 1.0}),
                        corner["tokens"] / top))
    return out


def _lag(filter_: Filter, corners, batches, theta: float) -> ResponseCondition:
    rows, holds = [], True
    for tokens, ratio, shortest in corners:
        try:
            needed = passing_from(filter_, ratio, batches, theta)
        except ValueError as refused:
            holds = False
            rows.append(f"D = {tokens:g}: {refused}")
            continue
        holds &= bool(shortest >= needed)
        rows.append(f"D = {tokens:g}: A / sigma {ratio:.3g}, K* = {needed} (K* (1 - beta) = "
                    f"{needed * (1 - filter_.slowest):.3g}), shortest run {shortest:g}")
    return ResponseCondition(Stated(
        "linear-response duration",
        "The √(B/D) exponent's lag and startup part, the exact linear-response fixed_tokens slope of the declared "
        f"filter over B in [{batches[0]:g}, {batches[1]:g}] (`linear_lag.slope_lin`), is within {theta:g} of 1/2 for "
        f"runs of at least K* steps at B_max (K*: the rung of `linear_lag.duration_ladder` from which every evaluated "
        f"rung passes): {'; '.join(rows)}.", entails=(LINEAR_RESPONSE_QUADRATIC,)), holds)


def _nonlinearity(filter_: Filter, cubic: CubicResponse, corners, batches, theta: float,
                  tau: float | None) -> ResponseCondition:
    low, top = batches
    kappa = cubic.kappa_extreme if tau is None else cubic.kappa(tau)
    where = "its extreme over tau in [1/h, 1]" if tau is None else f"at the mean gradient's tau = {tau:.4g}"
    factors = (1.0, math.sqrt(top / low), top / low)
    rows, holds, worst = [], True, 0.0
    for tokens, ratio, shortest in corners:
        z0 = contraction(filter_, ratio * math.sqrt(top), round(shortest))
        amplitude = filter_.amplification ** 2 * cubic.size * ratio ** 2 * top
        shift = exponent_shift(first_order(amplitude / factors[-1], z0, kappa, cubic.nu, cubic.size), factors)
        holds &= bool(abs(shift) <= theta)
        worst = max(worst, shift, key=abs)
        order = "first order" if abs(kappa) * amplitude <= VALIDITY else "an upper estimate, kappa A_max > 0.3"
        rows.append(f"D = {tokens:g}: A_max {amplitude:.3g}, z0 {z0:.3g}, kappa A_max {kappa * amplitude:.3g}, "
                    f"Delta_1 = {shift:+.3f} over B in [{low:g}, {top:g}] ({order})")
    reading = (f"√(B/D) to {theta:g}" if holds else
               f"√(B/D) times the derived correction, exponent shift Delta_1 = {worst:+.3f} (shipped as 0)")
    return ResponseCondition(Stated(
        "initial-SNR nonlinearity",
        f"The readout's nonlinearity at the run's filtered initial SNR^2 A = rho^2 d r^2 B (r the per-sample, "
        f"per-entry A / sigma) moves the lr exponent by the derived Delta_1, the fitted slope of log2(1 + Delta_1 B) "
        f"over the batch range, within {theta:g} at every corner; kappa = {kappa:.4g} {where} at the base shape "
        f"{cubic.m}x{cubic.n} (numerical, standard error {cubic.beta_se:.1g} per unit tau): {'; '.join(rows)}. "
        f"Reading: {reading}.", entails=(FIRST_ORDER_CORRECTION,)), holds)


def _self_induced(filter_: Filter, cubic: CubicResponse, corners, top: float) -> ResponseCondition:
    window = min(cubic.window(t) for t in cubic.purity_range)
    rows, holds = [], True
    for tokens, ratio, shortest in corners:
        y0, steps = ratio * math.sqrt(top), round(shortest)
        snr = math.sqrt(stationary_snr(filter_, gain(filter_, y0, steps)))
        holds &= bool(snr <= window)
        rows.append(f"D = {tokens:g}: {snr:.3g}")
    return ResponseCondition(Stated(
        "self-induced filtered SNR",
        "Diagnostic: the iterate's stationary self-induced filtered SNR sqrt(R) at the optimum's per-step gain "
        "(`linear_lag.stationary_snr`, P101's closed form for Nesterov) against the readout's rank-one-bounded 10% "
        f"window {window:.3g} at {cubic.m}x{cubic.n}: {'; '.join(rows)}. It decays like log K / K, so it carries no "
        "duration-independent correction.", entails=(LINEAR_RESPONSE_QUADRATIC,)), holds)


def _unevaluated(training) -> bool:
    """Whether ``training`` lacks what the conditions read: the base A / sigma, a batch range (the fixed_tokens slope
    moves B) and ranges for tokens and every axis A / sigma moves along."""
    ranges = {axis: (low, high) for axis, low, high in training.axis_ranges}
    gap = training.mean_gradient - training.token_noise
    return (training.mean_noise_ratio is None or not {"batch", "tokens"} | (gap.axes - {"batch"}) <= set(ranges)
            or ranges["batch"][0] == ranges["batch"][1])


NOT_EVALUATED = Stated(
    "linear-response duration", "The √(B/D) rule's conditions are not evaluated: they need the base A / sigma, a batch "
    "range (the fixed_tokens slope moves B) and ranges for tokens and every axis A / sigma moves along.")


def response_conditions(filter_: Filter, cubic: CubicResponse | None, training, theta: float = SLOPE_TOLERANCE,
                        tau: float | None = None) -> tuple[ResponseCondition, ...]:
    """(a) the lag / startup duration, (b) the initial-SNR nonlinearity with Delta_1 and (c) the self-induced SNR
    (a diagnostic) of the readout ``cubic`` (at the base shape; None: not given, so (b) and (c) are not evaluated)
    behind ``filter_`` at ``training`` (an `sde.TrainingScale`), read at each corner of its ranges with B = B_max.
    ``tau``: the mean gradient's purity where it is read (`validate`); None: kappa's structural extreme."""
    if _unevaluated(training):
        return (ResponseCondition(NOT_EVALUATED, None),)
    corners, batches = _corners(training), dict((a, (lo, hi)) for a, lo, hi in training.axis_ranges)["batch"]
    lag = _lag(filter_, corners, batches, theta)
    if cubic is None:
        return lag, ResponseCondition(Stated(
            "initial-SNR nonlinearity", "The readout's initial-SNR nonlinearity and its first-order correction are "
            "not evaluated: the base shape, which sets its cubic coefficient (`cubic_response`), is not given."), None)
    return lag, _nonlinearity(filter_, cubic, corners, batches, theta, tau), _self_induced(filter_, cubic, corners,
                                                                                         batches[1])


def rule_conditions(data, training, betas, eps_coscaled: bool) -> tuple[Stated, ...]:
    """The Stateds `sde.schedule` attaches to a fixed-memory spectral readout's √(B/D) rule (``data``: its
    `calculus.TransformRuleData`, ``betas``: the base betas or None): (a)-(c) of `response_conditions` on the declared
    filter and the readout at ``data.base_shape``, (d) its susceptibility premise unverified until checked, (e) beta
    fixed and eps co-scaled (``eps_coscaled``: the derived eps follows the step's noise)."""
    rules = data.transform.singular_value_rules()
    premise = data.monotonicity.premise if data.monotonicity is not None else None
    out = [] if premise is None else [Stated(
        "susceptibility premise unverified", f"The √(B/D) rule rests on `{premise.name}`, which is unverified at "
        "rule time: until `validate.mean_susceptibility` checks it at the base shape and executed eps, the rule reads "
        "\"premise unverified\".")]
    out.append(Stated(
        "fixed beta, co-scaled eps", "The rule holds at a fixed beta (the fixed memory class: a token-clock beta, "
        "1 - beta ~ B, would make lr ~ B at fixed D, P116 (67), and is not this rule) and with eps co-scaled with the "
        "step's noise sigma sqrt(v) / sqrt(B), " + ("as derived here." if eps_coscaled else
                                                    "which the derived eps does not do: the rule is not read there.")))
    if _unevaluated(training):
        return (NOT_EVALUATED, *out)
    try:
        filter_ = data.momentum_filter(betas)
    except (TypeError, NotImplementedError) as why:
        filter_ = why
    if not numeric(filter_):
        return (Stated("linear-response duration", "The √(B/D) rule's conditions are not evaluated: its momentum "
                       f"filter is not numeric at the base betas {betas}."), *out)
    shape = data.base_shape
    cubic = None if shape is None or rules is None else cubic_response(rules.singular_value_map, *shape)
    return (*(c.stated for c in response_conditions(filter_, cubic, training)), *out)
