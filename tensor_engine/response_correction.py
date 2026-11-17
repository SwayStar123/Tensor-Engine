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
from dataclasses import dataclass, replace

import numpy as np

from .assumptions import Stated
from .cubic_response import CUBIC_RESPONSE, CubicResponse, cubic_response
from .linear_filter import Filter
from .linear_lag import (LINEAR_RESPONSE_QUADRATIC, SLOPE_TOLERANCE, contraction, gain, numeric, passing_from,
                         stationary_snr)

VALIDITY = 0.3              # adopted tolerance (referee): past kappa A_max = 0.3, Delta_1 is an upper estimate
NONLINEARITY_CHECK = "response_nonlinearity"    # the `validate` function reading (b) and (c) at a layer's own law

FIRST_ORDER_CORRECTION = Stated(
    "first-order nonlinear slope correction",
    "The √(B/D) exponent's correction Delta_1 is P99 (29) at first order in the filtered initial SNR^2 A = A_1 "
    "||H x0||^2 / sigma^2, A_1 = c^2 / v the filter's first-chaos multiplier (`Filter.amplification` squared; claim "
    "nesterov_hermite_multiplier for Nesterov), its R and z0 "
    "read off the exact linear surrogate's contraction (long-run noise covariance; P99's one-step R is ~rho^2 too "
    "large), its kappa at the structural extreme over tau in [1/h, 1] at the base shape, not at the mean gradient's "
    "own spectrum (rank one is the worst at square shapes, the sign flips on tall ones; "
    "`validate.response_nonlinearity` reads the actual one). On the harness quadratic (8x8, per-entry A / sigma 0.1 at B = 1, B = 1, 2, 4, z0 at B = 1, kappa at its "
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


COST_BOUND = 128 ** 2       # base-shape entries past which the cubic Monte Carlo is left to `validate` (seconds below)


@dataclass(frozen=True)
class ResponseCondition:
    """One condition of a fixed-memory rule's reading; ``holds`` None: not evaluated; ``reading``: what the rule reads
    under it (one line, the export's); ``worst``: (b)'s exponent shift of largest |Delta_1| over the corners
    (`run_dominance`'s: its exponent farthest from 1)."""
    stated: Stated
    holds: bool | None
    reading: str
    worst: float | None = None


@dataclass(frozen=True)
class TokenCorner:
    """A corner of the ranges at B = B_max, at the parameter's own data (``exposure``): its tokens D, the per-sample
    per-entry A / sigma there, its batch range and its shortest run D / B_max (steps are D / B either way)."""
    tokens: float
    ratio: float
    batches: tuple[float, float]
    shortest: float


def token_corners(training, exposure) -> list[TokenCorner]:
    """The corners, each at the parameter's data: B and D times the exposure's constant and its scale at the corner;
    A / sigma at the constant times D (``training``'s mean gradient reads the scale already, as `sde.schedule`
    rewrites it)."""
    low, top = ranges_of(training)["batch"]
    out = []
    for corner in box_corners(training):
        if corner["batch"] != top:
            continue
        share, ratio = at_data(training, exposure, corner)
        out.append(TokenCorner(share * corner["tokens"], ratio, (share * low, share * top), corner["tokens"] / top))
    return out


def ranges_of(training) -> dict[str, tuple[float, float]]:
    """Axis -> (low, high) of ``training``'s stated ranges."""
    return {axis: (low, high) for axis, low, high in training.axis_ranges}


def box_corners(training) -> list[dict[str, float]]:
    """Every corner of ``training``'s ranges, as axis -> value."""
    ranges = ranges_of(training)
    return [dict(zip(sorted(ranges), point)) for point in itertools.product(*(ranges[a] for a in sorted(ranges)))]


def at_data(training, exposure, point: dict) -> tuple[float, float]:
    """(the parameter's share of the data, its per-sample A / sigma) at ``point`` of the ranges (`token_corners`)."""
    constant = float(exposure.constant)
    gap = training.mean_gradient - training.token_noise
    return (constant * exposure.scale.value(point),
            training.mean_noise_ratio * gap.value({**point, "batch": 1.0, "tokens": constant * point["tokens"]}))


def _lag(filter_: Filter, corners, theta: float) -> ResponseCondition:
    rows, holds = [], True
    for c in corners:
        try:
            needed = passing_from(filter_, c.ratio, c.batches, theta)
        except ValueError as refused:
            holds = False
            rows.append(f"D = {c.tokens:g}: {refused}")
            continue
        holds &= bool(c.shortest >= needed)
        rows.append(f"D = {c.tokens:g}: A / sigma {c.ratio:.3g}, K* = {needed} (K* (1 - beta) = "
                    f"{needed * (1 - filter_.slowest):.3g}), shortest run {c.shortest:g}")
    return ResponseCondition(Stated(
        "linear-response duration",
        "The √(B/D) exponent's lag and startup part, the exact linear-response fixed_tokens slope of the declared "
        f"filter over each corner's batch range (`linear_lag.slope_lin`), is within {theta:g} of 1/2 for runs of at "
        "least K* steps at B_max (K*: the rung of `linear_lag.duration_ladder` from which every evaluated rung "
        f"passes; runs past the ladder's top rung are read at it, not evaluated): {'; '.join(rows)}.", entails=(LINEAR_RESPONSE_QUADRATIC,)), holds,
        "lag within tolerance" if holds else f"lag outside tolerance: {'; '.join(rows)}")


def worst_shift(cubic: CubicResponse, amplitude: float, z0: float, factors) -> tuple[float, float]:
    """(the exponent shift of largest |shift|, its tau) over the purity endpoints 1/h and 1, Delta_1 read at
    A = ``amplitude`` / max(factors): Delta_1 is affine in kappa, and its kappa coefficient changes sign at z0 = ln 2,
    so the worst is an endpoint but not always the largest |kappa|."""
    return max(((exponent_shift(first_order(amplitude / factors[-1], z0, cubic.kappa(t), cubic.nu, cubic.size),
                                factors), t) for t in cubic.purity_range), key=lambda pair: abs(pair[0]))


def _nonlinearity(filter_: Filter, cubic: CubicResponse, corners, theta: float,
                  tau: float | None) -> ResponseCondition:
    rows, holds, worst = [], True, 0.0
    for c in corners:
        low, top = c.batches
        factors = (1.0, math.sqrt(top / low), top / low)
        z0 = contraction(filter_, c.ratio * math.sqrt(top), round(c.shortest))
        amplitude = filter_.amplification ** 2 * cubic.size * c.ratio ** 2 * top
        if tau is None:
            shift, at = worst_shift(cubic, amplitude, z0, factors)
        else:
            shift, at = exponent_shift(first_order(amplitude / factors[-1], z0, cubic.kappa(tau), cubic.nu,
                                                   cubic.size), factors), tau
        kappa = abs(cubic.kappa(tau)) if tau is not None else max(abs(cubic.kappa(t)) for t in cubic.purity_range)
        leading = kappa * amplitude / z0          # the gate; kappa A_max alone sets Delta_1's validity
        holds &= bool(leading <= theta)
        worst = max(worst, shift, key=abs)
        order = "first order" if kappa * amplitude <= VALIDITY else "an upper estimate, kappa A_max > 0.3"
        rows.append(f"D = {c.tokens:g}: A_max {amplitude:.3g}, z0 {z0:.3g}, |kappa| {kappa:.4g}, |kappa| A_max / "
                    f"z0 = {leading:.3g}, Delta_1 = {shift:+.3f} at tau {at:.4g} over B in [{low:g}, {top:g}] "
                    f"({order})")
    where = "the worse of tau = 1/h and 1" if tau is None else f"the mean gradient's tau = {tau:.4g}"
    reading = (f"√(B/D) to {theta:g}" if holds else
               f"√(B/D) times the derived correction, exponent shift Delta_1 = {worst:+.3f} (shipped as 0)")
    return ResponseCondition(Stated(
        "initial-SNR nonlinearity",
        f"The readout's nonlinearity at the run's filtered initial SNR^2 A = rho^2 d r^2 B (r the per-sample, "
        f"per-entry A / sigma), its leading term |kappa| A_max / z0, is within the slope tolerance {theta:g} at "
        f"every corner; the derived Delta_1 (the fitted slope of log2(1 + Delta_1 B) over the batch range) is "
        f"reported; kappa at {where} at the base shape {cubic.m}x{cubic.n} (numerical, standard error {cubic.beta_se:.1g} per unit tau): {'; '.join(rows)}. "
        f"Reading: {reading}.", entails=(FIRST_ORDER_CORRECTION,), check=NONLINEARITY_CHECK), holds, reading, worst)


def _self_induced(filter_: Filter, cubic: CubicResponse, corners) -> ResponseCondition:
    window = min(cubic.window(t) for t in cubic.purity_range)
    rows, holds = [], True
    for c in corners:
        top = c.batches[1]
        snr = math.sqrt(stationary_snr(filter_, gain(filter_, c.ratio * math.sqrt(top), round(c.shortest))))
        holds &= bool(snr <= window)
        rows.append(f"D = {c.tokens:g}: {snr:.3g}")
    return ResponseCondition(Stated(
        "self-induced filtered SNR",
        "Diagnostic: the iterate's stationary self-induced filtered SNR sqrt(R) at the optimum's per-step gain "
        "(`linear_lag.stationary_snr`, P101's closed form for Nesterov) against the readout's rank-one-bounded 10% "
        f"window {window:.3g} at {cubic.m}x{cubic.n}: {'; '.join(rows)}. It decays like log K / K, so it carries no "
        "duration-independent correction.", entails=(LINEAR_RESPONSE_QUADRATIC,), check=NONLINEARITY_CHECK), holds,
        "inside the window" if holds else "outside the window (diagnostic)")


def declared_filter(data, betas) -> Filter | None:
    """``data``'s (a `calculus.TransformRuleData`) declared momentum filter at the base ``betas``; None: none."""
    try:
        return data.momentum_filter(betas)
    except (TypeError, NotImplementedError):
        return None


def unread(training, exposure) -> str | None:
    """Why ``training`` lacks the corners a run surrogate reads (None: it has them)."""
    ranges = ranges_of(training)
    gap = training.mean_gradient - training.token_noise
    if (training.mean_noise_ratio is None
            or not {"batch", "tokens"} | (gap.axes - {"batch"}) | exposure.scale.axes <= set(ranges)):
        return ("they need the base A / sigma and ranges for batch, tokens and every axis A / sigma or the exposure "
                "moves along")
    if ranges["tokens"][0] < ranges["batch"][1]:
        return "a corner of the ranges runs less than one step (D < B_max)"
    return None


def _unevaluated(training, exposure) -> str | None:
    """Why ``training`` lacks what the conditions read (None: it has it)."""
    why = unread(training, exposure)
    if why is None and ranges_of(training)["batch"][0] == ranges_of(training)["batch"][1]:
        return "they need a batch range (the fixed_tokens slope moves B)"
    return why


def _lag_unevaluated(why: str) -> ResponseCondition:
    return ResponseCondition(Stated("linear-response duration", f"The √(B/D) rule's lag condition is not evaluated: "
                                    f"{why}."), None, f"not evaluated: {why}")


def _nonlinearity_unevaluated(why: str) -> ResponseCondition:
    return ResponseCondition(Stated("initial-SNR nonlinearity", "The √(B/D) rule's initial-SNR condition is not "
                                    f"evaluated: {why}.", check=NONLINEARITY_CHECK), None, f"not evaluated: {why}")


def response_conditions(filter_: Filter, cubic: CubicResponse | None, training, exposure,
                        theta: float = SLOPE_TOLERANCE, tau: float | None = None,
                        ratio: float | None = None) -> tuple[ResponseCondition, ...]:
    """(a) the lag / startup duration, (b) the initial-SNR nonlinearity with Delta_1 and (c) the self-induced SNR
    (a diagnostic) of the readout ``cubic`` (at the base shape; None: not given, so (b) and (c) are not evaluated)
    behind ``filter_`` at ``training`` (an `sde.TrainingScale`, its mean gradient read at the parameter's data) and
    ``exposure`` (an `sde.Exposure`), read at each corner of its ranges with B = B_max. ``tau``: the mean gradient's
    purity where it is read (`validate.response_nonlinearity`); None: the worse purity endpoint. ``ratio``: a measured
    per-sample A / sigma, read at the ranges' least-tokens corner (the measured build as the range's shortest run), in
    place of the declared one; its scaling along the ranges stays the declared one."""
    if ratio is not None and _unevaluated(unit := replace(training, mean_noise_ratio=1.0), exposure) is None:
        least = min(token_corners(unit, exposure), key=lambda c: c.tokens).ratio
        training = replace(training, mean_noise_ratio=ratio / least)
    why = _unevaluated(training, exposure)
    if why is not None:
        return (_lag_unevaluated(why),)
    corners = token_corners(training, exposure)
    lag = _lag(filter_, corners, theta)
    if cubic is None:
        return lag, _nonlinearity_unevaluated("the base shape, which sets the readout's cubic coefficient "
                                              "(`cubic_response`), is not given")
    try:
        nonlinear = _nonlinearity(filter_, cubic, corners, theta, tau)
    except ValueError as refused:       # a degenerate corner: the surrogate has no optimum there
        return lag, _nonlinearity_unevaluated(str(refused))
    try:
        return lag, nonlinear, _self_induced(filter_, cubic, corners)
    except ValueError as refused:       # (c) is a diagnostic: its refusal keeps (b)'s reading
        return lag, nonlinear, ResponseCondition(Stated(
            "self-induced filtered SNR", f"Diagnostic not evaluated: {refused}.", check=NONLINEARITY_CHECK), None,
            f"not evaluated: {refused}")


def rule_conditions(data, training, betas, exposure) -> tuple[ResponseCondition, ...]:
    """The conditions `sde.schedule` attaches to a fixed-memory spectral readout's √(B/D) rule (``data``: its
    `calculus.TransformRuleData`, ``betas``: the base betas or None): (a)-(c) of `response_conditions` on the declared
    filter and the readout at ``data.base_shape`` (past `COST_BOUND` entries (b) and (c) are left to `validate`),
    (d) its susceptibility premise, unverified until checked, (e) beta fixed and eps co-scaled; (a)-(c) are not
    evaluated where a manifold renormalises the step (``data.own_readout`` False)."""
    rules = data.transform.singular_value_rules()
    premise = data.monotonicity.premise if data.monotonicity is not None else None
    out = [] if premise is None else [ResponseCondition(Stated(
        "susceptibility premise unverified", f"The √(B/D) rule rests on `{premise.name}`, which is unverified at "
        "rule time: until `validate.mean_susceptibility` checks it at the base shape and executed eps, the rule reads "
        "\"premise unverified\"."), None, "premise unverified")]
    out.append(ResponseCondition(Stated(
        "fixed beta, co-scaled eps", "The rule holds at a fixed beta (the fixed memory class: a token-clock beta, "
        "1 - beta ~ B, would make lr ~ B at fixed D, P116 (67), and is not this rule) and with eps co-scaled with the "
        "step's noise sigma sqrt(v) / sqrt(B), as derived here. Holds by construction: the rule is attached only to the "
        "fixed memory class, whose eps exponent this derivation sets."), True, "fixed beta, co-scaled eps"))
    why = _unevaluated(training, exposure)
    if why is None and not data.own_readout:
        why = ("a manifold renormalises the step after its filter, so its readout is not the transform's map the "
               "linear surrogate and the cubic response model")
    if why is not None:
        return (_lag_unevaluated(why), *out)
    filter_ = declared_filter(data, betas)
    if not numeric(filter_):
        return (_lag_unevaluated(f"the momentum filter is not numeric at the base betas {betas}"), *out)
    shape = data.base_shape
    if shape is not None and shape[0] * shape[1] > COST_BOUND:
        lag = response_conditions(filter_, None, training, exposure)[0]
        return (lag, _nonlinearity_unevaluated(f"at derivation time (cost: the {shape[0]}x{shape[1]} base shape is "
                                               f"past {COST_BOUND} entries); `validate.response_nonlinearity` "
                                               "computes kappa(e) for the layer"), *out)
    cubic = None if shape is None or rules is None else cubic_response(rules.singular_value_map, *shape)
    return (*response_conditions(filter_, cubic, training, exposure), *out)
