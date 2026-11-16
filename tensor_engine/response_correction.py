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
from .cubic_response import CUBIC_RESPONSE, CubicResponse
from .linear_filter import Filter
from .linear_lag import LAG_TOLERANCE, LINEAR_RESPONSE_QUADRATIC, contraction, duration_steps, gain, stationary_snr

VALIDITY = 0.3              # kappa A_max past which first order overshoots (0.6 gave +40%, referee): an upper estimate

FIRST_ORDER_CORRECTION = Stated(
    "first-order nonlinear slope correction",
    "The √(B/D) exponent's correction Delta_1 is P99 (29) at first order in the filtered initial SNR^2, its R and z0 "
    "read off the exact linear surrogate's contraction (long-run noise covariance; P99's one-step R is ~rho^2 too "
    "large), its kappa at the structural extreme over tau in [1/h, 1] at the base shape, not at the mean gradient's "
    "own spectrum (rank one is the worst at square shapes, the sign flips on tall ones; `validate` reads the actual "
    "one). Predicted on the harness quadratic at beta 0.95 (its offset's purity): +0.073 / +0.045 at K0 = 2048 / "
    "32768 against +0.070 +- 0.003 / +0.049 +- 0.001 measured on the shipped optimizer, -0.019 along fixed_batch "
    "against -0.019 +- 0.004; it overshoots by 35-40% at kappa A B ~ 0.6. Second order in A is not derived.", entails=(CUBIC_RESPONSE, LINEAR_RESPONSE_QUADRATIC))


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


def response_conditions(filter_: Filter, cubic: CubicResponse, training, theta: float = LAG_TOLERANCE,
                        tau: float | None = None) -> tuple[ResponseCondition, ...]:
    """(a) the lag / startup duration, (b) the initial-SNR nonlinearity with Delta_1 and (c) the self-induced SNR
    (a diagnostic) of the readout ``cubic`` behind ``filter_`` at ``training`` (an `sde.TrainingScale`). At each corner
    of its ranges with B = B_max, the per-sample, per-entry A / sigma r (``mean_noise_ratio`` along A over the
    per-sample noise) gives ||H x0||^2 / sigma^2 = d r^2 B (d the shape's entries, sigma per entry). ``tau``: the mean
    gradient's purity where it is read (`validate`); None: kappa's structural extreme."""
    ranges = {axis: (low, high) for axis, low, high in training.axis_ranges}
    gap = training.mean_gradient - training.token_noise
    if (training.mean_noise_ratio is None or not {"batch", "tokens"} | (gap.axes - {"batch"}) <= set(ranges)
            or ranges["batch"][0] == ranges["batch"][1]):
        missing = Stated("linear-response duration", "The √(B/D) rule's conditions are not evaluated: they need the "
                         "base A / sigma, a batch range (the fixed_tokens slope moves B) and ranges for tokens and "
                         "every axis A / sigma moves along.")
        return (ResponseCondition(missing, None),)
    (low, top), rho2 = ranges["batch"], filter_.amplification ** 2
    kappa = cubic.kappa_extreme if tau is None else cubic.kappa(tau)
    where = "the extreme over tau in [1/h, 1]" if tau is None else f"at the mean gradient's tau = {tau:.4g}"
    factors = (1.0, math.sqrt(top / low), top / low)
    lags, nonlinear, induced = [], [], []
    lag_holds, linear_holds, induced_holds, worst = True, True, True, None
    for point in itertools.product(*(ranges[a] for a in sorted(ranges))):
        corner = dict(zip(sorted(ranges), point))
        if corner["batch"] != top:
            continue
        ratio = training.mean_noise_ratio * gap.value({**corner, "batch": 1.0})
        shortest = corner["tokens"] / top
        needed = duration_steps(filter_, ratio, (low, top), theta)
        lag_holds &= shortest >= needed
        lags.append(f"D = {corner['tokens']:g}: A / sigma {ratio:.3g}, K* = {needed} (K* (1 - beta) = "
                    f"{needed * (1 - filter_.slowest):.3g}), shortest run {shortest:g}")
        y0, steps = ratio * math.sqrt(top), round(shortest)
        z0, amplitude = contraction(filter_, y0, steps), rho2 * cubic.size * ratio ** 2 * top
        level = abs(kappa) * amplitude / z0
        linear_holds &= level <= theta
        delta1 = first_order(amplitude / factors[-1], z0, kappa, cubic.nu, cubic.size)
        shift = exponent_shift(delta1, factors)
        estimate = "first order" if abs(kappa) * amplitude <= VALIDITY else "an upper estimate (kappa A_max > 0.3)"
        nonlinear.append(f"D = {corner['tokens']:g}: A_max {amplitude:.3g}, z0 {z0:.3g}, |kappa| A_max / z0 = "
                         f"{level:.3g}, Delta_1 = {shift:+.3f} over B in [{low:g}, {top:g}] ({estimate})")
        worst = shift if worst is None or abs(shift) > abs(worst) else worst
        snr = math.sqrt(stationary_snr(filter_, gain(filter_, y0, steps)))
        window = min(cubic.window(t) for t in cubic.purity_range)
        induced_holds &= snr <= window
        induced.append(f"D = {corner['tokens']:g}: {snr:.3g}")
    shape = f"{cubic.m}x{cubic.n}"
    lag = Stated("linear-response duration",
                 "The √(B/D) exponent's lag and startup part, the exact linear-response fixed_tokens slope of the "
                 f"declared filter over B in [{low:g}, {top:g}] (`linear_lag.slope_lin`), is within {theta:g} of "
                 f"1/2 for runs of at least K* steps at B_max: {'; '.join(lags)}.", entails=(LINEAR_RESPONSE_QUADRATIC,))
    reading = (f"√(B/D) holds to {theta:g}" if linear_holds else
               f"√(B/D) times the derived correction, exponent shift Delta_1 = {worst:+.3f} (shipped as 0)")
    snr_stated = Stated("initial-SNR nonlinearity",
                        f"The readout's response stays linear at the run's filtered initial SNR, |kappa| A_max / z0 <= "
                        f"{theta:g} at the largest B/D (kappa = {kappa:.4g}, {where} at the base "
                        f"shape {shape}, numerical with standard error {cubic.beta_se:.1g} per unit tau): {'; '.join(nonlinear)}. "
                        f"Reading: {reading}.", entails=(FIRST_ORDER_CORRECTION,))
    induced_stated = Stated("self-induced filtered SNR",
                            "Diagnostic: the iterate's stationary self-induced filtered SNR sqrt(R) at the optimum's "
                            "per-step gain (`linear_lag.stationary_snr`, P101's closed form for Nesterov) against the "
                            f"readout's rank-one-bounded 10% window {window:.3g} at {shape}: {'; '.join(induced)}. It "
                            "decays like log K / K, so it carries no duration-independent correction.",
                            entails=(LINEAR_RESPONSE_QUADRATIC,))
    return (ResponseCondition(lag, bool(lag_holds)), ResponseCondition(snr_stated, bool(linear_holds)),
            ResponseCondition(induced_stated, bool(induced_holds)))
