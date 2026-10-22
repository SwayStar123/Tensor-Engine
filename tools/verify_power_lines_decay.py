"""Numerically check the power-law quadratic decay-horizon asymptotics.

This is corroboration for the analytic argument, not an engine input or a proof.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar


LOG_DECAY_BOUNDS = (-14.0, 0.0)
LOGIT_RATE_BOUNDS = (-7.0, 7.0)


def _rates(parameters):
    logit_fraction, log_decay = parameters
    decay = np.exp(log_decay)
    fraction = 1 / (1 + np.exp(-logit_fraction))
    eta = fraction * 2 / (1 + decay)
    return eta, decay


def _parameters(eta, decay):
    fraction = eta * (1 + decay) / 2
    if not 0 < fraction < 1:
        raise ValueError(f"unstable rates: eta={eta}, decay={decay}")
    return np.array([np.log(fraction / (1 - fraction)), np.log(decay)])


def final_loss(parameters, steps, target_power, *, finite_target=False,
               spectrum_power=2.0, initial_power=4.0, noise_power=0.0,
               modes=None):
    """Exact mean/variance recursion for scheduled SGD on diagonal quadratics."""
    eta, decay = _rates(parameters)
    modes = modes or max(128, int(4 * np.sqrt(steps)))
    index = np.arange(1, modes + 1, dtype=float)
    hessian = index ** -spectrum_power
    initial_error_sq = 2 * index ** -initial_power / hessian
    target_sq = np.zeros(modes) if finite_target else 2 * index ** -target_power / hessian
    if finite_target:
        target_sq[0] = 2 / hessian[0]
    target = np.sqrt(target_sq)
    noise_variance = index ** -noise_power
    initial_gain = np.ones(modes)
    decay_bias = np.zeros(modes)
    variance = np.zeros(modes)
    for step in range(steps):
        learning_rate = eta * (1 - step / steps)
        contraction = 1 - learning_rate * (hessian + decay)
        initial_gain *= contraction
        decay_bias = contraction * decay_bias - learning_rate * decay * target
        variance = contraction**2 * variance + learning_rate**2 * noise_variance
    error_sq = initial_gain**2 * initial_error_sq + decay_bias**2 + variance
    return 0.5 * np.sum(hessian * error_sq)


@dataclass(frozen=True)
class Optimum:
    eta: float
    decay: float
    loss: float
    exposure: float
    start_spread: float
    truncation_exposure_error: float
    truncation_rate_error: float


def _optimize_joint(kwargs, starts):
    results = []
    for start in starts:
        result = minimize(
            lambda parameters: final_loss(parameters, **kwargs), start,
            method="L-BFGS-B", bounds=(LOGIT_RATE_BOUNDS, LOG_DECAY_BOUNDS),
            options={"maxiter": 160, "ftol": 1e-11},
        )
        if not result.success:
            raise RuntimeError(
                f"optimisation failed at D={kwargs['steps']}: {result.message}"
            )
        results.append(result)
    return results


def stable_optimum(steps, target_power, *, finite_target=False,
                   spectrum_power=2.0, initial_power=4.0, noise_power=0.0,
                   modes=None, starts=None):
    """Find a bounded stable optimum and diagnose local and tail convergence."""
    modes = modes or max(128, int(4 * np.sqrt(steps)))
    kwargs = dict(steps=steps, target_power=target_power,
                  finite_target=finite_target, spectrum_power=spectrum_power,
                  initial_power=initial_power, noise_power=noise_power, modes=modes)
    starts = starts or ((-2, -8), (0, -3), (2, -3))
    results = _optimize_joint(kwargs, starts)
    best = min(results, key=lambda result: result.fun)
    eta, decay = _rates(best.x)
    exposures = np.array([_rates(result.x)[0] * _rates(result.x)[1] * steps
                          for result in results])
    spread = np.ptp(exposures) / max(abs(np.mean(exposures)), 1e-12)
    loss_spread = max(result.fun for result in results) / best.fun - 1
    larger_results = _optimize_joint({**kwargs, "modes": 2 * modes}, starts)
    larger_best = min(larger_results, key=lambda result: result.fun)
    larger_eta, larger_decay = _rates(larger_best.x)
    exposure = eta * decay * steps
    larger_exposure = larger_eta * larger_decay * steps
    truncation_exposure_error = abs(larger_exposure / exposure - 1)
    truncation_rate_error = abs(larger_eta / eta - 1)
    if eta * (1 + decay) >= 2:
        raise AssertionError(f"unstable optimum at D={steps}")
    if np.any(np.isclose(best.x, (LOGIT_RATE_BOUNDS[0], LOG_DECAY_BOUNDS[0]), atol=2e-3)) or np.any(
            np.isclose(best.x, (LOGIT_RATE_BOUNDS[1], LOG_DECAY_BOUNDS[1]), atol=2e-3)):
        raise AssertionError(f"optimum reached a search boundary at D={steps}: {best.x}")
    if spread > 0.03 or loss_spread > 2e-5:
        raise AssertionError(
            f"multi-start optima disagree at D={steps}: exposure spread {spread:.3g}, "
            f"loss spread {loss_spread:.3g}"
        )
    if truncation_exposure_error > 0.03 or truncation_rate_error > 0.03:
        raise AssertionError(
            f"mode truncation changed optimum at D={steps}: exposure "
            f"{truncation_exposure_error:.3g}, rate {truncation_rate_error:.3g}"
        )
    return Optimum(
        eta, decay, best.fun, exposure, spread,
        truncation_exposure_error, truncation_rate_error,
    )


def joint_exposures(target_power, *, durations=(256, 512, 1024, 2048), **kwargs):
    optima = [stable_optimum(int(duration), target_power, **kwargs) for duration in durations]
    return np.asarray(durations), np.array([optimum.exposure for optimum in optima]), optima


def fixed_eta_horizons(*, durations=(2048, 4096, 8192, 16384), eta=1.0,
                       modes=None):
    """Optimize decay at fixed eta, with boundary and truncation diagnostics."""
    horizons = []
    truncation_errors = []
    for duration in durations:
        count = modes or max(128, int(4 * np.sqrt(duration)))

        def objective(log_decay, mode_count=count):
            decay = np.exp(log_decay)
            return final_loss(
                _parameters(eta, decay), duration, 3.02,
                spectrum_power=2, initial_power=3.02, noise_power=1.9058,
                modes=mode_count,
            )

        optimum = minimize_scalar(
            objective, bounds=LOG_DECAY_BOUNDS, method="bounded",
            options={"xatol": 2e-5},
        )
        if not optimum.success:
            raise RuntimeError(f"fixed-eta optimisation failed at D={duration}: {optimum.message}")
        if min(optimum.x - LOG_DECAY_BOUNDS[0], LOG_DECAY_BOUNDS[1] - optimum.x) < 2e-3:
            raise AssertionError(f"fixed-eta optimum reached a boundary at D={duration}")
        larger_optimum = minimize_scalar(
            lambda log_decay: objective(log_decay, 2 * count),
            bounds=LOG_DECAY_BOUNDS, method="bounded", options={"xatol": 2e-5},
        )
        if not larger_optimum.success:
            raise RuntimeError(
                f"fixed-eta truncation optimisation failed at D={duration}: "
                f"{larger_optimum.message}"
            )
        horizon = 1 / (eta * np.exp(optimum.x) * duration)
        larger_horizon = 1 / (eta * np.exp(larger_optimum.x) * duration)
        truncation_error = abs(larger_horizon / horizon - 1)
        if truncation_error > 0.02:
            raise AssertionError(
                f"fixed-eta mode truncation has not converged at D={duration}: {truncation_error:.3g}"
            )
        horizons.append(horizon)
        truncation_errors.append(truncation_error)
    return np.asarray(durations), np.array(horizons), np.array(truncation_errors)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def main():
    growing_d, growing_u, _ = joint_exposures(99, finite_target=True)
    matched_d, matched_u, _ = joint_exposures(4)
    shrinking_d, shrinking_u, _ = joint_exposures(3.5)
    fixed_d, fixed_tau, _ = fixed_eta_horizons()
    ratios = growing_u / np.log(growing_d)
    results = {
        "alpha < beta: final u/log(D)": ratios[-1],
        "alpha < beta: u/log(D) relative range": np.ptp(ratios) / np.mean(ratios),
        "alpha = beta: exposure slope (expected 0)": slope(matched_d, matched_u),
        "alpha > beta: exposure slope (expected -1/12)": slope(shrinking_d, shrinking_u),
        "fixed eta: horizon slope (expected -0.527)": slope(fixed_d, fixed_tau),
    }
    for label, value in results.items():
        print(f"{label}: {value:.4f}")
    if not 0 < ratios[-1] or np.ptp(ratios[-3:]) / np.mean(ratios[-3:]) > 0.2:
        raise AssertionError("u/log(D) is not converging to a nonzero constant")
    if abs(results["alpha = beta: exposure slope (expected 0)"]) > 0.04:
        raise AssertionError("matched exposure is not asymptotically constant")
    if abs(results["alpha > beta: exposure slope (expected -1/12)"] + 1 / 12) > 0.04:
        raise AssertionError("shrinking-exposure slope disagrees with -1/12")
    if abs(results["fixed eta: horizon slope (expected -0.527)"] + 0.527) > 0.08:
        raise AssertionError("fixed-eta horizon slope disagrees with -0.527")


if __name__ == "__main__":
    main()
