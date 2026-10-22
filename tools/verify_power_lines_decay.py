"""Numerically check the power-law quadratic decay-horizon asymptotics.

This is a validation experiment, not an input to any engine rule.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.optimize import minimize, minimize_scalar


def final_loss(log_rates, steps, target_power, *, finite_target=False,
               spectrum_power=2.0, initial_power=4.0, noise_power=0.0):
    """Exact mean/variance recursion for scheduled SGD on diagonal quadratics."""
    eta, decay = np.exp(log_rates)
    modes = max(128, int(4 * np.sqrt(steps)))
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


def joint_exposures(target_power, *, finite_target=False):
    durations = np.array([256, 512, 1024, 2048])
    rates = np.log([0.05, 0.05])
    exposures = []
    for duration in durations:
        objective = partial(final_loss, steps=duration, target_power=target_power,
                            finite_target=finite_target)
        optimum = minimize(objective, rates, method="Nelder-Mead",
                           options={"maxiter": 120, "xatol": 2e-4})
        if not optimum.success:
            raise RuntimeError(f"joint optimisation failed at D={duration}: {optimum.message}")
        rates = optimum.x
        eta, decay = np.exp(rates)
        exposures.append(eta * decay * duration)
    return durations, np.array(exposures)


def fixed_eta_horizons():
    durations = np.array([2048, 4096, 8192, 16384])
    eta = 1.0
    horizons = []
    for duration in durations:
        objective = lambda log_decay: final_loss(
            (np.log(eta), log_decay), duration, 3.02,
            spectrum_power=2, initial_power=3.02, noise_power=1.9058,
        )
        optimum = minimize_scalar(objective, bounds=(-14, 0), method="bounded")
        if not optimum.success:
            raise RuntimeError(f"fixed-eta optimisation failed at D={duration}: {optimum.message}")
        horizons.append(1 / (eta * np.exp(optimum.x) * duration))
    return durations, np.array(horizons)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def main():
    growing_d, growing_u = joint_exposures(99, finite_target=True)
    matched_d, matched_u = joint_exposures(4)
    shrinking_d, shrinking_u = joint_exposures(3.5)
    fixed_d, fixed_tau = fixed_eta_horizons()
    results = {
        "alpha < beta: u/log(D) endpoint ratio": growing_u[-1] / np.log(growing_d[-1]),
        "alpha = beta: exposure slope (expected 0)": slope(matched_d, matched_u),
        "alpha > beta: exposure slope (expected -1/12)": slope(shrinking_d, shrinking_u),
        "fixed eta: horizon slope (expected -0.527)": slope(fixed_d, fixed_tau),
    }
    for label, value in results.items():
        print(f"{label}: {value:.4f}")
    if not growing_u[-1] > growing_u[0]:
        raise AssertionError("logarithmically growing exposure was not observed")
    if abs(results["alpha = beta: exposure slope (expected 0)"]) > 0.04:
        raise AssertionError("matched exposure is not asymptotically constant")
    if abs(results["alpha > beta: exposure slope (expected -1/12)"] + 1 / 12) > 0.04:
        raise AssertionError("shrinking-exposure slope disagrees with -1/12")
    if abs(results["fixed eta: horizon slope (expected -0.527)"] + 0.527) > 0.08:
        raise AssertionError("fixed-eta horizon slope disagrees with -0.527")


if __name__ == "__main__":
    main()
