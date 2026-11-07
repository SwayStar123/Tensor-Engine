"""Check power-law quadratic decay-horizon asymptotics numerically."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from tensor_engine import Mono, TrainingScale
from tensor_engine.calculus import Elementwise
from tensor_engine.sde import schedule
from tests import references

LOG_DECAY_BOUNDS = (-14.0, 0.0)
LOGIT_RATE_BOUNDS = (-7.0, 7.0)


def _steps(steps):
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    return int(steps)


def _durations(durations):
    durations = tuple(durations)
    if not durations:
        raise ValueError("durations must be nonempty")
    return tuple(_steps(duration) for duration in durations)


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


def _modes(modes, steps):
    if modes is None:
        return max(128, int(4 * np.sqrt(steps)))
    if isinstance(modes, bool) or not isinstance(modes, Integral) or modes < 1:
        raise ValueError(f"modes must be a positive integer, got {modes!r}")
    return int(modes)


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (Real, np.number)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _target_power(target_power, finite_target):
    if finite_target:
        if target_power is not None:
            raise ValueError("target_power must be None when finite_target is set")
        return None
    if target_power is None:
        raise ValueError("target_power is required unless finite_target is set")
    return _finite("target_power", target_power)


def _starts(starts):
    if starts is None:
        return ((-2.0, -8.0), (0.0, -3.0), (2.0, -3.0))
    checked = []
    for start in starts:
        if np.ndim(start) != 1 or len(start) != 2:
            raise ValueError(f"start must have length 2, got {start!r}")
        logit_rate, log_decay = (_finite("start", value) for value in start)
        if not (LOGIT_RATE_BOUNDS[0] <= logit_rate <= LOGIT_RATE_BOUNDS[1]
                and LOG_DECAY_BOUNDS[0] <= log_decay <= LOG_DECAY_BOUNDS[1]):
            raise ValueError(
                f"start {start!r} lies outside the bounds {LOGIT_RATE_BOUNDS} x {LOG_DECAY_BOUNDS}"
            )
        checked.append((logit_rate, log_decay))
    if not checked:
        raise ValueError("starts must be nonempty")
    return tuple(checked)


def _on_boundary(x):
    lower = (LOGIT_RATE_BOUNDS[0], LOG_DECAY_BOUNDS[0])
    upper = (LOGIT_RATE_BOUNDS[1], LOG_DECAY_BOUNDS[1])
    return bool(np.any(np.isclose(x, lower, atol=2e-3)) or np.any(np.isclose(x, upper, atol=2e-3)))


def _final_state(eta, decay, steps, hessian, target, noise_variance):
    initial_gain = np.ones_like(hessian)
    decay_bias = np.zeros_like(hessian)
    variance = np.zeros_like(hessian)
    for step in range(steps):
        learning_rate = eta * (1 - step / steps)
        contraction = 1 - learning_rate * (hessian + decay)
        initial_gain *= contraction
        decay_bias = contraction * decay_bias - learning_rate * decay * target
        variance = contraction**2 * variance + learning_rate**2 * noise_variance
    return initial_gain, decay_bias, variance


def final_loss(parameters, steps, target_power=None, *, finite_target=False,
               spectrum_power=2.0, initial_power=4.0, noise_power=0.0,
               modes=None):
    """Exact mean/variance recursion for scheduled SGD on diagonal quadratics."""
    steps = _steps(steps)
    target_power = _target_power(target_power, finite_target)
    spectrum_power = _finite("spectrum_power", spectrum_power)
    initial_power = _finite("initial_power", initial_power)
    noise_power = _finite("noise_power", noise_power)
    eta, decay = _rates(parameters)
    modes = _modes(modes, steps)
    index = np.arange(1, modes + 1, dtype=float)
    hessian = index ** -spectrum_power
    initial_error_sq = 2 * index ** -initial_power / hessian
    target_sq = np.zeros(modes) if finite_target else 2 * index ** -target_power / hessian
    if finite_target:
        target_sq[0] = 2 / hessian[0]
    target = np.sqrt(target_sq)
    noise_variance = index ** -noise_power
    initial_gain, decay_bias, variance = _final_state(
        eta, decay, steps, hessian, target, noise_variance
    )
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


def stable_optimum(steps, target_power=None, *, finite_target=False,
                   spectrum_power=2.0, initial_power=4.0, noise_power=0.0,
                   modes=None, starts=None):
    """Find a bounded stable optimum and diagnose local and tail convergence."""
    steps = _steps(steps)
    modes = _modes(modes, steps)
    kwargs = dict(steps=steps, target_power=target_power,
                  finite_target=finite_target, spectrum_power=spectrum_power,
                  initial_power=initial_power, noise_power=noise_power, modes=modes)
    starts = _starts(starts)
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
    if _on_boundary(best.x) or _on_boundary(larger_best.x):
        raise AssertionError(
            f"optimum reached a search boundary at D={steps}: {best.x}, {larger_best.x}"
        )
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


def joint_exposures(target_power=None, *, durations=(256, 512, 1024, 2048), **kwargs):
    durations = _durations(durations)
    optima = [stable_optimum(duration, target_power, **kwargs) for duration in durations]
    return np.asarray(durations), np.array([optimum.exposure for optimum in optima]), optima


def _optimize_fixed_eta(duration, eta, modes):
    def objective(log_decay):
        decay = np.exp(log_decay)
        return final_loss(
            _parameters(eta, decay), duration, 3.02,
            spectrum_power=2, initial_power=3.02, noise_power=1.9058,
            modes=modes,
        )

    optimum = minimize_scalar(
        objective, bounds=LOG_DECAY_BOUNDS, method="bounded",
        options={"xatol": 2e-5},
    )
    if not optimum.success:
        raise RuntimeError(
            f"fixed-eta optimisation failed at D={duration}: {optimum.message}"
        )
    return optimum


def fixed_eta_horizons(*, durations=(2048, 4096, 8192, 16384), eta=1.0,
                       modes=None):
    """Optimize decay at fixed eta, with boundary and truncation diagnostics."""
    horizons = []
    truncation_errors = []
    durations = _durations(durations)
    for duration in durations:
        count = _modes(modes, duration)
        optimum = _optimize_fixed_eta(duration, eta, count)
        if min(optimum.x - LOG_DECAY_BOUNDS[0], LOG_DECAY_BOUNDS[1] - optimum.x) < 2e-3:
            raise AssertionError(f"fixed-eta optimum reached a boundary at D={duration}")
        larger_optimum = _optimize_fixed_eta(duration, eta, 2 * count)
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


def bend(x, y):
    """The range of a deterministic series' slopes over consecutive durations: a stated heuristic for the finite-
    duration drift of its local exponent, not a bound on the distance from the asymptotic exponent."""
    return float(np.ptp(np.diff(np.log(y)) / np.diff(np.log(x))))


def agrees(x, y, expected, competing=None):
    """Whether the log-log slope is within its bend (a heuristic band, see `bend`) of ``expected``. A ``competing``
    exponent of the same quantity must lie more than twice the bend away, else the two bands overlap and the series
    cannot tell them apart (raises)."""
    width = bend(x, y)
    if competing is not None and abs(competing - expected) <= 2 * width:
        raise AssertionError(f"underpowered: bend {width:.3g} does not separate {expected} from {competing}")
    return bool(abs(slope(x, y) - expected) <= width)


def engine_horizon_exponent():
    """The tokens exponent of the engine's decay timescale (`sde.schedule`, the iso-horizon reading)."""
    scale = TrainingScale(Mono(), Mono(), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=1)
    return float(references.engine_iso_horizon_adamw(schedule(Elementwise(), scale))["timescale_tpp"].get("tokens"))


def power_lines_exponent():
    """The tokens exponent of Power Lines' fitted timescale (`tests/references.py`: the paper's claim)."""
    return float(references.POWER_LINES_ADAMW["timescale_tpp"].get("tokens"))


def main():
    growing_d, growing_u, _ = joint_exposures(finite_target=True)
    matched_d, matched_u, _ = joint_exposures(4)
    shrinking_d, shrinking_u, _ = joint_exposures(3.5)
    fixed_d, fixed_tau, _ = fixed_eta_horizons()
    results = {
        "alpha < beta: exploratory exposure slope": slope(growing_d, growing_u),
        "alpha = beta: exposure slope (the engine's horizon exponent)": slope(matched_d, matched_u),
        "alpha > beta: exploratory exposure slope": slope(shrinking_d, shrinking_u),
        "fixed eta: horizon slope (Power Lines' fit)": slope(fixed_d, fixed_tau),
    }
    for label, value in results.items():
        print(f"{label}: {value:.4f}")
    if np.any(np.diff(growing_u) <= 0):
        raise AssertionError("growing-exposure finite-duration trend reversed")
    engine, paper = engine_horizon_exponent(), power_lines_exponent()
    # no competing value is derived for the matched exposure, so only the bend bounds it
    if not agrees(matched_d, matched_u, engine):
        raise AssertionError("matched finite-duration exposure slope disagrees with the engine's horizon exponent")
    if np.any(np.diff(shrinking_u) >= 0):
        raise AssertionError("shrinking-exposure finite-duration trend reversed")
    if not agrees(fixed_d, fixed_tau, paper, competing=engine):
        raise AssertionError(f"fixed-eta horizon slope disagrees with Power Lines' fit {paper}")


if __name__ == "__main__":
    main()
