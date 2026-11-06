import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from tools import verify_power_lines_decay
from tools.verify_power_lines_decay import (LOG_DECAY_BOUNDS, LOGIT_RATE_BOUNDS, agrees, bend,
                                            engine_horizon_exponent, fixed_eta_horizons, joint_exposures,
                                            power_lines_exponent)


@pytest.mark.slow
def test_power_lines_recursion_checks_finite_duration_diagnostics():
    durations = (64, 128, 256, 512)
    common = {"durations": durations, "modes": 128}
    growing_d, growing_u, growing_optima = joint_exposures(finite_target=True, **common)
    matched_d, matched_u, matched_optima = joint_exposures(4, **common)
    shrinking_d, shrinking_u, shrinking_optima = joint_exposures(3.5, **common)
    fixed_d, fixed_tau, fixed_truncation_errors = fixed_eta_horizons(
        durations=(256, 512, 1024, 2048), modes=128
    )
    engine, paper = engine_horizon_exponent(), power_lines_exponent()

    assert np.all(np.diff(growing_u) > 0)
    assert agrees(matched_d, matched_u, engine) and not agrees(matched_d, matched_u, paper)
    assert np.all(np.diff(shrinking_u) < 0)
    assert agrees(fixed_d, fixed_tau, paper, competing=engine) and not agrees(fixed_d, fixed_tau, engine)
    assert 2 * bend(fixed_d, fixed_tau) < abs(paper - engine)
    for optimum in growing_optima + matched_optima + shrinking_optima:
        assert optimum.eta * (1 + optimum.decay) < 2
        assert optimum.start_spread < 0.03
        assert optimum.truncation_exposure_error < 0.03
        assert optimum.truncation_rate_error < 0.03
    assert np.all(fixed_truncation_errors < 0.02)


def test_the_exponents_come_from_the_engine_and_the_papers_claim():
    assert engine_horizon_exponent() == 0.0 and power_lines_exponent() == pytest.approx(-0.527)


def test_the_bend_band_fires_on_the_wrong_exponent_and_refuses_an_unresolved_pair():
    """The bend is a stated heuristic band, not a bound on the distance to the asymptotic exponent."""
    durations = np.array([256, 512, 1024, 2048])
    bent = durations ** -0.527 * np.exp(np.array([0.0, 0.01, 0.0, 0.0]))
    assert bend(durations, durations ** -0.527) == pytest.approx(0.0, abs=1e-12)
    assert 0 < bend(durations, bent) < 0.1
    assert agrees(durations, bent, -0.527, competing=0.0) and not agrees(durations, bent, 0.0, competing=-0.527)
    with pytest.raises(AssertionError, match="underpowered"):
        agrees(durations, bent, -0.527, competing=-0.5)
    overlapping = -0.527 + 1.5 * bend(durations, bent)         # the bands (a heuristic, not a bound) overlap
    with pytest.raises(AssertionError, match="underpowered"):
        agrees(durations, bent, -0.527, competing=overlapping)
    assert agrees(durations, bent, -0.527, competing=-0.527 + 2.5 * bend(durations, bent))


def test_joint_truncation_check_reoptimizes_each_mode_count(monkeypatch):
    mode_counts = []

    def optimize(kwargs, starts):
        mode_counts.append(kwargs["modes"])
        return [OptimizeResult(success=True, x=np.array([0.0, -3.0]), fun=1.0)
                for _ in starts]

    monkeypatch.setattr(verify_power_lines_decay, "_optimize_joint", optimize)
    verify_power_lines_decay.stable_optimum(16, 4, modes=32)
    assert mode_counts == [32, 64]


def _mock_joint(monkeypatch, x_by_modes):
    def optimize(kwargs, starts):
        return [OptimizeResult(success=True, x=np.array(x_by_modes[kwargs["modes"]]), fun=1.0)
                for _ in starts]

    monkeypatch.setattr(verify_power_lines_decay, "_optimize_joint", optimize)


def test_joint_truncation_errors_compare_the_larger_truncation_optimum(monkeypatch):
    _mock_joint(monkeypatch, {32: (0.0, -3.0), 64: (0.0, -3.0 + 0.025)})
    eta, decay = verify_power_lines_decay._rates((0.0, -3.0))
    larger_eta, larger_decay = verify_power_lines_decay._rates((0.0, -3.0 + 0.025))
    optimum = verify_power_lines_decay.stable_optimum(16, 4, modes=32)
    assert optimum.truncation_rate_error == pytest.approx(abs(larger_eta / eta - 1))
    assert optimum.truncation_exposure_error == pytest.approx(
        abs(larger_eta * larger_decay / (eta * decay) - 1)
    )
    assert 0.03 > optimum.truncation_exposure_error > 0.02


def test_joint_truncation_disagreement_raises(monkeypatch):
    _mock_joint(monkeypatch, {32: (0.0, -3.0), 64: (0.0, -2.0)})
    with pytest.raises(AssertionError, match="mode truncation changed optimum"):
        verify_power_lines_decay.stable_optimum(16, 4, modes=32)


@pytest.mark.parametrize("small, large", [
    ((0.0, LOG_DECAY_BOUNDS[0]), (0.0, -3.0)),
    ((0.0, -3.0), (LOGIT_RATE_BOUNDS[1], -3.0)),
])
def test_boundary_optimum_of_either_truncation_raises(monkeypatch, small, large):
    _mock_joint(monkeypatch, {32: small, 64: large})
    with pytest.raises(AssertionError, match="search boundary"):
        verify_power_lines_decay.stable_optimum(16, 4, modes=32)


def test_fixed_eta_truncation_disagreement_raises(monkeypatch):
    def optimize(duration, eta, modes):
        return OptimizeResult(success=True, x=-3.0 if modes == 32 else -2.0, fun=1.0)

    monkeypatch.setattr(verify_power_lines_decay, "_optimize_fixed_eta", optimize)
    with pytest.raises(AssertionError, match="fixed-eta mode truncation"):
        fixed_eta_horizons(durations=(16,), modes=32)


def test_fixed_eta_truncation_check_reoptimizes_each_mode_count(monkeypatch):
    mode_counts = []

    def optimize(duration, eta, modes):
        mode_counts.append(modes)
        return OptimizeResult(success=True, x=-3.0, fun=1.0)

    monkeypatch.setattr(verify_power_lines_decay, "_optimize_fixed_eta", optimize)
    verify_power_lines_decay.fixed_eta_horizons(durations=(16,), modes=32)
    assert mode_counts == [32, 64]


def test_invalid_truncation_and_starts_are_rejected():
    for modes in (0, True):
        with pytest.raises(ValueError, match="modes"):
            verify_power_lines_decay.final_loss((0.0, -3.0), 64, 4, modes=modes)
    with pytest.raises(ValueError, match="modes"):
        fixed_eta_horizons(durations=(64,), modes=0)
    for starts in ((), (start for start in ())):
        with pytest.raises(ValueError, match="starts"):
            verify_power_lines_decay.stable_optimum(64, 4, starts=starts)


def test_one_shot_starts_serve_both_truncations():
    starts = ((-2, -8), (0, -3), (2, -3))
    from_tuple = verify_power_lines_decay.stable_optimum(16, 4, modes=32, starts=starts)
    from_generator = verify_power_lines_decay.stable_optimum(16, 4, modes=32, starts=(start for start in starts))
    assert from_generator == from_tuple


@pytest.mark.parametrize("starts", [
    ((100, 100), (0, -3)),
    ((0, -15),),
    ((float("nan"), 0),),
    ((0, float("inf")),),
    ((0, -3, 1),),
    ((0,),),
])
def test_invalid_starts_are_rejected(starts):
    with pytest.raises(ValueError, match="start"):
        verify_power_lines_decay.stable_optimum(16, 4, modes=32, starts=starts)


@pytest.mark.parametrize("kwargs, message", [
    ({"finite_target": True, "target_power": 4}, "target_power must be None"),
    ({}, "target_power is required"),
    ({"target_power": float("nan")}, "target_power must be a finite"),
    ({"target_power": 4, "noise_power": float("nan")}, "noise_power must be a finite"),
    ({"target_power": 4, "spectrum_power": float("inf")}, "spectrum_power must be a finite"),
    ({"target_power": 4, "initial_power": None}, "initial_power must be a finite"),
])
def test_invalid_power_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        verify_power_lines_decay.final_loss((0.0, -3.0), 16, modes=4, **kwargs)
    with pytest.raises(ValueError, match=message):
        verify_power_lines_decay.stable_optimum(16, modes=4, **kwargs)


def test_empty_duration_sequences_are_rejected():
    with pytest.raises(ValueError, match="durations must be nonempty"):
        joint_exposures(4, durations=())
    with pytest.raises(ValueError, match="durations must be nonempty"):
        fixed_eta_horizons(durations=())


@pytest.mark.parametrize("steps", [0, -2, 1.5, True])
def test_invalid_durations_are_rejected(steps):
    with pytest.raises(ValueError, match="steps must be a positive integer"):
        verify_power_lines_decay.final_loss((0.0, -3.0), steps, 4, modes=1)
    with pytest.raises(ValueError, match="steps must be a positive integer"):
        joint_exposures(4, durations=(steps,), modes=1)
    with pytest.raises(ValueError, match="steps must be a positive integer"):
        fixed_eta_horizons(durations=(steps,), modes=1)


@pytest.mark.parametrize("steps", [1, 2])
def test_final_loss_matches_one_mode_closed_form(steps):
    eta = 0.4
    decay = 0.25
    target = np.sqrt(2.0)
    first_contraction = 1 - eta * (1 + decay)
    gain = first_contraction
    bias = -eta * decay * target
    variance = eta**2
    if steps == 2:
        second_rate = eta / 2
        second_contraction = 1 - second_rate * (1 + decay)
        gain *= second_contraction
        bias = second_contraction * bias - second_rate * decay * target
        variance = second_contraction**2 * variance + second_rate**2
    expected = 0.5 * (2 * gain**2 + bias**2 + variance)

    actual_gain, actual_bias, actual_variance = verify_power_lines_decay._final_state(
        eta,
        decay,
        steps,
        np.array([1.0]),
        np.array([target]),
        np.array([1.0]),
    )

    actual = verify_power_lines_decay.final_loss(
        verify_power_lines_decay._parameters(eta, decay),
        steps,
        finite_target=True,
        spectrum_power=3,
        initial_power=5,
        noise_power=2,
        modes=1,
    )

    assert actual_gain[0] == pytest.approx(gain)
    assert actual_bias[0] == pytest.approx(bias)
    assert actual_variance[0] == pytest.approx(variance)
    assert actual == pytest.approx(expected)


def test_final_loss_weights_modes_by_hessian_and_the_three_powers():
    eta, decay, steps = 0.4, 0.25, 2
    spectrum_power, initial_power, noise_power, target_power = 3, 5, 2, 4
    # modes 1, 2 -> hessian (1, 1/8); 2 i^-q / h = (2, 1/2); noise i^-r = (1, 1/4); 2 i^-s / h = (2, 1)
    hessian = (1.0, 1 / 8)
    initial_error_sq = (2.0, 0.5)
    noise = (1.0, 0.25)
    target = (np.sqrt(2.0), 1.0)
    expected = 0.0
    for h, e0_sq, s_sq, t in zip(hessian, initial_error_sq, noise, target):
        first = 1 - eta * (h + decay)
        second = 1 - eta / 2 * (h + decay)
        gain = first * second
        bias = second * (-eta * decay * t) - eta / 2 * decay * t
        variance = second**2 * eta**2 * s_sq + (eta / 2) ** 2 * s_sq
        expected += 0.5 * h * (gain**2 * e0_sq + bias**2 + variance)

    actual = verify_power_lines_decay.final_loss(
        verify_power_lines_decay._parameters(eta, decay), steps, target_power,
        spectrum_power=spectrum_power, initial_power=initial_power,
        noise_power=noise_power, modes=2,
    )

    assert actual == pytest.approx(expected)
