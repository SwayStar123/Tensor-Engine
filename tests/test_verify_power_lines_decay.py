import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from tools import verify_power_lines_decay
from tools.verify_power_lines_decay import fixed_eta_horizons, joint_exposures, slope


@pytest.mark.slow
def test_power_lines_recursion_checks_finite_duration_diagnostics():
    durations = (64, 128, 256, 512)
    common = {"durations": durations, "modes": 128}
    growing_d, growing_u, growing_optima = joint_exposures(
        99, finite_target=True, **common
    )
    matched_d, matched_u, matched_optima = joint_exposures(4, **common)
    shrinking_d, shrinking_u, shrinking_optima = joint_exposures(3.5, **common)
    fixed_d, fixed_tau, fixed_truncation_errors = fixed_eta_horizons(
        durations=(256, 512, 1024, 2048), modes=128
    )

    assert np.all(np.diff(growing_u) > 0)
    assert slope(matched_d, matched_u) == pytest.approx(0.0, abs=0.04)
    assert np.all(np.diff(shrinking_u) < 0)
    assert slope(fixed_d, fixed_tau) == pytest.approx(-0.527, abs=0.06)
    for optimum in growing_optima + matched_optima + shrinking_optima:
        assert optimum.eta * (1 + optimum.decay) < 2
        assert optimum.start_spread < 0.03
        assert optimum.truncation_exposure_error < 0.03
        assert optimum.truncation_rate_error < 0.03
    assert np.all(fixed_truncation_errors < 0.02)


def test_joint_truncation_check_reoptimizes_each_mode_count(monkeypatch):
    mode_counts = []

    def optimize(kwargs, starts):
        mode_counts.append(kwargs["modes"])
        return [OptimizeResult(success=True, x=np.array([0.0, -3.0]), fun=1.0)
                for _ in starts]

    monkeypatch.setattr(verify_power_lines_decay, "_optimize_joint", optimize)
    verify_power_lines_decay.stable_optimum(16, 4, modes=32)
    assert mode_counts == [32, 64]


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
        target_power=7,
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
