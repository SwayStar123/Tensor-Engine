import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from tools import verify_power_lines_decay
from tools.verify_power_lines_decay import fixed_eta_horizons, joint_exposures, slope


@pytest.mark.slow
def test_power_lines_recursion_matches_finite_duration_trends():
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

    growing_ratio = growing_u / np.log(growing_d)
    assert growing_ratio[-1] > 0
    assert np.ptp(growing_ratio[-3:]) / np.mean(growing_ratio[-3:]) < 0.1
    assert slope(matched_d, matched_u) == pytest.approx(0.0, abs=0.04)
    assert slope(shrinking_d, shrinking_u) == pytest.approx(-1 / 12, abs=0.025)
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
