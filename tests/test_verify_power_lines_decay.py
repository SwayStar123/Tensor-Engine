import numpy as np
import pytest

from tools.verify_power_lines_decay import fixed_eta_horizons, joint_exposures, slope


@pytest.mark.slow
def test_power_lines_recursion_corroborates_all_asymptotic_regimes():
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
    assert growing_ratio[-1] < growing_ratio[0]
    assert np.ptp(growing_ratio[-3:]) / np.mean(growing_ratio[-3:]) < 0.1
    assert slope(matched_d, matched_u) == pytest.approx(0.0, abs=0.04)
    assert slope(shrinking_d, shrinking_u) == pytest.approx(-1 / 12, abs=0.025)
    assert slope(fixed_d, fixed_tau) == pytest.approx(-0.527, abs=0.06)
    for optimum in growing_optima + matched_optima + shrinking_optima:
        assert optimum.truncation_exposure_error > 1e-6
        assert optimum.truncation_rate_error > 1e-6
        assert optimum.eta * (1 + optimum.decay) < 2
        assert optimum.start_spread < 0.03
        assert optimum.truncation_exposure_error < 0.03
        assert optimum.truncation_rate_error < 0.03
    assert np.all(fixed_truncation_errors > 1e-6)
    assert np.all(fixed_truncation_errors < 0.02)
