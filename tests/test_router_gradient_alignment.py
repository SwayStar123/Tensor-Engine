import pytest

from experiments.router_gradient_alignment import calibrate_null_contrast, run, slope

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_trained_router_score_sum_calibration_and_regression():
    """Regress the slopes and resolve contrasts only beyond calibrated endpoint uncertainty."""
    results = run(widths=(8, 12, 16, 24), seeds=(0, 1, 2), backward_steps=8, batch=4)
    expected = {
        "adam": (-0.154, -0.182, 0.028, 0.508),
        "muon": (-0.209, -0.386, 0.177, 0.555),
    }
    expected_calibration = {
        "adam": (-0.151, 0.185, -0.179, -0.142, 0.162, 0.236, -0.279, 0.279, 0.257, 0.330),
        "muon": (-0.153, 0.166, -0.172, -0.138, 0.153, 0.197, -0.236, 0.268, 0.251, 0.299),
    }
    for name, measured in results.items():
        calibration = calibrate_null_contrast(measured)
        control_calibration = calibrate_null_contrast(measured, control=True)
        observed = tuple(slope(measured, field) for field in
                         ("score_rms", "shuffled_rms", "excess", "control_excess"))
        assert observed == pytest.approx(expected[name], abs=0.005)
        calibration_values = (*calibration.interval, *calibration.endpoint_confidence[0],
                              *calibration.endpoint_confidence[1], *control_calibration.interval,
                              *control_calibration.endpoint_confidence[1])
        assert calibration_values == pytest.approx(expected_calibration[name], abs=0.005)
        assert calibration.tail_probability_standard_error == pytest.approx(0.006899, abs=1e-6)
        assert calibration.endpoint_confidence[0][0] < slope(measured, "excess")
        assert slope(measured, "excess") < calibration.endpoint_confidence[1][1]
        assert slope(measured, "control_excess") > control_calibration.endpoint_confidence[1][1]
        assert min(m.router_change for m in measured) > 0
