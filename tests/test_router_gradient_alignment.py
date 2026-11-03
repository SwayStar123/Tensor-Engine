import pytest

from experiments.router_gradient_alignment import calibrate_null_contrast, run, slope

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_trained_router_score_sum_calibration_and_regression():
    """Regress the slopes and resolve contrasts only beyond calibrated endpoint uncertainty."""
    results = run(widths=(8, 12, 16, 24), seeds=(0, 1, 2), backward_steps=8, batch=4)
    expected = {
        "adam": (-0.181, -0.189, 0.008, 0.510),
        "muon": (-0.221, -0.388, 0.167, 0.553),
    }
    expected_calibration = {
        "adam": (-0.160, 0.187, -0.188, -0.148, 0.169, 0.218, -0.286, 0.284, 0.259, 0.348),
        "muon": (-0.154, 0.164, -0.184, -0.138, 0.155, 0.203, -0.233, 0.259, 0.251, 0.283),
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
