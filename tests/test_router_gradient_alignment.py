import pytest

from experiments.router_gradient_alignment import calibrate_null_contrast, run, slope


@pytest.mark.slow
def test_trained_router_score_sum_calibration_and_regression():
    """Regress the slopes and resolve contrasts only beyond calibrated endpoint uncertainty."""
    results = run(widths=(6, 8, 12, 16), seeds=(0, 1, 2), backward_steps=3, batch=2)
    expected = {
        "adam": {
            "score_rms": (-0.94, -0.87),
            "shuffled_rms": (-0.80, -0.72),
            "excess": (-0.18, -0.11),
            "control_rms": (0.29, 0.38),
            "control_shuffled_rms": (-0.43, -0.33),
            "control_excess": (0.67, 0.75),
        },
        "muon": {
            "score_rms": (-1.03, -0.95),
            "shuffled_rms": (-0.86, -0.78),
            "excess": (-0.21, -0.13),
            "control_rms": (0.18, 0.27),
            "control_shuffled_rms": (-0.54, -0.45),
            "control_excess": (0.68, 0.76),
        },
    }
    for name, measured in results.items():
        for field, bounds in expected[name].items():
            assert bounds[0] < slope(measured, field) < bounds[1]
        calibration = calibrate_null_contrast(measured)
        control_calibration = calibrate_null_contrast(measured, control=True)
        assert calibration.endpoint_confidence[0][0] < slope(measured, "excess")
        assert slope(measured, "excess") < calibration.endpoint_confidence[1][1]
        assert slope(measured, "control_excess") > control_calibration.endpoint_confidence[1][1]
        assert min(m.router_change for m in measured) > 0
