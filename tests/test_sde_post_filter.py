"""Batch/duration transfer for transforms that normalise after momentum."""
import math

import pytest

from experiments.sde_post_filter import (
    CALIBRATION_BLOCKS,
    CALIBRATION_SEED,
    CALIBRATION_STRIDE,
    HELD_OUT_NULL_STARTS,
    SAME_CONDITION_MARGIN,
    TRANSFER_CONDITIONS,
    VALIDATION_STARTS,
    calibrate,
    paired_log_effect,
    validate,
)


def test_paired_log_effect_uses_within_seed_ratios():
    assert paired_log_effect([1, 10, 100], [2, 20, 200]) == pytest.approx(2)


@pytest.mark.slow
def test_frozen_null_calibration_is_reproducible():
    report = calibrate()
    assert report["confidence"] >= 0.95
    assert report["null_content"] == 0.99
    assert report["independent_12_pair_null_experiments"] == CALIBRATION_BLOCKS
    assert report["seed_start"] == CALIBRATION_SEED
    assert report["seed_stride"] == CALIBRATION_STRIDE
    assert report["order_statistic_rank"] == CALIBRATION_BLOCKS
    assert report["margin"] <= SAME_CONDITION_MARGIN
    assert report["margin"] > SAME_CONDITION_MARGIN - 0.001


@pytest.mark.slow
def test_fixed_beta_transfer_residuals_and_old_rule_controls_are_reproducible():
    report = validate()
    predictions = report["predictions"]
    condition_keys = {str(condition) for condition in TRANSFER_CONDITIONS}
    control_keys = {str(condition) for condition in TRANSFER_CONDITIONS[:2]}
    assert set(predictions) == condition_keys
    assert len(report["blocks"]) == len(VALIDATION_STARTS)
    assert [block["start"] for block in report["blocks"]] == list(VALIDATION_STARTS)
    assert all(set(block["measured"]) == condition_keys for block in report["blocks"])
    assert set(report["old_rule"]) == control_keys

    ordered_keys = [str(condition) for condition in TRANSFER_CONDITIONS]
    expected_predictions = (0.685800511, 1.090563941, 1.113142031)
    expected_measurements = (
        (0.680160706, 1.054249283, 1.032879904),
        (0.682796930, 1.055240146, 1.055264886),
        (0.682536589, 1.085706972, 1.080474360),
    )
    expected_signed_residuals = (
        (-0.008258, -0.033866, -0.074836),
        (-0.004389, -0.032927, -0.053395),
        (-0.004771, -0.004464, -0.029787),
    )
    for key, expected_prediction in zip(ordered_keys, expected_predictions):
        assert predictions[key] == pytest.approx(expected_prediction, abs=1e-6)
    for block, measurements, residuals in zip(
        report["blocks"], expected_measurements, expected_signed_residuals
    ):
        for key, expected_measurement, expected_residual in zip(
            ordered_keys, measurements, residuals
        ):
            measured = block["measured"][key]
            assert measured == pytest.approx(expected_measurement, abs=1e-6)
            signed_residual = math.log(measured / predictions[key])
            assert signed_residual == pytest.approx(expected_residual, abs=1e-6)
    controls = [report["old_rule"][key] for key in ordered_keys[:2]]
    assert controls == pytest.approx([0.192892, 5.021511], abs=1e-6)

    null_residuals = [abs(math.log(effect)) for effect in report["held_out_nulls"]]
    assert len(null_residuals) == len(HELD_OUT_NULL_STARTS)
    assert max(null_residuals) < SAME_CONDITION_MARGIN
