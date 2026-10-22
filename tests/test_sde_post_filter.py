"""Batch/duration transfer for transforms that normalise after momentum."""
import math

import pytest

from experiments.sde_post_filter import (
    CALIBRATION_BLOCKS,
    CALIBRATION_MARGIN,
    HELD_OUT_NULL_STARTS,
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
    assert report["margin"] <= CALIBRATION_MARGIN
    assert report["margin"] > CALIBRATION_MARGIN - 0.001


@pytest.mark.slow
def test_calibrated_fixed_beta_transfer_with_old_rule_controls():
    report = validate()
    predictions = report["predictions"]
    for block, expected_start in zip(report["blocks"], VALIDATION_STARTS):
        assert block["start"] == expected_start
        for condition, prediction in predictions.items():
            measured = block["measured"][condition]
            assert abs(math.log(measured / prediction)) < CALIBRATION_MARGIN

    for condition, measured in report["old_rule"].items():
        assert abs(math.log(measured / predictions[condition])) > CALIBRATION_MARGIN

    null_residuals = [abs(math.log(effect)) for effect in report["held_out_nulls"]]
    assert max(null_residuals) < CALIBRATION_MARGIN
    assert len(null_residuals) == len(HELD_OUT_NULL_STARTS)
