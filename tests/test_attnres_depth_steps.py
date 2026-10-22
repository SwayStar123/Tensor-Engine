import pytest

from experiments.attnres_depth_steps import calibrated_changes


def test_paired_calibration_removes_null_bias_and_computes_interval():
    null = {"change": [0.4, 0.5, 0.6]}

    assert calibrated_changes(null, null)["change"] == (0.0, 0.0, False)
    mean, half_width, fired = calibrated_changes({"change": [0.3, 0.7, 1.1]}, null)["change"]
    assert mean == pytest.approx(0.2)
    assert half_width == pytest.approx(4.303 * 0.3 / 3 ** 0.5)
    assert not fired

    mean, half_width, fired = calibrated_changes({"change": [2.0, 2.0, 2.0]},
                                                  {"change": [0.0, 0.0, 0.0]})["change"]
    assert (mean, half_width, fired) == (2.0, 0.0, True)


def test_paired_calibration_requires_matching_three_seed_controls():
    with pytest.raises(ValueError, match="same changes"):
        calibrated_changes({"target": [0, 0, 0]}, {"null": [0, 0, 0]})
    with pytest.raises(ValueError, match="three paired seeds"):
        calibrated_changes({"change": [0, 0]}, {"change": [0, 0]})
