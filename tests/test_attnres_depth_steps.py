import math

import pytest

from experiments.attnres_depth_steps import _errors, _operating_checks, calibrate_operating_point, calibrated_changes
from tensor_engine.calculus import ADAM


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


def test_operating_point_requires_nonempty_identical_changes():
    with pytest.raises(ValueError, match="same nonempty changes"):
        calibrate_operating_point({}, {}, {})
    with pytest.raises(ValueError, match="same nonempty changes"):
        calibrate_operating_point(
            {"change": [0.0, 0.0, 0.0]},
            {"change": [0.0, 0.0, 0.0]},
            {"other": [1.0, 1.0, 1.0]},
        )


def test_operating_point_rejects_nonfinite_errors():
    values = {"change": [0.0, 0.0, 0.0]}
    with pytest.raises(ValueError, match="errors must be finite"):
        calibrate_operating_point(values, values, {"change": [1.0, float("nan"), 1.0]})


def test_executed_null_is_distinct_and_wrong_target_fires():
    kwargs = {"ratios": (1, 2), "batch": 1, "seq": 2}
    target, null, violation = _operating_checks(ADAM, 1, 0, **kwargs)

    assert target.keys() == null.keys() == violation.keys()
    assert any(math.isfinite(target[name].measured) and math.isfinite(null[name].measured)
               and abs(target[name].measured - null[name].measured) > 0.1 for name in target)
    repeated_null = {name: [error] * 3 for name, error in _errors(null).items()}
    wrong_target = {name: [error] * 3 for name, error in _errors(violation, target).items()}
    verdict = calibrated_changes(wrong_target, repeated_null)
    assert all(fired for _, _, fired in verdict.values())
