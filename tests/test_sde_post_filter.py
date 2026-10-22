"""Batch/duration transfer for transforms that normalise after momentum (descriptive, no acceptance verdict)."""
import math

import pytest

from experiments.sde_post_filter import (
    TRANSFER_CONDITIONS,
    VALIDATION_STARTS,
    label,
    paired_log_effect,
    validate,
)


def test_paired_log_effect_uses_within_seed_ratios():
    assert paired_log_effect([1, 10, 100], [2, 20, 200]) == pytest.approx(2)


@pytest.mark.slow
def test_fixed_beta_transfer_prediction_and_measurements():
    """Pinned CPU float64 measurements (abs 1e-4): platform-level draw differences stay far below the effects."""
    report = validate()
    keys = [label(condition) for condition in TRANSFER_CONDITIONS]
    predictions = report["predictions"]
    assert list(predictions) == keys
    assert [block["start"] for block in report["blocks"]] == list(VALIDATION_STARTS)
    assert list(report["old_beta_rule"]) == keys[:2]

    ratios = [predictions[key]["ratio"] for key in keys]
    assert ratios == pytest.approx([0.685800511, 1.090563941, 1.113142031], abs=1e-4)
    bands = [predictions[key]["band"] for key in keys]
    flat_bands = [value for band in bands for value in band]
    assert flat_bands == pytest.approx([0.667539, 0.704803, 0.991272, 1.193888, 0.779388, 1.460448], abs=1e-4)
    assert all(low < ratio < high for ratio, (low, high) in zip(ratios, bands))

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
    for block, measurements, residuals in zip(report["blocks"], expected_measurements, expected_signed_residuals):
        for key, expected_measurement, expected_residual, ratio in zip(keys, measurements, residuals, ratios):
            measured = block["measured"][key]
            assert measured == pytest.approx(expected_measurement, abs=1e-4)
            assert math.log(measured / ratio) == pytest.approx(expected_residual, abs=1e-4)

    # Batch agreement (<1%) is below the map-error band half-width (~2.7%); the duration shortfall is inside its band.
    batch_low, batch_high = bands[0]
    assert all(batch_low < block["measured"][keys[0]] < batch_high for block in report["blocks"])

    # The earlier scaling of 1 - beta1 with SDE time moves the ratios by far more than the fixed-beta rule.
    controls = [report["old_beta_rule"][key] for key in keys[:2]]
    assert controls == pytest.approx([0.192892, 5.021511], abs=1e-4)
    fixed_worst = [max(abs(math.log(block["measured"][key] / ratio)) for block in report["blocks"])
                   for key, ratio in zip(keys[:2], ratios)]
    old_deviation = [abs(math.log(control / ratio)) for control, ratio in zip(controls, ratios)]
    assert all(old > 10 * fixed for old, fixed in zip(old_deviation, fixed_worst))
