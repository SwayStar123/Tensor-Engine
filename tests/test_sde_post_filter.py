"""Batch/duration transfer for transforms that normalise after momentum (descriptive, no acceptance verdict)."""
from fractions import Fraction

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
def test_fixed_beta_transfer_measurements_and_exact_prediction_aggregation(monkeypatch):
    """Windows measurement pins keep abs 1e-4; synthetic tail energies check ratio and band aggregation exactly."""
    from experiments import sde_post_filter as experiment

    base = (Fraction(1), Fraction(2), Fraction(4))
    tails = {condition: (Fraction(index + 2), Fraction(index + 3), Fraction(index + 5))
             for index, condition in enumerate(TRANSFER_CONDITIONS)}
    tails[experiment.BASE_BATCH, experiment.BASE_TOKENS] = base
    monkeypatch.setattr(experiment, "predicted_tail_energy", lambda batch, tokens: tails[batch, tokens])
    report = validate()
    keys = [label(condition) for condition in TRANSFER_CONDITIONS]
    predictions = report["predictions"]
    assert list(predictions) == keys
    assert [block["start"] for block in report["blocks"]] == list(VALIDATION_STARTS)
    assert list(report["old_beta_rule"]) == keys[:2]

    ratios = [predictions[key]["ratio"] for key in keys]
    expected_ratios = [float(tails[condition][1] / base[1]) for condition in TRANSFER_CONDITIONS]
    assert ratios == pytest.approx(expected_ratios, rel=1e-14, abs=0)
    assert ratios != pytest.approx([2 * ratio for ratio in expected_ratios], rel=1e-14, abs=0)
    bands = [predictions[key]["band"] for key in keys]
    expected_bands = [(tails[condition][0] / base[2], tails[condition][2] / base[0])
                      for condition in TRANSFER_CONDITIONS]
    assert bands == expected_bands

    expected_measurements = (
        (0.680160706, 1.054249283, 1.032879904),
        (0.682796930, 1.055240146, 1.055264886),
        (0.682536589, 1.085706972, 1.080474360),
    )
    for block, measurements in zip(report["blocks"], expected_measurements):
        for key, expected_measurement in zip(keys, measurements):
            measured = block["measured"][key]
            assert measured == pytest.approx(expected_measurement, abs=1e-4)
            assert measured != pytest.approx(expected_measurement + 0.01, abs=1e-4)

    # The control runs retain their original Windows measurement pins.
    controls = [report["old_beta_rule"][key] for key in keys[:2]]
    assert controls == pytest.approx([0.192892, 5.021511], abs=1e-4)
    assert controls != pytest.approx([2 * value for value in controls], abs=1e-4)
