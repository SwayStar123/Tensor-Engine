import pytest

from experiments.attnres_depth_steps import calibrated_changes, selected


def test_paired_calibration_removes_null_bias_and_computes_interval():
    null = {"change": [0.4, 0.5, 0.6]}

    assert calibrated_changes(null, null)["change"] == (0.0, 0.0, False)
    mean, half_width, fired = calibrated_changes({"change": [0.3, 0.7, 1.1]}, null)["change"]
    assert mean == pytest.approx(0.2)
    assert half_width == pytest.approx(4.303 * 0.3 / 3 ** 0.5)
    assert not fired


def test_paired_calibration_requires_matching_three_seed_controls():
    with pytest.raises(ValueError, match="same changes"):
        calibrated_changes({"target": [0, 0, 0]}, {"null": [0, 0, 0]})
    with pytest.raises(ValueError, match="three paired seeds"):
        calibrated_changes({"change": [0, 0]}, {"change": [0, 0]})


def test_the_selected_changes_are_the_case_s_depth_deviations():
    """The experiment reads the depth deviations alone, built without the width settings' derivation."""
    from tensor_engine.primitives.depth_read import attnres_graph
    g = attnres_graph()
    changing = {t.name for t in g.tensors.values() if t.producer is not None} - {"embed", "stack"}
    assert selected() == changing
