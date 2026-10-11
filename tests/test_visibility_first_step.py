import numpy as np
import pytest

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.primitives.attend import attend_moments, attend_output_correlation
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.sink_softmax import visible_weight_moments
from tensor_engine.primitives.softmax import softmax_backward_energy, softmax_forward_energy


def test_restricted_softmax_energies_use_each_rows_visible_keys():
    visibility = Visibility("window", count=2)
    # At zero scores the four rows see 1, 2, 2, 2 keys.
    assert softmax_forward_energy(4, 0.0, visibility) == pytest.approx((1.0 + 3 / 2) / 4)
    assert softmax_backward_energy(4, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, visibility) == pytest.approx(3 / 16)


def test_sink_energy_includes_the_dropped_denominator_slot():
    visibility = Visibility("none").with_sink(0.0)
    energy, overlap = attend_moments(3, 0.0, visibility)
    assert energy == pytest.approx(np.full(3, 3 / 16))
    assert overlap == pytest.approx(np.full((3, 3), 3 / 16))
    assert softmax_backward_energy(3, 0.0, SOFTMAX_BACKWARD_SECOND_MOMENT.formula, visibility) == pytest.approx(33 / 256)


def test_visibility_attention_correlations_are_finite_for_non_rectangular_rows():
    visibility = Visibility("window", count=2)
    corr = attend_output_correlation(4, 0.7, np.eye(4), visibility)
    assert corr.shape == (4, 4)
    assert np.isfinite(corr).all()
    assert np.diag(corr) == pytest.approx(np.ones(4))


def test_visible_weight_moments_include_sink_mass():
    energy, mean, pair = visible_weight_moments(2, 0.0, 0.0)
    assert energy == pytest.approx(2 / 9)
    assert mean == pytest.approx(1 / 3)
    assert pair == pytest.approx(1 / 9)
