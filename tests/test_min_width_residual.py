"""The reported minimum width (`tensor_engine.min_width`) of the residual MLP against the shipped `GraphModel`'s executed
init, at the loose setting (F = 2, delta = 0.25). Widths in the thousands cost a 9-36 M entry matrix per block and seed."""
import numpy as np
import pytest

from tensor_engine import min_width

from .min_width_checks import (executed_in_child, executed_residual_rms, not_rejected, reported_width_holds,
                               residual_model, rms_failures)


def test_the_child_process_draws_the_in_process_values_bit_for_bit():
    widths = (8, 24)
    child = executed_in_child("W2", 3, "tanh", widths, 4)
    for width in widths:
        assert np.array_equal(child[width], [executed_residual_rms("W2", 3, "tanh", width, seed) for seed in range(4)])


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
@pytest.mark.parametrize("name, factor, delta", [("W1", 2.0, 0.25), ("W2", 2.0, 0.25)])
def test_reported_width_holds_on_the_executed_residual_mlp(act, name, factor, delta):
    reported_width_holds(act, name, factor, delta)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_residual_detector_can_fire(act):
    """The binomial detector rejects a width where the failure probability is above delta: block 2 of the residual MLP
    at width 2 (reported: more than a hundred), and the certified width is not a claim about that smaller one."""
    cert = min_width.min_widths(residual_model(3, act), 2.0, 0.25)["W2"]["init"]
    rms = np.array([executed_residual_rms("W2", 3, act, 2, seed) for seed in range(200)])
    fails = rms_failures(rms, cert.scale, 2.0)
    assert cert.width > 100 and not not_rejected(fails, 200, 0.25), (act, fails)
