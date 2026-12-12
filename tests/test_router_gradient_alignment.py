import pytest

from experiments.router_gradient_alignment import (OPTIMIZERS, calibrate_null_contrast, derivation, derived_alignment_gap,
                                                   run, slope)
from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.slow
def test_trained_router_score_sum_against_its_derived_readings():
    """The score-gradient sum's excess over its shuffled null against the engine's two readings of that sum.

    The shuffle realises the independent (init) reading; the derived gap to the aligned (training) reading is the
    excess of a fully aligned sum. Tolerances are the nulls' calibrated endpoint brackets (shifted to the aligned
    prediction for the aligned comparisons). The score and shuffle slopes themselves are not compared: the selected
    members' value differences are pre-asymptotic at these widths (findings 2026-11-04), and the contrast cancels them.
    The batch is the least that puts every build inside the routed rules' selection tails (`tail_batch`), so the engine
    renders every eps group.
    """
    results = run(widths=(8, 12, 16, 24), seeds=(0, 1, 2), backward_steps=8)     # `tail_batch`'s batch
    for optimizer in OPTIMIZERS:
        measured = results[optimizer.name]
        assert COEFFICIENT_GRADIENT_INDEPENDENCE in derivation(optimizer).stated
        gap = float(derived_alignment_gap(optimizer))
        null = calibrate_null_contrast(measured)
        control_null = calibrate_null_contrast(measured, control=True)
        low, high = null.endpoint_confidence[0][0], null.endpoint_confidence[1][1]
        control_low, control_high = control_null.endpoint_confidence[0][0], control_null.endpoint_confidence[1][1]
        excess, control_excess = slope(measured, "excess"), slope(measured, "control_excess")
        assert low < excess < high, "the score sum departs from the independent reading"
        assert excess < gap + low, "the score sum is not resolved from the aligned reading"
        assert gap + control_low < control_excess < gap + control_high, "the aligned control misses the derived gap"
        assert control_excess > control_high, "the aligned control does not fire"
        assert min(m.router_change for m in measured) > 0
