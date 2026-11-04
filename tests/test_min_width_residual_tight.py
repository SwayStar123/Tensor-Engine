"""The tight setting (F = 1.5, delta = 0.1) of `test_min_width_residual`: its own file keeps each under 180 s."""
import pytest

from .min_width_checks import reported_width_holds


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_reported_width_holds_on_the_executed_residual_mlp_at_the_tight_setting(act):
    reported_width_holds(act, "W2", 1.5, 0.1)
