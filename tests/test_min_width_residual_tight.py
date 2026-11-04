"""The tightest residual-MLP setting of `test_min_width_residual` (F = 1.5, delta = 0.1): widths in the thousands, a file of
its own."""
import pytest

from .test_min_width_residual import check_reported_width, reuse_freed_matrices  # noqa: F401 (the autouse fixture)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_reported_width_holds_on_the_executed_residual_mlp_at_the_tight_setting(act):
    check_reported_width(act, "W2", 1.5, 0.1)
