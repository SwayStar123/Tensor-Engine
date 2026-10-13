import math

import pytest

from tests.prenorm_scaffolding import adam_rules, loglog_slope


def test_adam_rules_uses_the_shipped_depth_coherence_policy():
    rules, derivation = adam_rules("1")
    assert rules
    assert derivation.issues == []


def test_loglog_slope_known_power():
    assert loglog_slope([1, 2, 4], [3, 12, 48]) == pytest.approx(2.0)


@pytest.mark.parametrize("xs, ys", [([1, 2], [1, 0]), ([1, 2], [1, math.inf]), ([1, math.nan], [1, 2])])
def test_loglog_slope_rejects_nonpositive_or_nonfinite_values(xs, ys):
    with pytest.raises(ValueError, match=r"finite positive values.*ys=.*xs="):
        loglog_slope(xs, ys)
