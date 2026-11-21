import math

import pytest

from tensor_engine import Mono
from tensor_engine.assumptions import DEPTH_COHERENCE
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.primitives import of
from tensor_engine.primitives.base import _DepthReading
from tensor_engine.rules import Channel
from tests.prenorm_scaffolding import adam_rules, loglog_slope


def test_adam_rules_uses_the_shipped_depth_coherence_policy():
    """At alpha = 1, an untied branch propagates with a CLT sum and its own changes add coherently."""
    rules, derivation = adam_rules("1")
    assert rules
    assert derivation.issues == []
    assert DEPTH_COHERENCE in derivation.stated
    depth = Mono.of(depth=1)
    factor = derivation.factors["res"]
    assert factor == -depth
    residual = derivation.graph.tensors["res"].producer
    reading = _DepthReading(residual, derivation)
    scales = [derivation.forward[t.name] for t in residual.inputs]
    for channel, gain in ((Channel.PROP, depth / 2), (Channel.SHARED, depth)):
        reading.channel = channel
        terms = of(residual).delta(residual, scales, [None, ONE], None, reading)
        assert mono_max(terms) == factor + gain, channel


def test_loglog_slope_known_power():
    assert loglog_slope([1, 2, 4], [3, 12, 48]) == pytest.approx(2.0)


@pytest.mark.parametrize("xs, ys", [([1, 2], [1, 0]), ([1, 2], [1, math.inf]), ([1, math.nan], [1, 2])])
def test_loglog_slope_rejects_nonpositive_or_nonfinite_values(xs, ys):
    with pytest.raises(ValueError, match=r"finite positive values.*ys=.*xs="):
        loglog_slope(xs, ys)
