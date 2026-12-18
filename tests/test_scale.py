import re
from types import SimpleNamespace

import pytest

from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.primitives.scale import Scale


# Regression guard for the explicit rejection; not a feature test.
def test_fixed_table_statistics_reject_on_the_statistics_paths():
    op = SimpleNamespace(attrs={"table_value": [1.0, 2.0]}, output=SimpleNamespace(name="table scale"))
    primitive = Scale()
    message = "scale table scale: fixed table statistics are not implemented"

    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.predict(op, [(1.0, 0.0)], None)
    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.first_step(op, None, None, None)
    with pytest.raises(LimitRefusal, match="joint law with the fixed table"):
        primitive.limit_fluctuation(op, None, None, None, None)


def test_exact_series_uses_the_executed_gain_and_refuses_a_table():
    """A fixed power alone says nothing about whether the executed pullback is uniform."""
    import torch

    from tensor_engine import Graph
    from tensor_engine.defn import memo
    from tensor_engine.exponents import ONE
    from tensor_engine.jets import Jet
    from tensor_engine.primitives import of

    g = Graph()
    op = g.scale(g.input("x", g.dim("d", base_size=2), encoding="dense"), ONE, base_factor=0.1).producer
    ctx = SimpleNamespace(factor=lambda o: o.attrs["base_factor"])
    x = torch.ones(2, dtype=torch.float64, requires_grad=True)
    p = of(op)
    with memo.scope():
        series = p.jet(op, [Jet.source()])
        y = p.run(op, [x], None, ctx)
        grad, = torch.autograd.grad(y.sum(), x)
        assert series.value[1] == y[0].item() and series.pullback[0] == grad[0].item()
        op.attrs["table_value"] = [1.0, -1.0]
        grad, = torch.autograd.grad(p.run(op, [x], None, ctx).sum(), x)
        assert grad[0] != grad[1] and p.jet(op, [Jet.source()]) is None


def test_a_zero_coefficient_has_an_exact_zero_series_at_any_power():
    from tensor_engine import Graph, Mono
    from tensor_engine.jets import Jet
    from tensor_engine.primitives import of

    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    for power in (None, Mono.of(width=1)):
        op = g.scale(x, power, base_factor=0.0).producer
        assert of(op).jet(op, [Jet.source()]) == Jet.constant(0)
