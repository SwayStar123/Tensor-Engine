from types import SimpleNamespace

import pytest

from tensor_engine import Graph, Mono
from tensor_engine.along import Along
from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.primitives import of
from tensor_engine.primitives.scale import Scale
from tensor_engine.step_constants import Stat

SC = SimpleNamespace(ctx=SimpleNamespace(factor=lambda _: -2.0))


def _scale(**attrs):
    g = Graph()
    op = g.scale(g.input("x", g.dim("d"), encoding="dense"), factor=Mono(), name="table scale").producer
    op.attrs.update(attrs)
    return op


# Regression guard for the explicit rejection; not a feature test.
def test_per_entry_table_statistics_reject_on_the_first_step_and_limit_paths():
    op = _scale(table_value=[1.0, 2.0])

    with pytest.raises(DerivationError, match="no derived rule applies"):
        Scale().first_step(op, [Stat(1.0)], None, SC)
    with pytest.raises(LimitRefusal, match="joint law with the fixed table"):
        Scale().limit_fluctuation(op, None, None, None, None)


def test_a_scalar_table_scales_the_first_step_like_the_factor():
    """The output is |factor| / |table| times the input and the gradient passes back by the same."""
    rule = Scale().first_step(_scale(table_value=4.0, table_divide=True), [Stat(1.5, abs_mean=1.0)], None, SC)

    assert rule.abs_mean == pytest.approx(0.5)
    assert rule.backward(Stat(3.0))[0].rms == pytest.approx(1.5)


@pytest.mark.parametrize("attrs", [{"table_value": 0.0, "table_divide": True}, {"table_value": float("inf")},
                                   {"table_value": float("nan")}])
def test_a_zero_divisor_or_non_finite_multiplier_refuses(attrs):
    with pytest.raises(DerivationError, match="no derived rule applies"):
        Scale().first_step(_scale(**attrs), [Stat(1.0)], None, SC)


def test_a_zero_multiplier_is_a_fixed_zero_not_its_input():
    rule = Scale().first_step(_scale(table_value=0.0), [Stat(1.5, abs_mean=1.0, kurt=7.0)], None, SC)

    assert (rule.abs_mean, rule.kurt, rule.inherit, rule.structured) == (0.0, 0.0, False, False)


def test_stop_gradient_and_stream_map_read_their_output_from_the_input_it_equals():
    """stop_gradient's output is its input (uses, classes, along carried, nothing flows back); stream_map's is its input 1."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    stopped = g.stop_gradient(x, "stopped")
    along = Along(mean=0.3)
    stat = Stat(1.0, along=along, uses="uses", score_classes="classes")
    rule = of(stopped.producer).first_step(stopped.producer, [stat], None, SC)
    assert (rule.inherit, rule.structured, rule.along, rule.backward(stat)[0].rms) == (True, True, along, 0.0)

    stream = g.stream(x, "s", depth=Mono.of(depth=1))
    mapped = g.stream_map(stream, g.norm(stream, "n", kind="layer", gain=False), "m")
    other = Stat(1.0, along=along, uses="mapped uses", score_classes="mapped classes")
    rule = of(mapped.producer).first_step(mapped.producer, [stat, other], None, SC)
    assert (rule.inherit, rule.uses, rule.classes) == (False, "mapped uses", "mapped classes")
