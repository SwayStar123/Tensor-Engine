"""Executed axes of statistics, weighted sums and streams."""
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph, Mono
from tensor_engine.defn.run import interpret
from tensor_engine.graph import Count, DENSE, Reduction
from tensor_engine.primitives import of
from tests.test_divisor_zeros import _step


def _context(dtype):
    return SimpleNamespace(dtype=dtype, factor=lambda op: 1., size=lambda d: d.base_size, ratios={}, buffer=None)


def test_unknown_layout_loses_constants_but_a_failing_value_is_not_unknown():
    from tensor_engine.defn import term
    from tensor_engine.defn.constants import constants
    step = _step(None, [], ())
    assert constants(term.Defn(term.Const((term.B,), 1)), None, step) is None
    assert constants(term.Defn(term.Slot(())), None, step) is None
    for error in (ValueError, NotImplementedError):
        def broken(ctx):
            raise error("broken constant")

        with pytest.raises(error, match="broken constant"):
            constants(term.Defn(term.Const((), broken)), None, step)


def _compare(op, xs, weight=None):
    ctx = _context(xs[0].dtype)
    primitive = of(op)
    actual = primitive.run(op, xs, weight, ctx)
    y = interpret(primitive.defn(op), op, xs, weight, ctx)
    torch.testing.assert_close(y, actual, rtol=0, atol=1e-12, equal_nan=True)
    return actual


@pytest.mark.parametrize("other", [(3., 4.), (0., 0.)])
def test_one_position_row_cannot_certify_another(other):
    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", g.counts.seq, g.counts.seq, d)
    over = Reduction.of(g, (Count(Mono(), 2),), "row", ((2,), 4))
    op = g.norm(x, "row", gain=False, over=over, eps=0.).producer
    data = torch.tensor([0., 0., *other], dtype=torch.float64).reshape(1, 2, 2, 1)
    actual = _compare(op, [data])
    step = _step(op, [data], data.shape)
    assert torch.isnan(actual[:, 0]).all()
    # With every input recorded the constants interpreter knows each nonsingular row, not just its zero pattern.
    torch.testing.assert_close(of(op).constants(op, step).value, actual, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("axis", [None, 2, 3])
def test_normalization_and_gain_bind_independent_occurrences(axis):
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    over = (d,) if axis is None else Reduction.of(g, (d,), "stat", ((axis,), 4))
    op = g.norm(x, "norm", over=over, gain_dims=(d,), eps=0.).producer
    data = torch.tensor([[[[1., 2.], [3., 4.]]]], dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([1., 2.], dtype=data.dtype)
    actual = _compare(op, [data], weight)
    grad, = torch.autograd.grad(actual[0, 0, 0, 0], data)
    slot = (axis or 3) - 2
    assert (grad != 0).any(2 + slot).flatten().tolist() == [True, False]
    square, = of(op).forward_sums(op)
    assert square.axes == (("in", 0, slot),)
    assert any(("in", 0, 1) in group and ("param", "out_dims", 0) in group for group in of(op).axis_links(op))


def test_equal_head_and_channel_sizes_do_not_collapse_attention_route_or_scan():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    probs = g.softmax(g.contract(x, x, d, "scores"), "p", mask="none")
    op = g.attend(probs, x, "attend").producer
    values = torch.arange(1., 9., dtype=torch.float64).reshape(1, 2, 2, 2)
    _compare(op, [torch.full_like(values, .5), values])
    for group in of(op).axis_links(op):
        assert not {("out", 0), ("out", 1)} <= set(group)

    q, k, v = (g.input(name, (d, d, d), encoding=DENSE) for name in "qkv")
    data = values.unsqueeze(1)
    scores = g.input("s", d, encoding=DENSE)
    op = g.route(scores, v, d, d, "route", normalize=False).producer
    _compare(op, [torch.ones(1, 1, 2, dtype=data.dtype), data])
    op = g.delta_rule(q, k, v, None, None, "scan", erase=False).producer
    seq = torch.cat((data, -data), dim=1)
    _compare(op, [seq, seq, seq])


def test_shared_weight_counts_the_executed_contraction_not_the_storage():
    """Both uses share one draw, but the sliced use sums only the exposed columns."""
    from tensor_engine.defn import laws
    from tensor_engine.frontend import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.rules_data import base_gains

    class Shared(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(width, width))

        def forward(self, x, y):
            return (torch.nn.functional.linear(x, self.weight)
                    + torch.nn.functional.linear(y, self.weight[:, :self.weight.shape[1] // 2]))

    def inputs(m):
        return tuple(torch.randn(2, n, requires_grad=True) for n in (m.weight.shape[1], m.weight.shape[1] // 2))

    g = trace(Shared, inputs, (16, 32), {"x": "BF", "y": "BF"}, objective=CROSS_ENTROPY).graph
    gains = base_gains(g, {d.name: d.base_size for d in g.dims.values()})
    for op, x in zip((o for o in g.ops if o.param), inputs(Shared(16)), strict=True):
        fan, = laws.matrix(op, of(op).defn(op).out).fan
        count, = (c for c in of(op).base_counts(op, g) if c.input == "fan_in")
        assert fan.base_size == count.base == x.shape[1]
        assert gains[op.output.name] == pytest.approx(x.shape[1] ** -0.5)


def test_a_linear_step_reads_a_fixed_zero_from_its_literals_not_a_rounded_value():
    """A zero literal makes a fixed zero, alone or as a factor; a product that underflows to 0.0 is refused, alone or
    as a factor (it is not zero)."""
    from tensor_engine.defn.linear_step import _combination
    from tensor_engine.defn.term import Co, Const, Input
    x, zero, tiny = Input((), 0), Const((), 0.0), Co((), "mul", (Const((), 1e-200), Const((), 1e-200)))
    assert _combination(zero, None, None) == {} and _combination(Co((), "mul", (x, zero)), None, None) == {}
    assert _combination(tiny, None, None) is None and _combination(Co((), "mul", (x, tiny)), None, None) is None
