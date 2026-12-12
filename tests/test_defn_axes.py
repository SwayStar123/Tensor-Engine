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
    x.layout = ("batch", g.seq, g.seq, d)
    over = Reduction.of(g, (Count(Mono(), 2),), "row", ((2,), 4))
    op = g.norm(x, "row", gain=False, over=over, eps=0.).producer
    data = torch.tensor([0., 0., *other], dtype=torch.float64).reshape(1, 2, 2, 1)
    actual = _compare(op, [data])
    step = _step(op, [data], data.shape)
    assert torch.isnan(actual[:, 0]).all()
    assert torch.equal(of(op).divisor_nonzero(op, [False], step), actual.isfinite())
    assert of(op).constants(op, step).isnan().all()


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


def test_stream_zero_certificates_require_an_executable_divisor(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=2), encoding=DENSE)
    s = g.stream(x, "s", Mono.of(depth=1))
    r = g.residual(s, x, "n", normalized="w")
    read = g.depth_read(g.depth_stack(x, "stack"), "read")
    zero = torch.zeros(1, 1, 2, dtype=torch.float16)
    for op, xs in ((r.producer, [zero, zero]), (read.producer, [zero.unsqueeze(2)])):
        primitive = of(op)
        weight = torch.ones(2, dtype=zero.dtype)
        assert _compare(op, xs, weight).isnan().all()
        assert _compare(op, [x.double() for x in xs], weight.double()).eq(0).all()
        z = [True] * len(xs)
        step = _step(op, xs, zero.shape, zero.dtype)
        safe = primitive.divisor_nonzero(op, z, step)
        assert not torch.as_tensor(safe).any()
        with monkeypatch.context() as patch:
            patch.setattr(primitive, "divisor_nonzero", lambda op, z: False)
            assert not primitive.forward_zero(op, z, False)
            assert primitive.backward_zero(op, z, False) == ([False] * len(z), False)
            assert primitive.changes(op, [False] * len(z), z, z, False, False)
        constants = primitive.constants(op, step)
        assert constants is None or constants.isnan().all()


def test_a_scan_and_a_depth_mixture_keep_secondary_position_axes():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, d, d)
    data = torch.arange(24, dtype=torch.float64).reshape(1, 2, 3, 2, 2) / 10
    scan = g.delta_rule(x, x, x, None, None, "scan", erase=False)
    _compare(scan.producer, [data, data, data])
    stack = g.depth_stack(x, "stack")
    entry = _compare(stack.producer, [data])
    push = g.depth_push(stack, x, "push")
    combined = _compare(push.producer, [entry, data.flip(2)])
    read = g.depth_read(push, "read")
    _compare(read.producer, [combined], data[0, 0, 0])


def test_pairwise_contractions_keep_the_axes_after_the_keys():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", (d, d), encoding=DENSE)
    x.layout = ("batch", g.seq, g.seq, d, d)
    data = torch.arange(24, dtype=torch.float64).reshape(1, 2, 3, 2, 2) / 10
    scores = g.contract(x, x, d, "scores")
    logits = _compare(scores.producer, [data, data])
    sink = g.sink_softmax(scores, "sink", queries=Mono())
    probs = _compare(sink.producer, [logits], torch.tensor([.1, .2], dtype=data.dtype))
    result = g.attend(sink, x, "result", queries=Mono())
    _compare(result.producer, [probs, data])


@pytest.mark.parametrize("positions", [2, 3])
@pytest.mark.parametrize("kind", ["gain", "bias", "lerp"])
def test_a_trailing_broadcast_cannot_silently_read_positions(kind, positions):
    """Equal sizes would run on the wrong axis, unequal ones would fail only at execution."""
    from tensor_engine.defn import diff, term
    from tensor_engine.errors import DerivationError

    g = Graph()
    d = g.dim("d", base_size=2, width=1)
    x, y = (g.input(name, d, encoding=DENSE) for name in ("x", "y"))
    x.layout = y.layout = ("batch", d, positions)
    data = torch.arange(1., 1 + 2 * positions, dtype=torch.float64).reshape(1, 2, positions)
    weight = torch.tensor([10., 20.], dtype=data.dtype, requires_grad=True)
    ops = {"gain": lambda **kw: g.gain(x, "out", (d,), **kw),
           "bias": lambda **kw: g.bias(x, "out", (d,), **kw),
           "lerp": lambda: g.lerp(x, y, "out", "w", (d,))}
    with pytest.raises(DerivationError, match="parameter broadcast"):
        ops[kind]()
    assert not g.params and not g.ops

    if kind == "lerp":
        x.layout = y.layout = ("batch", positions, d)
        op = ops[kind]().producer
        a = data.transpose(1, 2)
        xs = [a, a.square()]
        expected = a + weight * (xs[1] - a)
    else:
        op = ops[kind](channel_axis=1).producer
        xs = [data]
        channel = weight[:, None]
        expected = data * channel if kind == "gain" else data + channel
    actual = _compare(op, xs, weight)
    torch.testing.assert_close(actual, expected)
    seed = torch.zeros_like(actual)
    seed[0, 0, 1] = 1.
    grad, = torch.autograd.grad(actual, weight, seed)
    adjoint = diff.adjoint(of(op).defn(op))[None]
    torch.testing.assert_close(interpret(term.Defn(adjoint), op, xs, weight, _context(data.dtype), seed=seed), grad)
