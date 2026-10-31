"""The NETSOR view of a graph (`tensor_engine.netsor`): each primitive's `netsor` hook and `program`."""
import math
from fractions import Fraction
from types import SimpleNamespace

from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.init_law import InitLaw
from tensor_engine.model_zoo.models import mlp
from tensor_engine.netsor import Identity, MatMul, Nonlin, Outside, instructions, program
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Primitive
from tensor_engine.torch_model import GraphModel, Shape


def model_of(graph, **base):
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4, **base}, {"width": 1.0}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape).double()


def op_of(graph, name):
    return next(op for op in graph.ops if op.output.name == name)


def test_linear_is_a_matrix_with_the_effective_std_and_fan_in():
    graph = mlp(depth=2)
    model = model_of(graph)
    op = op_of(graph, "W_h1")
    instruction = of(op).netsor(op, model.ctx)
    assert instruction == MatMul("W_h1", model.weight_std(op) * model.ctx.factor(op), 64, op.param.in_dims,
                                 op.param.out_dims)
    assert math.isclose(instruction.std * math.sqrt(instruction.fan_in), 1.0)         # the muP hidden sigma
    first = of(op_of(graph, "W_in")).netsor(op_of(graph, "W_in"), model.ctx)
    assert first.fan_in == 8 and first.fan_in_dims == op_of(graph, "W_in").param.in_dims


def linear_graph(**builder):
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    tokens = g.input("tokens", v)
    h = g.linear(tokens, d, "embed")
    return g, d, v, tokens, h


def test_linear_outside_reasons():
    ctx = SimpleNamespace(init_law=InitLaw.GAUSSIAN)
    g, d, v, tokens, h = linear_graph()
    g.linear(h, v, "head", shared="embed")                                         # tied, transposed
    assert "a transposed use" in of(op_of(g, "head")).netsor(op_of(g, "head"), ctx).reason

    g = Graph()
    d, v, k = g.dim("d", width=1), g.dim("v"), g.dim("k")
    g.conv(g.input("x", (v,), encoding="dense"), d, k, "conv")
    assert "a convolution" in of(op_of(g, "conv")).netsor(op_of(g, "conv"), ctx).reason

    g = Graph()
    d = g.dim("d", width=1)
    g.linear(g.linear(g.input("x", d, encoding="dense"), d, "a"), d, "free", scale=None)
    assert "derives" in of(op_of(g, "free")).netsor(op_of(g, "free"), ctx).reason

    g, d, v, tokens, h = linear_graph()
    orthogonal = SimpleNamespace(init_law=InitLaw.ORTHOGONAL)
    assert "orthogonal law" in of(op_of(g, "embed")).netsor(op_of(g, "embed"), orthogonal).reason


def test_act_is_phi_with_the_claims_constant_or_outside():
    graph = mlp(depth=1, act="silu")
    model = model_of(graph)
    op = op_of(graph, "h0")
    assert of(op).netsor(op, model.ctx) == Nonlin("silu", Fraction(3, 2), 0.0)
    sigmoid = mlp(depth=1, act="sigmoid")
    assert of(op_of(sigmoid, "h0")).netsor(op_of(sigmoid, "h0"), model.ctx).phi0 == 0.5
    for fn in ("sin", "softplus"):
        g = Graph()
        d = g.dim("d", width=1)
        g.act(g.input("x", d, encoding="dense"), fn, name="a")
        reason = of(op_of(g, "a")).netsor(op_of(g, "a"), model.ctx).reason
        assert f"states no Lipschitz constant for '{fn}'" in reason


def test_bias_is_the_identity_when_zero_initialised():
    graph = mlp(depth=1)
    model = model_of(graph)
    assert of(op_of(graph, "b_in")).netsor(op_of(graph, "b_in"), model.ctx) == Identity()
    random = mlp(depth=1, zero_bias=False)
    reason = of(op_of(random, "b_in")).netsor(op_of(random, "b_in"), model.ctx).reason
    assert "'b_in'" in reason and "randomly initialised" in reason


def test_default_is_outside_for_every_other_primitive():
    g = Graph()
    d = g.dim("d", width=1)
    g.norm(g.input("x", d, encoding="dense"), "ln")
    op = op_of(g, "ln")
    assert of(op).netsor(op, None) == Outside("norm 'ln': not a NETSOR instruction at init")
    overriding = {kind for kind, p in PRIMITIVES.items() if type(p).netsor is not Primitive.netsor}
    assert overriding == {"linear", "grouped", "act", "bias"}               # grouped inherits Linear's, and is outside
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    g.grouped(g.input("x", d, encoding="dense"), group, d, "G")
    ctx = SimpleNamespace(init_law=InitLaw.GAUSSIAN)
    assert "a grouped weight" in of(op_of(g, "G")).netsor(op_of(g, "G"), ctx).reason


def test_program_is_the_upstream_chain_in_order():
    graph = mlp(depth=2)
    model = model_of(graph)
    steps = program(model, graph.tensors["W_h1"])
    assert [s.op.output.name for s in steps] == ["W_in", "b_in", "h0", "W_h1"]
    assert [type(s.instruction) for s in steps] == [MatMul, Identity, Nonlin, MatMul]
    assert all(s.scale == 1.0 for s in steps)


def test_program_reports_the_nearest_outside_op_and_ties():
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    h = g.norm(g.linear(g.input("tokens", v), d, "embed"), "ln")
    g.loss(g.linear(h, d, "W"))
    model = model_of(g, d=16, v=8)
    outside = program(model, g.tensors["W"])
    assert outside == Outside("norm 'ln': not a NETSOR instruction at init")

    g, d, v, tokens, h = linear_graph()
    g.loss(g.linear(g.act(h, "relu", name="a"), v, "head", shared="embed"))
    tied = program(model_of(g, d=16, v=8), g.tensors["head"])
    assert isinstance(tied, Outside) and "transposed" in tied.reason

    g, d, v, tokens, h = linear_graph()
    h2 = g.linear(g.act(h, "relu", name="a"), d, "W")
    g.loss(g.linear(g.act(h2, "relu", name="b"), d, "W2", shared="W"))
    tied = program(model_of(g, d=16, v=8), g.tensors["W2"])
    assert isinstance(tied, Outside) and "'W'" in tied.reason and "drawn by more than one op" in tied.reason


def test_unit_scaling_op_constants_are_the_steps_scale():
    graph = mlp(depth=1, act="tanh")
    d = derive_for(graph, SGD)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 64, "out": 4}, {"width": 1.0}, {}),
                       unit=True, seq_len=1).double()
    steps = program(model, graph.tensors["W_out"])
    assert [s.scale for s in steps] == [model.op_scale.get((s.op, 0), 1.0) for s in steps]
    assert any(s.scale != 1.0 for s in steps)


def test_program_is_iterative_and_reads_the_table_once():
    """A chain of 1200 ops (past the default recursion limit) with a shared table, and parameters named `outside` have
    no instruction. Frozen weights with no rules: only the instructions are read."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.input("x", d, encoding="dense")
    for i in range(600):
        h = g.act(g.linear(h, d, f"W{i}"), "relu", name=f"a{i}")
    g.loss(h)
    g.freeze(*g.params)
    model = GraphModel(g, None, {}, Shape({"d": 4}, {"width": 1.0}, {})).double()
    table = instructions(model)
    steps = program(model, g.tensors["W599"], table)
    assert [s.op.output.name for s in steps][:3] == ["W0", "a0", "W1"] and len(steps) == 1199
    blocked = instructions(model, {"W5": "frozen by the module"})
    assert blocked[op_of(g, "W5")] == Outside("'W5': frozen by the module")
    assert program(model, g.tensors["W7"], blocked) == Outside("'W5': frozen by the module")
    assert program(model, g.tensors["W3"], blocked)[-1].op.output.name == "W3"
