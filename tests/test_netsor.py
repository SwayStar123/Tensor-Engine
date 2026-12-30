"""The NETSOR view of a graph (`tensor_engine.netsor`): each primitive's `netsor` hook and `program`."""
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.graph import Graph
from tensor_engine.init_law import InitLaw
from tensor_engine.model_zoo.models import mlp
from tensor_engine.exponents import Mono
from tensor_engine.netsor import Combine, Identity, MatMul, Nonlin, Outside, instructions, program
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _unrefused


def model_of(graph, **base):
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4, **base}, {"width": 1.0}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape).double()


def op_of(graph, name):
    return next(op for op in graph.ops if op.output.name == name)


@pytest.fixture(scope="module")
def two_layer():
    graph = mlp(depth=2)
    return model_of(graph)


def test_linear_is_a_matrix_with_the_effective_std_and_fan_in(two_layer):
    graph, model = two_layer.graph, two_layer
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
    for fn, expected in (("sin", Nonlin("sin", Fraction(1), 0.0)), ("softplus", None)):
        g = Graph()
        d = g.dim("d", width=1)
        g.act(g.input("x", d, encoding="dense"), fn, name="a")
        read = of(op_of(g, "a")).netsor(op_of(g, "a"), model.ctx)
        if expected is None:
            assert f"states no Lipschitz constant for '{fn}'" in read.reason
        else:
            assert read == expected


def test_act_carries_its_homogeneity_claim():
    """Only an activation that declares a claim for phi(c y) = c phi(y) is homogeneous: relu, not tanh."""
    relu, tanh = (of(op_of(g, "h0")).netsor(op_of(g, "h0"), model_of(g).ctx) for g in (mlp(depth=1, act="relu"),
                                                                                       mlp(depth=1, act="tanh")))
    assert relu.homogeneity == "ACT_RELU_FORWARD" and tanh.homogeneity is None


def _applied(phi: str, arg: str) -> str:
    """The Lean term ``phi`` (a function name or ``fun z => body``) applied to ``arg``, as a statement writes it."""
    if phi.startswith("fun z => "):
        return phi.removeprefix("fun z => ").replace("z", arg)
    return f"{phi} {arg if ' ' not in arg else f'({arg})'}"


def test_every_declared_homogeneity_claim_proves_homogeneity_of_its_activation():
    """The claim an activation names states phi(c z) = c phi(z) of the executed function the Lean rule model reads for
    it (`Rules.actOp`)."""
    import re
    from pathlib import Path
    from tensor_engine import claims
    from tensor_engine.activations import ACTIVATIONS
    source = Path(__file__).parents[1] / "formal/TensorEngine/Proofs/RuleCheck/Link5Basic.lean"
    executed = dict(re.findall(r'^  \| "(\w+)" => some (.+)$', source.read_text(), re.M))
    declared = {fn: a.homogeneity_claim for fn, a in ACTIVATIONS.items() if a.homogeneity_claim}
    assert declared
    for fn, name in declared.items():
        phi = executed[fn]
        homogeneity = f"{_applied(phi, 'c * z')} = c * {_applied(phi, 'z')}"
        assert homogeneity in getattr(claims, name).lean_identity, (fn, name, homogeneity)


def stream_model(graph, depth, width=1.0, *, derivation=None):
    """The executed model whose op coefficients are under test: refused rules (a sum of the stream and its scaled copy
    is refused, `Rule.refused`: copies may cancel) are executed as validation executes them."""
    d = derivation or derive_for(graph, SGD)
    shape = Shape({"in": 8, "d": 16, "v": 8, "out": 4}, {"width": width, "depth": float(depth)}, {"stream": 1})
    return GraphModel(graph, d, _unrefused(parameterize(d, SGD)), shape).double()


def test_sums_and_scalings_are_combinations_with_the_executed_coefficients():
    """add: (1, 1); scale: (factor,), outside when the engine derives the factor; residual: (1, factor), outside when
    normalised or derived; a stream's start is the identity."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("v")), d, "embed"), "stream", Mono.of(depth=1))
    b = g.linear(g.act(h, "relu", name="a"), d, "W")
    out = g.residual(h, b, "res", scale=Mono.of(depth=-1))
    g.loss(g.scale(g.add(out, g.scale(out, Mono.of(width=1), name="up"), "sum"), None, name="free"), CROSS_ENTROPY)
    model = stream_model(g, 3, width=4.0)
    assert of(op_of(g, "stream")).netsor(op_of(g, "stream"), model.ctx) == Identity()
    assert of(op_of(g, "res")).netsor(op_of(g, "res"), model.ctx) == Combine((1.0, 1 / 3))
    assert of(op_of(g, "up")).netsor(op_of(g, "up"), model.ctx) == Combine((4.0,))
    assert of(op_of(g, "sum")).netsor(op_of(g, "sum"), model.ctx) == Combine((1.0, 1.0))
    assert "factor the engine derives" in of(op_of(g, "free")).netsor(op_of(g, "free"), model.ctx).reason
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("v")), d, "embed"), "stream", Mono.of(depth=1))
    g.loss(g.residual(h, g.linear(h, d, "W"), "derived"), CROSS_ENTROPY)
    assert "factor the engine derives" in of(op_of(g, "derived")).netsor(op_of(g, "derived"),
                                                                       stream_model(g, 2).ctx).reason
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("v")), d, "embed"), "stream", Mono.of(depth=1))
    g.loss(g.residual(h, g.linear(h, d, "W"), "nres", normalized="step"), CROSS_ENTROPY)
    assert "normalised" in of(op_of(g, "nres")).netsor(op_of(g, "nres"), stream_model(g, 2).ctx).reason


def stream_graph(tie=False):
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("v")), d, "embed"), "stream", Mono.of(depth=1))
    out = g.residual(h, g.linear(g.act(h, "tanh", name="a"), d, "W"), "res", scale=Mono.of(depth=-1 if tie else -0.5))
    g.loss(g.linear(out, d, "head"), CROSS_ENTROPY)
    if tie:
        g.tie_depth("W")
    return g


def test_program_unrolls_a_repeated_block_layer_by_layer():
    """A block's layer l reads the stream of layer l - 1 (layer 0: the stream's start); an op after the block reads the last
    layer's output; the steps say which step feeds each input, so the residual sums are visible."""
    graph = stream_graph()
    model = stream_model(graph, 3)
    steps = program(model, graph.tensors["W"], layer=1)
    assert [(s.op.output.name, s.layer) for s in steps] == [("embed", 0), ("stream", 0), ("a", 0), ("W", 0), ("res", 0),
                                                           ("a", 1), ("W", 1)]
    assert [s.sources for s in steps] == [(None,), (0,), (1,), (2,), (1, 3), (4,), (5,)]
    assert [type(s.instruction) for s in steps] == [MatMul, Identity, Nonlin, MatMul, Combine, Nonlin, MatMul]
    assert steps[4].instruction.coefficients == (1.0, 3 ** -0.5)
    head = program(model, graph.tensors["head"])
    assert [(s.op.output.name, s.layer) for s in head][-3:] == [("W", 2), ("res", 2), ("head", 0)]
    assert len([s for s in head if s.op.output.name == "W"]) == 3
    default = program(model, graph.tensors["W"])
    assert [(s.op.output.name, s.layer) for s in default][-1] == ("W", 2)


def test_a_matrix_tied_across_depth_is_outside():
    graph = stream_graph(tie=True)
    d = derive_for(graph, SGD)
    tied = program(stream_model(graph, 3, derivation=d), graph.tensors["W"])
    assert isinstance(tied, Outside) and "'W'" in tied.reason and "tied weight" in tied.reason
    single = stream_model(graph, 1, derivation=d)
    assert not isinstance(program(single, graph.tensors["W"]), Outside)     # one layer: one draw


def test_a_coordinate_table_is_not_a_scalar_combination():
    import torch

    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    a = g.act(x, "exp").producer
    op = g.scale(a.output, Mono()).producer
    op.attrs["table_value"] = [1., -1.]
    ctx = SimpleNamespace(factor=lambda op: 1.)
    ones = of(a).run(a, [torch.zeros(2)], None, ctx)
    assert of(op).run(op, [ones], None, ctx).tolist() == [1., -1.]
    assert isinstance(of(op).netsor(op, ctx), Outside)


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
    g = Graph()
    group, d = g.dim("group"), g.dim("d", width=1)
    g.grouped(g.input("x", d, encoding="dense"), group, d, "G")
    ctx = SimpleNamespace(init_law=InitLaw.GAUSSIAN)
    assert of(op_of(g, "G")).netsor(op_of(g, "G"), ctx) == Outside("grouped 'G': not a NETSOR instruction at init")


def test_program_is_the_upstream_chain_in_order(two_layer):
    steps = program(two_layer, two_layer.graph.tensors["W_h1"])
    assert [s.op.output.name for s in steps] == ["W_in", "b_in", "h0", "W_h1"]
    assert [type(s.instruction) for s in steps] == [MatMul, Identity, Nonlin, MatMul]
    assert all(s.scale == 1.0 for s in steps)


def test_program_reports_the_nearest_outside_op_and_ties():
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    h = g.norm(g.linear(g.input("tokens", v), d, "embed"), "ln")
    g.loss(g.linear(h, d, "W"), CROSS_ENTROPY)
    model = model_of(g, d=16, v=8)
    outside = program(model, g.tensors["W"])
    assert outside == Outside("norm 'ln': not a NETSOR instruction at init")

    g, d, v, tokens, h = linear_graph()
    g.loss(g.linear(g.act(h, "relu", name="a"), v, "head", shared="embed"))
    tied = program(model_of(g, d=16, v=8), g.tensors["head"])
    assert isinstance(tied, Outside) and "transposed" in tied.reason

    g, d, v, tokens, h = linear_graph()
    h2 = g.linear(g.act(h, "relu", name="a"), d, "W")
    g.loss(g.linear(g.act(h2, "relu", name="b"), d, "W2", shared="W"), CROSS_ENTROPY)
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
    g.loss(h, CROSS_ENTROPY)
    g.freeze(*g.params)
    model = GraphModel(g, None, {}, Shape({"d": 4}, {"width": 1.0}, {})).double()
    table = instructions(model)
    steps = program(model, g.tensors["W599"], table)
    assert [s.op.output.name for s in steps][:3] == ["W0", "a0", "W1"] and len(steps) == 1199
    blocked = instructions(model, {"W5": "frozen by the module"})
    assert blocked[op_of(g, "W5")] == Outside("'W5': frozen by the module")
    assert program(model, g.tensors["W7"], blocked) == Outside("'W5': frozen by the module")
    assert program(model, g.tensors["W3"], blocked)[-1].op.output.name == "W3"
