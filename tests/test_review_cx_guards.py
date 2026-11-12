"""Adversarial VJP support, cotangent-span and depth-position regressions for PR 182."""
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.calculus import Chain, Orthogonal
from tensor_engine.exponents import ONE
from tensor_engine.param_geometry import param_geometry
from tensor_engine.positions import FULL, bind, count, gradient_reach
from tensor_engine.primitives import of


@pytest.mark.parametrize("tokens", [4, 16])
def test_an_activation_after_a_position_offset_cannot_certify_full_gradient_support(tokens):
    import torch

    length = Mono.of(length=1)
    graph = Graph(seq=length, uses=length)
    features = graph.dim("features", width=1, base_size=8)
    classes = graph.dim("classes", base_size=3)
    hidden = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=tokens)
    sigmoid = graph.act(hidden, "sigmoid", "sigmoid")
    offset = graph.offset(sigmoid, "offset", table="offsets")
    offset.producer.attrs["table_value"] = [[[1.0]] + [[-2.0]] * (tokens - 1)]
    gated = graph.act(offset, "relu", "gated")
    graph.loss(graph.linear(gated, classes, "readout", base_uses=tokens))
    assert of(offset.producer).position_map(offset.producer).rows == 2
    for read in (bind, param_geometry, lambda g: derive_for(g, ADAM),
                 lambda g: derive_for(g, Chain(Orthogonal(rank="auto")))):
        with pytest.raises(ValueError, match="gated: activation gradient support not derived"):
            read(graph)

    # Execute the shipped primitives without asking a refused graph for coefficients.
    inputs = torch.arange(1, 1 + tokens * 8, dtype=torch.float64).reshape(1, tokens, 8) / (tokens * 8)
    weight = torch.eye(8, dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(factor=lambda op: 1.0)
    values = of(hidden.producer).run(hidden.producer, [inputs], weight, ctx)
    values.retain_grad()
    values_sigmoid = of(sigmoid.producer).run(sigmoid.producer, [values], None, ctx)
    shifted = of(offset.producer).run(offset.producer, [values_sigmoid], None, ctx)
    active = of(gated.producer).run(gated.producer, [shifted], None, ctx)
    readout = torch.arange(24, dtype=torch.float64).reshape(3, 8) / 24
    logits = of(graph.loss_inputs[0].producer).run(graph.loss_inputs[0].producer, [active], readout, ctx)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.zeros(tokens, dtype=torch.long)).backward()
    assert torch.count_nonzero(values.grad[:, 0]) == 8
    assert torch.equal(values.grad[:, 1:], torch.zeros_like(values.grad[:, 1:]))
    torch.testing.assert_close(weight.grad, torch.outer(values.grad[0, 0], inputs[0, 0]))


@pytest.mark.parametrize("fn", ["relu", "relu6", "hardsigmoid", "gelu", "sin", "sigmoid"])
def test_activation_support_refuses_without_a_nonzero_vjp_declaration(fn):
    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    op = graph.act(x, fn, "activation").producer
    with pytest.raises(ValueError, match="activation gradient support not derived"):
        of(op).gradient_share(op, 0, FULL, [ONE], ONE)


@pytest.mark.parametrize("fn", ["identity", "leaky_relu"])
def test_declared_nonzero_activation_vjps_preserve_support_but_only_identity_keeps_span(fn):
    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    op = graph.act(x, fn, "activation").producer
    passed = of(op).gradient_share(op, 0, FULL, [ONE], ONE)
    assert passed.share == ONE and passed.base_full
    assert passed.rank_uses is (fn == "identity")


@pytest.mark.parametrize("slope", [0.0, 0.01, 1.0])
def test_a_leaky_activation_endpoint_cannot_inherit_an_invalid_vjp_declaration(slope):
    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    op = graph.act(x, "leaky_relu", "activation", negative_slope=slope).producer
    if slope == 0.0:
        with pytest.raises(ValueError, match="activation gradient support not derived"):
            of(op).gradient_share(op, 0, FULL, [ONE], ONE)
    else:
        passed = of(op).gradient_share(op, 0, FULL, [ONE], ONE)
        assert passed.base_full and passed.rank_uses is (slope == 1.0)


@pytest.mark.parametrize("operation", ["sum", "mean"])
def test_a_feature_bottleneck_keeps_support_but_cannot_certify_automatic_rank(operation):
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    length = Mono.of(width=Fraction(1, 2))
    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=64)
    hidden_dim = graph.dim("hidden", width=1, base_size=64)
    singleton = graph.dim("singleton", base_size=1)
    classes = graph.dim("classes", base_size=8)
    hidden = graph.linear(graph.input("x", incoming, encoding="dense"), hidden_dim, "W", base_uses=16)
    reduced = graph.feature_reduce(hidden, hidden_dim, singleton, "reduced", operation=operation,
                                   axes=(-1,), keepdim=True)
    graph.loss(graph.linear(reduced, classes, "readout", base_uses=16))
    passed = of(reduced.producer).gradient_share(reduced.producer, 0, FULL, [length], length)
    assert passed.share == ONE and passed.base_full and not passed.rank_uses
    assert param_geometry(graph)["W"].rank_uses is False
    bind(graph)
    geometry = param_geometry(graph)["W"]
    assert geometry.uses == length and geometry.base_uses == 16 and not geometry.rank_uses
    with pytest.raises(ValueError, match="rank 'auto': reached positions do not establish independent cotangent"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"incoming": 64, "hidden": 64, "singleton": 1, "classes": 8}, {}, {})).double()
    generator = torch.Generator().manual_seed(182)
    momentum = torch.zeros(64, 64, dtype=torch.float64)
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        inputs = torch.randn(1, 16, 64, dtype=torch.float64, generator=generator)
        logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
        targets = torch.arange(16)[None] % 8
        _mean_loss(graph, logits, targets, 1).backward()
        cotangent = rec["W"][0].grad
        torch.testing.assert_close(cotangent, cotangent[..., :1].expand_as(cotangent))
        gradient = model.params["W__0"].grad
        torch.testing.assert_close(gradient, gradient[:1].expand_as(gradient))
        assert torch.linalg.matrix_rank(gradient).item() == 1
        momentum = 0.9 * momentum + gradient
        assert torch.linalg.matrix_rank(momentum).item() == 1


def test_position_locality_alone_certifies_neither_support_nor_cotangent_span():
    from tensor_engine.primitives.base import POSITION_WISE, Primitive

    class LocalOnly(Primitive):
        def position_map(self, op):
            return POSITION_WISE

    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    op = graph.act(x, "identity", "local").producer
    with pytest.raises(ValueError, match="has no derived share"):
        LocalOnly().gradient_share(op, 0, FULL, [ONE], ONE)


def test_rank_permission_survives_only_declared_span_preserving_vjps():
    graph = Graph()
    features = graph.dim("features", width=1, base_size=64)
    hidden = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=16)
    shifted = graph.offset(hidden, "offset", value=1.0)
    graph.loss(graph.act(shifted, "identity", "identity"))
    assert gradient_reach(graph, {})[hidden][ONE].rank_uses
    # An invertible entrywise table can still map different positions' cotangents into the same direction.
    graph.loss_inputs.clear()
    scaled = graph.scale(shifted, ONE, "scaled")
    scaled.producer.attrs["table_value"] = [[[1.0] * 64, [2.0] + [1.0] * 63]]
    graph.loss(scaled)
    assert not gradient_reach(graph, {})[hidden][ONE].rank_uses


@pytest.mark.parametrize("push", [False, True])
@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
@pytest.mark.parametrize("record_sources", [False, True])
def test_depth_sources_keep_token_correspondence_without_a_fake_physical_layout(push, length, record_sources):
    graph = Graph(seq=length, uses=length)
    features = graph.dim("features", width=1, base_size=8)
    x = graph.input("x", features, encoding="dense")
    stack = graph.depth_stack(x, "stack")
    if record_sources:
        stack.layout = ("batch", length, Mono.of(depth=1), features)
    partial = graph.linear(x, features, "W", base_uses=16)
    source = graph.depth_push(stack, partial, "push") if push else stack
    if record_sources:
        source.layout = ("batch", length, Mono.of(depth=1), features)
    read = graph.depth_read(source, "read", partial=partial)
    graph.loss(graph.linear(read, graph.dim("classes", base_size=3), "readout", base_uses=16))
    if not record_sources:
        assert stack.physical_layout is None and source.physical_layout is None
    assert count(graph, source) == count(graph, read) == length
    from tensor_engine.positions import position_layout
    assert position_layout(source) == position_layout(x) == ("batch", length)
    assert read.physical_layout == ("batch", length, features)
    bind(graph)
    assert partial.producer.attrs["loss_ratio"] == ONE
    from tensor_engine.primitives.depth_read import GRADIENT_POSITION_NONCANCELLATION
    assert GRADIENT_POSITION_NONCANCELLATION in derive_for(graph, ADAM).stated


@pytest.mark.parametrize("join", ["push", "read"])
def test_depth_source_joins_still_refuse_unproved_token_correspondence(join):
    graph = Graph()
    features = graph.dim("features", base_size=8)
    x = graph.input("x", features, encoding="dense")
    x.layout = ("batch", 2, features)
    stack = graph.depth_stack(x, "stack")
    other = graph.input("other", features, encoding="dense")
    other.layout = ("batch", 6, features)
    tensor = (graph.depth_push(stack, other, "joined") if join == "push"
              else graph.depth_read(stack, "joined", partial=other))
    with pytest.raises(ValueError, match="position correspondence not derived"):
        count(graph, tensor)


def test_weighted_sum_noncancellation_has_an_audited_formalization_disposition():
    from tensor_engine.primitives.mix import GRADIENT_POSITION_NONCANCELLATION
    from tools.formalization_map import ASSUMPTION_DISPOSITIONS

    disposition = ASSUMPTION_DISPOSITIONS[GRADIENT_POSITION_NONCANCELLATION.name]
    assert "conditional modelling assumption, not proved" in disposition
    assert "no automatic-rank permission" in disposition
