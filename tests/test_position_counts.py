"""Position maps compose, and parameter gradients use the loss's normalization."""
import copy

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, parameterize


@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_over_several_growing_axes_matches_a_fixed_position_control(keepdim):
    rows, columns = Mono.of(rows=1), Mono.of(columns=1)
    graph = Graph(seq=rows + columns, positions=rows + columns)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", rows, columns, *x.dims)
    h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "a"), "relu", "h")
    pooled = graph.position_reduce(h, "pooled", axes=(1, 2), keepdim=keepdim)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "b"))
    control = graph.along({"rows": 0, "columns": 0, "width": 1}, axis="width")
    actual = derive_for(graph, ADAM)
    from tensor_engine.positions import effective_positions
    for op in control.ops:
        if op.param is not None:
            op.attrs["positions"] = effective_positions(graph.tensors[op.output.name].producer)
    expected = derive_for(control, ADAM)
    assert actual.issues == expected.issues == []
    for name in ("a", "b"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu


def test_losses_with_different_position_counts_refuse_the_ambiguous_average():
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "weight")
    graph.loss(h)
    graph.loss(graph.position_reduce(h, "pooled", keepdim=True))
    with pytest.raises(ValueError, match="loss inputs have counts"):
        derive_for(graph, ADAM)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="exact-zero logits inherit a vanishing scale and trigger a false regime diagnostic")
def test_nested_pool_counts_compose_with_an_equivalent_single_pool():
    graph = Graph()
    features = graph.dim("features")
    x = graph.input("x", features, encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "weight")
    first, second = graph.dim("first", compression=1), graph.dim("second", compression=1)
    pooled = graph.pool(h, graph.zero(h), first, "first_pool", bias=False)
    pooled = graph.pool(pooled, graph.zero(pooled), second, "second_pool", bias=False)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "readout"))
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    y = control.linear(y, control.dim("hidden", width=1), "weight")
    block = control.dim("block", compression=2)
    y = control.pool(y, control.zero(y), block, "pooled", bias=False)
    control.loss(control.linear(y, control.dim("classes"), "readout"))
    assert graph.position_count(pooled) == control.position_count(y)
    actual, expected = derive_for(graph, ADAM), derive_for(control, ADAM)
    assert actual.issues == expected.issues == []
    for name in ("weight", "readout"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu


def test_position_selection_and_feature_expansion_keep_the_remaining_count():
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, 0))
    expanded = graph.expand(selected, (graph.dim("copies", copies=1), *x.dims), "expanded", new=(0,))
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    reduced = control.position_reduce(y, "single", keepdim=False)
    assert graph.position_count(expanded) == control.position_count(reduced)


def test_unrecorded_input_extent_refuses_instead_of_assuming_a_count():
    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", ("input", "x", 1), *x.dims)
    with pytest.raises(ValueError, match="no scaling law for input extent"):
        graph.linear(x, graph.dim("output"), "weight")


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("optimizer", ["sgd", "adam", "muon", "hyperp", "ngpt"])
def test_uniform_position_counts_preserve_the_declared_independence(optimizer, gradient_scale):
    from tensor_engine.model_zoo.models import attention_block
    from tests.derivation_grid import ASSUMPTIONS, OPTIMIZERS

    graph = attention_block()
    control = copy.deepcopy(graph)
    control.seq = Mono()
    for tensor in control.tensors.values():
        if tensor.layout is not None:
            tensor.layout = tuple(Mono() if extent == graph.seq else extent for extent in tensor.layout)
    assumptions = ASSUMPTIONS["init_grads" if gradient_scale == "init" else "default"]
    opt = OPTIMIZERS[optimizer]
    actual, expected = derive_for(graph, opt, assumptions), derive_for(control, opt, assumptions)
    for name, result in actual.params.items():
        control_result = expected.params[name]
        for field in ("sigma", "mu", "grad", "grad_init", "grad_out", "activation", "structure"):
            assert getattr(result, field) == getattr(control_result, field)
    assert actual.stated == expected.stated
    assert actual.issues == expected.issues
    assert parameterize(actual, opt) == parameterize(expected, opt)


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_sink_averages_over_queries_like_a_parameter_on_the_attended_output(gradient_scale):
    from tensor_engine import rules
    from tensor_engine.positions import parameter_count
    from tensor_engine.solve import _EvalContext, _param_uses, resolve_assumptions

    queries, keys = Mono.of(queries=1), Mono.of(keys=1)
    graph = Graph(seq=queries, uses=queries)
    head = graph.dim("head")
    query = graph.input("q", head, encoding="dense")
    key = graph.input("k", head, encoding="dense")
    key.layout = ("batch", keys, head)
    scores = graph.contract(query, key, over=head, name="scores", keys=keys, queries=queries)
    probs = graph.sink_softmax(scores, "probs")
    attended = graph.attend(probs, key, "attended")
    output = graph.bias(attended, "bias")
    graph.loss(output)
    sink, bias = probs.producer, output.producer
    assert parameter_count(graph, sink) == parameter_count(graph, bias)
    assert sink.attrs["uses"] == bias.attrs["uses"]
    assumptions = resolve_assumptions(graph, Assumptions(gradient_scale=gradient_scale))
    ctx = _EvalContext(graph, assumptions, {})
    grads = dict.fromkeys(graph.tensors.values(), Mono())
    acts = dict.fromkeys(graph.tensors.values(), Mono())
    uses = _param_uses(graph, grads, acts, ctx)
    sink_activation = rules.param_activation(sink, [acts[scores]], assumptions)
    bias_activation = rules.param_activation(bias, [acts[attended]], assumptions)
    assert uses[sink.param.name][0] - sink_activation == uses[bias.param.name][0] - bias_activation


def test_explicit_loss_level_independence_survives_reduction_and_rebinding():
    from tensor_engine.positions import bind, effective_positions
    from tensor_engine.solve import _EvalContext, _param_uses, resolve_assumptions

    length, declared = Mono.of(length=1), Mono.of(independent=1)
    graph = Graph(seq=length)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    pooled = graph.position_reduce(x, "pooled", keepdim=True)
    out = graph.linear(pooled, graph.dim("classes"), "weight", positions=declared)
    graph.loss(out)
    control = Graph(positions=declared)
    y = control.input("x", control.dim("features"), encoding="dense")
    control.loss(control.linear(y, control.dim("classes"), "weight"))
    readings = []
    for current in (graph, control):
        assumptions = resolve_assumptions(current, Assumptions(gradient_scale="init"))
        ctx = _EvalContext(current, assumptions, {})
        scales = dict.fromkeys(current.tensors.values(), Mono())
        readings.append(_param_uses(current, scales, scales, ctx))
    assert readings[0] == readings[1]
    assert out.producer.attrs["positions"] == declared
    assert effective_positions(out.producer) == declared
    bind(graph)
    assert effective_positions(out.producer) == declared
    graph.loss_inputs = [x]
    bind(graph)
    assert effective_positions(out.producer) == declared - graph.position_count(x)


def test_default_pool_declaration_is_transported_without_becoming_a_slot_count():
    from tensor_engine import rules
    from tensor_engine.solve import _EvalContext, _param_uses, resolve_assumptions

    graph = Graph()
    features = graph.dim("features", width=1)
    x = graph.input("x", features, encoding="dense")
    h = graph.linear(x, features, "weight")
    pooled = graph.pool(h, graph.zero(h), graph.dim("block", compression=1), "pool", bias=False)
    graph.loss(pooled)
    ratio = graph.position_count(h) - graph.position_count(pooled)
    control = Graph(seq=graph.dims["block"].size)
    y = control.input("x", control.dim("features", width=1), encoding="dense")
    out = control.linear(y, y.dims, "weight")
    control.loss(control.pool(out, control.zero(out), control.dim("block", compression=1), "pool", bias=False))
    assumptions = Assumptions(gradient_scale="init")
    readings, changes = [], []
    for current, use in ((graph, h.producer), (control, out.producer)):
        resolved = resolve_assumptions(current, assumptions)
        ctx = _EvalContext(current, resolved, {})
        acts = dict.fromkeys(current.tensors.values(), Mono())
        grads = dict.fromkeys(current.tensors.values(), Mono())
        readings.append(_param_uses(current, grads, acts, ctx))
        changes.append(rules.delta(use, [Mono()], [None], rules.ParamScales(Mono(), Mono()), ctx))
    assert readings[0] == readings[1]
    assert changes[0] == changes[1]
    assert h.producer.attrs["positions"] == graph.positions


def test_chained_feature_selectors_refresh_their_verified_layouts():
    graph = Graph(seq=Mono.of(length=1))
    a, b, c = (graph.dim(name) for name in ("a", "b", "c"))
    x = graph.input("x", (a, b, c), encoding="dense")
    y = graph.slice(x, (b, c), "y")
    y.producer.attrs["physical_index"] = (2, 0)
    z = graph.slice(y, (c,), "z")
    z.producer.attrs["physical_index"] = (2, 0)
    out = graph.linear(z, graph.dim("classes"), "weight")
    graph.loss(out)
    control = Graph(seq=graph.seq)
    source = control.input("x", control.dim("c"), encoding="dense")
    control.loss(control.linear(source, control.dim("classes"), "weight"))
    actual, expected = derive_for(graph, ADAM), derive_for(control, ADAM)
    assert graph.position_count(z) == control.position_count(source)
    assert actual.params["weight"].grad == expected.params["weight"].grad
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)


def test_along_transports_counts_inside_nested_physical_extent_expressions():
    from tensor_engine.graph import along_scale

    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    pooled = graph.pool(x, graph.zero(x), graph.dim("block", compression=1), "pool", bias=False)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "weight"))
    rates = {"length": 2, "compression": 1}
    expected = along_scale(graph.position_count(pooled), rates, "ray")
    along = graph.along(rates, "ray")
    assert along.position_count(along.tensors[pooled.name]) == expected
    actual = derive_for(along, ADAM)
    control = Graph(seq=expected)
    source = control.input("x", control.dim("features"), encoding="dense")
    source = control.scale(source, actual.forward[pooled.name], "scaled")
    control.loss(control.linear(source, control.dim("classes"), "weight"))
    reference = derive_for(control, ADAM)
    assert actual.params["weight"].grad_out == reference.params["weight"].grad_out


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_uniform_declared_noise_preserves_the_existing_per_use_gradient_baseline(gradient_scale):
    declared = Mono.of(independent=1)

    def make(positions):
        graph = Graph(seq=Mono.of(length=1), positions=positions)
        x = graph.input("x", graph.dim("features"), encoding="dense")
        h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "weight"), "relu", "h")
        graph.loss(graph.linear(h, graph.dim("classes"), "readout"))
        return graph

    graph, control = make(declared), make(Mono())
    for op in control.ops:
        if op.param is not None:
            op.attrs["action_positions"] = declared
    assumptions = Assumptions(gradient_scale=gradient_scale)
    actual, expected = derive_for(graph, ADAM, assumptions), derive_for(control, ADAM, assumptions)
    for name in graph.params:
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)
