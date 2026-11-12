"""Position maps compose, and parameter gradients use the loss's normalization."""
import copy
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, parameterize
from tensor_engine.calculus import SGD
from tensor_engine.exponents import ONE
from tensor_engine.positions import bind


def _diagonal_product(length, swap):
    graph = Graph(seq=length, uses=length * 2)
    features = graph.dim("features", width=1, base_size=8)
    classes = graph.dim("classes", base_size=8)
    dot = graph.dim("dot", base_size=3)
    x = graph.input("x", features, encoding="dense")
    x.layout = ("batch", length, length, features)
    h = graph.linear(x, classes, "W", base_uses=4)
    q, k = (graph.input(name, (classes, dot), encoding="dense") for name in ("q", "k"))
    scores = graph.contract(q, k, dot, "scores")
    masked = graph.keymask(scores, "diagonal", "window", count=1)
    p = graph.softmax(masked, "probs", mask="none")
    weighted = graph.mul(p, h, "weighted") if swap else graph.mul(h, p, "weighted")
    graph.loss(graph.position_reduce(weighted, "logits", axes=(2,), operation="sum"), pairwise=False)
    return graph


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
@pytest.mark.parametrize("swap", [False, True])
def test_a_diagonal_product_refuses_unproved_gradient_counts_and_rank(length, swap):
    """The pair graph executes exactly like a token graph, but its product has no backward support certificate."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = _diagonal_product(length, swap)
    control = Graph(seq=length, uses=length)
    features = control.dim("features", width=1, base_size=8)
    classes = control.dim("classes", base_size=8)
    control.loss(control.linear(control.input("x", features, encoding="dense"), classes, "W", base_uses=2))
    optimizers = (ADAM, SGD, Chain(Orthogonal(rank="auto")))
    for read in (bind, *(lambda g, opt=opt: derive_for(g, opt) for opt in optimizers)):
        with pytest.raises(ValueError, match="weighted: product gradient support not derived"):
            read(graph)
    bind(control)
    assert control.tensors["W"].producer.attrs["loss_ratio"] == ONE
    for optimizer in optimizers:
        assert derive_for(control, optimizer).issues == []

    # Reuse only the valid control's coefficients for execution; no derivation is claimed for the product graph.
    d = derive_for(control, ADAM)
    rules = parameterize(d, ADAM)
    shape = Shape({name: dim.base_size for name, dim in graph.dims.items()}, {}, {})
    model = GraphModel(graph, None, rules, shape).double()
    token_model = GraphModel(control, d, rules, Shape({"features": 8, "classes": 8}, {}, {})).double()
    with torch.no_grad():
        token_model.params["W__0"].copy_(model.params["W__0"])
    for tokens in (2, 5):
        model.zero_grad(set_to_none=True)
        token_model.zero_grad(set_to_none=True)
        x = torch.randn(1, tokens, tokens, 8, dtype=torch.float64)
        inputs = {"x": x, **{name: torch.randn(1, tokens, 8, 3, dtype=torch.float64) for name in ("q", "k")}}
        output, rec = model(None, record=True, retain_grad=True, inputs=inputs)
        selected = x[:, torch.arange(tokens), torch.arange(tokens)]
        expected, _ = token_model(None, inputs={"x": selected})
        indicator = torch.eye(tokens, dtype=torch.float64)[None, :, :, None].expand_as(rec["probs"][0])
        assert torch.equal(rec["probs"][0], indicator)
        torch.testing.assert_close(output[0], expected[0])
        targets = torch.arange(tokens)[None] % 8
        loss = _mean_loss(graph, output, targets, 1)
        token_loss = _mean_loss(control, expected, targets, 1)
        torch.testing.assert_close(loss, token_loss)
        loss.backward()
        token_loss.backward()
        gradient = rec["W"][0].grad
        off_diagonal = ~torch.eye(tokens, dtype=torch.bool)
        assert torch.equal(gradient[:, off_diagonal], torch.zeros_like(gradient[:, off_diagonal]))
        torch.testing.assert_close(model.params["W__0"].grad, token_model.params["W__0"].grad)
        assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() <= tokens


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("partial", [False, True])
def test_a_product_has_no_implicit_positionwise_gradient_support(index, partial):
    """Even dense inputs and a fixed count cannot prove a product's other operand nonzero."""
    from tensor_engine.positions import FULL, Reach
    from tensor_engine.primitives import of

    graph = Graph()
    features = graph.dim("features")
    a, b = (graph.input(name, features, encoding="dense") for name in ("a", "b"))
    product = graph.mul(a, b, "product")
    reach = Reach.of(Mono.of(length=-1)) if partial else FULL
    with pytest.raises(ValueError, match="product: product gradient support not derived"):
        of(product.producer).gradient_share(product.producer, index, reach, [ONE, ONE], ONE)


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
def test_a_singleton_diagonal_mix_refuses_unproved_gradient_support(length):
    """Only T of T^2 pair positions reach W; the feature loss divides its gradient by T against token classification."""
    import math
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph(seq=length, uses=length * 2)
    features = graph.dim("features", width=1, base_size=8)
    classes = graph.dim("classes", base_size=8)
    one, dot = graph.dim("one", base_size=1), graph.dim("dot", base_size=1)
    x = graph.input("x", features, encoding="dense")
    x.layout = ("batch", length, length, features)
    h = graph.linear(x, (one, classes), "W", base_uses=16)
    q, k = (graph.input(name, (one, dot), encoding="dense") for name in ("q", "k"))
    scores = graph.contract(q, k, dot, "scores")
    p = graph.softmax(graph.keymask(scores, "diagonal", "window", count=1), "probs", mask="none")
    graph.loss(graph.mix(p, h, one, "weighted"), pairwise=False)
    for read in (bind, *(lambda g, opt=opt: derive_for(g, opt)
                         for opt in (ADAM, SGD, Chain(Orthogonal(rank="auto"))))):
        with pytest.raises(ValueError, match="weighted: weighted-sum gradient support not derived"):
            read(graph)

    control = Graph(seq=length, uses=length)
    incoming = control.dim("features", width=1, base_size=8)
    control.loss(control.linear(control.input("x", incoming, encoding="dense"),
                                control.dim("classes", base_size=8), "W", base_uses=4))
    d = derive_for(control, ADAM)
    assert control.tensors["W"].producer.attrs["loss_ratio"] == ONE
    rules = parameterize(d, ADAM)
    model = GraphModel(graph, None, rules, Shape({name: dim.base_size for name, dim in graph.dims.items()}, {}, {})).double()
    token_model = GraphModel(control, d, rules, Shape({"features": 8, "classes": 8}, {}, {})).double()
    with torch.no_grad():
        token_model.params["W__0"].copy_(model.params["W__0"].reshape(8, 8))
    for tokens in (2, 5):
        model.zero_grad(set_to_none=True)
        token_model.zero_grad(set_to_none=True)
        x = torch.randn(1, tokens, tokens, 8, dtype=torch.float64)
        inputs = {"x": x, **{name: torch.randn(1, tokens, 1, 1, dtype=torch.float64) for name in ("q", "k")}}
        output, rec = model(None, record=True, retain_grad=True, inputs=inputs)
        selected = x[:, torch.arange(tokens), torch.arange(tokens)]
        expected, _ = token_model(None, inputs={"x": selected})
        assert torch.equal(rec["probs"][0], torch.eye(tokens, dtype=torch.float64)[None, :, :, None])
        torch.testing.assert_close(output[0][:, torch.arange(tokens), torch.arange(tokens)], expected[0])
        off_diagonal = ~torch.eye(tokens, dtype=torch.bool)
        assert torch.equal(output[0][:, off_diagonal], torch.zeros_like(output[0][:, off_diagonal]))
        targets = torch.arange(tokens)[None] % 8
        pair_targets = targets[:, :, None].expand(1, tokens, tokens)
        loss = _mean_loss(graph, output, pair_targets, 1)
        token_loss = _mean_loss(control, expected, targets, 1)
        torch.testing.assert_close(loss, token_loss / tokens + (1 - 1 / tokens) * math.log(8))
        loss.backward()
        token_loss.backward()
        gradient = rec["W"][0].grad
        assert torch.equal(gradient[:, off_diagonal], torch.zeros_like(gradient[:, off_diagonal]))
        torch.testing.assert_close(model.params["W__0"].grad.reshape(8, 8), token_model.params["W__0"].grad / tokens)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("pairs", [False, True])
def test_a_mix_has_no_implicit_gradient_support(index, partial, pairs):
    from tensor_engine.positions import FULL, Reach
    from tensor_engine.primitives import of

    graph = Graph()
    over, features = graph.dim("over"), graph.dim("features")
    weights = graph.input("weights", over, encoding="dense")
    values = graph.input("values", (over, features), encoding="dense")
    mixed = graph.mix(weights, values, over, "mixed", keys=ONE if pairs else None)
    reach = Reach.of(Mono.of(length=-1)) if partial else FULL
    with pytest.raises(ValueError, match="mixed: weighted-sum gradient support not derived"):
        of(mixed.producer).gradient_share(mixed.producer, index, reach, [ONE, ONE], ONE)


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
def test_a_product_of_sigmoids_preserves_proved_gradient_positions(optimizer, length):
    import torch
    from tensor_engine.positions import FULL, Reach
    from tensor_engine.primitives import of

    graph = Graph(seq=length)
    features = graph.dim("features", base_size=3)
    a, b = (graph.act(graph.input(name, features, encoding="dense"), "sigmoid", name + "_positive")
            for name in ("a", "b"))
    product = graph.mul(a, b, "product")
    graph.loss(graph.linear(product, graph.dim("classes", base_size=2), "W"))
    for reach in (FULL, Reach.of(Mono.of(length=-1))):
        for index in (0, 1):
            assert of(product.producer).gradient_share(product.producer, index, reach, [length] * 2, length) == reach
    assert derive_for(graph, optimizer).issues == []

    x, y = (torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True) for _ in range(2))
    positive = x.sigmoid(), y.sigmoid()
    out = of(product.producer).run(product.producer, positive, None, None)
    grads = torch.autograd.grad(out.sum(), (x, y))
    for gradient, own, other in zip(grads, positive, reversed(positive)):
        torch.testing.assert_close(gradient, own * (1 - own) * other)
        assert torch.all(gradient > 0)


@pytest.mark.parametrize("kind", ["mul", "mix"])
def test_a_sigmoid_of_masked_logits_is_not_a_nonzero_multiplier(kind):
    """Strict positivity on finite arguments cannot discharge sigmoid(-inf)'s exact zero mask."""
    import torch
    from tensor_engine.positions import FULL
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import everywhere_nonzero

    graph = Graph()
    one, dot = graph.dim("one", base_size=1), graph.dim("dot", base_size=2)
    q, k = (graph.input(name, (one, dot), encoding="dense") for name in ("q", "k"))
    scores = graph.contract(q, k, dot, "scores")
    gate = graph.act(graph.keymask(scores, "diagonal", "window", count=1), "sigmoid", "gate")
    values = graph.input("values", one, encoding="dense")
    out = graph.mul(gate, values, "product") if kind == "mul" else graph.mix(gate, values, one, "mixed")
    assert everywhere_nonzero(gate) is False
    with pytest.raises(ValueError, match="gradient support not derived"):
        of(out.producer).gradient_share(out.producer, 1, FULL, [ONE, ONE], ONE)
    masked = torch.full((1, 3, 3, 1), float("-inf"), dtype=torch.float64)
    masked[:, torch.arange(3), torch.arange(3)] = 0
    actual = of(gate.producer).run(gate.producer, [masked], None, None)
    assert torch.equal(actual[..., 0], torch.eye(3, dtype=torch.float64)[None] / 2)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("targets", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_a_positive_mix_states_feature_noncancellation_and_preserves_position_support(index, targets, partial):
    from tensor_engine.positions import FULL, Reach
    from tensor_engine.primitives import of
    from tensor_engine.primitives.mix import GRADIENT_POSITION_NONCANCELLATION

    length = Mono.of(length=1)
    graph = Graph(seq=length)
    over, features = graph.dim("over", base_size=2), graph.dim("features", width=1, base_size=4)
    w = graph.act(graph.input("w", (over, features) if targets else over, encoding="dense"), "sigmoid", "weights")
    v = graph.act(graph.input("v", (over, features), encoding="dense"), "sigmoid", "values")
    out = graph.mix(w, v, over, "mixed")
    reach = Reach.of(Mono.of(length=-1)) if partial else FULL
    actual = of(out.producer).gradient_share(out.producer, index, reach, [length] * 2, length)
    assert actual == reach
    assert actual.rank_uses is False
    graph.loss(graph.linear(out, graph.dim("classes", base_size=2), "W"))
    result = derive_for(graph, ADAM)
    assert result.issues == []
    assert GRADIENT_POSITION_NONCANCELLATION in result.stated


def test_a_positive_mix_still_refuses_physical_key_broadcasting():
    from tensor_engine.positions import FULL
    from tensor_engine.primitives import of

    graph = Graph()
    over = graph.dim("over")
    w, v = (graph.act(graph.input(name, over, encoding="dense"), "sigmoid", name + "_positive")
            for name in ("w", "v"))
    out = graph.mix(w, v, over, "mixed", keys=ONE)
    for index in (0, 1):
        with pytest.raises(ValueError, match="weighted-sum gradient support not derived"):
            of(out.producer).gradient_share(out.producer, index, FULL, [ONE, ONE], ONE)


@pytest.mark.parametrize("sink", [False, True])
def test_attention_cannot_restore_full_coverage_from_equal_powers(sink):
    from dataclasses import replace
    from tensor_engine.positions import FULL
    from tensor_engine.primitives import of

    graph = Graph()
    features = graph.dim("features")
    q, k = (graph.input(name, features, encoding="dense") for name in ("q", "k"))
    scores = graph.contract(q, k, features, "scores")
    probabilities = (graph.sink_softmax if sink else graph.softmax)(scores, "probabilities", mask="none")
    attended = graph.attend(probabilities, k, "attended")
    uncertain = replace(FULL, base_full=False)
    for tensor, counts in ((probabilities, [ONE]), (attended, [ONE, ONE])):
        op = tensor.producer
        for index in range(len(op.inputs)):
            with pytest.raises(ValueError, match="no derived share"):
                of(op).gradient_share(op, index, uncertain, counts, ONE)


@pytest.mark.parametrize("shorten", [False, True])
@pytest.mark.parametrize("sink", [False, True])
def test_causal_support_cannot_be_expanded_into_concatenated_banks(shorten, sink):
    """The second bank gets zero keys, or just its first key after shortening the first bank by one."""
    import torch
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = Graph(seq=length)
    features = graph.dim("features", base_size=3)
    q, x1, x2 = (graph.input(name, features, encoding="dense") for name in ("q", "x1", "x2"))
    if shorten:
        x1 = graph.slice(x1, x1.dims, "shortened", position_index=(1, slice(None, -1)))
    keys = [graph.linear(x, features, "K" + str(i)) for i, x in enumerate((x1, x2))]
    scores = graph.concat([graph.contract(q, k, features, "score" + str(i)) for i, k in enumerate(keys)],
                          (), "scores", along="positions")
    values = graph.concat([graph.linear(x, features, "V" + str(i)) for i, x in enumerate((x1, x2))],
                          (features,), "values", along="positions")
    probs = (graph.sink_softmax if sink else graph.softmax)(scores, "probs", mask="causal")
    attended = graph.attend(probs, values, "attended")
    graph.loss(graph.linear(attended, graph.dim("classes", base_size=2), "readout"))
    for read in (bind, lambda g: derive_for(g, ADAM), lambda g: derive_for(g, SGD)):
        with pytest.raises(ValueError, match="(values|scores): a gradient reaching.*no derived share"):
            read(graph)

    # Execute the reviewed composition with arbitrary weights; no refused coefficients are substituted.
    for tokens in (3, 5):
        first = tokens - int(shorten)
        a = torch.ones(1, first, 3, dtype=torch.float64)
        b = torch.ones(1, tokens, 3, dtype=torch.float64)
        w1, w2 = (torch.eye(3, dtype=torch.float64, requires_grad=True) for _ in range(2))
        banks = a @ w1, b @ w2
        joined = of(values.producer).run(values.producer, banks, None, None)
        joined.retain_grad()
        logits = torch.zeros(1, tokens, first + tokens, dtype=torch.float64, requires_grad=True)
        p = of(probs.producer).run(probs.producer, [logits], torch.tensor(0.0) if sink else None, None)
        output = of(attended.producer).run(attended.producer, [p, joined], None, None)
        output.sum().backward()
        reached = joined.grad[:, first:].abs().sum(-1) != 0
        expected = torch.zeros_like(reached)
        expected[:, :int(shorten)] = True
        assert torch.equal(reached, expected)
        if shorten:
            assert torch.all(w2.grad > 0)
        else:
            assert torch.equal(w2.grad, torch.zeros_like(w2.grad))


def test_full_scaling_power_is_not_an_interval_or_intersection_certificate():
    from dataclasses import replace
    from tensor_engine.positions import FULL
    from tensor_engine.primitives import of

    graph = Graph()
    features = graph.dim("features")
    parts = [graph.input(name, features, encoding="dense") for name in ("a", "b")]
    joined = graph.concat(parts, (features,), "joined", along="positions")
    primitive = of(joined.producer)
    for index in (0, 1):
        assert primitive.gradient_share(joined.producer, index, FULL, [ONE, ONE], ONE).base_full
        with pytest.raises(ValueError, match="no derived share"):
            primitive.gradient_share(joined.producer, index, replace(FULL, base_full=False), [ONE, ONE], ONE)
    uncertain = replace(FULL, base_full=False)
    with pytest.raises(ValueError, match="overlap is not derived"):
        uncertain.within(uncertain, "intersection")


@pytest.mark.parametrize("metadata", ["singleton", "different_keys", "unrecorded_weights", "unrecorded_values",
                                      "recorded_output", "fixed_keys"])
def test_attend_refuses_an_unproved_key_position_correspondence(metadata):
    """A singleton value broadcasts to all keys; subtracting its count from pair positions would invent T^2 queries."""
    import torch
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = Graph(seq=length, uses=length)
    features = graph.dim("features", width=1)
    scores = graph.input("scores", (), encoding="dense")
    scores.layout = ("batch", length, 5 if metadata == "fixed_keys" else length)
    probs = graph.softmax(scores, "probs", mask="none")
    source = graph.input("values", features, encoding="dense")
    source.layout = ("batch", length * 2 if metadata == "different_keys" else 1, features)
    values = graph.linear(source, features, "W_v")
    if metadata == "unrecorded_weights":
        probs.layout = None
    if metadata == "unrecorded_values":
        values.layout = None
    attended = graph.attend(probs, values, "attended")
    if metadata == "recorded_output":
        attended.layout = ("batch", length, features)
    graph.loss(graph.linear(attended, graph.dim("classes"), "readout"))
    for read in (lambda g: g.position_count(attended), bind, lambda g: derive_for(g, ADAM)):
        with pytest.raises(ValueError, match="attended: attention position correspondence not derived"):
            read(graph)

    # Execution allows this broadcast; its value gradient sums queries, which the refused rule cannot transport.
    weights = torch.softmax(torch.randn(2, 5, 5), dim=2)
    singleton = torch.randn(2, 1, 3, requires_grad=True)
    output = of(attended.producer).run(attended.producer, [weights, singleton], None, None)
    assert output.shape == (2, 5, 3)
    torch.testing.assert_close(output, singleton.expand_as(output))
    gradient, = torch.autograd.grad(output.sum(), singleton)
    torch.testing.assert_close(gradient, torch.full_like(singleton, 5))


def test_attend_with_matching_physical_keys_counts_only_its_queries():
    length = Mono.of(length=1)
    graph = Graph(seq=length, uses=length)
    features = graph.dim("features", width=1)
    scores = graph.input("scores", (), encoding="dense")
    scores.layout = ("batch", length, length)
    values = graph.linear(graph.input("values", features, encoding="dense"), features, "W_v")
    attended = graph.attend(graph.softmax(scores, "probs", mask="none"), values, "attended")
    graph.loss(graph.linear(attended, graph.dim("classes"), "readout"))
    bind(graph)
    assert graph.position_count(attended) == length
    assert values.producer.attrs["loss_ratio"] == ONE


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
@pytest.mark.parametrize("overlap", [False, True])
def test_a_pool_cannot_reuse_an_unproved_rank_base(length, overlap):
    """A 31-position input pooled in blocks of 16 contributes at most sixteen of W's declared outer products."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=32)
    hidden = graph.dim("hidden", width=1, base_size=32)
    block = graph.dim("block", base_size=16)
    h = graph.linear(graph.input("x", incoming, encoding="dense"), hidden, "W", base_uses=31)
    logits = graph.input("logits", hidden, encoding="dense")
    out = graph.dim("out", width=1, base_size=16) if overlap else hidden
    pooled = graph.pool(h, logits, block, "pooled", bias=False, overlap=overlap, out=out)
    graph.loss(pooled)
    bind(graph)
    assert h.producer.attrs["reached_base_full"] is False
    assert param_geometry(graph)["W"].base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {}, {}))
    inputs = torch.randn(1, 31, 32)
    channel_logits = torch.randn(1, 31, 32)
    outputs, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs, "logits": channel_logits})
    _mean_loss(graph, outputs, torch.tensor([[0]]), 1).backward()
    gradient = rec["W"][0].grad
    assert torch.equal(gradient[:, 16:], torch.zeros_like(gradient[:, 16:]))
    expected = (model.factor(h.producer) * model.use_multiplier(h.producer)
                * gradient[0, :16].T @ inputs[0, :16])
    torch.testing.assert_close(model.params["W__0"].grad, expected)
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() <= 16


@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_over_several_growing_axes_matches_a_fixed_position_control(keepdim):
    """The mean's input carries the declared token-level P_eff and the loss's per-use factor; its readout one position."""
    rows, columns = Mono.of(rows=1), Mono.of(columns=1)
    graph = Graph(seq=rows + columns, positions=rows + columns)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", rows, columns, *x.dims)
    h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "a"), "relu", "h")
    pooled = graph.position_reduce(h, "pooled", axes=(1, 2), keepdim=keepdim)
    graph.loss(graph.linear(pooled, graph.dim("classes"), "b"))
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    y = control.act(control.linear(y, control.dim("hidden", width=1), "a", positions=graph.positions), "relu", "h")
    control.loss(control.linear(y, control.dim("classes"), "b"))
    actual, expected = derive_for(graph, ADAM), derive_for(control, ADAM)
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


def test_a_dead_parameter_beside_losses_of_different_counts_binds():
    """A use reaching no loss has no gradient, so no loss count to read: the two trunks bind with or without it."""
    def two_trunks(dead):
        graph = Graph(seq=Mono.of(length=1))
        x = graph.input("x", graph.dim("features"), encoding="dense")
        graph.loss(graph.linear(x, graph.dim("tokens"), "per_token"))
        pooled = graph.position_reduce(graph.linear(x, graph.dim("hidden", width=1), "W_pool"), "pooled", keepdim=True)
        graph.loss(graph.linear(pooled, graph.dim("classes"), "readout"))
        if dead:
            graph.linear(x, graph.dim("unused"), "W_dead")
        return graph

    live, dead = two_trunks(False), two_trunks(True)
    for graph in (live, dead):
        bind(graph)
    ratios = {op.output.name: op.attrs.get("loss_ratio") for op in live.ops if op.param is not None}
    assert {op.output.name: op.attrs.get("loss_ratio") for op in dead.ops if op.param is not None} == \
        {**ratios, "W_dead": None}
    assert ratios == {"per_token": ONE, "W_pool": Mono.of(length=1), "readout": ONE}


@pytest.mark.parametrize("recorded", [True, False])
def test_a_pool_of_values_and_logits_at_different_counts_refuses(recorded):
    """Refused whether the counts come from the executed layouts or from the pools' own rules."""
    graph = Graph(seq=Mono.of(length=1))
    values = graph.input("values", graph.dim("features"), encoding="dense")
    if not recorded:
        values.layout = None
    logits = graph.pool(values, graph.zero(values), graph.dim("inner", compression=1), "inner", bias=False)
    pooled = graph.pool(values, logits, graph.dim("block", compression=1), "pooled", bias=False)
    with pytest.raises(ValueError, match="pooled: values and logits have different position counts"):
        graph.position_count(pooled)


def _selected(length: Mono, select: bool) -> Graph:
    graph = Graph(seq=length)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "W"), "relu", "h")
    if select:
        h = graph.slice(h, h.dims, "selected", position_index=(1, 0))
    graph.loss(graph.linear(h, graph.dim("classes"), "readout"))
    return graph


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_a_parameter_before_a_position_selection_reads_only_the_selected_positions(gradient_scale):
    """Only the selected position sends W a gradient: its use reads as at that one position, not at the T it runs at."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    actual = derive_for(_selected(Mono.of(length=1), True), ADAM, assumptions)
    expected = derive_for(_selected(Mono(), False), ADAM, assumptions)
    assert actual.issues == expected.issues == []
    for name in ("W", "readout"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("uses", [ONE, Mono.of(length=2)])
@pytest.mark.parametrize("index", [0, [0, 3], slice(None, None, 2)])
def test_partial_reach_accumulation_refuses_hard_counts_unrelated_to_physical_positions(gradient_scale, uses, index):
    from tensor_engine.formats import BF16
    from tensor_engine.precision.accumulation import op_errors
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = Graph(seq=length) if uses == ONE else Graph(seq=length, uses=uses)
    h = graph.linear(graph.input("x", graph.dim("incoming"), encoding="dense"), graph.dim("classes"), "W")
    selected = graph.slice(h, h.dims, "selected", position_index=(1, index))
    graph.loss(graph.linear(selected, graph.dim("out"), "readout"))
    d = derive_for(graph, ADAM, Assumptions(gradient_scale=gradient_scale))
    assert h.producer.attrs["reached_base_full"] is False
    assert h.producer.attrs["reached"] == (ONE if isinstance(index, slice) else -length)
    message = "partial reach requires hard uses equal to its physical position count"
    with pytest.raises(ValueError, match=message):
        of(h.producer).accumulations(h.producer, d)
    with pytest.raises(ValueError, match=message):
        op_errors(d, h.producer, BF16, "nearest")


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("uses", [Mono.of(length=1), Mono.of(batch=1, length=1)])
def test_accumulation_counts_only_two_reached_positions(gradient_scale, uses):
    import torch
    from tensor_engine.formats import BF16
    from tensor_engine.precision.accumulation import op_errors
    from tensor_engine.primitives import of
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    length = Mono.of(length=1)
    graph = Graph(seq=length, positions=length, uses=uses)
    incoming = graph.dim("incoming", width=1, base_size=8)
    classes = graph.dim("classes", base_size=8)
    h = graph.linear(graph.input("x", incoming, encoding="dense"), classes, "W")
    graph.loss(graph.slice(h, h.dims, "selected", position_index=(1, [0, 3])))
    d = derive_for(graph, ADAM, Assumptions(gradient_scale=gradient_scale))
    op = h.producer
    assert op.attrs["reached"] == -length
    assert op.attrs["position_ratio"] == -length
    gradient, = (s for s in of(op).accumulations(op, d) if s.what == "weight gradient")
    batch = Mono.of(batch=1)
    assert gradient.length == batch
    assert gradient.gain == batch / 2
    error, = (e for e in op_errors(d, op, BF16, "nearest") if e.sum.what == "weight gradient")
    assert error.swamping.exponent == batch / 2
    assert error.error.exponent == batch / 2

    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"incoming": 8, "classes": 8}, {}, {})).double()
    for tokens in (4, 9):
        model.zero_grad(set_to_none=True)
        inputs = torch.randn(1, tokens, 8, dtype=torch.float64)
        logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
        _mean_loss(graph, logits, torch.tensor([[0, 1]]), 1).backward()
        g = rec["W"][0].grad
        unused = [i for i in range(tokens) if i not in (0, 3)]
        assert torch.equal(g[:, unused], torch.zeros_like(g[:, unused]))
        expected = sum(torch.outer(g[0, i], inputs[0, i]) for i in (0, 3))
        expected = expected * model.factor(op) * model.use_multiplier(op)
        torch.testing.assert_close(model.params["W__0"].grad, expected)


@pytest.mark.parametrize("index", [[0, 3], slice(None, None, 2)])
@pytest.mark.parametrize("encoding", ["one_hot", "position_index"])
@pytest.mark.parametrize("growing_ids", [False, True])
def test_selected_lookup_accumulations_refuse_unproved_support_overlap(index, encoding, growing_ids):
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = Graph(seq=length, positions=length, uses=length)
    ids = graph.dim("ids", length=int(growing_ids), base_size=16)
    h = graph.linear(graph.input("x", ids, encoding=encoding), graph.dim("classes", base_size=8), "W")
    graph.loss(graph.slice(h, h.dims, "selected", position_index=(1, index)))
    d = derive_for(graph, ADAM)
    assert h.producer.attrs["reached_base_full"] is False
    with pytest.raises(ValueError, match="weight-gradient accumulation support overlap is not derived"):
        of(h.producer).accumulations(h.producer, d)


@pytest.mark.parametrize("index", [[0, 3], slice(None, None, 2)])
def test_selected_routed_accumulations_refuse_unproved_support_overlap(index):
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = Graph(seq=length, positions=length, uses=length)
    experts = graph.dim("experts", width=1, base_size=4)
    top = graph.dim("top", base_size=2)
    x = graph.input("x", graph.dim("incoming", base_size=8), encoding="dense")
    scores = graph.act(graph.input("scores", experts, encoding="dense"), "sigmoid", "positive")
    h = graph.grouped(x, experts, graph.dim("classes", base_size=8), "W")
    routed = graph.route(scores, h, experts, top, "routed")
    graph.loss(graph.slice(routed, routed.dims, "selected", position_index=(1, index)))
    d = derive_for(graph, ADAM)
    assert h.producer.attrs["support_over"] == experts
    assert h.producer.attrs["reached_base_full"] is False
    with pytest.raises(ValueError, match="weight-gradient accumulation support overlap is not derived"):
        of(h.producer).accumulations(h.producer, d)


def test_a_selection_after_a_position_mixing_map_refuses():
    """Which of a pool's input positions feed the selected block is not derived: refused, not read as all of them."""
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "W")
    pooled = graph.pool(h, graph.zero(h), graph.dim("block", compression=1), "pooled", bias=False)
    graph.loss(graph.linear(graph.slice(pooled, pooled.dims, "selected", position_index=(1, 0)),
                            graph.dim("classes"), "readout"))
    with pytest.raises(ValueError, match="pooled: a gradient reaching .* has no derived share at input W"):
        bind(graph)


def _trunk(auxiliary: bool) -> Graph:
    graph = Graph(seq=Mono.of(length=1))
    x = graph.input("x", graph.dim("features"), encoding="dense")
    h = graph.act(graph.linear(x, graph.dim("hidden", width=1), "trunk"), "relu", "h")
    graph.loss(graph.linear(h, graph.dim("tokens"), "per_token"))
    if auxiliary:
        detached = graph.stop_gradient(h, "detached")
        pooled = graph.pool(detached, graph.zero(detached), graph.dim("block", compression=1), "pooled", bias=False)
        graph.loss(graph.linear(pooled, graph.dim("classes"), "auxiliary"))
    return graph


def test_a_detached_auxiliary_loss_at_another_count_leaves_the_trunk_alone():
    """The pooled loss sends the trunk no gradient through the stop: the trunk reads its token loss only."""
    actual, expected = derive_for(_trunk(True), ADAM), derive_for(_trunk(False), ADAM)
    for name in ("trunk", "per_token"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu


def test_an_unused_input_at_another_count_leaves_a_declaration_alone():
    """A use's declaration is stated at its own data's count: an input it does not read changes nothing."""
    def readout(unused: bool):
        graph = Graph(seq=Mono.of(length=1), positions=Mono.of(independent=1))
        x = graph.input("x", graph.dim("features"), encoding="dense")
        graph.loss(graph.linear(x, graph.dim("classes"), "weight"))
        if unused:
            extra = graph.input("extra", graph.dim("other"), encoding="dense")
            extra.layout = ("batch", Mono(), *extra.dims)
        bind(graph)
        return graph.tensors["weight"].producer.attrs["position_ratio"]

    assert readout(True) == readout(False)


def test_a_shrinking_use_count_cancelled_by_a_broadcast_dim_refuses_at_its_declaration():
    graph = Graph(uses=Mono.of(width=-1))
    x = graph.input("x", (graph.dim("heads", width=1), graph.dim("head_dim")), encoding="dense")
    with pytest.raises(ValueError, match=r"temperature: hard use count n\^-1 must not shrink"):
        graph.gain(x, "temperature", ())


def test_nested_pool_counts_compose_like_one_pool_over_both_blocks():
    graph = Graph()
    h = graph.input("x", graph.dim("features"), encoding="dense")
    for name in ("first", "second"):
        h = graph.pool(h, graph.zero(h), graph.dim(name, compression=1), name, bias=False)
    control = Graph()
    y = control.input("x", control.dim("features"), encoding="dense")
    y = control.pool(y, control.zero(y), control.dim("block", compression=2), "pooled", bias=False)
    assert graph.position_count(h) == control.position_count(y)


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
    graph.loss(graph.linear(x, graph.dim("output"), "weight"))
    with pytest.raises(ValueError, match="no scaling law for input extent"):
        derive_for(graph, ADAM)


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
    name = "init position-gradient noncancellation"
    assert tuple(s for s in actual.stated if s.name != name) == expected.stated
    assert any(s.name == name for s in actual.stated) == (gradient_scale == "init" or optimizer == "sgd")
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
    probs = graph.sink_softmax(scores, "probs", mask="none")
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


def test_a_use_declaration_is_transported_like_the_graph_default():
    length, declared = Mono.of(length=1), Mono.of(independent=1)

    def make(per_use: bool):
        graph = Graph(seq=length, positions=Mono() if per_use else declared)
        pooled = graph.position_reduce(graph.input("x", graph.dim("features"), encoding="dense"), "pooled",
                                       keepdim=True)
        graph.loss(graph.linear(pooled, graph.dim("classes"), "weight", positions=declared if per_use else None))
        return derive_for(graph, ADAM)

    actual, expected = make(True), make(False)
    assert actual.params["weight"].grad == expected.params["weight"].grad
    assert parameterize(actual, ADAM)["weight"].lr == parameterize(expected, ADAM)["weight"].lr


def test_a_pool_reads_the_count_ratio_not_the_absolute_count():
    """Inputs at 1 pooled to 1 / r read as inputs at r pooled to 1."""
    from tensor_engine import rules
    from tensor_engine.solve import _EvalContext, _param_uses, resolve_assumptions

    graph = Graph()
    features = graph.dim("features", width=1)
    x = graph.input("x", features, encoding="dense")
    h = graph.linear(x, features, "weight")
    pooled = graph.pool(h, graph.zero(h), graph.dim("block", compression=1), "pool", bias=False)
    graph.loss(pooled)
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


def test_chained_feature_selectors_keep_their_verified_layouts():
    graph = Graph(seq=Mono.of(length=1))
    a, b, c = (graph.dim(name) for name in ("a", "b", "c"))
    x = graph.input("x", (a, b, c), encoding="dense")
    y = graph.slice(x, (b, c), "y", physical_index=(2, 0))
    z = graph.slice(y, (c,), "z", physical_index=(2, 0))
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


def _averaged(length: Mono, averaged: bool) -> Graph:
    """W reading the mean of iid x over T independent positions, else a one-position x at the mean's scale T^-1/2."""
    graph = Graph(seq=length if averaged else Mono(), positions=length if averaged else Mono())
    x = graph.input("x", graph.dim("features", width=1), encoding="dense")
    if averaged:
        x = graph.position_reduce(x, "mean", keepdim=False)
    else:
        x = graph.scale(x, length * Fraction(-1, 2), "mean")
    graph.loss(graph.linear(x, graph.dim("classes"), "W"))
    return graph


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


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_an_init_mean_readout_matches_its_distributionally_equivalent_scaled_gaussian(optimizer):
    """mean_T of iid Gaussian x equals one Gaussian scaled by T^-1/2 in law; dW = (p-y) mean(x)^T keeps that factor."""
    length = Mono.of(length=1)
    assumptions = Assumptions(gradient_scale="init")
    actual, expected = (derive_for(_averaged(length, mean), optimizer, assumptions) for mean in (True, False))
    assert actual.params["W"].grad == expected.params["W"].grad == length * Fraction(-1, 2)
    assert actual.params["W"].mu == expected.params["W"].mu
    assert parameterize(actual, optimizer) == parameterize(expected, optimizer)
    assert "init position-gradient noncancellation" not in {s.name for s in actual.stated}


def test_init_position_means_state_the_unproved_entrywise_noncancellation():
    length = Mono.of(length=1)
    graph = Graph(seq=length, positions=length)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    graph.loss(graph.linear(x, graph.dim("classes"), "W"))
    actual = derive_for(graph, ADAM, Assumptions(gradient_scale="init"))
    statement = next(s for s in actual.stated if s.name == "init position-gradient noncancellation")
    assert "W:" in statement.statement
    assert "Independent zero-mean terms violate this assumption" in statement.statement


def _mean_pooled(seq: Mono) -> Graph:
    graph = Graph(seq=seq)
    d = graph.dim("d", width=1)
    h = graph.act(graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), d, "W_in"), "relu", "h")
    graph.loss(graph.linear(graph.position_reduce(h, "pooled", keepdim=True), graph.dim("out"), "W_out"))
    return graph


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_a_default_declaration_keeps_a_mean_pooled_readout_at_one_independent_position(gradient_scale):
    """The default P_eff (one) read at the mean's single output is one, not 1 / seq: both weights' updates and lrs read
    as at fixed positions, and so do their gradients; the readout's at init checks the backward given the engine's own
    forward (``read`` scales by the derived ``pooled``, which averages positions independent at init whatever P_eff is
    declared: open, docs/todo.md)."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    actual = derive_for(_mean_pooled(Mono.of(seq=1)), ADAM, assumptions)
    fixed = derive_for(_mean_pooled(Mono()), ADAM, assumptions)
    readout = Graph()
    x = readout.input("x", readout.dim("d", width=1), encoding="dense")
    x = readout.scale(x, actual.forward["pooled"], "pooled")
    readout.loss(readout.linear(x, readout.dim("out"), "W_out"))
    read = derive_for(readout, ADAM, assumptions)
    assert actual.issues == fixed.issues == read.issues == []
    rules, fixed_rules = parameterize(actual, ADAM), parameterize(fixed, ADAM)
    for name in ("W_in", "W_out"):
        assert actual.params[name].mu == fixed.params[name].mu
        assert rules[name].lr == fixed_rules[name].lr
    assert actual.params["W_in"].grad == fixed.params["W_in"].grad
    readout_control = read if gradient_scale == "init" else fixed
    assert actual.params["W_out"].grad == readout_control.params["W_out"].grad


def _cross_attention(keys: Mono, positions: Mono = Mono(), mask: str = "none") -> Graph:
    """Queries over x attending to a memory of ``keys`` positions, every key visible to every query unless ``mask``."""
    queries = Mono.of(queries=1)
    graph = Graph(seq=queries, positions=positions)
    width, head = graph.dim("w", width=1), graph.dim("head", width=1)
    x = graph.input("x", width, encoding="dense")
    memory = graph.input("memory", width, encoding="dense")
    memory.layout = ("batch", keys, width)
    q, k, v = (graph.linear(source, head, name) for source, name in ((x, "W_q"), (memory, "W_k"), (memory, "W_v")))
    scores = graph.contract(q, k, over=head, name="scores", keys=keys, queries=queries)
    graph.loss(graph.linear(graph.attend(graph.softmax(scores, "probs", mask=mask), v, "attended"), graph.dim("out"),
                            "W_o"))
    return graph


def test_causal_rows_over_an_independent_memory_axis_refuse():
    """A causal row sees min(queries, keys) of its keys, a different count on each side of keys = queries."""
    with pytest.raises(ValueError, match="the keys its causal rows see are not derived"):
        bind(_cross_attention(Mono.of(keys=1), mask="causal"))


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_cross_attention_over_an_independent_memory_axis_matches_its_substitution_on_a_ray(gradient_scale):
    """Decoder (queries) and memory (keys) counts need no common anchor under the default declaration, and the derivation
    commutes with substituting keys = queries^2. This checks substitution consistency, not the memory-side factor
    keys / queries itself: no public-API graph at fixed length reproduces a growing key axis's softmax backward."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    actual = derive_for(_cross_attention(Mono.of(keys=1)), ADAM, assumptions)
    expected = derive_for(_cross_attention(Mono.of(queries=2)), ADAM, assumptions)
    assert actual.issues == expected.issues     # attend's data-law Gram upper bound, the same on both
    gram, = actual.issues
    assert gram.startswith("attended: attend reads") and "whose features grow: their Gram across positions" in gram

    def on_ray(m):
        return Mono.of(width=m.at({"width": 1}), queries=m.at({"queries": 1, "keys": 2}))

    for name in ("W_q", "W_k", "W_v", "W_o"):
        assert on_ray(actual.params[name].grad) == expected.params[name].grad
        assert on_ray(actual.params[name].mu) == expected.params[name].mu


def test_a_growing_declaration_over_inputs_of_several_counts_refuses():
    graph = _cross_attention(Mono.of(queries=2), positions=Mono.of(queries=1))
    with pytest.raises(ValueError, match="needs one graph-input position count"):
        derive_for(graph, ADAM)


@pytest.mark.parametrize("uses", [Mono.of(batch=1), Mono.of(batch=1, queries=1), Mono.of(queries=2)])
def test_hard_uses_move_with_their_upstream_count_whatever_the_build_order(uses):
    """Hard uses count external axes too, so they may exceed the positions; each use reads its own upstream count, so
    a use directly on an input keeps the declaration and the build order changes nothing."""
    queries, keys = Mono.of(queries=1), Mono.of(keys=1)

    def build(memory_first):
        graph = Graph(seq=queries, uses=uses)
        width = graph.dim("w", width=1)

        def memory():
            source = graph.input("memory", width, encoding="dense")
            source.layout = ("batch", keys, width)
            graph.linear(source, width, "W_m")

        if memory_first:
            memory()
        graph.linear(graph.input("x", width, encoding="dense"), width, "W_x")
        if not memory_first:
            memory()
        return {op.output.name: op.attrs["uses"] for op in graph.ops if op.param is not None}

    assert build(True) == build(False) == {"W_m": uses, "W_x": uses}


def test_a_declaration_no_upstream_input_count_can_hold_refuses():
    """P_eff <= count picks the count among several: W_o's data, at queries and at queries^(1/2), holds no declared
    queries^2. W_k's data has the one count it is stated at, the fixed-count control's reading."""
    from tensor_engine.positions import anchor

    graph = _cross_attention(Mono.of(queries=Fraction(1, 2)), positions=Mono.of(queries=2))
    memory = graph.tensors["W_k"].producer.inputs
    assert anchor(graph, memory, graph.positions) == Mono.of(queries=Fraction(1, 2))
    with pytest.raises(ValueError, match=r"upstream of \['attended'\].*declare this use's own count"):
        derive_for(graph, ADAM)


def test_a_growing_declaration_read_at_added_positions_refuses():
    """A score bias sits at the (query, key) pairs, more positions than its data's: neither copies nor recorded as
    independent, so a growing declaration cannot be read there; the default one reads min(1, pairs)."""
    from tensor_engine.positions import bind, effective_positions

    def scored(positions):
        length = Mono.of(seq=1)
        graph = Graph(seq=length, positions=positions, uses=length)
        width, head = graph.dim("w", width=1), graph.dim("head", width=1)
        x = graph.input("x", width, encoding="dense")
        q, k = (graph.linear(x, head, name) for name in ("W_q", "W_k"))
        graph.loss(graph.bias(graph.contract(q, k, over=head, name="scores", keys=length, queries=length), "b"),
                   pairwise=True)
        return graph

    fixed = scored(Mono())
    bind(fixed)
    assert effective_positions(fixed.tensors["b"].producer, fixed.positions) == Mono()
    with pytest.raises(ValueError, match="added positions are copies or independent is not recorded"):
        bind(scored(Mono.of(seq=1)))


def _conditioned(lengths):
    """x(B, T, F) + c(B, F)[:, None], traced at these lengths."""
    import torch
    from torch import nn
    from tensor_engine.frontend import trace

    class Conditioned(nn.Module):
        def __init__(self, width, length=4):
            super().__init__()
            self.a, self.c, self.o = nn.Linear(3, width), nn.Linear(3, width), nn.Linear(width, 2)
            self.length = length

        def forward(self, x, c):
            return self.o(torch.relu(self.a(x) + self.c(c)[:, None, :]))

    traced = trace(Conditioned, lambda m: (torch.randn(2, m.length, 3), torch.randn(2, 3)), widths=None,
                   axes={"width": (8, 16), "length": lengths}, layouts={"x": "BTF", "c": "BF"})
    return derive_for(traced.graph, ADAM)


def test_a_position_broadcast_refuses_for_its_missing_backward_sum():
    with pytest.raises(ValueError, match="different position counts"):
        _conditioned((4, 8))


@pytest.mark.parametrize("join", ["add", "mul", "lerp"])
@pytest.mark.parametrize("layouts", ["crossed", "fixed", "missing"])
@pytest.mark.parametrize("recorded_output", [False, True])
def test_equal_total_counts_do_not_certify_position_correspondence(join, layouts, recorded_output):
    length = Mono.of(length=1) if layouts != "fixed" else ONE
    graph = Graph(seq=length)
    features = graph.dim("features")
    x, y = (graph.input(name, features, encoding="dense") for name in ("x", "y"))
    x.layout, y.layout = (("batch", length, 1, features), ("batch", 1, length, features))
    if layouts == "missing":
        x.layout = y.layout = None
    joined = graph.lerp(x, y, "joined", "weight") if join == "lerp" else getattr(graph, join)(x, y, "joined")
    if recorded_output:
        joined.layout = ("batch", length, features)
    with pytest.raises(ValueError, match="position correspondence not derived"):
        graph.position_count(joined)


@pytest.mark.parametrize("optimizer", ["adam", "orthogonal"])
def test_crossed_position_broadcast_can_exceed_the_declared_rank_bound(optimizer):
    """ReLU turns two T-position inputs into T^2 independent basis vectors; the square readout has rank T^2-1."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal

    tokens = 3
    coordinates = torch.arange(tokens * tokens)
    row = torch.arange(tokens)[:, None]
    x = torch.where(coordinates // tokens == row, 1.0, -1.0).double()
    y = torch.where(coordinates % tokens == row, 1.0, -1.0).double()
    hidden = torch.relu(x[:, None, :] + y[None, :, :])
    assert torch.equal(hidden.reshape(tokens * tokens, -1), 2 * torch.eye(tokens * tokens, dtype=torch.float64))
    weight = torch.zeros(tokens * tokens, tokens * tokens, dtype=torch.float64, requires_grad=True)
    logits = torch.nn.functional.linear(hidden, weight)
    torch.nn.functional.cross_entropy(logits.reshape(-1, tokens * tokens), coordinates).backward()
    assert torch.linalg.matrix_rank(weight.grad).item() == tokens * tokens - 1 > tokens

    length = Mono.of(length=1)
    graph = Graph(seq=length, uses=length)
    features = graph.dim("features", width=1, base_size=tokens * tokens)
    a, b = (graph.input(name, features, encoding="dense") for name in ("a", "b"))
    a.layout, b.layout = (("batch", length, 1, features), ("batch", 1, length, features))
    h = graph.act(graph.add(a, b, "joined"), "relu", "hidden")
    # An explicit use count lets construction finish; derivation must still validate the join's physical axes.
    graph.loss(graph.linear(h, features, "W", zero_init=True, uses=length, base_uses=tokens), pairwise=False)
    opt = ADAM if optimizer == "adam" else Chain(Orthogonal(rank="auto"))
    with pytest.raises(ValueError, match="position correspondence not derived"):
        derive_for(graph, opt)


def test_matching_position_axes_preserve_counts_through_feature_joins_and_attention():
    """Verified layouts survive primitives whose output features differ from their inputs'."""
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    features, doubled = graph.dim("features", width=1), graph.dim("doubled", width=1)
    x = graph.input("x", features, encoding="dense")
    scores = graph.contract(x, x, features, "scores")
    probs = graph.softmax(scores, "probs", mask="none")
    attended = graph.attend(probs, x, "attended")
    joined = graph.add(x, attended, "joined")
    concatenated = graph.concat([x, joined], (doubled,), "concatenated")
    assert scores.physical_layout == ("batch", length, length)
    assert attended.physical_layout == joined.physical_layout == x.physical_layout
    assert concatenated.physical_layout == ("batch", length, doubled)
    assert graph.position_count(concatenated) == length


@pytest.mark.xfail(strict=True, raises=ValueError, reason="position broadcast backward not carried (docs/todo.md)")
def test_a_position_broadcast_operand_derives_like_a_fixed_length_control():
    """The broadcast operand's gradient sums over the T positions, which elementwise rules do not carry; its parameters
    must read as at fixed length."""
    actual, expected = _conditioned((4, 8)), _conditioned((4, 4))
    assert actual.issues == expected.issues == []
    for name, result in actual.params.items():
        assert result.grad == expected.params[name].grad
        assert result.mu == expected.params[name].mu


def _row(declared: Mono, select: bool, before: bool) -> Graph:
    """x at (T, T) positions with one row selected (else the T positions of one row), W before or after the row."""
    length = Mono.of(length=1)
    graph = Graph(seq=length, positions=declared)
    x = graph.input("x", graph.dim("features"), encoding="dense")
    x.layout = ("batch", length, length, *x.dims) if select else ("batch", length, *x.dims)
    hidden = graph.dim("hidden", width=1)
    h = graph.linear(x, hidden, "W") if before else x
    if select:
        h = graph.slice(h, h.dims, "row", position_index=(1, 0))
    h = graph.act(h if before else graph.linear(h, hidden, "W"), "relu", "h")
    graph.loss(graph.linear(h, graph.dim("classes"), "readout"))
    return graph


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("declared", [Mono.of(length=1), Mono.of(length=Fraction(1, 2))])
def test_a_selected_row_keeps_the_declared_correlation_like_a_row_input(declared, before, gradient_scale):
    """Under the explicit uniform covariance premise, a subset keeps its correlation 1 / P_eff, so one row
    of T^2 positions reads min(T, P_eff) independent ones, as an input of that row's T positions; averaging the T^2
    down to T (the merge law) would leave one. W after the row reads its positions, W before it the ones its gradient
    reaches."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    actual = derive_for(_row(declared, True, before), ADAM, assumptions)
    expected = derive_for(_row(declared, False, before), ADAM, assumptions)
    assert actual.issues == expected.issues
    for name in ("W", "readout"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("before", [False, True])
def test_row_transport_states_the_covariance_premise_a_global_effective_count_cannot_prove(before, gradient_scale):
    """x_ij=z_i and equicorrelated data both have P_eff=T globally, but a selected row of the former has P_eff=1."""
    length = 8
    positions = [(i, j) for i in range(length) for j in range(length)]
    # Unit variances; two entries have covariance one exactly when their independent row sources coincide.
    covariance_sum = sum(i == k for i, j in positions for k, l in positions)
    assert Fraction(len(positions) ** 2, covariance_sum) == length
    row = [(0, j) for j in range(length)]
    assert Fraction(len(row) ** 2, sum(i == k for i, j in row for k, l in row)) == 1

    assumptions = Assumptions(gradient_scale=gradient_scale)
    declared = Mono.of(length=1)
    actual = derive_for(_row(declared, True, before), ADAM, assumptions)
    premise, = (s for s in actual.stated if s.name == "uniform position-covariance transport")
    assert "W" in premise.statement and "readout" in premise.statement
    assert "common nonnegative off-diagonal covariance" in premise.statement
    assert "selected subset (including gradient support)" in premise.statement
    assert "x_ij = z_i" in premise.statement and "violates" in premise.statement
    control = derive_for(_row(declared, False, before), ADAM, assumptions)
    assert all(s.name != premise.name for s in control.stated)


@pytest.mark.parametrize("query_power,key_power", [(2, 1), (1, 2)])
@pytest.mark.parametrize("given", [False, True])
@pytest.mark.parametrize("raw", [False, True])
def test_a_rectangular_window_refuses_underived_query_coverage(query_power, key_power, given, raw):
    """Q=T^2,K=T,w=4 reaches Theta(T) queries, not all Q; supplying per-row counts cannot prove coverage."""
    queries, keys = Mono.of(length=query_power), Mono.of(length=key_power)
    graph = Graph(seq=queries)
    width = graph.dim("width", width=1)
    x, memory = (graph.input(name, width, encoding="dense") for name in ("x", "memory"))
    memory.layout = ("batch", keys, width)
    q = graph.linear(x, width, "query")
    k, v = (graph.linear(memory, width, name) for name in ("key", "value"))
    if raw:
        scores = graph.input("scores", width, encoding="dense")
        scores.layout = ("batch", queries, keys, width)
    else:
        scores = graph.contract(q, k, over=width, name="scores", keys=keys, queries=queries)
    scores = graph.gain(scores, "temperature", ())
    counts = {"keys": ONE, "queries": ONE} if given else {}
    with pytest.raises(ValueError, match="rectangular window coverage not derived"):
        masked = graph.keymask(scores, "window", "window", count=4, **counts)
        probs = graph.sink_softmax(masked, "probs", mask="none")
        graph.loss(graph.linear(graph.attend(probs, v, "attended"), graph.dim("out"), "readout"))
        bind(graph)


def test_a_pair_support_reader_refuses_key_coverage_greater_than_the_key_set():
    from tensor_engine.primitives.base import PairCounts, pair_support

    keys, queries = Mono.of(length=1), Mono.of(length=2)
    graph = Graph(seq=queries)
    feature = graph.dim("feature")
    q, k = (graph.input(name, feature, encoding="dense") for name in ("q", "k"))
    k.layout = ("batch", keys, feature)
    scores = graph.contract(q, k, over=feature, name="scores", keys=keys, queries=queries)
    with pytest.raises(ValueError, match="mask coverage not derived"):
        pair_support(PairCounts(ONE, ONE), scores)


@pytest.mark.parametrize("graph_power", [1, 2, 3])
@pytest.mark.parametrize("query_power,key_power,block_power,visible_power", [(1, 2, 0, 1), (2, 1, 0, 1), (2, 2, 1, 1)])
def test_block_visibility_uses_physical_queries_and_caps_at_physical_keys(
        graph_power, query_power, key_power, block_power, visible_power):
    from tensor_engine.primitives.base import masked_support
    from tensor_engine.primitives import of
    from tensor_engine.primitives.keymask import visible as executed_visibility

    query_count, key_count, block_size = 8 ** query_power, 8 ** key_power, 2 * 8 ** block_power
    shown = executed_visibility("blocks", query_count, key_count, block=block_size)
    assert shown.tolist() == [[k < q // block_size for k in range(key_count)] for q in range(query_count)]

    queries, keys = Mono.of(length=query_power), Mono.of(length=key_power)
    visible = Mono.of(length=visible_power)
    graph = Graph(seq=Mono.of(length=graph_power))
    features = graph.dim("features", width=1)
    q, k = (graph.input(name, features, encoding="dense") for name in ("q", "k"))
    q.layout, k.layout = (("batch", queries, features), ("batch", keys, features))
    scores = graph.gain(graph.contract(q, k, features, "scores"), "temperature", ())
    block = graph.dim("block", length=block_power, base_size=2)
    masked = graph.keymask(scores, "masked", "blocks", block=block)
    graph.loss(masked, pairwise=True)
    bind(graph)
    assert masked.producer.attrs["keys"] == visible
    assert masked.producer.attrs["queries"] == queries
    support = masked_support(masked, graph.position_count(masked))
    assert support.share == support.keys == visible - keys
    assert support.queries == ONE
    assert scores.producer.attrs["loss_ratio"] == visible
    premise, = of(masked.producer).stated(masked.producer)
    assert premise.name == "nonempty block-mask coverage"
    assert "Q >= 2 r" in premise.statement and "K >= 1" in premise.statement
    actual = derive_for(graph, ADAM)
    assert premise in actual.stated


@pytest.mark.parametrize("recorded", [True, False])
def test_a_block_mask_without_a_contraction_requires_physical_query_key_axes(recorded):
    graph = Graph(seq=Mono.of(length=2))
    scores = graph.input("scores", graph.dim("head"), encoding="dense")
    block = graph.dim("block", base_size=2)
    if not recorded:
        scores.layout = None
    with pytest.raises(ValueError, match="block mask coverage not derived.*no query/key axes"):
        graph.keymask(scores, "masked", "blocks", block=block)
    scores.layout = ("batch", Mono.of(length=1), Mono.of(length=2), *scores.dims)
    masked = graph.keymask(scores, "masked", "blocks", block=block)
    assert masked.producer.attrs["keys"] == masked.producer.attrs["queries"] == Mono.of(length=1)


@pytest.mark.parametrize("declared", ["keys", "queries"])
def test_explicit_block_counts_cannot_replace_physical_coverage(declared):
    length = Mono.of(length=1)
    graph = Graph(seq=length * 2)
    features = graph.dim("features")
    q, k = (graph.input(name, features, encoding="dense") for name in ("q", "k"))
    q.layout = ("batch", length, features)
    scores = graph.contract(q, k, features, "scores")
    with pytest.raises(ValueError, match="block mask coverage not derived: declared counts"):
        graph.keymask(scores, "masked", "blocks", block=graph.dim("block", base_size=2),
                      **{declared: length * 2})


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_mask_counts_do_not_certify_a_window_block_intersection(reverse):
    """Both masks have Theta(T) pairs separately; their intersection has exactly three pairs for T>=5."""
    for length in (5, 8, 32):
        pairs = {(q, k) for q in range(length) for k in range(length)
                 if k <= q and q - k < 4 and k < q // 2}
        assert pairs == {(2, 0), (3, 0), (4, 1)}
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    width, block = graph.dim("width", width=1), graph.dim("block", base_size=2)
    x = graph.input("x", width, encoding="dense")
    q, k, v = (graph.linear(x, width, name) for name in ("query", "key", "value"))
    scores = graph.gain(graph.contract(q, k, over=width, name="scores"), "temperature", ())
    masks = [("window", {"count": 4}), ("blocks", {"block": block})]
    if reverse:
        masks.reverse()
    first, second = masks
    masked = graph.keymask(scores, "first", first[0], **first[1])
    with pytest.raises(ValueError, match="mask intersection not derived"):
        masked = graph.keymask(masked, "second", second[0], **second[1])
        probs = graph.sink_softmax(masked, "probs", mask="none")
        graph.loss(graph.linear(graph.attend(probs, v, "attended"), graph.dim("out"), "readout"))
        bind(graph)


@pytest.mark.parametrize("share", [Mono.of(length=-1), ONE])
def test_equal_reach_summaries_without_a_common_mask_witness_refuse_intersection(share):
    from tensor_engine.positions import Reach

    if share != ONE:
        with pytest.raises(ValueError, match="overlap is not derived"):
            Reach(share, ONE, ONE).within(Reach(share, ONE, ONE), "equal counts")
    with pytest.raises(ValueError, match="overlap is not derived"):
        Reach(share, ONE, ONE, frozenset({object()})).within(
            Reach(share, ONE, ONE, frozenset({object()})), "different masks")
    witness = frozenset({object()})
    reached = Reach(share, ONE, ONE, witness)
    assert reached.within(Reach(share, ONE, ONE, witness), "same mask") == reached


def _windowed(length: Mono, explicit: bool = False) -> Graph:
    """Attention with a learned temperature on the scores and a fixed window of keys per query."""
    graph = Graph(seq=length)
    width, head = graph.dim("w", width=1), graph.dim("head", width=1)
    x = graph.input("x", width, encoding="dense")
    q, k, v = (graph.linear(x, head, name) for name in ("W_q", "W_k", "W_v"))
    scores = graph.gain(graph.contract(q, k, over=head, name="scores"), "temperature", ())
    counts = {"keys": ONE, "queries": ONE} if explicit else {}
    probs = graph.softmax(graph.keymask(scores, "window", "window", count=4, **counts), "probs", mask="none")
    graph.loss(graph.linear(graph.attend(probs, v, "attended"), graph.dim("out"), "W_o"))
    return graph


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("explicit", [False, True])
def test_a_temperature_before_a_fixed_window_reads_like_at_a_fixed_length(gradient_scale, explicit):
    """Only the T w visible score pairs send the temperature a gradient: over the T queries the loss averages, its use
    is Theta(1) loss positions, as at a fixed length, not the T^2 pairs it runs at."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    growing, fixed = _windowed(Mono.of(length=1), explicit), _windowed(Mono(), explicit)
    bind(growing)
    assert growing.tensors["temperature"].producer.attrs["loss_ratio"] == ONE
    actual, expected = derive_for(growing, ADAM, assumptions), derive_for(fixed, ADAM, assumptions)
    assert actual.issues == expected.issues
    for name in ("temperature", "W_q", "W_k", "W_v", "W_o"):
        assert actual.params[name].grad == expected.params[name].grad
        assert actual.params[name].mu == expected.params[name].mu
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)


def _uncontracted(length: Mono) -> Graph:
    """A learned temperature on pair scores no contraction counts (a graph input), windowed, softmaxed and attended."""
    graph = Graph(seq=length)
    head = graph.dim("head", width=1)
    scores = graph.input("scores", head, encoding="dense")
    scores.layout = ("batch", length, length, head)
    values = graph.input("values", head, encoding="dense")
    masked = graph.keymask(graph.gain(scores, "temperature", ()), "window", "window", count=4)
    graph.loss(graph.linear(graph.attend(graph.softmax(masked, "probs", mask="none"), values, "attended"),
                            graph.dim("out"), "W_o"))
    return graph


def test_a_mask_over_uncontracted_scores_at_fixed_positions_reaches_them_all():
    """At a fixed count every shown support is Theta(all) of it, with no contraction to count it out of; at a growing
    one the mask's share needs the scores' pair counts, so it refuses."""
    fixed = _uncontracted(Mono())
    bind(fixed)
    assert fixed.tensors["temperature"].producer.attrs["loss_ratio"] == ONE
    with pytest.raises(ValueError, match="have no contraction to count them out of"):
        bind(_uncontracted(Mono.of(length=1)))


def _paired(token: bool, pairwise: bool) -> Graph:
    """h = W x read by a token readout loss and / or a pairwise objective contract(h, h) over T queries and keys."""
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    h = graph.linear(graph.input("x", graph.dim("features"), encoding="dense"), graph.dim("hidden", width=1), "W")
    if token:
        graph.loss(graph.linear(h, graph.dim("classes"), "readout"))
    if pairwise:
        graph.loss(graph.contract(h, h, over=h.dims, name="scores", keys=length, queries=length), pairwise=True)
    return graph


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_a_pairwise_fixed_window_counts_its_physical_queries_like_a_fixed_length(optimizer, gradient_scale):
    from tensor_engine.positions import loss_count
    from tensor_engine.primitives.base import own_counts

    def windowed(length):
        graph = Graph(seq=length)
        features = graph.dim("features", base_size=8)
        x = graph.input("x", features, encoding="dense")
        selected = graph.slice(x, x.dims, "selected", position_index=(1, slice(0, 4)))
        scores = graph.contract(selected, selected, over=features, name="scores")
        graph.loss(graph.gain(scores, "temperature", ()), pairwise=True)
        assert own_counts(scores.producer).queries == own_counts(scores.producer).keys == ONE
        assert loss_count(graph, graph.loss_inputs[0]) == ONE
        return graph

    actual, fixed = windowed(Mono.of(length=1)), windowed(ONE)
    assumptions = Assumptions(gradient_scale=gradient_scale)
    derived, control = (derive_for(g, optimizer, assumptions) for g in (actual, fixed))
    assert derived.issues == control.issues == []
    assert actual.tensors["temperature"].producer.attrs["loss_ratio"] == ONE
    assert derived.params["temperature"].grad == control.params["temperature"].grad
    assert derived.params["temperature"].mu == control.params["temperature"].mu
    assert parameterize(derived, optimizer) == parameterize(control, optimizer)


@pytest.mark.parametrize("axis", ["keys", "queries", "key_count"])
def test_a_contraction_refuses_counts_inconsistent_with_its_operands(axis):
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    features = graph.dim("features")
    x = graph.input("x", features, encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, slice(0, 4)))
    with pytest.raises(ValueError, match="contraction position count inconsistent"):
        graph.contract(selected, selected, features, "scores", **{axis: length})


@pytest.mark.parametrize("sink", [False, True])
def test_attention_readers_inherit_operand_pair_counts_after_selection(sink):
    graph = Graph(seq=Mono.of(length=1))
    features = graph.dim("features")
    x = graph.input("x", features, encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, slice(0, 4)))
    scores = graph.contract(selected, selected, features, "scores")
    weigh = graph.sink_softmax if sink else graph.softmax
    probs = weigh(scores, "probs")
    assert probs.producer.attrs["keys"] == probs.producer.attrs["queries"] == ONE


def test_a_pairwise_objective_averages_over_its_queries_like_a_token_loss():
    """The executed mean of a pairwise objective (a cross-entropy over each query's keys) runs over its T queries, the
    token loss's count: W reads the two losses' means as one, and the pairwise one alone as the token one alone."""
    ratios = {}
    for token, pairwise in ((True, False), (False, True), (True, True)):
        graph = _paired(token, pairwise)
        bind(graph)
        ratios[token, pairwise] = graph.tensors["W"].producer.attrs["loss_ratio"]
    assert ratios[False, True] == ratios[True, True] == ratios[True, False]


def test_the_executed_mean_divides_by_the_engines_loss_count():
    """`validate._loss_positions` and `positions.loss_count` read one definition: each loss's queries or positions."""
    from tensor_engine.positions import loss_count
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _inputs, _loss_positions

    graph, batch, seq = _paired(True, True), 2, 5
    d = derive_for(graph, ADAM)
    shape = Shape({"features": 4, "hidden": 8, "classes": 3}, {"width": 1.0}, {})
    logits, _ = GraphModel(graph, d, parameterize(d, ADAM), shape)(None, inputs=_inputs(graph, shape, batch, seq))
    assert [_loss_positions(graph, t, y, batch) for t, y in zip(graph.loss_inputs, logits)] == [seq, seq]
    assert [loss_count(graph, t) for t in graph.loss_inputs] == [graph.seq, graph.seq]


def _heads(averaged: bool) -> Graph:
    """iid x (B, T, H, F), H = T, averaged over T (else x (B, 1, H, F) at the mean's scale T^-1/2), read by W over F
    alone at each of the H heads, summed over them into the loss."""
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    heads, features = graph.dim("heads", length=1), graph.dim("features", width=1)
    x = graph.input("x", (heads, features), encoding="dense")
    x.layout = ("batch", length if averaged else ONE, heads, features)
    if not averaged:
        x = graph.scale(x, Mono.of(length=Fraction(-1, 2)), "scaled")
    mean = graph.position_reduce(x, "mean", keepdim=False)
    out = graph.dim("out", width=1)
    graph.loss(graph.feature_reduce(graph.linear(mean, out, "W", over=(features,)), (heads,), (out,), "summed", "sum",
                                    axes=(1,), keepdim=False))
    return graph


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_independent_broadcast_heads_survive_the_mean_over_positions(gradient_scale):
    """The H heads W is broadcast over are independent coordinates, not the averaged positions: transporting the
    declared P_eff through the mean leaves them, as at an input that has no positions to average."""
    from tensor_engine.positions import effective_positions

    assumptions = Assumptions(gradient_scale=gradient_scale)
    graphs = _heads(True), _heads(False)
    actual, expected = (derive_for(graph, ADAM, assumptions) for graph in graphs)
    assert actual.issues == expected.issues
    heads = graphs[1].dims["heads"].size
    assert [effective_positions(g.tensors["W"].producer, g.positions) for g in graphs] == [heads, heads]
    assert actual.params["W"].grad == expected.params["W"].grad
    assert actual.params["W"].mu == expected.params["W"].mu
    assert parameterize(actual, ADAM) == parameterize(expected, ADAM)


def _causal_cross(memory: Mono, sink: bool, *, explicit: bool = False) -> Graph:
    """T queries over ``memory`` physical keys with default causal normalization (optionally declared)."""
    length = Mono.of(length=1)
    graph = Graph(seq=length)
    width, head = graph.dim("w", width=1), graph.dim("head", width=1)
    x = graph.input("x", width, encoding="dense")
    source = graph.input("memory", width, encoding="dense")
    source.layout = ("batch", memory, width)
    q, k, v = (graph.linear(s, head, name) for s, name in ((x, "W_q"), (source, "W_k"), (source, "W_v")))
    scores = graph.gain(graph.contract(q, k, over=head, name="scores", keys=memory, queries=length), "temperature", ())
    weigh = graph.sink_softmax if sink else graph.softmax
    probs = weigh(scores, "probs", mask="causal", keys=length if explicit else None)
    graph.loss(graph.linear(graph.attend(probs, v, "attended"), graph.dim("out"), "W_o"))
    return graph


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_a_causal_softmax_reaches_only_the_keys_its_rows_see(sink, gradient_scale, optimizer):
    """Query i sees keys j <= i: of T^2 memory keys the first T get a gradient, T^2 / 2 of the T^3 score pairs; the
    temperature and all projections derive as over those T keys, including W_q's backward sum."""
    from tensor_engine import rules

    length = Mono.of(length=1)
    assumptions = Assumptions(gradient_scale=gradient_scale)
    graphs = _causal_cross(length + length, sink), _causal_cross(length, sink)
    for graph in graphs:
        bind(graph)
    for name in ("temperature", "W_q", "W_k", "W_v", "W_o"):
        actual, expected = (graph.tensors[name].producer.attrs for graph in graphs)
        assert (actual["loss_ratio"], actual["position_ratio"]) == (expected["loss_ratio"], expected["position_ratio"])
    contractions = [graph.tensors["scores"].producer for graph in graphs]
    assert [op.attrs["keys"] for op in contractions] == [length, length]
    assert contractions[0].own_pairs.keys == length + length
    # Isolate the aligned and independent contraction readings from the surrounding derivation.
    assert rules.backward(contractions[0], [ONE, ONE], ONE, None, ONE, assumptions) == \
        rules.backward(contractions[1], [ONE, ONE], ONE, None, ONE, assumptions)
    actual, expected = (derive_for(graph, optimizer, assumptions) for graph in graphs)
    assert actual.issues == expected.issues
    for name in actual.params:
        assert actual.params[name].grad == expected.params[name].grad, name
        assert actual.params[name].mu == expected.params[name].mu, name
    assert parameterize(actual, optimizer) == parameterize(expected, optimizer)


@pytest.mark.parametrize("sink", [False, True])
def test_default_causal_normalization_counts_visible_keys_and_retains_physical_keys(sink):
    """Zero scores average i+1 independent values, regardless of the unreachable physical memory suffix."""
    import torch
    from types import SimpleNamespace
    from tensor_engine import rules
    from tensor_engine.primitives import of

    length = Mono.of(length=1)
    graph = _causal_cross(length + length, sink)
    declared = _causal_cross(length + length, sink, explicit=True)
    for name in ("probs", "attended"):
        op = graph.tensors[name].producer
        assert op.attrs["keys"] == length
        assert op.attrs["queries"] == length
        assert op.attrs == declared.tensors[name].producer.attrs
    scores = graph.tensors["scores"]
    assert scores.producer.own_pairs.keys == length + length
    assert scores.physical_layout == ("batch", length, length + length)
    probs = graph.tensors["probs"].producer
    bounds = []
    ctx = SimpleNamespace(regime=lambda *args: None,
                          require_le=lambda value, bound, why: bounds.append((value, bound)))
    p = rules.ParamScales(ONE, ONE) if sink else None
    assert rules.forward(probs, [ONE], p, ctx) == [-length]
    assert bounds and all(value.le(bound) for value, bound in bounds)

    # An orthonormal value basis gives the exact row variance for independent unit-variance values.
    queries, keys = 4, 16
    weights = of(probs).run(probs, [torch.zeros(1, queries, keys)], torch.tensor(0.0) if sink else None, None)
    values = torch.eye(keys).unsqueeze(0)
    output = of(graph.tensors["attended"].producer).run(
        graph.tensors["attended"].producer, [weights, values], None, None)
    visible = torch.arange(1, queries + 1, dtype=weights.dtype)
    expected = visible / (visible + int(sink)).square()
    torch.testing.assert_close(output.square().sum(-1)[0], expected)
    assert torch.equal(weights[:, :, queries:], torch.zeros_like(weights[:, :, queries:]))


@pytest.mark.parametrize("sink", [False, True])
def test_explicit_causal_normalization_cannot_count_unreachable_keys(sink):
    graph = _causal_cross(Mono.of(length=2), sink)
    weigh = graph.sink_softmax if sink else graph.softmax
    with pytest.raises(ValueError, match="causal normalization counts contradict physical coverage"):
        weigh(graph.tensors["scores"], "wrong", mask="causal", keys=Mono.of(length=2))


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("unrestricted_first", [False, True])
def test_causal_and_unrestricted_readers_union_their_contraction_counts(sink, unrestricted_first):
    """A causal reader narrows its own read; another reader still needs the whole physical memory."""
    length = Mono.of(length=1)
    memory = length + length
    graph = Graph(seq=length)
    features = graph.dim("features", width=1)
    query = graph.input("query", features, encoding="dense")
    source = graph.input("source", features, encoding="dense")
    source.layout = ("batch", memory, features)
    scores = graph.contract(query, source, over=features, name="scores", keys=memory)
    weigh = graph.sink_softmax if sink else graph.softmax
    for mask in (("none", "causal") if unrestricted_first else ("causal", "none")):
        probs = weigh(scores, f"{mask}_probs", mask=mask, keys=memory if mask == "none" else length)
        graph.loss(graph.attend(probs, source, f"{mask}_out"))
    assert scores.producer.own_pairs.keys == memory
    assert scores.producer.attrs["keys"] == memory
    assert scores.producer.attrs["queries"] == length


@pytest.mark.parametrize("sink", [False, True])
def test_a_causal_reader_refuses_incomparable_query_and_key_counts(sink):
    graph = Graph(seq=Mono.of(queries=1))
    features = graph.dim("features", width=1)
    queries = graph.input("queries", features, encoding="dense")
    keys = graph.input("keys", features, encoding="dense")
    keys.layout = ("batch", Mono.of(keys=1), features)
    scores = graph.contract(queries, keys, features, "scores", keys=Mono.of(keys=1))
    weigh = graph.sink_softmax if sink else graph.softmax
    with pytest.raises(ValueError, match="causal read pair counts not derived"):
        weigh(scores, "probs", mask="causal")


def _ranked(length: Mono, select: bool, index=0) -> Graph:
    """A growing square W (uses T per step) before a one-position selection (else read at every position)."""
    graph = Graph(seq=length, uses=length)
    d_in, d, out = graph.dim("in", base_size=8), graph.dim("d", width=1, base_size=64), graph.dim("out", base_size=8)
    h = graph.linear(graph.input("x", d_in, encoding="dense"), d, "W", base_uses=16)
    if select:
        h = graph.slice(h, h.dims, "selected", position_index=(1, index))
    graph.loss(graph.linear(graph.act(h, "relu", "h"), out, "head", base_uses=1 if select else 16))
    return graph


def test_the_rank_reading_counts_only_the_terms_a_loss_gradient_reaches():
    """After a one-position selection one of W's T outer products per example is nonzero: its terms read as at a fixed
    length, whose count at the base is unrecorded, so rank "auto" refuses; read at every position it reads them."""
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry

    optimizer = Chain(Orthogonal(rank="auto"))
    selected, fixed = _ranked(Mono.of(length=1), True), _ranked(Mono(), True)
    for graph in (selected, fixed):
        bind(graph)
    assert param_geometry(selected)["W"].uses == param_geometry(fixed)["W"].uses
    with pytest.raises(ValueError, match="loss gradient has narrowed support has no base count"):
        derive_for(selected, optimizer)
    derive_for(_ranked(Mono.of(length=1), False), optimizer)


def test_a_mean_before_a_readout_refuses_automatic_rank_despite_full_support():
    """Every token's cotangent is the same: W's gradient is g mean(x)^T, with rank one at batch one."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    length = Mono.of(width=Fraction(1, 2))
    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=64)
    hidden = graph.dim("hidden", width=1, base_size=64)
    classes = graph.dim("classes", base_size=8)
    h = graph.linear(graph.input("x", incoming, encoding="dense"), hidden, "W", base_uses=16)
    pooled = graph.position_reduce(h, "mean")
    graph.loss(graph.linear(pooled, classes, "readout", base_uses=1))
    # A caller inspecting geometry before bind must not regain the discarded rank permission.
    assert param_geometry(graph)["W"].rank_uses is False
    bind(graph)
    geometry = param_geometry(graph)["W"]
    assert h.producer.attrs["reached"] == ONE
    assert h.producer.attrs["reached_base_full"] is True
    assert geometry.uses == length and geometry.base_uses == 16
    with pytest.raises(ValueError, match="rank 'auto': reached positions do not establish independent cotangent"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"incoming": 64, "hidden": 64, "classes": 8}, {}, {})).double()
    inputs = torch.randn(1, 16, 64, dtype=torch.float64)
    logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
    _mean_loss(graph, logits, torch.tensor([2]), 1).backward()
    g = rec["mean"][0].grad
    torch.testing.assert_close(rec["W"][0].grad, g[:, None, :].expand_as(rec["W"][0]) / 16)
    expected = model.factor(h.producer) * model.use_multiplier(h.producer) * torch.outer(g[0], inputs[0].mean(0))
    torch.testing.assert_close(model.params["W__0"].grad, expected)
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == 1


@pytest.mark.parametrize("operation", ["mean", "sum", "table"])
def test_position_reductions_never_certify_automatic_rank_terms(operation):
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry

    graph = Graph()
    features = graph.dim("features", width=1, base_size=64)
    h = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=16)
    options = {"table": ((1,) * 16,)} if operation == "table" else {}
    pooled = graph.position_reduce(h, "pooled", operation=operation, **options)
    graph.loss(graph.linear(pooled, graph.dim("classes", base_size=8), "readout", base_uses=1))
    bind(graph)
    geometry = param_geometry(graph)["W"]
    assert h.producer.attrs["reached_base_full"] is True
    assert geometry.base_uses == 16 and geometry.rank_uses is False
    with pytest.raises(ValueError, match="rank 'auto': reached positions do not establish independent cotangent"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))


def test_full_support_cannot_restore_a_discarded_rank_permission():
    from dataclasses import replace
    from tensor_engine.positions import FULL, Reach, union

    support = Reach.of(ONE)
    assert support.base_full is True and support.rank_uses is False
    assert support.within(FULL, "support").rank_uses is False
    assert FULL.within(support, "support").rank_uses is False
    assert union(support, FULL, "branches").rank_uses is False
    assert union(FULL, support, "branches").rank_uses is False
    assert replace(FULL, rank_uses=False).within(FULL, "support").rank_uses is False


def test_a_hand_built_geometry_does_not_certify_rank_uses_by_default():
    from tensor_engine.calculus import Orthogonal, read_rank
    from tensor_engine.param_geometry import ParamGeometry

    geometry = ParamGeometry(Mono.of(width=1), Mono.of(width=1),
                             base_fan_in=64, base_fan_out=64, base_uses=16)
    with pytest.raises(ValueError, match="no rank-use certificate"):
        read_rank(geometry, Orthogonal())


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
def test_a_fixed_count_selection_cannot_reuse_the_unselected_rank_base(length):
    """One selected token gives one outer product, even when both position-count exponents are zero."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=8)
    hidden = graph.dim("hidden", width=1, base_size=8)
    classes = graph.dim("classes", base_size=8)
    x = graph.input("x", incoming, encoding="dense")
    h = graph.linear(x, hidden, "W", base_uses=16)
    selected = graph.slice(h, h.dims, "selected", position_index=(1, 0))
    graph.loss(graph.linear(selected, classes, "readout", base_uses=1))
    bind(graph)
    geometry = param_geometry(graph)["W"]
    assert geometry.uses == ONE
    assert geometry.base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    # Execute with Adam's non-rank-dependent derivation to check the premise behind the refusal.
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"incoming": 8, "hidden": 8, "classes": 8}, {}, {}))
    inputs = torch.randn(1, 16, 8)
    logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
    _mean_loss(graph, logits, torch.tensor([0]), 1).backward()
    gradient = rec["W"][0].grad
    assert torch.equal(gradient[:, 1:], torch.zeros_like(gradient[:, 1:]))
    expected = model.factor(h.producer) * model.use_multiplier(h.producer) * torch.outer(gradient[0, 0], inputs[0, 0])
    weight = model.params["W__0"]
    torch.testing.assert_close(weight.grad, expected)
    assert torch.linalg.matrix_rank(weight.grad).item() == 1


def test_a_constant_fraction_selection_also_invalidates_the_rank_base():
    """A stride keeps the leading power even on a growing axis; it does not keep the recorded sixteen terms."""
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry

    graph = _ranked(Mono.of(length=1), True, slice(None, None, 2))
    bind(graph)
    assert graph.tensors["W"].producer.attrs["reached"] == ONE
    assert param_geometry(graph)["W"].base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
def test_a_skipping_unfold_cannot_reuse_the_unread_rank_base(length):
    """A size-one, stride-sixteen window reads one token at the base, giving W one outer product."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=8)
    hidden = graph.dim("hidden", width=1, base_size=8)
    taps = graph.dim("taps", base_size=1)
    classes = graph.dim("classes", base_size=8)
    x = graph.input("x", incoming, encoding="dense")
    h = graph.linear(x, hidden, "W", base_uses=16)
    windows = graph.unfold(h, (hidden, taps), "windows", {"kind": "tensor", "dimension": 1, "size": 1, "step": 16})
    graph.loss(graph.linear(windows, classes, "readout", base_uses=1))
    bind(graph)
    assert h.producer.attrs["reached_base_full"] is False
    assert param_geometry(graph)["W"].base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(
        {"incoming": 8, "hidden": 8, "taps": 1, "classes": 8}, {}, {}))
    inputs = torch.randn(1, 16, 8)
    logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
    _mean_loss(graph, logits, torch.tensor([[0]]), 1).backward()
    gradient = rec["W"][0].grad
    assert torch.equal(gradient[:, 1:], torch.zeros_like(gradient[:, 1:]))
    expected = model.factor(h.producer) * model.use_multiplier(h.producer) * torch.outer(gradient[0, 0], inputs[0, 0])
    torch.testing.assert_close(model.params["W__0"].grad, expected)
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == 1


@pytest.mark.parametrize("length", [ONE, Mono.of(length=1)])
def test_a_skipping_convolution_cannot_reuse_the_unread_rank_base(length):
    """A kernel-one, stride-sixteen convolution reaches one of W's sixteen base outer products."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", width=1, base_size=8)
    hidden = graph.dim("hidden", width=1, base_size=8)
    taps, classes = graph.dim("taps", base_size=1), graph.dim("classes", base_size=8)
    h = graph.linear(graph.input("x", incoming, encoding="dense"), hidden, "W", base_uses=16)
    channels = graph.reshape(h, h.dims, "channels", order=(0, 2, 1))
    skipped = graph.conv(channels, hidden, taps, "convolution", base_uses=1)
    skipped.producer.attrs["spatial"] = {"kernel_size": (1,), "stride": (16,)}
    skipped.layout = ("batch", hidden, ("conv", length, 1, 16, 0, 1))
    tokens = graph.reshape(skipped, skipped.dims, "tokens", order=(0, 2, 1))
    graph.loss(graph.linear(tokens, classes, "readout", base_uses=1))
    bind(graph)
    assert h.producer.attrs["reached_base_full"] is False
    assert param_geometry(graph)["W"].base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(
        {"incoming": 8, "hidden": 8, "taps": 1, "classes": 8}, {}, {}))
    inputs = torch.randn(1, 16, 8)
    logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
    _mean_loss(graph, logits, torch.tensor([[0]]), 1).backward()
    gradient = rec["W"][0].grad
    assert torch.equal(gradient[:, 1:], torch.zeros_like(gradient[:, 1:]))
    expected = model.factor(h.producer) * model.use_multiplier(h.producer) * torch.outer(gradient[0, 0], inputs[0, 0])
    torch.testing.assert_close(model.params["W__0"].grad, expected)
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == 1


@pytest.mark.parametrize("table_container", [list, tuple])
def test_a_zero_multiplier_table_refuses_an_unproved_gradient_support(table_container):
    """A deterministic position mask leaves one outer product; being entrywise cannot certify full coverage."""
    import torch
    from types import SimpleNamespace
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.primitives import of

    graph = Graph()
    features = graph.dim("features", width=1, base_size=8)
    h = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=16)
    masked = graph.scale(h, ONE, "masked")
    masked.producer.attrs["table_value"] = table_container([[[1.0]] + [[0.0]] * 15])
    graph.loss(graph.linear(masked, graph.dim("classes", base_size=8), "readout", base_uses=16))
    for read in (bind, lambda g: derive_for(g, Chain(Orthogonal(rank="auto")))):
        with pytest.raises(ValueError, match="multiplier gradient support not derived"):
            read(graph)

    inputs = torch.arange(1, 129, dtype=torch.float64).reshape(1, 16, 8)
    weight = torch.eye(8, dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(factor=lambda op: 1.0)
    hidden = of(h.producer).run(h.producer, [inputs], weight, ctx)
    hidden.retain_grad()
    of(masked.producer).run(masked.producer, [hidden], None, ctx).sum().backward()
    assert torch.equal(hidden.grad[:, 1:], torch.zeros_like(hidden.grad[:, 1:]))
    torch.testing.assert_close(weight.grad, torch.outer(hidden.grad[0, 0], inputs[0, 0]))
    assert torch.linalg.matrix_rank(weight.grad).item() == 1


@pytest.mark.parametrize("multiplier", [-2.0, 0.5])
def test_nonzero_multiplier_tables_preserve_the_incoming_gradient_support(multiplier):
    from tensor_engine.positions import FULL
    from tensor_engine.primitives import of

    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    op = graph.scale(x, ONE, "scaled").producer
    op.attrs["table_value"] = [[[multiplier]] * 16]
    assert of(op).gradient_share(op, 0, FULL, [ONE], ONE) is FULL


@pytest.mark.parametrize("per", ["coordinate", "example"])
def test_a_growing_dropout_ratio_refuses_the_unproved_gradient_support(per):
    from tensor_engine.calculus import Chain, Orthogonal

    length = Mono.of(length=1)
    graph = Graph(seq=length, uses=length)
    incoming = graph.dim("incoming", length=1, base_size=8)
    hidden = graph.dim("hidden", length=1, base_size=8)
    h = graph.linear(graph.input("x", incoming, encoding="dense"), hidden, "W", base_uses=16)
    dropped = graph.dropout(h, p=0.5, ratio=length, per=per, name="dropped")
    graph.loss(graph.linear(dropped, graph.dim("classes", base_size=8), "readout"))
    # q = 1/(1+T^2): coordinate masks leave only O(1) of Theta(T^2) entries; example masks drop whole steps.
    for optimizer in (ADAM, Chain(Orthogonal(rank="auto"))):
        with pytest.raises(ValueError, match="dropout gradient support not derived:.*keep probability vanish"):
            derive_for(graph, optimizer)


@pytest.mark.parametrize("ratio", [ONE, Mono.of(length=-1), None])
def test_bounded_dropout_ratios_keep_the_position_power_but_do_not_certify_base_terms(ratio):
    from tensor_engine.param_geometry import param_geometry

    graph = Graph(seq=Mono.of(length=1), uses=Mono.of(length=1))
    features = graph.dim("features", width=1, base_size=8)
    h = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=16)
    graph.loss(graph.dropout(h, p=0.5, ratio=ratio))
    bind(graph)
    assert h.producer.attrs["reached"] == ONE
    assert h.producer.attrs["reached_base_full"] is False
    assert param_geometry(graph)["W"].base_uses is None
    assert derive_for(graph, ADAM).issues == []


def test_zero_dropout_does_not_refuse_a_growing_unused_ratio():
    graph = Graph(seq=Mono.of(length=1))
    h = graph.linear(graph.input("x", graph.dim("features"), encoding="dense"), graph.dim("hidden", width=1), "W")
    graph.loss(graph.dropout(h, p=0, ratio=Mono.of(length=1)))
    bind(graph)
    assert h.producer.attrs["reached"] == ONE
    assert h.producer.attrs["reached_base_full"] is True


@pytest.mark.parametrize("column", [0, 7, 15])
def test_a_sparse_position_table_cannot_reuse_the_unread_rank_base(column):
    """One nonzero column reads one position: batch one's square-matrix gradient is one outer product."""
    import torch
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.param_geometry import param_geometry
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _mean_loss

    graph = Graph()
    incoming = graph.dim("incoming", width=1, base_size=8)
    hidden = graph.dim("hidden", width=1, base_size=8)
    x = graph.input("x", incoming, encoding="dense")
    h = graph.linear(x, hidden, "W", base_uses=16)
    table = (tuple(1 if j == column else 0 for j in range(16)),)
    graph.loss(graph.position_reduce(h, "selected", operation="table", table=table))
    bind(graph)
    assert h.producer.attrs["reached_base_full"] is False
    assert param_geometry(graph)["W"].base_uses is None
    with pytest.raises(ValueError, match="rank 'auto': unknown base.*narrowed support"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))

    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"incoming": 8, "hidden": 8}, {}, {}))
    inputs = torch.randn(1, 16, 8)
    logits, rec = model(None, record=True, retain_grad=True, inputs={"x": inputs})
    _mean_loss(graph, logits, torch.tensor([[0]]), 1).backward()
    gradient = rec["W"][0].grad
    unread = [j for j in range(16) if j != column]
    assert torch.equal(gradient[:, unread], torch.zeros_like(gradient[:, unread]))
    expected = model.factor(h.producer) * model.use_multiplier(h.producer) * torch.outer(
        gradient[0, column], inputs[0, column])
    torch.testing.assert_close(model.params["W__0"].grad, expected)
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == 1


def test_table_coverage_uses_the_union_of_nonzero_columns():
    """Complementary rows cover all columns; selecting one row loses the full-base certificate again."""
    from tensor_engine.param_geometry import param_geometry

    for selected in (False, True):
        graph = Graph()
        features = graph.dim("features", width=1, base_size=8)
        h = graph.linear(graph.input("x", features, encoding="dense"), features, "W", base_uses=16)
        table = tuple(tuple(int(j % 2 == i) for j in range(16)) for i in range(2))
        pooled = graph.position_reduce(h, "pooled", operation="table", table=table)
        if selected:
            pooled = graph.slice(pooled, pooled.dims, "selected", position_index=(1, 0))
        graph.loss(pooled)
        bind(graph)
        assert h.producer.attrs["reached_base_full"] is (not selected)
        assert param_geometry(graph)["W"].base_uses == (None if selected else 16)


def _uncontracted_causal(positions: tuple, mask: str, sink: bool = False, queries: Mono | None = None) -> Graph:
    """A temperature on logits no contraction forms, laid out (batch, *positions, head), under ``mask``."""
    graph = Graph(seq=Mono.of(length=1), uses=Mono.of(length=1))
    head = graph.dim("head", width=1, base_size=8)
    scores = graph.input("scores", head, encoding="dense")
    scores.layout = ("batch", *positions, head)
    values = graph.linear(graph.input("values", head, encoding="dense"), head, "W_v", base_uses=16)
    weigh = graph.sink_softmax if sink else graph.softmax
    probs = weigh(graph.gain(scores, "temperature", ()), "probs", mask=mask, queries=queries)
    graph.loss(graph.linear(graph.attend(probs, values, "attended"), graph.dim("out", base_size=8), "W_o", base_uses=2))
    return graph


@pytest.mark.parametrize("sink", [False, True])
def test_causal_rows_over_logits_no_contraction_forms_reach_them_all(sink):
    """Physical T x T scores normalize over keys and execute attend at unequal T and H, for both softmax variants."""
    import torch
    from tensor_engine.torch_model import GraphModel, Shape

    length = Mono.of(length=1)
    ratios = []
    for mask in ("causal", "none"):
        graph = _uncontracted_causal((length, length), mask, sink)
        bind(graph)
        ratios.append({k: graph.tensors["temperature"].producer.attrs[k] for k in ("loss_ratio", "position_ratio")})
        d = derive_for(graph, ADAM)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"head": 8, "out": 8}, {}, {}))
        (logits,), rec = model(None, record=True, inputs={"scores": torch.randn(1, 16, 16, 8),
                                                       "values": torch.randn(1, 16, 8)})
        assert logits.shape == (1, 16, 8)
        probabilities = rec["probs"][0]
        if mask == "causal":
            hidden = torch.ones(16, 16, dtype=torch.bool).triu(1)
            assert torch.equal(probabilities[:, hidden], torch.zeros_like(probabilities[:, hidden]))
        mass = probabilities.sum(dim=2)
        if sink:
            assert ((mass > 0) & (mass < 1)).all()
        else:
            torch.testing.assert_close(mass, torch.ones_like(mass))
    assert ratios[0] == ratios[1]


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_refuses_a_key_axis_without_physical_query_rows(sink, mask):
    """(B,T,H) is not shared (B,Q,T,H) scores: the executor otherwise mistakes H=8 for keys when T=16."""
    from tensor_engine.calculus import Chain, Orthogonal

    for read in (bind, lambda graph: derive_for(graph, Chain(Orthogonal(rank="auto")))):
        with pytest.raises(ValueError, match="softmax physical query/key axes not derived"):
            read(_uncontracted_causal((Mono.of(length=1),), mask, sink))


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("mask", ["causal", "none"])
def test_softmax_execution_refuses_to_treat_features_as_keys(sink, mask):
    import torch
    from tensor_engine.primitives import of

    graph = _uncontracted_causal((Mono.of(length=1),), mask, sink)
    op = graph.tensors["probs"].producer
    with pytest.raises(ValueError, match="softmax physical query/key axes not derived"):
        of(op).run(op, [torch.randn(1, 16, 8)], torch.zeros(8) if sink else None, None)


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("queries", [None, ONE])
def test_a_causal_softmax_over_logits_with_a_fixed_query_axis_refuses(sink, queries):
    """Raw scores (B, 2, T, H): the executed causal rows (dims 1, 2) reach three pairs and the first two keys, not every
    key. Their T positions equal the softmax's T keys, as one-per-key logits' do, so only the layout's query axis tells
    them apart."""
    reason = "query axis" if queries is None else "with no contraction, which keys its readers reach is not derived"
    with pytest.raises(ValueError, match=reason):
        bind(_uncontracted_causal((2, Mono.of(length=1)), "causal", sink, queries))
    from tensor_engine.calculus import Chain, Orthogonal
    with pytest.raises(ValueError, match=reason):
        derive_for(_uncontracted_causal((2, Mono.of(length=1)), "causal", sink, queries), Chain(Orthogonal(rank="auto")))


def test_causal_support_requires_query_axes_even_when_the_total_count_is_fixed():
    """Equal total powers, including zero, cannot recover missing physical axes."""
    from tensor_engine.primitives.softmax import logit_support

    graph = _uncontracted_causal((ONE, ONE), "causal")
    graph.tensors["scores"].layout = None
    graph.tensors["temperature"].layout = None
    with pytest.raises(ValueError, match="establishes no query axis"):
        logit_support(graph.tensors["probs"].producer, ONE)


def _masked_scores(pairwise: bool | None) -> Graph:
    """Raw (B, T, T, H) scores at a fixed T, a learned gain and a key window, read by a loss declared ``pairwise``."""
    graph = Graph()
    heads = graph.dim("heads", width=1)
    scores = graph.input("scores", heads, encoding="dense")
    scores.layout = ("batch", ONE, ONE, heads)
    masked = graph.keymask(graph.gain(scores, "gain", ()), "masked", "window", count=2)
    graph.loss(masked, pairwise)
    return graph


def test_a_loss_over_pair_scores_no_contraction_forms_declares_its_objective():
    """No contraction marks the masked scores as (query, key) pairs: undeclared, the executed objective was a
    cross-entropy over the heads at every pair, fully masked ones included (NaN). The loss must say which it is;
    declared pairwise, it is a cross-entropy over each query's visible keys, averaged over the laid-out queries."""
    import torch

    from tensor_engine.positions import loss_count
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _loss_positions, _mean_loss

    def executed(graph, targets):
        d = derive_for(graph, ADAM)
        shape = Shape({"heads": 3}, {"width": 1.0}, {})
        logits, _ = GraphModel(graph, d, parameterize(d, ADAM), shape)(None, inputs={"scores": torch.randn(2, 5, 5, 3)})
        return logits, _mean_loss(graph, logits, targets, 2)

    with pytest.raises(ValueError, match="declare whether the loss is pairwise"):
        executed(_masked_scores(None), torch.randint(0, 3, (2, 5, 5)))
    graph = _masked_scores(True)
    (logits,), loss = executed(graph, None)
    assert torch.isfinite(loss)
    assert (_loss_positions(graph, graph.loss_inputs[0], logits, 2), loss_count(graph, graph.loss_inputs[0])) == (5, ONE)


def test_a_feature_objective_over_masked_raw_pairs_refuses_before_execution():
    """A matching (B,Q,K) target would otherwise silently turn a key objective into CE over masked heads."""
    with pytest.raises(ValueError, match="feature objective over masked key pairs"):
        _masked_scores(False)


@pytest.mark.parametrize("query_shape", [(), (3,), (2, 3)])
def test_pairwise_loss_counts_rows_before_keys_and_preserves_feature_slices(query_shape):
    """One-row and multi-axis queries use the same visible-key CE, once for each feature slice."""
    import math
    import torch
    from tensor_engine.positions import loss_count
    from tensor_engine.validate import _loss_positions, _mean_loss

    graph = Graph()
    heads = graph.dim("heads")
    scores = graph.input("scores", heads, encoding="dense")
    scores.layout = ("batch", *query_shape, 5, heads)
    graph.loss(scores, pairwise=True)
    logits = torch.tensor([-100.0, 100.0]).expand(2, *query_shape, 5, 2).clone()
    logits[..., 2:, :] = -torch.inf
    logits.requires_grad_()
    assert _loss_positions(graph, scores, logits, 2) == math.prod(query_shape)
    assert loss_count(graph, scores) == ONE
    loss = _mean_loss(graph, [logits], None, 2)
    torch.testing.assert_close(loss, torch.tensor(2 * math.log(2)))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[..., 2:, :], torch.zeros_like(logits.grad[..., 2:, :]))


def test_a_declared_raw_pairwise_loss_uses_visible_keys_and_averages_its_queries():
    """Two equally weighted visible keys give log(2) per head, regardless of head offsets or the number of queries."""
    import math
    import torch
    from tensor_engine.validate import _mean_loss

    graph = _masked_scores(True)
    for queries in (3, 7):
        logits = torch.tensor([-100.0, 100.0]).expand(2, queries, 5, 2).clone()
        logits[:, :, 2:] = -torch.inf
        logits.requires_grad_()
        loss = _mean_loss(graph, [logits], None, 2)
        torch.testing.assert_close(loss, torch.tensor(2 * math.log(2)))
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        assert torch.equal(logits.grad[:, :, 2:], torch.zeros_like(logits.grad[:, :, 2:]))


@pytest.mark.parametrize("prefix", [(2,), (2, 3, 5)])
def test_feature_objectives_draw_targets_for_their_full_executed_prefix(prefix):
    """Both pooled (B,C) and declared (B,R,S,C) feature objectives draw one class per prefix entry."""
    import torch
    from tensor_engine.validate import _mean_loss

    graph = Graph()
    scores = graph.input("scores", graph.dim("classes"), encoding="dense")
    scores.layout = ("batch", *prefix[1:], *scores.dims)
    graph.loss(scores, pairwise=False)
    logits = torch.randn(*prefix, 7, requires_grad=True)
    torch.manual_seed(182)
    targets = torch.randint(0, 7, prefix)
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1))
    torch.manual_seed(182)
    actual = _mean_loss(graph, [logits], None, prefix[0])
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("pooled", [False, True])
def test_measure_draws_targets_from_pooled_and_multiaxis_feature_objectives(pooled):
    """Measurement must label the executed (B,C) or declared (B,2,3,C) objective, including preceding updates."""
    import math
    from tensor_engine.validate import measure

    graph = Graph()
    x = graph.input("x", graph.dim("features", base_size=8), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1, base_size=8), "W")
    objective = (graph.position_reduce(h, "pooled", keepdim=False) if pooled else
                 graph._op("reshape", (h,), h.dims, "split", physical_shape=("batch", 2, 3, *h.dims), source_batch_axis=0))
    graph.loss(graph.linear(objective, graph.dim("classes", base_size=4), "readout"), pairwise=False)
    _, _, measurements, _ = measure(graph, ADAM, "width", (1, 2), {"features": 8, "hidden": 8, "classes": 4}, {},
                                    batch=2, seq=6, seeds=1, step=2)
    for values in measurements.values():
        assert ("param", "W") in values and ("param", "readout") in values
        assert all(math.isfinite(value) for samples in values.values() for value in samples)
