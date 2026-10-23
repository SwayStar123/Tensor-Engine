"""Regression checks for repeated parameters and unsupported rare dropout limits."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Series, Term
from tensor_engine.tp.tape import Layout, Node, Tape
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.frontend import ParameterMap
from tensor_engine.model_zoo.models import dropout_mlp, prenorm_mlp_stack


def test_fixed_factor_keeps_its_traced_base_coefficient_in_both_executors():
    graph = Graph()
    d = graph.dim("d")
    output = graph.scale(graph.input("x", d, encoding="dense"), Mono.of(), "scaled")
    op = output.producer
    op.attrs["base_factor"] = 0.25

    finite = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {}))
    limit = LimitModel.__new__(LimitModel)
    limit.ratios = {}
    assert finite.factor(op) == pytest.approx(0.25)
    assert limit.factor(op).coef == pytest.approx(finite.factor(op))


def test_limit_parameter_map_runs_forward_backward_and_update():
    graph = Graph()
    d = graph.dim("d")
    output = graph.gain(graph.input("x", d, encoding="dense"), "gain", (d,))
    op = output.producer
    op.attrs["parameter_map"] = ParameterMap(1.0, 2.0, lambda value: value.square())
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"d": 3}, base_lr=0.1, virtual=8, sample=16)
    parameter = model.params["gain__0"]
    parameter.value = Series.of(torch.full((3,), 4.0, dtype=torch.float64))
    x = torch.tensor([[[1.0, 2.0, 3.0]]], dtype=torch.float64)
    values = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": x})
    torch.testing.assert_close(values[("gain", 0)].value.coef(0), 16 * x)
    model.backward(torch.zeros(1, 1, dtype=torch.long))
    upstream = torch.softmax(16 * x, -1)
    upstream[..., 0] -= 1
    expected_gradient = (upstream * x * 8).reshape(-1)
    torch.testing.assert_close(parameter.grad.coef(0), expected_gradient)

    before = parameter.value.coef(0).clone()
    hyper = model.hyper["gain"]
    model.step(1)
    expected = before - hyper.lr.coef * hyper.mult.coef ** 2 * expected_gradient
    torch.testing.assert_close(parameter.value.coef(0), expected)
    updated = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": x})
    torch.testing.assert_close(updated[("gain", 0)].value.coef(0), expected.square() * x)


def test_limit_detached_parameter_use_has_no_tape_gradient():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    detached = graph.gain(x, "detached", (d,), param_name="gain")
    detached.producer.attrs["parameter_detached"] = True
    trained = graph.gain(x, "trained", (d,), param_name="gain")
    twice = graph.scale(trained, Mono.of(), "twice")
    twice.producer.attrs["base_factor"] = 2.0
    output = graph.add(detached, twice, "out")
    graph.loss(output)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"d": 3}, virtual=8, sample=16)
    values = model.forward(torch.zeros(2, 1, dtype=torch.long),
                           inputs={"x": torch.ones(2, 1, 3, dtype=torch.float64)})
    node = values[("out", 0)]
    model.tape.backward([(node, Series.of(torch.ones(node.shape, dtype=torch.float64)))])
    torch.testing.assert_close(model.params["gain__0"].grad.coef(0), torch.full((3,), 4.0, dtype=torch.float64))


@pytest.mark.slow
def test_sigmoid_vjp_fills_a_degree_twelve_window_with_exact_derivatives():
    """The Tape pullback uses sigmoid's Taylor recurrence through degrees 9--12."""
    graph = Graph()
    tape = Tape(Layout(graph, {}, 1))
    base = torch.tensor([0.3], dtype=torch.float64)
    tangent = torch.tensor([1.0], dtype=torch.float64)
    x = Node(Series({Fraction(0): Term(base, {}), Fraction(-1, 12): Term(tangent, {})}),
             ("B",), (1,), "x")
    out = tape.smooth(torch.sigmoid, [x], [None], ("B",), name="sigmoid")
    tape.backward([(out, Series.of(torch.ones_like(base)))])

    sigmoid_coefficients = [torch.sigmoid(base)]
    for degree in range(13):
        convolution = sum(sigmoid_coefficients[k] * sigmoid_coefficients[degree - k]
                          for k in range(degree + 1))
        sigmoid_coefficients.append((sigmoid_coefficients[degree] - convolution) / (degree + 1))
    for degree in range(13):
        expected = (degree + 1) * sigmoid_coefficients[degree + 1] * tangent.pow(degree)
        torch.testing.assert_close(x.grad.coef(-Fraction(degree, 12)), expected, rtol=1e-11, atol=1e-14)


def test_sigmoid_vjp_degree_fifty_error_names_the_op_degree_gap_and_budget():
    graph = Graph()
    tape = Tape(Layout(graph, {}, 1))
    base = torch.tensor([0.3], dtype=torch.float64)
    x = Node(Series({Fraction(0): Term(base, {}), Fraction(-1, 50): Term(torch.ones_like(base), {})}),
             ("B",), (1,), "x")
    out = tape.smooth(torch.sigmoid, [x], [None], ("B",), name="sigmoid")
    with pytest.raises(NotImplementedError, match=(
            r"sigmoid VJP input 0: exact Taylor degree 50 for window 1 and gap 1/50 exceeds "
            r"the directional-JVP budget degree 12 "
            r"with 1 corrections \(cost is exponential in the degree\)")):
        tape.backward([(out, Series.of(torch.ones_like(base)))])


def test_depth_tied_parameters_share_one_update_state():
    graph = prenorm_mlp_stack(gain=True)
    graph.tie_depth("W_a", "W_b", "ln")
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "d_model": 4, "d_ff": 8, "out": 3},
                       {"stream": 3}, virtual=16, sample=32)
    for name in graph.depth_tied:
        op = next(op for op in graph.ops if op.param is not None and op.param.name == name)
        assert model.param(op, 0) is model.param(op, 1)
        assert model.param(op, 0) is model.param(op, 2)
        assert f"{name}__1" not in model.state
    trace = model.train(torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long), 1,
                        inputs={"x": torch.randn(2, 1, 4, dtype=torch.float64)})
    assert set(trace.updates[0]) == set(model.params)
    assert all(f"{name}__0" in trace.updates[0] for name in graph.depth_tied)
    for name in ("W_a", "W_b"):
        assert len(model.params[f"{name}__0"].history[0]) == 3


@pytest.mark.parametrize(("per", "exponent"), [("coordinate", Fraction(-1, 4)), ("coordinate", Fraction(1, 4)),
                                               ("example", Fraction(1, 4))])
def test_unsupported_width_varying_dropout_names_the_case(per, exponent):
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per=per)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32)
    case = "coordinate rare events" if exponent < 0 else "growing noise ratio"
    with pytest.raises(NotImplementedError, match=case):
        model.forward(torch.zeros(2, 1, dtype=torch.long),
                      inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


def test_fading_dropout_in_eval_mode_is_identity():
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=-Fraction(1, 4)))
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32, training=False)
    values = model.forward(torch.zeros(2, 1, dtype=torch.long),
                           inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})
    op = next(op for op in graph.ops if op.kind == "dropout")
    before = values[(op.inputs[0].name, 0)].value
    after = values[(op.output.name, 0)].value
    assert set(after.terms) == set(before.terms)
    for exponent in before.terms:
        torch.testing.assert_close(after.terms[exponent].coef, before.terms[exponent].coef,
                                   rtol=0, atol=0)


def test_fading_per_example_dropout_has_the_rare_event_limit_and_correct_order():
    """Finite masks and the TP correction follow the fading per-example law."""
    import math

    from tensor_engine.torch_model import GraphModel

    exponent = -Fraction(1, 4)
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per="example")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    op = next(op for op in graph.ops if op.kind == "dropout")
    batch, trials = 32, 96
    base = {"in": 4, "hidden": 4, "out": 3}
    inputs = {"x": torch.ones(batch, 1, 4)}
    for width in (16, 64, 256):
        dropped = 0
        kept_values = []
        for seed in range(trials):
            torch.manual_seed(seed)
            finite = GraphModel(graph, derivation, rules, Shape(base, {"width": width}, {}))
            _, values = finite(None, record=True, inputs=inputs)
            before, after = values[op.inputs[0].name][0], values[op.output.name][0]
            ratio = after.flatten(1).norm(dim=1) / before.flatten(1).norm(dim=1)
            dropped += int((ratio == 0).sum())
            kept_values.extend(ratio[ratio != 0].tolist())
        rho2 = (0.2 / 0.8) * width ** float(2 * exponent)
        probability = rho2 / (1 + rho2)
        samples = batch * trials
        error = math.sqrt(probability * (1 - probability) / samples)
        assert abs(dropped / samples - probability) <= 4 * error
        assert kept_values == pytest.approx([1 + rho2] * len(kept_values), rel=2e-6)

    limit = LimitModel(graph, derivation, rules, ADAM, base, virtual=16, sample=32)
    values = limit.forward(torch.zeros(batch, 1, dtype=torch.long), inputs={"x": inputs["x"].double()})
    before, after = values[(op.inputs[0].name, 0)].value, values[(op.output.name, 0)].value
    assert set(after.terms) == set(before.terms) | {max(before.terms) + 2 * exponent}
    correction = after - before
    leading = max(before.terms)
    torch.testing.assert_close(correction.terms[leading + 2 * exponent].coef,
                               before.terms[leading].coef * (0.2 / 0.8))


@pytest.mark.parametrize("exponent", [Fraction(-1, 4), Fraction(-1, 2)])
def test_fading_per_example_correction_is_retained_within_the_series_window(exponent):
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per="example")
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32)
    op = next(op for op in graph.ops if op.kind == "dropout")
    values = model.forward(torch.zeros(2, 1, dtype=torch.long),
                           inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})
    before, after = values[(op.inputs[0].name, 0)].value, values[(op.output.name, 0)].value
    leading = before.lead
    correction = after - before
    torch.testing.assert_close(correction.terms[leading + 2 * exponent].coef,
                               before.terms[leading].coef * (0.2 / 0.8))


@pytest.mark.parametrize("exponent", [Fraction(-3, 4), Fraction(-1)])
def test_fading_per_example_correction_outside_the_series_window_is_rejected(exponent):
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per="example")
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32)
    with pytest.raises(NotImplementedError, match=rf"dropout drop0: fading per-example correction r\^{2 * exponent} "):
        model.forward(torch.zeros(2, 1, dtype=torch.long),
                      inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


@pytest.mark.parametrize("exponent", [Fraction(-1, 4), Fraction(-3, 8), Fraction(-1, 2)])
def test_fading_per_example_correction_reaches_gradient_and_sgd_update(exponent):
    graph = Graph()
    dim = graph.dim("d")
    x = graph.input("x", dim, encoding="dense")
    gained = graph.gain(x, "gain", (dim,))
    output = graph.dropout(gained, 0.2, name="drop", ratio=Mono.of(width=exponent), per="example")
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"d": 3}, base_lr=0.1, virtual=8, sample=16)
    parameter = model.params["gain__0"]
    parameter.value = Series.of(torch.ones(3, dtype=torch.float64))
    values = model.forward(torch.zeros(2, 1, dtype=torch.long),
                           inputs={"x": torch.ones(2, 1, 3, dtype=torch.float64)})
    node = values[("drop", 0)]
    model.tape.backward([(node, Series.of(torch.ones(node.shape, dtype=torch.float64)))])
    torch.testing.assert_close(parameter.grad.coef(0), torch.full((3,), 2.0, dtype=torch.float64))
    correction_order = 2 * exponent
    torch.testing.assert_close(parameter.grad.coef(correction_order),
                               torch.full((3,), 0.5, dtype=torch.float64))

    model.step(1)
    torch.testing.assert_close(parameter.value.coef(0), torch.full((3,), 0.8, dtype=torch.float64))
    torch.testing.assert_close(parameter.value.coef(correction_order),
                               torch.full((3,), -0.05, dtype=torch.float64))


def test_nulltest_guarantee_is_scoped_to_symmetric_null_terms():
    """A rare centered Bernoulli is mean zero but the symmetric bound can fail badly."""
    from tensor_engine.tp.nulltest import Resolution

    terms, probability = 64, 0.001
    resolution = Resolution()
    # On the event all Bernoulli draws are zero, every centered term equals -p.
    total = torch.tensor([-terms * probability], dtype=torch.float64)
    second = torch.tensor([terms * probability ** 2], dtype=torch.float64)
    assert resolution.resolved("asymmetric", total, second, terms).item()
    assert (1 - probability) ** terms > resolution.alpha
    assert "independent symmetric null terms" in str(resolution)
    assert "heuristic otherwise" in str(resolution)


def test_depth_tied_stack_finite_width_converges_to_limit():
    """Shared SGD gradient uses predict the executed stack's one-step change at width 32."""
    import math
    from tensor_engine import SGD
    from tensor_engine.tp.finite import finite_trace, rms

    graph = prenorm_mlp_stack()
    graph.tie_depth("W_a", "W_b")
    d = derive_for(graph, SGD)
    rules = parameterize(d, SGD)
    base = {"in": 4, "d_model": 4, "d_ff": 8, "out": 3}
    tokens = torch.zeros(2, 1, dtype=torch.long)
    targets = torch.tensor([[0], [1]])
    inputs = {"x": torch.randn(2, 1, 4, generator=torch.Generator().manual_seed(42), dtype=torch.float64)}
    limits = [LimitModel(graph, d, rules, SGD, base, {"stream": 3},
                         virtual=128, sample=256, base_lr=0.5, seed=s)
              .train(tokens, targets, 1, inputs=inputs) for s in range(3)]
    finite = [finite_trace(graph, d, rules, SGD, base, {"width": 32}, tokens, targets, 1,
                           base_depth={"stream": 3}, base_lr=0.5, seed=s,
                           inputs={"x": inputs["x"].float()}) for s in range(3)]
    for key in [("res", 2), ("act", 2), ("W_out", 0)]:
        lim = math.sqrt(sum((t.values[1][key] - t.values[0][key]).value_rms(32) ** 2 for t in limits) / 3)
        fin = math.sqrt(sum(rms(t["values"][1][key] - t["values"][0][key]) ** 2 for t in finite) / 3)
        # Measured finite/limit ratios: 0.947-1.083 over 8 seed offsets.
        assert abs(fin / lim - 1) < 0.10, (key, fin, lim)
