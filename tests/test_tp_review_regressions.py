"""Regression checks for repeated parameters and unsupported rare dropout limits."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Series, Term, smooth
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


@pytest.mark.parametrize("per", ["coordinate", "example"])
@pytest.mark.parametrize("exponent", [Fraction(-1, 4), Fraction(1, 4)])
def test_width_varying_dropout_is_explicitly_unsupported(per, exponent):
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per=per)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32)
    with pytest.raises(NotImplementedError, match="noise ratio"):
        model.forward(torch.zeros(2, 1, dtype=torch.long),
                      inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


def test_dense_full_order_expansion_is_rejected_before_derivative_work():
    value = torch.ones(1, dtype=torch.float64)
    dense = Series({Fraction(0): Term(value, {}), Fraction(-1, 50): Term(value, {})})

    def expansion_started(_):
        raise AssertionError("the expansion started before its resource bound was checked")

    with pytest.raises(
        NotImplementedError,
        match=r"requires degree 50 for minimum relative order gap 1/50; maximum supported degree is 8",
    ):
        smooth(expansion_started, [dense], [None], all_orders=True)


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


def test_asymmetric_null_is_rejected_instead_of_using_the_symmetric_threshold():
    """A rare centered Bernoulli proves that empirical moments cannot calibrate the asymmetric null."""
    from tensor_engine.tp.nulltest import Resolution

    terms, probability = 64, 0.001
    resolution = Resolution()
    # On the event all Bernoulli draws are zero, every centered term equals -p.
    total = torch.tensor([-terms * probability], dtype=torch.float64)
    second = torch.tensor([terms * probability ** 2], dtype=torch.float64)
    assert (1 - probability) ** terms > resolution.alpha
    with pytest.raises(ValueError, match="null sum 'asymmetric'.*no supported law was proved structurally"):
        resolution.resolved("asymmetric", total, second, terms, None)


def test_shipped_null_split_rejects_an_unproved_law():
    """Tape must not silently apply the symmetric threshold to an even, potentially skewed integrand."""
    from tensor_engine.graph import Graph
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Tape

    graph = Graph()
    graph.dim("d", width=1)
    tape = Tape(Layout(graph, {"d": 4}, 16))
    with pytest.raises(ValueError, match="null sum 'activation'.*no supported law was proved structurally"):
        tape._split_null(Series(), Fraction(0), torch.tensor([0.1]), torch.tensor([1.0]),
                         0.25, 1, {}, {}, "activation", 64)


def test_shipped_update_moment_rejects_an_unproved_law():
    """Optimizer moments must carry the same structural proof obligation as Tape sums."""
    from tensor_engine.tp.nulltest import Resolution
    from tensor_engine.tp.updates import moment

    values = torch.linspace(-1, 1, 64, dtype=torch.float64)[:, None]
    nonlinear = values.exp()
    with pytest.raises(ValueError, match="null sum 'weight'.*no supported law was proved structurally"):
        moment(values, nonlinear, 1.0, Resolution(), "weight", {})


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
