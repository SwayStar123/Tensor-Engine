"""Regression checks for parameter updates and unsupported TP readings."""
from tensor_engine.objectives import CROSS_ENTROPY, Objective
import dataclasses
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, TrainingScale, derive_for, limit_reference, parameterize
from tensor_engine.tp.gaussian import Parts
from tensor_engine.tp.program import CONTINUOUS_MAP, SUPPLIED_LAW_MAY_JUMP, GrownMatrix, LimitModel
from tensor_engine.tp.claim_bridge import sum_power
from tensor_engine.provenance import Parity, source
from tensor_engine.sde import Undetermined
from tensor_engine.tp.series import (UNDETERMINED, Floor, Kink, Scalar, Series, Term, bilinear as series_bilinear,
                                     smooth)
from tensor_engine.tp.nulltest import Resolution
from tensor_engine.tp.tape import Layout, Node, Tape
from tensor_engine.tp.updates import Hyper
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, _measuring_param_groups
from tensor_engine.frontend import ParameterMap
from tensor_engine.model_zoo.models import dropout_mlp, prenorm_mlp_stack
from tensor_engine.errors import LimitRefusal
from tests import bands
from tests.test_tp_limit import SEEDS, _rms_ratio_band


def _downstream_matrix_input(value):
    graph = Graph()
    width = graph.dim("width", width=1)
    layout = Layout(graph, {"width": 2}, 1)
    frozen = Hyper(None, None, None, Scalar(1.0))
    matrix = GrownMatrix("W", "later", layout, (width,), (width,), (), Scalar(1.0), frozen,
                         torch.Generator().manual_seed(9), torch.float64, 4)
    return matrix.act(value, False), matrix


def test_fixed_factor_keeps_its_traced_base_coefficient_in_both_executors():
    graph = Graph()
    d = graph.dim("d")
    output = graph.scale(graph.input("x", d, encoding="dense"), Mono.of(), "scaled", base_factor=0.25)
    op = output.producer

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
    op.attrs["parameter_map"] = ParameterMap(1.0, 2.0, lambda value: value.square(), value_changing=True)
    graph.loss(output, CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"d": 3}, base_lr=0.1, virtual=8, sample=16)
    parameter = model.params["gain__0"]
    parameter.value = model.param_init["gain__0"] = Series.of(torch.full((3,), 4.0, dtype=torch.float64))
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


def test_radial_normalizer_backward_keeps_the_later_matrix_dependency():
    graph = Graph()
    fixed = graph.dim("fixed")
    width = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("x", fixed, encoding="dense"), width, "input")
    first = graph.linear(hidden, width, "first")
    normalized = graph.norm(first, "norm", gain=False)
    second = graph.linear(normalized, width, "second")
    graph.loss(graph.linear(second, graph.dim("classes"), "head"), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"fixed": 2, "width": 2, "classes": 3}, virtual=8, sample=16)
    tokens = torch.zeros(2, 1, dtype=torch.long)
    values = model.forward(tokens, inputs={"x": torch.randn(2, 1, 2, dtype=torch.float64)})
    model.backward(tokens)

    radial = values[("first", 0)].cov
    assert radial is not None
    assert all(model.params["second__0"].gauss.family(True) in term.dependencies
               for term in radial.terms.values())


def test_degree_zero_input_does_not_create_a_false_repeated_input_dependency(monkeypatch):
    from tensor_engine.tp.gaussian import GaussianMatrix

    independent = Series.of(torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64))
    dependency = ("other", True)
    dependent = Series.of(torch.ones(4, 1, dtype=torch.float64), dependencies={dependency})
    result = smooth(lambda a, b: a, [independent, dependent], [1, 0], active=[True, False])
    assert dependency not in result.terms[Fraction(0)].dependencies

    matrix = GaussianMatrix("matrix", 4, 4, 1.0, torch.Generator().manual_seed(31))
    first = matrix.parts(result.coef(0), {}, dependencies=result.terms[Fraction(0)].dependencies).hat
    matrix.apply_t(first[0], first[1])

    def unexpected_zdot(*args, **kwargs):
        raise AssertionError("an independent repeated input must omit Z-dot")

    monkeypatch.setattr(matrix, "_zdot", unexpected_zdot)
    repeated = matrix.parts(result.coef(0), {}, dependencies=result.terms[Fraction(0)].dependencies)
    torch.testing.assert_close(repeated.hat[0], first[0])

    active = smooth(lambda a, b: a + b, [independent, dependent], [1, 1])
    assert dependency in active.terms[Fraction(0)].dependencies
    dependent_matrix = GaussianMatrix("dependent", 4, 4, 1.0, torch.Generator().manual_seed(32))
    dependent_first = dependent_matrix.parts(active.coef(0), {},
                                             dependencies=active.terms[Fraction(0)].dependencies).hat
    dependent_matrix.apply_t(dependent_first[0], dependent_first[1])
    called = False
    original_zdot = dependent_matrix._zdot

    def counted_zdot(*args, **kwargs):
        nonlocal called
        called = True
        return original_zdot(*args, **kwargs)

    monkeypatch.setattr(dependent_matrix, "_zdot", counted_zdot)
    dependent_matrix.parts(active.coef(0), {}, dependencies={dependent_matrix.family(True)})
    assert called


def test_degree_zero_input_does_not_reach_smooth_vjp():
    dependency = ("other", True)
    graph = Graph()
    d = graph.dim("d")
    tape = Tape(Layout(graph, {"d": 1}, 1))
    a = Node(Series.of(torch.tensor([2.0], dtype=torch.float64)), (d,), (1,), "a")
    b = Node(Series.of(torch.tensor([3.0], dtype=torch.float64), dependencies={dependency}), (d,), (1,), "b")
    out = tape.smooth(lambda x, ignored: x, [a, b], [1, 0], (d,), active=[True, False])
    tape.backward([(out, Series.of(torch.ones(1, dtype=torch.float64)))])
    assert dependency not in a.grad.terms[Fraction(0)].dependencies


def test_degree_zero_normalizer_keeps_active_dependency_forward_and_backward():
    dependency = ("source", True)
    value = Series.of(torch.tensor([3.0, 4.0], dtype=torch.float64), dependencies={dependency})
    normalized = smooth(lambda x: x / x.norm(), [value], [0])
    torch.testing.assert_close(normalized.coef(0), torch.tensor([0.6, 0.8], dtype=torch.float64))
    assert dependency in normalized.terms[Fraction(0)].dependencies

    graph = Graph()
    d = graph.dim("d")
    tape = Tape(Layout(graph, {"d": 2}, 1))
    x = Node(value, (d,), (2,), "x")
    out = tape.smooth(lambda a: a / a.norm(), [x], [0], (d,))
    tape.backward([(out, Series.of(torch.tensor([1.0, 0.0], dtype=torch.float64)))])
    assert dependency in x.grad.terms[Fraction(0)].dependencies
    torch.testing.assert_close(x.grad.coef(0), torch.tensor([0.128, -0.096], dtype=torch.float64))


def test_fresh_independent_input_omits_zdot_but_dependent_input_keeps_it(monkeypatch):
    from tensor_engine.tp.gaussian import GaussianMatrix

    generator = torch.Generator().manual_seed(43)
    matrix = GaussianMatrix("matrix", 4, 4, 1.0, generator)
    control = torch.randn(4, 1, generator=generator, dtype=torch.float64)
    output, parity = matrix.apply(control, {})
    leaf, _ = matrix.apply_t(output, parity)
    fresh = torch.randn(4, 1, generator=generator, dtype=torch.float64)
    def unexpected_zdot(*args, **kwargs):
        raise AssertionError("a fresh independent input must omit Z-dot")

    monkeypatch.setattr(matrix, "_zdot", unexpected_zdot)
    independent = matrix.parts(fresh, {}, dependencies=frozenset())
    assert independent.dot is None

    called = False

    def counted_zdot(*args, **kwargs):
        nonlocal called
        called = True
        return torch.ones_like(fresh), {}, frozenset()

    monkeypatch.setattr(matrix, "_zdot", counted_zdot)
    dependent = matrix.parts(fresh + 0.1 * leaf, {}, dependencies={matrix.family(True)})
    assert called
    assert dependent.dot is not None


def test_same_order_components_share_one_linear_gaussian_application(monkeypatch):
    value = torch.arange(1, 3, dtype=torch.float64).reshape(2, 1)
    _, matrix = _downstream_matrix_input(Series.of(value))
    opposite = matrix.gauss.family(True)
    mixed = Series.of(value) + Series.of(value * 0.25, dependencies={opposite})
    parts = mixed.terms[Fraction(0)].parts()
    assert parts[0][2] != parts[1][2]

    zhat_parity = {"zhat": -1}
    zdot_parity = {"zdot": -1}

    def linear_oracle(x, parity, transpose=False, dependencies=None):
        dependencies = frozenset(dependencies or ())
        dot = (3 * x, zdot_parity, frozenset({opposite})) if opposite in dependencies else None
        return Parts((2 * x, zhat_parity, frozenset()), dot)

    monkeypatch.setattr(matrix.gauss, "parts", linear_oracle)
    acted = matrix.act(mixed, False)
    total = value * 1.25
    torch.testing.assert_close(acted.coef(0), 5 * total)
    by_parity = {frozenset(parity.items()): (coef, frozenset(dependencies))
                 for coef, parity, dependencies in acted.terms[Fraction(0)].parts()}
    torch.testing.assert_close(by_parity[frozenset(zhat_parity.items())][0], 2 * total)
    torch.testing.assert_close(by_parity[frozenset(zdot_parity.items())][0], 3 * total)
    assert by_parity[frozenset(zhat_parity.items())][1] == frozenset()
    assert by_parity[frozenset(zdot_parity.items())][1] == frozenset({opposite})


def test_adam_restart_discards_lower_order_gradient_dependencies(monkeypatch):
    graph = Graph()
    fixed = graph.dim("fixed")
    graph.linear(graph.input("x", fixed, encoding="dense"), fixed, "weight")
    layout = Layout(graph, {"fixed": 2}, 1)
    model = SimpleNamespace(graph=graph, layout=layout, stored_order=lambda p: (0, 1))
    rule = ADAM.transform.limit_rule()
    hyper = Hyper(ADAM.transform, Scalar(0.2), Scalar(1e-6), Scalar(1.0))
    state = rule.new_state()
    _, matrix = _downstream_matrix_input(Series.of(torch.ones(2, 2, dtype=torch.float64)))
    opposite = matrix.gauss.family(True)
    dependent = Series.of(torch.ones(2, 2, dtype=torch.float64), Fraction(-1),
                          dependencies={opposite})
    rule.explicit_step(model, "weight__0", None, dependent, 1, hyper, state)
    independent = Series.of(torch.eye(2, dtype=torch.float64))
    update = rule.explicit_step(model, "weight__0", None, independent, 2, hyper, state)
    assert frozenset(update.terms[Fraction(0)].dependencies) == frozenset()

    seed_output, seed_parity = matrix.gauss.apply(update.coef(0), {})
    matrix.gauss.apply_t(seed_output, seed_parity)

    def unexpected_zdot(*args, **kwargs):
        raise AssertionError("a restarted Adam update must omit Z-dot")

    monkeypatch.setattr(matrix.gauss, "_zdot", unexpected_zdot)
    acted = matrix.act(update, False)
    torch.testing.assert_close(acted.coef(0), seed_output)


@pytest.mark.parametrize("optimizer", [MUON, ADAM], ids=["orthogonal", "adam"])
def test_explicit_update_dependency_reaches_a_later_grown_matrix(optimizer):
    graph = Graph()
    fixed = graph.dim("fixed")
    graph.linear(graph.input("x", fixed, encoding="dense"), fixed, "weight")
    layout = Layout(graph, {"fixed": 2}, 1)
    model = SimpleNamespace(graph=graph, layout=layout, stored_order=lambda p: (0, 1))
    rule = optimizer.transform.limit_rule()
    hyper = Hyper(optimizer.transform, Scalar(0.2), Scalar(1e-6), Scalar(1.0))
    dependency = ("upstream", True)
    gradient = Series.of(torch.tensor([[1.0, 0.2], [-0.3, 0.7]], dtype=torch.float64),
                         dependencies={dependency})
    update = rule.explicit_step(model, "weight__0", None, gradient, 1, hyper, rule.new_state())

    acted, downstream = _downstream_matrix_input(update)
    assert all(dependency in term.dependencies for term in update.terms.values())
    assert all({dependency, downstream.gauss.family(False)} <= term.dependencies for term in acted.terms.values())


def test_zdot_standard_error_is_unavailable_for_one_coordinate():
    from tensor_engine.tp.gaussian import GaussianMatrix

    generator = torch.Generator().manual_seed(4)
    matrix = GaussianMatrix("matrix", 1, 4, 4.0, generator)
    x = torch.randn(1, 1, generator=generator, dtype=torch.float64)
    y = torch.randn(4, 1, generator=generator, dtype=torch.float64)
    leaf, parity = matrix.apply_t(y, {})
    matrix.parts(x + 0.1 * leaf, parity, dependencies={matrix.family(True)})

    record = matrix.zdot_raw_moment_standard_errors[-1]
    assert record.estimates.numel() == 1
    assert record.standard_errors is None


def test_zdot_standard_error_requires_certified_independent_coordinates():
    from tensor_engine.tp.gaussian import GaussianMatrix

    generator = torch.Generator().manual_seed(41)
    matrix = GaussianMatrix("matrix", 8, 8, 1.0, generator)
    independent = torch.randn(4, 1, generator=generator, dtype=torch.float64).repeat_interleave(2, dim=0)
    y = torch.randn(4, 1, generator=generator, dtype=torch.float64).repeat_interleave(2, dim=0)
    leaf, parity = matrix.apply_t(y, {})
    matrix.parts(independent + 0.1 * leaf, parity, dependencies={matrix.family(True)})
    record = matrix.zdot_raw_moment_standard_errors[-1]
    assert torch.isfinite(record.estimates).all()
    assert record.standard_errors is None


def test_gaussian_conditioning_state_and_lookup_are_bounded(monkeypatch):
    from tensor_engine.tp import gaussian

    calls = 0
    torch_equal = torch.equal

    def counted_equal(left, right):
        nonlocal calls
        calls += 1
        return torch_equal(left, right)

    monkeypatch.setattr(torch, "equal", counted_equal)
    generator = torch.Generator().manual_seed(14)
    matrix = gaussian.GaussianMatrix("matrix", 4, 4, 1.0, generator)
    control = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)
    control_output, control_parity = matrix.apply(control, {})
    matrix.apply_t(control_output, control_parity)
    for step in range(100):
        x = torch.tensor([[1.0], [step + 2.0], [step ** 2 + 3.0], [step ** 3 + 4.0]], dtype=torch.float64)
        matrix.apply(x, {})

    assert matrix.fwd.basis.size <= 4
    assert matrix.fwd.leaves.size <= 4
    assert len(matrix.fwd.blocks) <= 4
    assert len(matrix.fwd.repeat_controls) == 1
    assert calls <= 101
    repeated = matrix.parts(control.clone(), {}, dependencies=frozenset())
    assert repeated.dot is None
    torch.testing.assert_close(repeated.hat[0], control_output, rtol=0, atol=0)


def test_gaussian_repeat_after_opposite_family_is_numerically_idempotent():
    from tensor_engine.tp.gaussian import GaussianMatrix

    generator = torch.Generator().manual_seed(312)
    matrix = GaussianMatrix("matrix", 32, 32, 1.0, generator)
    opposite_input = torch.randn(32, 3, generator=generator, dtype=torch.float64)
    matrix.apply_t(opposite_input, {})
    repeated_input = torch.randn(32, 3, generator=generator, dtype=torch.float64)

    first = matrix.parts(repeated_input, {}, dependencies=frozenset())
    repeated = matrix.parts(repeated_input, {}, dependencies=frozenset())

    assert first.dot is None and repeated.dot is None
    assert repeated.hat[1:] == first.hat[1:]
    torch.testing.assert_close(repeated.hat[0], first.hat[0], rtol=0, atol=1e-12)


def test_limit_detached_parameter_use_has_no_tape_gradient():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    detached = graph.gain(x, "detached", (d,), param_name="gain")
    detached.producer.attrs["parameter_detached"] = True
    trained = graph.gain(x, "trained", (d,), param_name="gain")
    twice = graph.scale(trained, Mono.of(), "twice", base_factor=2.0)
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
    with pytest.raises(LimitRefusal, match=(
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
                        inputs={"x": torch.randn(2, 1, 4, generator=torch.Generator().manual_seed(0),
                                                 dtype=torch.float64)})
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
    with pytest.raises(LimitRefusal, match=case):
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
            with torch.no_grad():  # only the mask statistics of the recorded activations are read
                _, values = finite(None, record=True, inputs=inputs)
            before, after = values[op.inputs[0].name][0], values[op.output.name][0]
            ratio = after.flatten(1).norm(dim=1) / before.flatten(1).norm(dim=1)
            dropped += int((ratio == 0).sum())
            kept_values.extend(ratio[ratio != 0].tolist())
        rho2 = (0.2 / 0.8) * width ** float(2 * exponent)
        probability = rho2 / (1 + rho2)
        samples = batch * trials
        assert abs(dropped / samples - probability) <= bands.proportion(samples, probability, tests=3)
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
    with pytest.raises(LimitRefusal, match=rf"dropout drop0: fading per-example correction r\^{2 * exponent} "):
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
    assert resolution.resolved("tensor", "asymmetric", total, second, terms, Fraction(-1, 2)).item()
    assert resolution.told == {("tensor", "asymmetric", 0): Fraction(-1, 2)}     # told at its law of large numbers' order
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
              .train(tokens, targets, 1, inputs=inputs) for s in range(SEEDS)]
    finite_inputs = {"x": inputs["x"].float()}
    finite = [finite_trace(graph, d, rules, SGD, base, {"width": 32}, tokens, targets, 1,
                           base_depth={"stream": 3}, base_lr=0.5, seed=s, inputs=finite_inputs) for s in range(SEEDS)]
    keys = [("res", 2), ("act", 2), ("W_out", 0)]
    for key in keys:
        lim_sq = [(t.values[1][key] - t.values[0][key]).value_rms(32) ** 2 for t in limits]
        fin_sq = [rms(t["values"][1][key] - t["values"][0][key]) ** 2 for t in finite]
        lim, fin = math.sqrt(sum(lim_sq) / SEEDS), math.sqrt(sum(fin_sq) / SEEDS)
        assert abs(fin / lim - 1) < _rms_ratio_band(fin_sq, lim_sq, len(keys)), (key, fin, lim)


def test_adam_damping_crossover_beyond_the_float_range_is_recorded_not_raised():
    """eps r^(1/64) above a gradient r^0 of coefficient 1, eps = 1e-8: the step is m / eps = 1e8 at r^-1/64, and the
    crossover (sqrt(v) / eps)^64 = 1e512 exceeds the float range: recorded as unreached (inf), not an OverflowError."""
    from tensor_engine.tp.updates import AdamRunning, take_unreached
    take_unreached()
    step = AdamRunning((0.9, 0.99), Scalar(1e-8, Fraction(1, 64)), window=Fraction(0)).push(
        torch.ones(1, dtype=torch.float64), Fraction(0))
    torch.testing.assert_close(step[Fraction(-1, 64)], torch.full((1,), 1e8, dtype=torch.float64))
    assert take_unreached() == [float("inf")]


def test_a_gradient_whose_leading_order_cancels_over_its_rows_updates_from_the_next():
    """Two rows with opposite leading output factors and one input: sum_rows D X^T cancels exactly at r^0, so the
    update's factors are the r^-1/2 ones (`updates.leading_common`), never the cancelled pair. Rows cancelling in every
    order kept (each factor holds orders down to its lead - `WINDOW`, so lower product orders are incomplete) are
    refused, not read as no gradient; exactly zero factors are none."""
    from tensor_engine.tp.updates import leading_common
    gen = torch.Generator().manual_seed(0)
    d0, d1, x0 = (torch.randn(8, 1, generator=gen, dtype=torch.float64) for _ in range(3))
    half = Fraction(-1, 2)
    pairs = [(Series.of(d0) + Series.of(d1, half), Series.of(x0)), (Series.of(-d0), Series.of(x0))]
    ds, xs, order = leading_common(pairs)[:3]
    assert order == half
    torch.testing.assert_close(ds @ xs.T, d1 @ x0.T)
    d = Series.of(d0) + Series.of(d1, half) + Series.of(x0, Fraction(-1))
    x = Series.of(x0) + Series.of(d1, half)
    for rows in ([(Series.of(d0), Series.of(x0)), (Series.of(-d0), Series.of(x0))], [(d, x), (d.scale(-1.0), x)]):
        with pytest.raises(LimitRefusal, match="below the kept window"):
            leading_common(rows)
    assert leading_common([(Series(), Series.of(x0))]) is None
    assert leading_common([(Series.of(torch.zeros(8, 1, dtype=torch.float64)), Series.of(x0))]) is None


def test_a_near_cancellation_is_refused_even_when_its_crossover_is_beyond_reach():
    """A fixed nonzero imbalance eventually dominates every lower width order."""
    from tensor_engine.tp.updates import leading_common
    gen = torch.Generator().manual_seed(0)
    d0, d1, x0 = (torch.randn(8, 1, generator=gen, dtype=torch.float64) for _ in range(3))
    small = [(Series.of(d0) + Series.of(1e-5 * d1, Fraction(-1)), Series.of(x0)), (Series.of(-d0), Series.of(x0))]
    assert leading_common(small)[2] == Fraction(-1)     # exact cancellation, however small the next order
    imbalanced = [(Series.of((0.5 + 1e-12) * d0) + Series.of(d1, Fraction(-1, 2)), Series.of(x0)),
                  (Series.of(-(0.5 - 1e-12) * d0), Series.of(x0))]
    with pytest.raises(LimitRefusal, match="gradient_cancellation_unproved"):
        leading_common(imbalanced)


def test_a_grown_adam_reader_refuses_a_fixed_near_balanced_loss():
    graph = Graph()
    vocab, d, classes = graph.dim("vocab"), graph.dim("d", width=1), graph.dim("classes")
    h = graph.linear(graph.input("tok", vocab), d, "E")
    graph.loss(graph.linear(graph.linear(h, d, "W"), classes, "head"), CROSS_ENTROPY)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"vocab": 2, "d": 1, "classes": 2}, virtual=16, sample=32, base_eps=None)
    model.forward(torch.zeros(2, 1, dtype=torch.long))
    model.backward(torch.tensor([[0], [1]]),
                   weights=torch.tensor([[0.5 + 1e-12], [0.5 - 1e-12]], dtype=torch.float64))
    with pytest.raises(LimitRefusal, match="gradient_cancellation_unproved"):
        model.step(1)


def test_disjoint_outer_product_columns_skip_an_exactly_zero_order():
    """The leading D and X have disjoint support; the next order is a nonzero gradient."""
    from tensor_engine.tp.updates import leading_common
    d0 = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    x = torch.tensor([[0.0, 2.0], [0.0, -3.0]], dtype=torch.float64)
    d1 = torch.tensor([[0.0, 0.25], [0.0, -0.25]], dtype=torch.float64)
    half = Fraction(-1, 2)
    ds, xs, order = leading_common([(Series.of(d0) + Series.of(d1, half), Series.of(x))])[:3]
    assert order == half
    torch.testing.assert_close(ds @ xs.T, d1 @ x.T)
    assert leading_common([(Series.of(d0), Series.of(x))]) is None


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_disjoint_example_support_has_a_finite_fluctuation_driven_step(optimizer):
    graph = Graph()
    fixed, d, classes = graph.dim("in"), graph.dim("d", width=1), graph.dim("classes")
    h = graph.linear(graph.input("x", fixed, encoding="dense"), d, "first")
    graph.loss(graph.linear(graph.linear(h, d, "middle"), classes, "head"), CROSS_ENTROPY)
    derivation = derive_for(graph, optimizer)
    model = LimitModel(graph, derivation, parameterize(derivation, optimizer), optimizer,
                       {"in": 2, "d": 1, "classes": 2}, virtual=16, sample=32, base_eps=None)
    trace = model.train(torch.zeros(2, 1, dtype=torch.long),
                        torch.tensor([[[1.0, 0.0]], [[0.5, 0.5]]], dtype=torch.float64), 1,
                        inputs={"x": torch.tensor([[[0.0, 0.0]], [[1.0, -1.0]]], dtype=torch.float64)})
    step = trace.values[1][("head", 0)] - trace.values[0][("head", 0)]
    assert not step.is_zero
    assert all(bool(torch.isfinite(t.coef).all()) for t in step.terms.values())


def test_parameter_maps_dropping_growing_storage_axes_refuse_unproved_coordinate_provenance():
    graph = Graph()
    d, fixed, out = graph.dim("d", width=1), graph.dim("in"), graph.dim("out")
    y = graph.linear(graph.input("x", fixed, encoding="dense"), out, "W")
    y.producer.attrs["parameter_map"] = ParameterMap(
        1.0, 1.0, lambda w: w[0], storage_shape=(d, out, fixed), axes=(1, 2))
    graph.loss(y)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"d": 1, "in": 2, "out": 2}, virtual=16)
    with pytest.raises(LimitRefusal, match="parameter_map_coordinate_provenance"):
        model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 2, dtype=torch.float64)})


def test_adam_damped_coefficients_beyond_the_float_range_are_refused():
    """eps = 1e-12 r^(1/32) over a gradient [1, 0] at r^0: the damped expansion's terms (m / eps) (sqrt(v) / eps)^j reach
    1e12^33, beyond the float range: refused, never an inf (or a 0 * 0 / 0 nan where the truth is 0) in the step."""
    from tensor_engine.tp.updates import AdamRunning, take_unreached
    with pytest.raises(LimitRefusal, match="beyond the float range"):
        AdamRunning((0.9, 0.99), Scalar(1e-12, Fraction(1, 32))).push(torch.tensor([1.0, 0.0], dtype=torch.float64),
                                                                      Fraction(0))
    take_unreached()


@pytest.mark.parametrize("order", [Fraction(-3, 2), Fraction(-3)])
def test_initialization_cancellation_preserves_later_subwindow_updates(order):
    """w * (a + r^order b), w0=1: the first SGD step cancels init, the next leaves -r^order."""
    graph = Graph()
    classes = graph.dim("classes")
    a = graph.input("a", classes, encoding="dense")
    b = graph.input("b", classes, encoding="dense")
    small = graph.scale(b, Mono.of(width=order), "small")
    output = graph.gain(graph.add(a, small, "sum"), "gain", ())
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    # plain SGD: its heavy-ball momentum is betas[0] (`calculus.Identity.momentum_filter`), as the finite loop below
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"classes": 2}, betas=(0.0, 0.99))
    hyper = model.hyper["gain"]
    model.hyper["gain"] = dataclasses.replace(hyper, lr=Scalar(1.0), mult=Scalar(1.0))
    parameter = model.params["gain__0"]
    assert set(parameter.value.terms) == {Fraction(0)}
    torch.testing.assert_close(parameter.value.coef(0), torch.ones_like(parameter.value.coef(0)))
    tokens = torch.zeros(1, 1, dtype=torch.long)
    one = torch.ones(1, 1, 2, dtype=torch.float64)
    zero = torch.zeros_like(one)
    cotangent = {"gain": one / 2}
    for step, inputs in enumerate(({"a": one, "b": zero}, {"a": zero, "b": one}), 1):
        model.forward(tokens, inputs=inputs)
        model.backward(tokens, loss_grads=cotangent)
        model.step(step)
        if step == 1:
            assert parameter.value.is_zero
    assert set(parameter.value.terms) == {order}
    torch.testing.assert_close(parameter.value.coef(order), -torch.ones_like(parameter.value.coef(order)))
    # The accumulator retains both orders: adding via Series.__add__ would discard the second.
    assert set(model.moves["gain__0"].terms) == {Fraction(0), order}
    for ratio in (2, 16):
        finite = GraphModel(graph, derivation, parameterize(derivation, SGD),
                            Shape({"classes": 2}, {"width": ratio}, {})).double()
        stored = finite.params["gain__0"]
        mult = finite.multiplier("gain")
        with torch.no_grad():
            stored.fill_(1 / mult)
        for inputs in ({"a": one, "b": zero}, {"a": zero, "b": one}):
            finite.zero_grad()
            logits, _ = finite(tokens, inputs=inputs)
            (logits[0] * cotangent["gain"]).sum().backward()
            with torch.no_grad():
                stored.sub_(stored.grad / mult ** 2)
        expected = parameter.value.coef(order) * ratio ** float(order)
        torch.testing.assert_close(stored.detach() * mult, expected)


def _pruned_tape(shape=(2, 3, 8)):
    """A tape over a fixed dim d and X + Y / r (+ Z / r^2, pruned below the window: floor r^-2), its arrays and leaf
    maker; X and Y equal in the two halves of d, Z not."""
    graph = Graph()
    d = graph.dim("d")
    graph.input("x", d, encoding="dense")
    tape = Tape(Layout(graph, {"d": shape[-1]}, 1))
    axes = ("B", "P", d)
    gen = torch.Generator().manual_seed(0)
    half = shape[-1] // 2
    x, y = (torch.randn(*shape[:-1], half, generator=gen, dtype=torch.float64).repeat(1, 1, 2) for _ in range(2))
    z = torch.randn(shape, generator=gen, dtype=torch.float64)

    def leaf(orders, name):
        return Node.leaf(Series({Fraction(e): Term(c, {}) for e, c in orders}), axes, shape, name)
    pruned = tape.add(leaf([(0, x), (-1, y)], "head"), leaf([(-2, z)], "tail"), "a")
    assert set(pruned.value.terms) == {0, -1}
    return tape, pruned, (x, y, z), leaf, axes


def test_a_sum_cancelling_above_its_pruned_orders_is_refused_not_a_decided_zero():
    """(X + Y/r + Z/r^2) - (X + Y/r) = Z/r^2: the window pruned r^-2 from the first operand, so the sum is undetermined."""
    tape, a, (x, y, z), leaf, _ = _pruned_tape()
    s = tape.add(a, leaf([(0, -x), (-1, -y)], "b"), "s")
    for r in (4.0, 64.0):
        executed = (x + y / r + z / r ** 2) - (x + y / r)
        torch.testing.assert_close(executed, z / r ** 2)
        assert executed.abs().max() > 0
    why = f"s: {UNDETERMINED}"
    assert s.refused == {why} and tape.refusals == [why]
    assert a.value.floor.order == -2 and s.value.undetermined and s.value.floor.order == -2
    assert (a.value + (-a.value)).undetermined            # the same through the series algebra


def test_a_bilinear_and_a_smooth_map_cancelling_above_pruned_orders_are_refused():
    """The rule is each op's own: a difference of d's halves (X and Y equal there, Z not) cancels every kept order."""
    tape, a, (x, y, z), _, axes = _pruned_tape()
    half = x.shape[-1] // 2
    ones = Node.leaf(Series.of(torch.ones(2, 3, half, dtype=torch.float64)), axes, (2, 3, half), "ones")
    product = tape.bilinear(lambda u, v: (u[..., :half] - u[..., half:]) * v, a, ones, axes, name="product")
    smoothed = tape.smooth(lambda u: torch.sin(u[..., :half]) - torch.sin(u[..., half:]), [a], [None], axes,
                           name="smoothed")
    r = 64.0
    full = x + y / r + z / r ** 2
    assert (full[..., :half] - full[..., half:]).abs().max() > 0
    assert (torch.sin(full[..., :half]) - torch.sin(full[..., half:])).abs().max() > 0
    for node in (product, smoothed):
        assert node.refused == {f"{node.name}: {UNDETERMINED}"}
        assert node.value.undetermined and node.value.floor.order == -2


def test_an_exact_zero_with_nothing_pruned_is_still_decided():
    tape, _, (x, y, _), leaf, _ = _pruned_tape()
    s = tape.add(leaf([(0, x), (-1, y)], "head"), leaf([(0, -x), (-1, -y)], "minus"), "s")
    assert s.value.is_zero and not s.value.undetermined and s.value.floor is None
    assert s.refused == frozenset() and tape.refusals == []


def test_a_product_floor_is_each_factors_floor_times_the_others_top():
    """a = r^0 (floor r^-1/2), b = r^-1/2 (floor r^-1). Elementwise: max(-1/2 - 1/2, 0 - 1); a moment over a growing
    dim adds the power of the floor's parity: a CLT's for an a odd under a source along it, the law of large numbers'
    for an even a."""
    graph = Graph()
    n = graph.dim("n", width=1)
    graph.input("x", n, encoding="dense")
    layout = Layout(graph, {"n": 2}, 4)
    layout.add_source("A", (n,))
    tape = Tape(layout)
    axes, shape = ("B", "P", n), (2, 3, 8)
    gen = torch.Generator().manual_seed(1)

    def leaf(order, floor, name, parity):
        value = Series({order: Term(torch.randn(shape, generator=gen, dtype=torch.float64), parity)}, Floor(floor, parity))
        return Node.leaf(value, axes, shape, name)
    b = leaf(Fraction(-1, 2), Fraction(-1), "b", Parity())
    for parity, power in ((source("A"), sum_power(1, zero_mean=True)), (Parity(), sum_power(1, zero_mean=False))):
        a = leaf(Fraction(0), Fraction(-1, 2), "a", parity)
        elementwise = tape.bilinear(lambda u, v: u * v, a, b, axes, name="elementwise")
        assert elementwise.value.floor == Floor(Fraction(-1), parity)
        assert set(elementwise.value.terms) == {Fraction(-1, 2)}
        moment = tape.bilinear(lambda u, v: (u * v).sum(-1), a, b, ("B", "P"), moment=(n,), name="moment")
        assert moment.value.floor.order == -1 + power


def test_an_undetermined_cotangent_refuses_its_own_gradient_and_passes_on_its_floor():
    """x's two uses get G and -G (G = r^-1 X, pruned at r^-2): x's cotangent is undetermined; w's, through x and a third
    use seeded at r^0, holds that use's order and x's floor, and does not read x's refusal."""
    tape, _, (x, y, _), leaf, _ = _pruned_tape()
    w = leaf([(0, x)], "w")
    through = tape.scale(w, Scalar(1.0), "x")
    u, v = (tape.scale(through, Scalar(1.0), name) for name in ("u", "v"))
    third = tape.scale(w, Scalar(1.0), "third")
    cotangent = Series({Fraction(-1): Term(x, {})}, Floor(Fraction(-2)))
    tape.backward([(u, cotangent), (v, -cotangent), (third, Series.of(y))])
    assert through.cotangent().undetermined and through.grad_refused == {f"x (gradient): {UNDETERMINED}"}
    assert set(w.cotangent().terms) == {0} and w.cotangent().floor.order == -2 and w.grad_refused == frozenset()


def _summed_out_layout():
    """Growing dims w, u, v and a source s along v only: a sum of a part odd under s over w or u is summed out
    (`Layout.sum_of`: coefficient 0, its CLT not represented)."""
    graph = Graph()
    w, u, v = (graph.dim(name, width=1) for name in ("w", "u", "v"))
    graph.input("x", w, encoding="dense")
    layout = Layout(graph, {"w": 4, "u": 4, "v": 4}, 1)
    layout.add_source("s", [v])
    return Tape(layout), w, u, torch.Generator().manual_seed(2)


def test_an_unrepresented_clt_below_the_window_is_a_floor_not_a_decided_zero():
    """sum_w (Pe + r^-1 Po) Q with Po odd under s: Po Q's CLT (r^-1/2) is not represented; it is the floor, so cancelling
    the represented Pe Q leaves an undetermined value, not zero (executed: the CLT of sum_w Po Q, nonzero)."""
    tape, w, _, gen = _summed_out_layout()
    pe, po, q = (torch.randn(4, generator=gen, dtype=torch.float64) for _ in range(3))

    def leaf(items, name):
        return Node.leaf(Series({Fraction(e): Term(c, p) for e, c, p in items}), (w,), (4,), name)
    a = leaf([(0, pe, {}), (-1, po, source("s"))], "a")
    b = leaf([(0, q, {})], "b")
    o1 = tape.bilinear(lambda x, y: (x * y).sum(-1), a, b, (), moment=(w,), name="o1")
    o2 = tape.bilinear(lambda x, y: (x * y).sum(-1), leaf([(0, pe, {})], "a2"), b, (), moment=(w,), name="o2")
    assert o1.value.floor.order == Fraction(-1, 2) and bool((po * q).any())
    s = tape.add(o1, Node.leaf(-o2.value, (), (), "minus"), "s")
    assert s.refused == {f"s: {UNDETERMINED}"} and s.value.undetermined


def test_an_unrepresented_clt_in_a_cotangent_is_its_floor():
    """b's cotangent: Y through a, -Y directly, and a's sum over u of a cotangent odd under s (summed out: not
    represented, r^-2 + 1/2): b's is undetermined and refused, a's keeps its order with that floor."""
    tape, w, u, gen = _summed_out_layout()
    b = Node.leaf(Series.of(torch.randn(4, generator=gen, dtype=torch.float64)), (w,), (4,), "b")
    c = Node.leaf(Series.of(torch.randn(4, 4, generator=gen, dtype=torch.float64)), (u, w), (4, 4), "c")
    a = tape.scale(b, Scalar(1.0), "a")
    out = tape.add(a, c, "out")
    through, direct = tape.scale(a, Scalar(1.0), "through"), tape.scale(b, Scalar(1.0), "direct")
    y = Series.of(torch.randn(4, generator=gen, dtype=torch.float64))
    odd = Series({Fraction(-2): Term(torch.randn(4, 4, generator=gen, dtype=torch.float64), source("s"))})
    tape.backward([(out, odd), (through, y), (direct, -y)])
    assert set(a.cotangent().terms) == {0} and a.cotangent().floor.order == Fraction(-3, 2)
    assert b.cotangent().undetermined and b.grad_refused == {f"b (gradient): {UNDETERMINED}"}


def _at(series: Series, r: float) -> torch.Tensor:
    return sum(t.coef * r ** float(e) for e, t in series.terms.items())


def _smooth_case(all_orders):
    """sin(X + r^-g Y + r^-2 Z) against its exact value; Z pruned below the window."""
    gen = torch.Generator().manual_seed(3)
    x, y, z = (torch.randn(5, generator=gen, dtype=torch.float64) for _ in range(3))
    gap = Fraction(1, 3) if all_orders else Fraction(1, 2)
    full = Series({Fraction(0): Term(x, {}), -gap: Term(y, {}), Fraction(-2): Term(z, {})})
    value = smooth(torch.sin, [Series(full.terms).prune()], [None], all_orders=all_orders)
    return value, lambda r: torch.sin(sum(t.coef * r ** float(e) for e, t in full.terms.items()))


def _summed_case(bilinear):
    """A sum over a growing dim of parts odd under a source along it (CLT), with a pruned order, against the same op on
    each unpruned order alone, summed (bilinear: the product with an even operand, b1's coefficient-0 pair too)."""
    graph = Graph()
    n, v = graph.dim("n", width=1), graph.dim("v", width=1)
    graph.input("x", n, encoding="dense")
    layout = Layout(graph, {"n": 2, "v": 2}, 4)
    layout.add_source("A", (n,))
    layout.add_source("S", (v,))
    tape = Tape(layout)
    gen = torch.Generator().manual_seed(4)
    terms = {Fraction(0): source("A"), Fraction(-1, 2): source("A"), Fraction(-2): source("A")}
    if bilinear:
        terms[Fraction(-1)] = source("S")        # summed out: its CLT not represented (b1)
    full = {e: Term(torch.randn(3, 8, generator=gen, dtype=torch.float64), p) for e, p in terms.items()}
    if not bilinear:
        def op(series):
            return tape._summed_map(series, lambda c: c.sum(-1), (n,), ("B",))
        return op(Series(full).prune()), lambda r: sum(_at(op(Series({e: t})), r) for e, t in full.items())
    other = Series.of(torch.randn(3, 8, generator=gen, dtype=torch.float64))

    def op(series):
        return series_bilinear(lambda a, b: (a * b).sum(-1), series, other,
                               moment=lambda p: layout.sum_of(p, (n,), ("B",)), fluctuations=True)

    def exact(r):           # a coefficient-0 pair is the CLT of its particle sum: sqrt(base / V) r^1/2
        clt = {e: t for e, t in full.items() if t.parity == source("S")}
        return sum(_at(op(Series({e: t})), r) for e, t in full.items() if e not in clt) + sum(
            (t.coef * other.coef(0)).sum(-1) * math.sqrt(2 / 8) * r ** float(e + Fraction(1, 2)) for e, t in clt.items())
    return op(Series(full).prune()), exact


@pytest.mark.parametrize("case", ["smooth", "smooth all orders", "summed CLT", "bilinear CLT"])
def test_a_floor_bounds_what_was_pruned(case):
    """The pruned result's error against the unpruned one falls at least like r^floor (its slope from r = 1e2 to 1e4)."""
    value, exact = {"smooth": lambda: _smooth_case(False), "smooth all orders": lambda: _smooth_case(True),
                    "summed CLT": lambda: _summed_case(False), "bilinear CLT": lambda: _summed_case(True)}[case]()
    errors = [float((_at(value, r) - exact(r)).abs().max()) for r in (1e2, 1e4)]
    assert errors[1] > 0
    assert math.log(errors[1] / errors[0]) / math.log(1e2) <= float(value.floor.order) + 0.05


def _scan_model():
    graph = Graph()
    source_tensor = graph.input("x", graph.dim("feature"), encoding="dense")
    output = graph.scan(source_tensor, "prefix", "prod", 1)
    graph.loss(graph.linear(output, graph.dim("out"), "W_out"))
    d = derive_for(graph, SGD)
    model = LimitModel(graph, d, parameterize(d, SGD), SGD, {"feature": 1, "out": 3}, virtual=1, sample=8)
    return model, source_tensor, output.producer


def test_a_cancellation_through_a_scans_per_coordinate_prune_is_refused_not_a_decided_zero():
    """x = a + b/r along a fixed scan axis: prefix 1 = a0 a1 + (a0 b1 + b0 a1)/r + b0 b1/r^2, whose r^-2 the product's
    per-coordinate prune cuts (`Series.prune`): its floor, on prefix 1 only. Subtracting the kept orders leaves b0 b1/r^2
    executed: undetermined and refused, not a decided zero. Prefix 0, cut nowhere, stays decided alone."""
    from tensor_engine.primitives import of
    model, source_tensor, op = _scan_model()
    a, b = torch.tensor([1., 2.], dtype=torch.float64), torch.tensor([3., 5.], dtype=torch.float64)
    shape = (1, 2, 1)
    value = Series.of(a.reshape(shape)) + Series.of(b.reshape(shape), -1)
    x = Node.leaf(value, model.act_axes(source_tensor), shape, "x")
    prefixes = of(op).limit(op, model, [x], 0, "prefix@0")
    assert prefixes.value.floor.order == -2 and prefixes.value.floor.support.flatten().tolist() == [False, True]
    kept = Series.of(torch.stack([a[0], a[0] * a[1]]).reshape(shape))
    kept.add_term(Fraction(-1), torch.stack([b[0], a[0] * b[1] + b[0] * a[1]]).reshape(shape), {})
    rest = model.tape.add(prefixes, Node.leaf(-kept, prefixes.axes, shape, "kept"), "rest")
    for r in (4.0, 64.0):
        executed = (a + b / r).cumprod(0) - torch.stack([a[0] + b[0] / r, a[0] * a[1] + (a[0] * b[1] + b[0] * a[1]) / r])
        assert executed[1].abs() > 0 and executed[0] == 0
    why = f"rest: {UNDETERMINED}"
    assert rest.value.undetermined and why in model.tape.refusals and why in rest.refused
    first = model.fixed_map(prefixes, lambda c: c[:, :1], prefixes.axes, "first")
    assert first.value.floor is None and first.value.lead == 0 and not first.refused


def test_a_cancellation_into_an_l2_clamp_refuses_its_branch_not_a_decided_clamp():
    """c r^2 + d r + e is pruned to c r^2 + d r (floor r^0); minus its kept orders it is undetermined at r^0, where the
    clamp (eps = 1) binds or not as ||e|| does: the branch is refused, not read as clamped (a decided zero output)."""
    from tensor_engine.tp.series import l2_clamp_branches
    from .tp_checks import norm_on_tape
    graph = Graph()
    graph.norm(graph.input("x", graph.dim("d"), encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    c, d, e = (torch.tensor([[[u, v]]], dtype=torch.float64) for u, v in ((1., 2.), (3., -1.), (0.5, 0.25)))
    full = Series.of(c, 2) + Series.of(d, 1) + Series.of(e, 0)
    assert full.floor.order == 0 and set(full.terms) == {2, 1}
    value = full - (Series.of(c, 2) + Series.of(d, 1))
    assert value.undetermined
    _, out, _, tape = norm_on_tape(graph, {"d": 2}, value, c.shape)
    assert [m for m in tape.refusals if "the clamp's branch" in m and UNDETERMINED in m]
    assert out.refused >= {m for m in tape.refusals if "the clamp's branch" in m}
    # a decided input tied at ||x|| = eps through every order above its floor: undetermined, not a rounding tie
    tied = Series.of(torch.tensor([[[0.6, 0.8]]], dtype=torch.float64)).floored(Floor(Fraction(-1, 2)))
    square_sum = lambda t: t.sum(-1, keepdim=True)    # noqa: E731
    _, _, ties, unknown = l2_clamp_branches(tied, square_sum, 1.0, Scalar(1.0, 0), c)
    assert (ties, unknown) == (0, 1)
    _, _, ties, unknown = l2_clamp_branches(Series(tied.terms), square_sum, 1.0, Scalar(1.0, 0), c)
    assert (ties, unknown) == (1, 0)


def test_a_max_pool_winner_is_not_decided_by_an_order_at_its_floor():
    """Two entries equal at r^0 and differing only at r^-1, the floor: the winner is undecided (counted as a tie, which
    `SpatialPool.limit` refuses), as it is without the r^-1 order; with no floor r^-1 decides it."""
    from tensor_engine.primitives.spatial_pool import _max_pool_winners
    value = Series.of(torch.ones(1, 1, 1, 2, dtype=torch.float64))
    value.add_term(Fraction(-1), torch.tensor([[[[1., 2.]]]], dtype=torch.float64), {})
    config = {"kernel_size": (1, 2)}
    *_, ties = _max_pool_winners(Series(value.terms), lambda t: t, (1, 1, 1, 2), config, False)
    assert ties == 0
    *_, ties = _max_pool_winners(Series(value.terms, Floor(Fraction(-1))), lambda t: t, (1, 1, 1, 2), config, False)
    assert ties == 1


def test_a_floor_on_some_coordinates_above_every_decided_order_leaves_the_whole_series_undetermined():
    """(1, 0) + (0, 7)/r^4, plus 5/r^3 on coordinate 0 (cut: its floor, there only), minus (1, 0): the executed value is
    (5/r^3, 7/r^4), of order r^-3, so the decided r^-4 is no whole-series lead: refused; coordinate 1 alone is decided."""
    graph = Graph()
    d = graph.dim("d")
    graph.input("x", d, encoding="dense")
    tape = Tape(Layout(graph, {"d": 2}, 1))
    axes, shape = ("B", "P", d), (1, 1, 2)

    def leaf(orders, name):
        return Node.leaf(Series({Fraction(e): Term(torch.tensor(c, dtype=torch.float64).reshape(shape), {})
                                 for e, c in orders}), axes, shape, name)
    a = tape.add(leaf([(0, [1., 0.]), (-4, [0., 7.])], "a"), leaf([(-3, [5., 0.])], "b"), "sum")
    assert a.value.floor.order == -3 and not a.value.undetermined
    s = tape.add(a, leaf([(0, [-1., 0.])], "minus"), "s")
    assert s.value.lead == -4 and s.value.undetermined and s.refused == {f"s: {UNDETERMINED}"}
    alone = s.value.map(lambda c: c[..., 1:])
    assert alone.floor is None and alone.lead == -4 and not alone.undetermined


def test_disjoint_decided_factors_with_floors_are_no_decided_zero_gradient():
    """D (1, 0) with a floor r^-1 and X (0, 1): every product of their terms is zero, their floors' is not."""
    from tensor_engine.tp.updates import leading_common
    d = Series.of(torch.tensor([[1., 0.]], dtype=torch.float64)).floored(Floor(Fraction(-1)))
    x = Series.of(torch.tensor([[0., 1.]], dtype=torch.float64))
    with pytest.raises(LimitRefusal, match="every product of its decided orders is zero"):
        leading_common([(d, x)])
    assert leading_common([(Series(d.terms), x)]) is None


def test_a_kinked_map_is_floored_where_its_taylor_series_is_wrong():
    """relu(x0 + r^-1/2 x1) misses a remainder of RMS r^-3/4 and relu'(x) one of RMS r^-1/4: neither is a decided zero
    above those orders. A base point exactly on the kink holds it on a fixed share of coordinates: order r^-1/2."""
    half = Fraction(-1, 2)
    x0, x1 = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float64), torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
    x = Series.of(x0) + Series.of(x1).scale(1.0, half)
    assert smooth(torch.relu, [x], [1], kink=Kink(1, (0.0,))).floor.order == Fraction(-3, 4)
    atom = Series.of(x0 * torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)) + Series.of(x1).scale(1.0, half)
    assert smooth(torch.relu, [atom], [1], kink=Kink(1, (0.0,))).floor.order == half
    # a zero row is a structural zero: the unknown part does not move it off the kink
    row = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    zero_row = Series.of(x0 * row) + Series.of(x1 * row).scale(1.0, half)
    step = smooth(lambda a: (a > 0).double(), [zero_row.floored(Floor(Fraction(-3, 2)))], [None], kink=Kink(0, (0.0,)))
    assert step.floor.order == Fraction(-1, 4)
    unknown = Series(floor=Floor(half))      # nothing known: every coordinate may sit on the kink
    base = [torch.zeros(3, dtype=torch.float64)]
    assert smooth(torch.nn.functional.relu6, [unknown], [None], like=base, kink=Kink(0, (0.0,))).floor.order == 0
    graph = Graph()
    d = graph.dim("d")
    layout = Layout(graph, {"d": 3}, 1)
    tape = Tape(layout, torch.float64, False, Resolution())
    node = Node.leaf(x, (d,), (3,), "x")
    out = tape.smooth(torch.relu, [node], [1], (d,), name="relu", kink=Kink(1, (0.0,)))
    tape.backward([(out, Series.of(torch.ones(3, dtype=torch.float64)))])
    assert node.grad.floor.order == Fraction(-1, 4)


def test_the_activation_limit_takes_its_kinks_from_the_registry():
    graph = Graph()
    d, n = graph.dim("d"), graph.dim("n", width=1)
    hidden = graph.linear(graph.input("x", d, encoding="dense"), n, "W0")
    graph.loss(graph.linear(graph.act(hidden, "relu", "a"), graph.dim("out"), "W_out"), CROSS_ENTROPY)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"d": 3, "n": 4, "out": 3},
                       base_lr=0.1, virtual=16, sample=16)
    x = torch.randn(1, 2, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    tokens = torch.zeros(1, 2, dtype=torch.long)
    trace = model.train(tokens, torch.tensor([[0, 1]]), 1, inputs={"x": x})
    before, after = trace.values[0][("W0", 0)], trace.values[1][("W0", 0)]
    moved = max(e for e in after.terms if e < before.lead)
    assert trace.values[1][("a", 0)].floor.order == Fraction(3, 2) * moved


def test_muon_on_a_storage_mapped_table_moves_only_the_looked_up_rows():
    graph = Graph()
    vocab, d, out = graph.dim("vocab"), graph.dim("d", width=1), graph.dim("out")
    hidden = graph.linear(graph.input("ids", vocab), d, "E")
    hidden.producer.attrs["parameter_map"] = ParameterMap(0.0, 1.0, torch.t, (), False, (vocab, d), (1, 0))
    graph.loss(graph.linear(graph.act(hidden, "tanh", "a"), out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(graph, MUON)
    model = LimitModel(graph, derivation, parameterize(derivation, MUON), MUON, {"vocab": 10, "d": 8, "out": 8},
                       virtual=32, base_lr=0.1)
    table = model.params["E__0"]
    before = table.value
    model.train(torch.tensor([[0, 3, 5, 6]]), torch.tensor([[1, 2, 4, 7]]), 1)
    delta = table.value - before
    moved = delta.terms[delta.lead].coef.abs().sum(1) > 1e-9
    assert moved.nonzero().flatten().tolist() == [0, 3, 5, 6]


def test_limit_betas_are_the_finite_runs_at_a_batch_ratio():
    graph = Graph()
    d, n = graph.dim("d"), graph.dim("n", width=1)
    hidden = graph.linear(graph.input("x", d, encoding="dense"), n, "W0")
    graph.loss(graph.linear(graph.act(hidden, "tanh", "a"), graph.dim("out"), "W_out"), CROSS_ENTROPY)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale.noise_dominated(duration_exponent=Fraction(1)))
    base, ratios = {"d": 3, "n": 4, "out": 3}, {"batch": 4.0}
    model = LimitModel(graph, derivation, rules, ADAM, base, ratios=ratios, virtual=16, sample=16)
    finite = GraphModel(graph, derivation, rules, Shape(base, AxisRatios(ratios), {}))
    groups = _measuring_param_groups(finite, 1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99))
    taken = {group["name"].rsplit("__", 1)[0]: group["betas"] for group in groups}
    assert taken != {name: (0.9, 0.99) for name in taken}      # the clocks move with the batch
    assert {name: model.hyper[name].betas for name in taken} == taken
    undetermined = {name: dataclasses.replace(rule, weight_decay=Undetermined("off the family"))
                    for name, rule in rules.items()}
    with pytest.raises(LimitRefusal, match="weight_decay is undetermined"):
        LimitModel(graph, derivation, undetermined, ADAM, base, ratios=ratios, virtual=16, sample=16)


def test_a_convolution_by_a_grown_weight_is_refused_not_crashed():
    graph = Graph()
    c, n, kernel = graph.dim("in"), graph.dim("n", width=1), graph.dim("kernel")
    hidden = graph.act(graph.linear(graph.input("x", c, encoding="dense"), n, "W0"), "tanh", "a0")
    conv = graph.act(graph.conv(hidden, n, kernel, "C1"), "tanh", "a1")
    graph.loss(graph.linear(conv, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    reference = limit_reference(derive_for(graph, SGD), {"in": 8, "n": 8, "kernel": 3, "out": 8}, lr=0.1, steps=1,
                                robust=0, virtual=16, sample=64)
    assert not reference.rows
    assert any("shifted windows" in gap.reason for gap in reference.out_of_reach)


def test_a_supplied_loss_law_and_a_traced_map_state_what_their_floors_assume():
    graph = Graph()
    d = graph.dim("d")
    output = graph.gain(graph.input("x", d, encoding="dense"), "gain", (d,))
    output.producer.attrs["parameter_map"] = ParameterMap(1.0, 2.0, lambda value: value.square(), value_changing=True)
    graph.loss(output, Objective(law=lambda values, targets: values, batch="mean"))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, {"d": 3}, virtual=8, sample=16)
    model.forward(torch.zeros(1, 1, dtype=torch.long), inputs={"x": torch.ones(1, 1, 3, dtype=torch.float64)})
    model.backward(torch.zeros(1, 1, dtype=torch.long))
    assert [stated for _, stated in model.stated] == [CONTINUOUS_MAP, SUPPLIED_LAW_MAY_JUMP]


def test_a_supplied_loss_law_that_may_jump_at_the_base_output_leaves_the_seed_at_order_one():
    """A readout's output is all fluctuation (base 0, r^-1/2): sign(y - t) is +-1 at finite width, sign(0) in the
    limit, so the seed's unknown part is order 1."""
    graph = Graph()
    hidden = graph.linear(graph.input("x", graph.dim("d"), encoding="dense"), graph.dim("n", width=1), "input")
    objective = Objective(law=lambda values, targets: torch.sign(values - targets), batch="mean")
    graph.loss(graph.linear(hidden, graph.dim("out"), "head"), objective)
    derivation = derive_for(graph, SGD)
    base = {"d": 3, "n": 4, "out": 2}
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, base, virtual=8, sample=16)
    zeros = torch.zeros(1, 1, dtype=torch.long)
    model.forward(zeros, inputs={"x": torch.ones(1, 1, 3, dtype=torch.float64)})
    model.backward(zeros)
    assert model.values[("head", 0)].grad.floor.order == 0
