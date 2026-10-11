import math
from fractions import Fraction
from itertools import product

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import KINDS, of
from tensor_engine.primitives.loss import Loss
from tensor_engine.primitives.keymask import keymask, objective
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _inputs
from tensor_engine.tp.program import LimitModel


def _loss(kind="mse", target=True, auxiliary=False):
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target_tensor = graph.input("target", d, encoding="dense") if target else None
    output = graph.loss(prediction, kind=kind, target=target_tensor, auxiliary=auxiliary)
    return output.producer


def _slope(sizes, values):
    x = torch.tensor([math.log(size) for size in sizes], dtype=torch.float64)
    y = torch.tensor([math.log(value) for value in values], dtype=torch.float64)
    return ((x - x.mean()) * (y - y.mean())).sum().item() / (x - x.mean()).square().sum().item()


@pytest.mark.parametrize(
    "case",
    product(("mse", "cross_entropy"), ("mean", "sum"), (False, True),
            (False, True), (False, True), (1, 2), ("automatic", "explicit"),
            (False, True), ("none", "some", "all")),
)
def test_objective_construction_surface_is_total(case):
    (kind, reduction, pairwise, feature_growth, position_growth, loss_count,
     target_mode, weighted, ignored) = case
    graph = Graph(seq=Mono.of(seq=1) if position_growth else Mono())
    d = graph.dim("d", width=1) if feature_growth else graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    if pairwise:
        prediction = graph.contract(prediction, prediction, over=d, name="scores", scale=Mono())
    target = None
    if target_mode == "explicit":
        target = graph.input("target", prediction.dims, encoding="dense")
    if loss_count == 2:
        first = graph.input("first", d, encoding="dense")
        first_target = graph.input("first_target", d, encoding="dense")
        graph.loss(first, kind="mse", target=first_target)

    supported = (reduction == "mean" and not pairwise
                 and not weighted and ignored == "none"
                 and (kind == "mse" or target_mode == "automatic"))
    kwargs = dict(kind=kind, target=target, reduction=reduction, weighted=weighted,
                  ignore_index=None if ignored == "none" else -100,
                  name="objective")
    if supported:
        assert graph.loss(prediction, **kwargs).producer.attrs["reduction"] == "mean"
    else:
        with pytest.raises((NotImplementedError, ValueError), match="objective"):
            graph.loss(prediction, **kwargs)


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
@pytest.mark.parametrize("classes,positions", [(3, 1), (3, 2), (3, 4), (12, 2), (3, 8)])
def test_finite_objective_consumers_match_autograd(kind, classes, positions):
    """GraphModel and validation match finite autograd for the declared mean."""
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d", width=1)
    prediction = graph.input("prediction", d, encoding="dense")
    target_node = graph.input("target", d, encoding="dense") if kind == "mse" else None
    op = graph.loss(prediction, kind=kind, target=target_node).producer
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"d": 1}, {"width": classes}, {}))
    logits = torch.linspace(-0.7, 0.9, 2 * positions * classes, dtype=torch.float64)
    logits = logits.reshape(2, positions, classes).requires_grad_()
    if kind == "mse":
        target = torch.linspace(0.4, -0.2, logits.numel(), dtype=torch.float64).reshape_as(logits)
        inputs = {"prediction": logits, "target": target}
        external = torch.empty(())
        expected = torch.nn.functional.mse_loss(logits, target)
        values = {"target": [target]}
    else:
        target = torch.arange(2 * positions).reshape(2, positions) % classes
        inputs = {"prediction": logits}
        external = target
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1, classes), target.reshape(-1))
        values = None
    outputs, _ = model(None, inputs=inputs)
    graph_value = model.objective(outputs, external)
    validation_value = of(op).validation_objective(op, outputs[0], external, 2, values)
    expected_grad = torch.autograd.grad(expected, logits, retain_graph=True)[0]

    torch.testing.assert_close(graph_value, expected)
    torch.testing.assert_close(validation_value, expected)
    gradient = torch.autograd.grad(graph_value, logits, retain_graph=True)[0]
    torch.testing.assert_close(gradient, expected_grad)
    assert gradient.square().mean().sqrt().item() == pytest.approx(expected_grad.square().mean().sqrt().item(), rel=0, abs=1e-15)
    assert gradient.abs().mean().item() == pytest.approx(expected_grad.abs().mean().item(), rel=0, abs=1e-15)
    torch.testing.assert_close(torch.autograd.grad(validation_value, logits)[0], expected_grad)


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
def test_mean_gradient_rms_slopes_include_features_and_positions(kind):
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d", width=1)
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense") if kind == "mse" else None
    graph.loss(prediction, kind=kind, target=target)
    derivation = derive_for(graph, ADAM)
    expected = Mono.of(width=-1, seq=-1) if kind == "mse" else Mono.of(width=-0.5, seq=-1)
    assert derivation.grad[prediction.name] == expected

    for axis, sizes in (("width", (64, 128, 256, 512)), ("seq", (8, 16, 32, 64))):
        rms = []
        for size in sizes:
            classes, positions = (size, 2) if axis == "width" else (64, size)
            value = torch.zeros(2, positions, classes, dtype=torch.float64, requires_grad=True)
            goal = torch.ones_like(value) if kind == "mse" else torch.zeros(2, positions, dtype=torch.long)
            loss = (torch.nn.functional.mse_loss(value, goal) if kind == "mse" else
                    torch.nn.functional.cross_entropy(value.reshape(-1, classes), goal.reshape(-1)))
            rms.append(torch.autograd.grad(loss, value)[0].square().mean().sqrt().item())
        assert _slope(sizes, rms) == pytest.approx(float(expected.get(axis)), abs=0.01)


def test_mse_scale_and_change_include_the_target_and_quadratic_update():
    op = _loss()
    n1 = Mono.of(width=-1)
    terms = of(op).forward(op, [n1, n1], None, None)
    changes = of(op).delta(op, [n1, n1], [Mono(), None], None, None)

    assert all(term == Mono.of(width=-2) for term in terms)
    assert Mono() in changes
    assert of(op).backward(op, [n1, n1], Mono(), None, None, None) == [n1, n1]


def test_automatic_mse_target_uses_the_prediction_scale_consistently():
    op = _loss(target=False)
    n1 = Mono.of(width=-1)

    assert all(term == Mono.of(width=-2) for term in of(op).forward(op, [n1, Mono()], None, None))
    assert of(op).backward(op, [n1, Mono()], Mono(), None, None, None) == [n1, n1]


def test_mse_moments_and_structural_zeros_use_both_operands():
    op = _loss()

    with pytest.raises(NotImplementedError, match="operand correlation model"):
        of(op).predict(op, [(1.0, 1.0), (0.5, 1.0)], None)
    assert of(op).forward_zero(op, [False, True], None) is False
    assert of(op).forward_zero(op, [True, True], None) is True
    assert of(op).backward_zero(op, [True, True], None) == ([True, True], None)


def test_automatic_mse_target_and_executed_objective_follow_prediction_scale():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.scale(graph.input("x", d, encoding="dense"), Mono.of(width=-1), "prediction")
    graph.loss(prediction, kind="mse")
    derivation = derive_for(graph, ADAM)
    losses = []
    targets = []
    for width in (1.0, 100.0):
        shape = Shape({"d": 4}, {"width": width}, {})
        torch.manual_seed(3)
        inputs = _inputs(graph, shape, 2, 3, derivation)
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape)
        outputs, _ = model(None, inputs=inputs)
        losses.append(model.objective(outputs, torch.empty(())).item())
        targets.append(inputs[graph.losses[prediction].inputs[1].name].square().mean().sqrt().item())

    assert targets[1] / targets[0] == pytest.approx(1e-2)
    assert losses[1] / losses[0] == pytest.approx(1e-4)


@pytest.mark.parametrize("consumer", ["finite", "limit"])
def test_automatic_mse_target_follows_pooled_prediction_positions(consumer):
    graph = Graph()
    d = graph.dim("d")
    block = graph.dim("block")
    values = graph.input("values", d, encoding="dense")
    logits = graph.input("logits", d, encoding="dense")
    prediction = graph.pool(values, logits, block, "prediction", bias=False)
    graph.loss(prediction, kind="mse")
    derivation = derive_for(graph, ADAM)
    inputs = {
        "values": torch.ones(1, 4, 1, dtype=torch.float64),
        "logits": torch.zeros(1, 4, 1, dtype=torch.float64),
        "prediction_mse_target": torch.zeros(1, 2, 1, dtype=torch.float64),
    }
    if consumer == "finite":
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                           Shape({"d": 1, "block": 2}, {}, {}))
        outputs, _ = model(None, inputs=inputs)
        objective = model.objective(outputs, torch.empty(()))
        assert outputs[0].shape == (1, 2, 1)
        assert objective.item() == pytest.approx(1)
        return

    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"d": 1, "block": 2}, virtual=2, sample=4)
    model.forward(torch.zeros(1, 4, dtype=torch.long), inputs=inputs)
    assert model.values[(prediction.name, 0)].shape == (1, 2, 1)
    model.backward(torch.empty(()))


def test_explicit_mse_broadcast_layout_is_rejected():
    op = _loss()
    with pytest.raises(ValueError, match="broadcasting is unsupported"):
        of(op).objective(op, torch.ones(1, 1, 1), torch.zeros(1, 4, 1))


def test_objective_uses_operands_from_the_supplied_forward_for_value_and_gradient():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    graph.loss(prediction, kind="mse", target=target)
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {}, {}))
    first = torch.tensor([[[1.0]]], requires_grad=True)
    first_outputs, _ = model(None, inputs={"prediction": first, "target": torch.zeros_like(first)})
    second = torch.tensor([[[3.0]]], requires_grad=True)
    model(None, inputs={"prediction": second, "target": torch.zeros_like(second)})

    objective = model.objective(first_outputs, torch.empty(()))
    objective.backward()

    assert objective.item() == pytest.approx(1.0)
    torch.testing.assert_close(first.grad, torch.full_like(first, 2.0))
    assert second.grad is None


def test_objective_retains_each_forward_when_predictions_alias():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    graph.loss(prediction, kind="mse", target=target)
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {}, {}))
    value = torch.ones(1, 1, 1, requires_grad=True)
    first, _ = model(None, inputs={"prediction": value, "target": torch.zeros_like(value)})
    second, _ = model(None, inputs={"prediction": value, "target": torch.full_like(value, 3)})
    assert first[0] is second[0]

    first_loss = model.objective(first, torch.empty(()))
    second_loss = model.objective(second, torch.empty(()))
    assert first_loss.item() == pytest.approx(1)
    assert second_loss.item() == pytest.approx(4)
    torch.testing.assert_close(torch.autograd.grad(first_loss, value)[0], torch.full_like(value, 2))
    torch.testing.assert_close(torch.autograd.grad(second_loss, value)[0], torch.full_like(value, -4))


def test_unsupported_objective_configurations_are_rejected_at_construction():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    with pytest.raises(NotImplementedError, match="mse.*reduction 'sum'"):
        graph.loss(prediction, kind="mse", target=target, reduction="sum")

    pairwise_graph = Graph()
    d = pairwise_graph.dim("d")
    x = pairwise_graph.input("x", d, encoding="dense")
    scores = pairwise_graph.contract(x, x, over=d, name="scores", scale=Mono())
    with pytest.raises(NotImplementedError, match="mse.*pairwise prediction 'scores'"):
        pairwise_graph.loss(scores, kind="mse")


def test_growing_mse_mean_and_identical_objective_derivations():
    graph = Graph()
    d = graph.dim("d", width=1)
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    objective = graph.loss(prediction, kind="mse", target=target)
    derivation = derive_for(graph, ADAM)
    assert derivation.grad[prediction.name] == Mono.of(width=-1)

    zero_graph = Graph()
    d = zero_graph.dim("d")
    prediction = zero_graph.input("prediction", d, encoding="dense")
    objective = zero_graph.loss(prediction, kind="mse", target=prediction)
    zero = derive_for(zero_graph, ADAM)
    assert zero.forward[objective.name] is None
    assert zero.delta[objective.name] is None
    assert zero.grad[prediction.name] is None


@pytest.mark.parametrize("consumer", ["single", "validation"])
def test_mse_reduction_consumers_match_growing_feature_and_position_slopes(consumer):
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d", width=1)
    prediction = graph.input("prediction", d, encoding="dense")
    raw_target = graph.input("raw_target", d, encoding="dense")
    target = graph.scale(raw_target, Mono(), "target")
    graph.loss(prediction, kind="mse", target=target)
    derivation = derive_for(graph, ADAM)
    assert derivation.grad[prediction.name] == Mono.of(width=-1, seq=-1)

    feature_rms = []
    position_rms = []
    for width, positions, destination in ((4, 2, feature_rms), (16, 2, feature_rms),
                                           (4, 2, position_rms), (4, 8, position_rms)):
        model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                           Shape({"d": 1}, {"width": width}, {}))
        value = torch.ones(2, positions, width, dtype=torch.float64, requires_grad=True)
        raw = torch.zeros_like(value, requires_grad=True)
        inputs = {"prediction": value, "raw_target": raw}
        outputs, recorded = model(None, inputs=inputs)
        op = graph.losses[prediction]
        if consumer == "validation":
            objective = of(op).validation_objective(op, outputs[0], None, 2,
                                                     {"target": [raw * 1]})
        else:
            objective = model.objective(outputs, torch.empty(()))
        destination.append(torch.autograd.grad(objective, value)[0].square().mean().sqrt().item())

    assert feature_rms[1] / feature_rms[0] == pytest.approx(0.25)
    assert position_rms[1] / position_rms[0] == pytest.approx(0.25)


@pytest.mark.parametrize("base_width,virtual", [(2, 4), (3, 16)])
@pytest.mark.parametrize("positions", [1, 3, 7])
def test_limit_mse_computed_operand_gradients_match_finite_autograd(base_width, virtual, positions):
    graph = Graph()
    d_in = graph.dim("in")
    d = graph.dim("d", width=1)
    x = graph.input("x", d_in, encoding="dense")
    prediction = graph.linear(x, d, "prediction")
    target = graph.linear(x, d, "target")
    graph.loss(prediction, kind="mse", target=target)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 2, "d": base_width}, virtual=virtual, sample=16)
    model.forward(torch.zeros(1, positions, dtype=torch.long),
                  inputs={"x": torch.ones(1, positions, 2, dtype=torch.float64)})
    prediction_node = model.values[(prediction.name, 0)]
    target_node = model.values[(target.name, 0)]
    finite_prediction = prediction_node.value.coef(0).detach().requires_grad_()
    finite_target = target_node.value.coef(0).detach().requires_grad_()
    finite_loss = torch.nn.functional.mse_loss(finite_prediction, finite_target)
    finite_grads = torch.autograd.grad(finite_loss, (finite_prediction, finite_target))

    model.backward(torch.empty(()))
    prediction_grad = prediction_node.grad
    target_grad = target_node.grad
    assert prediction_grad.lead == Fraction(-1)
    assert target_grad.lead == Fraction(-1)
    # A coefficient of r^-1 represents the finite gradient divided by r. This
    # exact comparison is intentionally sensitive to any constant divisor error.
    torch.testing.assert_close(prediction_grad.coef(-1) / virtual, finite_grads[0], rtol=0, atol=1e-12)
    torch.testing.assert_close(target_grad.coef(-1) / virtual, finite_grads[1], rtol=0, atol=1e-12)


def test_limit_mse_seed_coefficient_is_independent_of_virtual_particles():
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout

    graph = Graph()
    d = graph.dim("d", width=1)
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    op = graph.loss(prediction, kind="mse", target=target).producer
    coefficients = []
    for virtual in (4, 16):
        layout = Layout(graph, {"d": 2}, virtual)
        value = torch.ones(1, 1, layout.vsize(d), dtype=torch.float64)
        nodes = [SimpleNamespace(shape=value.shape, value=Series.of(value)),
                 SimpleNamespace(shape=value.shape, value=Series.of(torch.zeros_like(value)))]
        model = SimpleNamespace(dtype=torch.float64, layout=layout)
        seed = Loss().limit_seeds(op, model, nodes, None)[0][1]
        assert seed.lead == Fraction(-1)
        coefficients.append(seed.coef(-1).mean().item())
    assert coefficients == pytest.approx([1.0, 1.0])


def test_graph_model_rejects_reduction_override():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    graph.loss(prediction, kind="mse", target=target)
    model = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {}))
    value = torch.ones(1, 1, 2, requires_grad=True)
    outputs, _ = model(None, inputs={"prediction": value, "target": torch.zeros_like(value)})
    with pytest.raises(NotImplementedError, match="reduction override 'sum'.*declared 'mean'"):
        model.objective(outputs, torch.empty(()), reduction="sum")


def test_cross_entropy_ignored_targets_are_explicitly_rejected():
    op = _loss("cross_entropy", target=False)
    with pytest.raises(NotImplementedError, match="prediction_cross_entropy.*ignored"):
        of(op).objective(op, torch.zeros(1, 1, 3), torch.tensor([[-100]]))


def test_ce_coefficient_seed_rejects_unsupported_class_layout():
    from tensor_engine.claims import coefficient_certificates as cc

    graph = Graph()
    f = graph.dim("f")
    d = graph.dim("d")
    x = graph.input("x", (f, d), encoding="dense")
    prediction = x
    op = graph.loss(prediction, name="objective").producer
    result = of(op).certificate_seed(op, prediction, {}, None)
    assert isinstance(result, cc.Unavailable)
    assert "objective:" in result.reason


def test_ce_first_step_seed_rejects_multiple_feature_axes():
    graph = Graph()
    f = graph.dim("f")
    d = graph.dim("d")
    x = graph.input("x", (f, d), encoding="dense")
    op = graph.loss(x, name="objective").producer
    with pytest.raises(NotImplementedError, match="objective:.*one feature axis"):
        of(op).first_step_seeds(op, None, None)


def test_automatic_mse_target_after_pool_and_all_feature_mix_matches_tp():
    graph = Graph()
    d = graph.dim("d")
    block = graph.dim("block")
    values = graph.input("values", d, encoding="dense")
    logits = graph.input("logits", d, encoding="dense")
    pooled = graph.pool(values, logits, block, "pooled", bias=False)
    prediction = graph.mix(pooled, pooled, over=d, name="prediction")
    objective_node = graph.loss(prediction, kind="mse")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    inputs = {
        "values": torch.ones(1, 4, 1, dtype=torch.float64, requires_grad=True),
        "logits": torch.zeros(1, 4, 1, dtype=torch.float64),
        "prediction_mse_target": torch.zeros(1, 2, dtype=torch.float64),
    }
    finite = GraphModel(graph, derivation, rules, Shape({"d": 1, "block": 2}, {}, {}))
    outputs, _ = finite(None, inputs=inputs)
    actual = finite.objective(outputs, torch.empty(()))
    assert outputs[0].shape == (1, 2)
    expected = torch.nn.functional.mse_loss(outputs[0], inputs["prediction_mse_target"][:, :2])
    torch.testing.assert_close(actual, expected)
    finite_grad = torch.autograd.grad(actual, inputs["values"])[0]
    limit = LimitModel(graph, derivation, rules, ADAM, {"d": 1, "block": 2}, virtual=2, sample=4)
    limit.forward(torch.zeros(1, 4, dtype=torch.long),
                  inputs={name: value.detach() for name, value in inputs.items()})
    op = objective_node.producer
    operands = [limit.values[(operand.name, 0)] for operand in op.inputs]
    limit_objective = of(op).limit(op, limit, operands, 0, objective_node.name)
    torch.testing.assert_close(limit_objective.value.coef(0), actual)
    limit.backward(torch.empty(()))
    torch.testing.assert_close(limit.values[(values.name, 0)].grad.coef(0), finite_grad)


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_pairwise_objective_construction_requires_explicit_key_classes(kind, masked, auxiliary):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    scores = graph.contract(x, x, over=d, name="scores", scale=Mono())
    if masked:
        scores = graph.keymask(scores, "visible", "window", count=2)
    if kind == "cross_entropy" and auxiliary:
        op = graph.loss(scores, kind=kind, name="objective", auxiliary=True).producer
        assert op.attrs["class_position"] == 2
    else:
        with pytest.raises(NotImplementedError, match=f"objective: pairwise prediction '{scores.name}'"):
            graph.loss(scores, kind=kind, name="objective", auxiliary=auxiliary)
        assert not graph.losses


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("positions", [1, 2, 4, 7])
def test_ce_first_step_seed_moments_match_exact_autograd(batch, positions):
    from tensor_engine.step_constants import Stat, StepContext, sign_mean, sum_root

    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    op = graph.loss(prediction).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    sc = StepContext(model.ctx, batch, positions)
    seeds = of(op).first_step_seeds(op, Stat(0.0), sc)
    logits = torch.zeros(batch, positions, 3, dtype=torch.float64, requires_grad=True)
    target = torch.zeros(batch, positions, dtype=torch.long)
    loss = of(op).objective(op, logits, target)
    gradient = torch.autograd.grad(loss, logits)[0]
    for seed in seeds[:2]:
        assert seed.rms == pytest.approx(gradient.square().mean().sqrt().item(), rel=0, abs=1e-15)
        assert seed.abs == pytest.approx(gradient.abs().mean().item(), rel=0, abs=1e-15)
        assert seed.abs <= seed.rms
        expected_root = gradient.abs().mean() / (sign_mean() * gradient.square().mean().sqrt())
        assert sum_root(1, seed) == pytest.approx(expected_root.item(), rel=0, abs=1e-15)


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
def test_auxiliary_objectives_are_explicitly_rejected(kind):
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    with pytest.raises(NotImplementedError, match="objective: auxiliary objectives are unsupported"):
        graph.loss(prediction, kind=kind, name="objective", auxiliary=True)


@pytest.mark.parametrize("masked", [False, True])
def test_frontend_fixed_pairwise_auxiliary_objective_declares_key_classes(masked):
    from tensor_engine.frontend import trace

    class PairwiseObjective(torch.nn.Module):
        def forward(self, x):
            scores = x @ x.transpose(-1, -2)
            if masked:
                scores = keymask(scores, "window", count=2)
            return objective(scores)

    traced = trace(lambda width: PairwiseObjective(), lambda model: (torch.ones(1, 4, 3),),
                   None, {"x": "BTF"}, axes={"width": (1, 2)})
    (op,) = traced.graph.losses.values()
    assert op.attrs["class_position"] == 2


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
@pytest.mark.parametrize("selector", [0, -1, [0], slice(0, 2), slice(-2, None),
                                     slice(1, None), slice(-3, 2), slice(2, -3)])
@pytest.mark.parametrize("parameterized", [False, True])
def test_growing_position_objective_selection_rejected(kind, selector, parameterized):
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.linear(x, d, "W") if parameterized else x
    with pytest.raises(NotImplementedError, match="selected.*growing position axis"):
        selected = graph.slice(prediction, (d,), "selected", position_index=(1, selector))
        graph.loss(selected, kind=kind)


@pytest.mark.parametrize("positions", [0, 1])
def test_featureless_ce_rejected_at_construction(positions):
    graph = Graph()
    prediction = graph.input("x", (), encoding="dense")
    if not positions:
        prediction = graph.slice(prediction, (), "scalar", position_index=(1, 0))
    with pytest.raises(NotImplementedError, match="objective.*featureless cross_entropy"):
        graph.loss(prediction, name="objective")


@pytest.mark.parametrize("seq", [4, 16])
def test_selected_position_ce_first_step_seed_matches_autograd(seq):
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.slice(x, (d,), "selected", position_index=(1, 0))
    op = graph.loss(prediction).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    sc = StepContext(model.ctx, 1, seq)
    value = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(of(op).objective(op, value, torch.zeros(1, dtype=torch.long)), value)[0]
    seeds = of(op).first_step_seeds(op, Stat(0.0), sc)
    for seed in seeds[:2]:
        assert seed.rms == pytest.approx(gradient.square().mean().sqrt().item())
        assert seed.abs == pytest.approx(gradient.abs().mean().item())
    assert seeds[2] == pytest.approx(gradient.square().mean().item())
    assert seeds[3] == pytest.approx(gradient.square().sum().item())


@pytest.mark.parametrize("scale", [Mono(), Mono.of(width=-0.5)])
def test_automatic_mse_target_growing_features_runs_tp_with_declared_scale(scale):
    graph = Graph()
    din = graph.dim("in")
    width = graph.dim("width", width=1)
    x = graph.input("x", din, encoding="dense")
    prediction = graph.scale(graph.linear(x, width, "W"), scale, "prediction")
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    model = LimitModel(graph, derivation, rules, ADAM, {"in": 2, "width": 3}, virtual=2)
    inputs = {"x": torch.ones(1, 2, 2, dtype=torch.float64),
              op.inputs[1].name: torch.ones(1, 2, 6, dtype=torch.float64)}
    model.forward(torch.zeros(1, 2, dtype=torch.long), inputs=inputs)
    target = model.values[(op.inputs[1].name, 0)]
    assert target.value.lead == derivation.forward[prediction.name].get("width")
    torch.testing.assert_close(target.value.coef(target.value.lead), inputs[op.inputs[1].name])
    model.backward(torch.empty(()))
    assert model.values[(prediction.name, 0)].grad is not None
    with pytest.raises(ValueError, match="particle law requires shape"):
        model.forward(torch.zeros(1, 2, dtype=torch.long),
                      inputs={**inputs, op.inputs[1].name: torch.ones(1, 2, 3)})


@pytest.mark.parametrize("selector,rows", [(0, 1), ([0, 2], 2), (slice(0, 2), 2), (slice(-2, None), 2)])
def test_position_selection_layout_and_seed_divisor(selector, rows):
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.slice(x, (d,), "selected", position_index=(1, selector))
    op = graph.loss(prediction).producer
    assert not any(size.get("seq") for size in prediction.position_sizes)
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    sc = StepContext(model.ctx, 1, 8)
    actual = of(op).first_step_seeds(op, Stat(0.0), sc)[0]
    assert actual.rms == pytest.approx(math.sqrt(2 / 9) / rows)


def test_pooled_ce_seed_uses_executed_position_count():
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d, block = graph.dim("d"), graph.dim("block")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.pool(x, x, block, "pooled", bias=False)
    op = graph.loss(prediction).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3, "block": 2}, {}, {}))
    sc = StepContext(model.ctx, 1, 8)
    assert of(op).first_step_seeds(op, Stat(0.0), sc)[0].rms == pytest.approx(math.sqrt(2 / 9) / 4)


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
def test_selected_position_objective_validation_and_tp_match_finite(kind):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.slice(x, (d,), "selected", position_index=(1, 0))
    op = graph.loss(prediction, kind=kind).producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    shape = Shape({"d": 3}, {}, {})
    inputs = _inputs(graph, shape, 1, 4, derivation)
    inputs["x"] = torch.zeros(1, 4, 3, dtype=torch.float64)
    if kind == "mse":
        inputs[op.inputs[1].name] = torch.ones(1, 3, dtype=torch.float64)
    target = torch.zeros(1, 4, dtype=torch.long)
    finite = GraphModel(graph, derivation, rules, shape)
    outputs, _ = finite(None, inputs=inputs)
    operands = [inputs[t.name] if t.producer is None else outputs[0] for t in op.inputs]
    expected = of(op).training_objective(op, operands, target[:, 0])
    values = {name: [value] for name, value in inputs.items()}
    torch.testing.assert_close(of(op).validation_objective(op, outputs[0], target[:, 0], 1, values), expected)
    limit = LimitModel(graph, derivation, rules, ADAM, {"d": 3}, virtual=2)
    target = target[:, 0]
    limit.objective_targets = target
    limit.forward(target, inputs=inputs)
    nodes = [limit.values[(t.name, 0)] for t in op.inputs]
    assert nodes[0].axes == ("B", d)
    actual = of(op).limit(op, limit, nodes, 0, "loss").value.coef(0)
    torch.testing.assert_close(actual, expected)
    limit.backward(target)



def test_position_selection_without_feature_axes_executes_mse():
    graph = Graph()
    x = graph.input("x", (), encoding="dense")
    prediction = graph.slice(x, (), "selected", position_index=(1, 0))
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape({}, {}, {}))
    inputs = {"x": torch.ones(2, 4), op.inputs[1].name: torch.zeros(2)}
    outputs, _ = model(None, inputs=inputs)
    torch.testing.assert_close(model.objective(outputs, torch.empty(())), torch.tensor(1.0))



def test_concatenated_ce_seed_uses_executed_position_count():
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.concat([x, x], (d,), "joined", along="positions")
    op = graph.loss(prediction).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    sc = StepContext(model.ctx, 1, 4)
    assert of(op).first_step_seeds(op, Stat(0.0), sc)[0].rms == pytest.approx(math.sqrt(2 / 9) / 8)



def test_position_metadata_follows_joint_scaling_axis():
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d")
    prediction = graph.input("x", d, encoding="dense")
    graph.loss(prediction, kind="mse")
    along = graph.along({"seq": Fraction(1)})
    assert derive_for(along, ADAM).grad[prediction.name] == Mono.of(t=-1)


@pytest.mark.parametrize("kind", ["add", "mul", "lerp", "residual"])
@pytest.mark.parametrize("reverse", [False, True])
def test_broadcast_position_ce_seed_matches_autograd(kind, reverse):
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, (d,), "selected", position_index=(1, [0]))
    operands = (x, selected) if reverse else (selected, x)
    if kind == "residual":
        stream = graph.stream(operands[0], "stream", Mono())
        prediction = graph.residual(stream, operands[1], "prediction", scale=Mono())
    elif kind == "lerp":
        prediction = graph.lerp(*operands, "prediction", "interpolation")
    else:
        prediction = getattr(graph, kind)(*operands, name="prediction")
    op = graph.loss(prediction).producer
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape({"d": 3}, {}, {"stream": 1} if kind == "residual" else {}))
    values, _ = model(None, inputs={"x": torch.zeros(1, 8, 3, dtype=torch.float64)})
    value = values[0].detach().requires_grad_()
    gradient, = torch.autograd.grad(of(op).objective(op, value, torch.zeros(1, 8, dtype=torch.long)), value)
    sc = StepContext(model.ctx, 1, 8)
    actual = of(op).first_step_seeds(op, Stat(0.0), sc)[0]
    assert actual.rms == pytest.approx(gradient.square().mean().sqrt().item())


@pytest.mark.parametrize("select_features", [False, True])
def test_selected_position_feature_regroup_executes_both_models(select_features):
    graph = Graph()
    a, b, flat = graph.dim("a"), graph.dim("b"), graph.dim("flat")
    x = graph.input("x", (a, b), encoding="dense")
    selected = graph.slice(x, (a, b), "selected", position_index=(1, 0))
    prediction = (graph.slice(selected, (flat,), "regrouped", select={0: (0, 0.5)})
                  if select_features else graph.reshape(selected, (flat,), "regrouped"))
    op = graph.loss(prediction, kind="mse").producer
    base = {"a": 2, "b": 3, "flat": 3 if select_features else 6}
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    inputs = {"x": torch.arange(24, dtype=torch.float64).reshape(1, 4, 2, 3),
              op.inputs[1].name: torch.zeros(1, base["flat"], dtype=torch.float64)}
    finite = GraphModel(graph, derivation, rules, Shape(base, {}, {}))
    outputs, _ = finite(None, inputs=inputs)
    expected = inputs["x"][:, 0, :1 if select_features else 2].reshape(1, -1)
    torch.testing.assert_close(outputs[0], expected)
    limit = LimitModel(graph, derivation, rules, ADAM, base, virtual=2)
    limit.forward(torch.zeros(1, 4, dtype=torch.long), inputs=inputs)
    torch.testing.assert_close(limit.values[(prediction.name, 0)].value.coef(0), expected)
    limit.backward(torch.empty(()))
    assert limit.values[("x", 0)].grad is not None


def test_concatenated_automatic_mse_target_matches_forward_objective_and_backward():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.concat([x, x], (d,), "joined", along="positions")
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    inputs = {"x": torch.arange(12, dtype=torch.float64).reshape(1, 4, 3).requires_grad_(),
              op.inputs[1].name: torch.ones(1, 8, 3, dtype=torch.float64)}
    finite = GraphModel(graph, derivation, rules, Shape({"d": 3}, {}, {}))
    outputs, _ = finite(None, inputs=inputs)
    objective = finite.objective(outputs, torch.empty(()))
    gradient, = torch.autograd.grad(objective, inputs["x"])
    limit = LimitModel(graph, derivation, rules, ADAM, {"d": 3}, virtual=2)
    limit.forward(torch.zeros(1, 4, dtype=torch.long), inputs={k: v.detach() for k, v in inputs.items()})
    nodes = [limit.values[(t.name, 0)] for t in op.inputs]
    torch.testing.assert_close(nodes[0].value.coef(0), outputs[0])
    torch.testing.assert_close(of(op).limit(op, limit, nodes, 0, "objective").value.coef(0), objective)
    limit.backward(torch.empty(()))
    torch.testing.assert_close(limit.values[("x", 0)].grad.coef(0), gradient)
    with pytest.raises(ValueError, match="particle law requires shape.*8"):
        limit.forward(torch.zeros(1, 4, dtype=torch.long),
                      inputs={**inputs, op.inputs[1].name: torch.ones(1, 4, 3)})


@pytest.mark.parametrize("virtual", [2, 8])
def test_growing_class_ce_rejected_in_tp(virtual):
    graph = Graph()
    din, classes = graph.dim("in"), graph.dim("classes", width=1)
    x = graph.input("x", din, encoding="dense")
    prediction = graph.linear(x, classes, "W")
    graph.loss(prediction, name="objective")
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 2, "classes": 3}, virtual=virtual)
    with pytest.raises(NotImplementedError, match="objective: growing-class cross-entropy"):
        model.train(torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long), 0,
                    inputs={"x": torch.zeros(1, 2, 2)})


@pytest.mark.parametrize("training", [False, True])
def test_frozen_detached_parameter_executes_in_tp(training):
    from tensor_engine.sde import TrainingScale
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    frozen = graph.linear(x, d, "frozen")
    graph.freeze("frozen")
    prediction = graph.add(x, graph.stop_gradient(frozen))
    graph.loss(prediction)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale() if training else None)
    assert "frozen" in rules
    assert rules["frozen"].lr is None
    inputs = {"x": torch.ones(1, 2, 3, dtype=torch.float64)}
    limit = LimitModel(graph, derivation, rules, ADAM, {"d": 3}, virtual=2, seed=0)
    tokens = torch.zeros(1, 2, dtype=torch.long)
    limit.objective_targets = tokens
    limit.forward(tokens, inputs=inputs)
    parameter = limit.params["frozen__0"]
    before = parameter.value.coef(0).clone()
    limit.backward(tokens)
    limit.step(1)
    torch.testing.assert_close(parameter.value.coef(0), before)
    assert limit.hyper["frozen"].transform is None


@pytest.mark.parametrize("training", [False, True])
def test_compressed_attention_selector_has_explicit_frozen_rules(training):
    from tensor_engine.primitives.keymask import conformance_graph

    graph = conformance_graph(train_selector=training)
    assert any(op.attrs.get("auxiliary") for op in graph.losses.values()) == training
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    for name in ("W_qi", "W_ki", "W_zi"):
        assert graph.params[name].trainable == training
        assert (rules[name].lr is None) == (not training)
        assert rules[name].init_std == derivation.scales[name].sigma


def test_parameterization_rejects_unconnected_trainable_parameter():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    graph.loss(graph.add(x, graph.stop_gradient(graph.linear(x, d, "disconnected"))))
    with pytest.raises(ValueError, match="parameter 'disconnected': does not affect the loss"):
        parameterize(derive_for(graph, ADAM), ADAM)


@pytest.mark.parametrize("kind", ["add", "mul", "lerp"])
def test_incompatible_broadcast_positions_raise_named_error(kind):
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    a = graph.slice(x, (d,), "two_rows", position_index=(1, [0, 1]))
    b = graph.slice(x, (d,), "three_rows", position_index=(1, [0, 1, 2]))
    prediction = (graph.lerp(a, b, "prediction", "interpolation") if kind == "lerp"
                  else getattr(graph, kind)(a, b, name="prediction"))
    op = graph.loss(prediction).producer
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape({"d": 3}, {}, {}))
    with pytest.raises(ValueError, match=f"{kind} prediction: incompatible position lengths"):
        of(op).first_step_seeds(op, Stat(0.0), StepContext(model.ctx, 1, 8))


@pytest.mark.parametrize("generator", ["_inputs", "_draw_inputs"])
@pytest.mark.parametrize("layout", ["concat", "selected", "pooled", "scalar"])
def test_generated_automatic_mse_target_uses_prediction_layout(generator, layout):
    from tensor_engine import validate

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", () if layout == "scalar" else d, encoding="dense")
    if layout == "concat":
        prediction = graph.concat([x, x], (d,), "prediction", along="positions")
        expected = (1, 8, 3)
    elif layout in ("selected", "scalar"):
        prediction = graph.slice(x, x.dims, "prediction", position_index=(1, 0))
        expected = (1,) if layout == "scalar" else (1, 3)
    else:
        block = graph.dim("block")
        prediction = graph.pool(x, x, block, "prediction", bias=False)
        expected = (1, 2, 3)
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    shape = Shape({"d": 3, "block": 2}, {}, {})
    inputs = getattr(validate, generator)(graph, shape, 1, 4, derivation=derivation)
    assert inputs[op.inputs[1].name].shape == expected
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape)
    outputs, _ = model(None, inputs=inputs)
    assert torch.isfinite(model.objective(outputs, torch.empty(())))


def test_measure_generates_concatenated_automatic_mse_target():
    from tensor_engine.validate import measure

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    projected = graph.linear(x, d, "W")
    prediction = graph.concat([projected, projected], (d,), "joined", along="positions")
    graph.loss(prediction, kind="mse")
    _, _, measured = measure(graph, ADAM, "width", [1], {"d": 3}, {}, seq=4, batch=1, seeds=1)
    assert measured[1][("grad", "joined")] > 0
    assert measured[1][("param", "W")] > 0


@pytest.mark.parametrize("singleton_weights", [False, True])
def test_pairwise_mix_selected_mse_matches_tp_forward_objective_and_backward(singleton_weights):
    graph = Graph()
    heads, features, contracted = graph.dim("heads"), graph.dim("features"), graph.dim("contracted")
    q = graph.input("q", (heads, features, contracted), encoding="dense")
    k = graph.input("k", (heads, features, contracted), encoding="dense")
    keys = graph.concat([k, k], k.dims, "keys", along="positions")
    scores = graph.contract(q, keys, contracted, "scores")
    w = graph.input("w", heads, encoding="dense")
    weights = graph.slice(w, (heads,), "weights", position_index=(1, [0])) if singleton_weights else w
    mixed = graph.mix(weights, scores, heads, "mixed", keys=graph.seq)
    prediction = graph.slice(mixed, (features,), "prediction", position_index=(2, 0))
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    base = {"heads": 2, "features": 3, "contracted": 4}
    inputs = {"q": torch.ones(1, 4, 2, 3, 4, dtype=torch.float64).requires_grad_(),
              "k": torch.ones(1, 4, 2, 3, 4, dtype=torch.float64).requires_grad_(),
              "w": torch.ones(1, 4, 2, dtype=torch.float64).requires_grad_(),
              op.inputs[1].name: torch.zeros(1, 4, 3, dtype=torch.float64)}
    finite = GraphModel(graph, derivation, rules, Shape(base, {}, {}))
    outputs, _ = finite(None, inputs=inputs)
    objective = finite.objective(outputs, torch.empty(()))
    assert outputs[0].shape == (1, 4, 3)
    assert objective.item() == pytest.approx(64)
    gradients = torch.autograd.grad(objective, [inputs[name] for name in ("q", "k", "w")])
    limit = LimitModel(graph, derivation, rules, ADAM, base, virtual=2)
    limit.forward(torch.zeros(1, 4, dtype=torch.long), inputs={name: x.detach() for name, x in inputs.items()})
    nodes = [limit.values[(t.name, 0)] for t in op.inputs]
    torch.testing.assert_close(nodes[0].value.coef(0), outputs[0])
    torch.testing.assert_close(of(op).limit(op, limit, nodes, 0, "objective").value.coef(0), objective)
    limit.backward(torch.empty(()))
    for name, gradient in zip(("q", "k", "w"), gradients):
        torch.testing.assert_close(limit.values[(name, 0)].grad.coef(0), gradient)



def test_position_broadcast_mix_matches_tp_forward_objective_and_backward():
    graph = Graph()
    heads, features = graph.dim("heads"), graph.dim("features")
    w = graph.input("w", heads, encoding="dense")
    x = graph.input("x", (heads, features), encoding="dense")
    weights = graph.slice(w, (heads,), "weights", position_index=(1, [0]))
    values = graph.concat([x, x], x.dims, "values", along="positions")
    prediction = graph.mix(weights, values, heads, "prediction")
    op = graph.loss(prediction, kind="mse").producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    base = {"heads": 2, "features": 3}
    inputs = {"w": torch.ones(1, 4, 2, dtype=torch.float64).requires_grad_(),
              "x": torch.ones(1, 4, 2, 3, dtype=torch.float64).requires_grad_(),
              op.inputs[1].name: torch.zeros(1, 8, 3, dtype=torch.float64)}
    finite = GraphModel(graph, derivation, rules, Shape(base, {}, {}))
    outputs, _ = finite(None, inputs=inputs)
    objective = finite.objective(outputs, torch.empty(()))
    assert objective.item() == pytest.approx(4)
    gradients = torch.autograd.grad(objective, [inputs[name] for name in ("w", "x")])
    limit = LimitModel(graph, derivation, rules, ADAM, base, virtual=2)
    limit.forward(torch.zeros(1, 4, dtype=torch.long), inputs={name: x.detach() for name, x in inputs.items()})
    nodes = [limit.values[(t.name, 0)] for t in op.inputs]
    torch.testing.assert_close(nodes[0].value.coef(0), outputs[0])
    torch.testing.assert_close(of(op).limit(op, limit, nodes, 0, "objective").value.coef(0), objective)
    limit.backward(torch.empty(()))
    for name, gradient in zip(("w", "x"), gradients):
        torch.testing.assert_close(limit.values[(name, 0)].grad.coef(0), gradient)


@pytest.mark.parametrize("path,skewed", [("measure", False), ("spectra", False),
                                         ("first_step", False), ("spectra", True),
                                         ("first_step", True)])
def test_concatenated_ce_measurements_use_executed_rows(path, skewed, monkeypatch):
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.validate import measure, measure_spectra, measure_first_step

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    projected = graph.linear(x, d, "W")
    prediction = graph.concat([projected, projected], (d,), "joined", along="positions")
    graph.loss(prediction)
    original = Loss.validation_objective
    observed = []

    def check(self, op, logits, targets, batch, values):
        assert targets.shape == logits.shape[:-1] == (1, 8)
        if skewed:
            assert torch.equal(targets, torch.full((1, 8), 2))
        loss = original(self, op, logits, targets, batch, values)
        reference = torch.nn.functional.cross_entropy(logits.reshape(-1, 3), targets.reshape(-1))
        torch.testing.assert_close(loss, reference)
        observed.append(logits)
        return loss

    monkeypatch.setattr(Loss, "validation_objective", check)
    data = DataLaw(targets=(0., 0., 1.)) if skewed else None
    if path == "measure":
        _, _, result = measure(graph, ADAM, "width", [1], {"d": 3}, {}, seq=4, batch=1, seeds=1)
        assert result[1][("param", "W")] > 0
    elif path == "spectra":
        result = measure_spectra(graph, ADAM, {"d": 3}, {}, seq=4, batch=1, data=data)
        flat = observed[0].detach().reshape(8, 3)
        torch.testing.assert_close(torch.as_tensor(result.forward[("joined", 0)]),
                                   torch.linalg.svdvals(flat).square() / 8)
    else:
        result = measure_first_step(graph, ADAM, {"d": 3}, {}, seq=4, batch=1, data=data)
        assert result.loss_gradient_ms > 0
    assert len(observed) == 1
    assert observed[0].grad is not None


@pytest.mark.parametrize("path", ["spectra", "first_step"])
def test_ce_measurements_reject_target_law_with_wrong_class_count(path):
    from tensor_engine.assumptions import DataLaw
    from tensor_engine.validate import measure_spectra, measure_first_step

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.linear(x, d, "W")
    output = graph.loss(prediction)
    measure = measure_spectra if path == "spectra" else measure_first_step
    with pytest.raises(ValueError, match=f"{output.name}: target law must have 3 class probabilities"):
        measure(graph, ADAM, {"d": 3}, {}, seq=4, batch=1, data=DataLaw(targets=(1., 0.)))


@pytest.mark.parametrize("kind", ["mse", "cross_entropy"])
@pytest.mark.parametrize("singleton_weights", [False, True])
def test_mix_growing_position_selection_rejected(kind, singleton_weights):
    graph = Graph(seq=Mono.of(seq=1))
    heads, features = graph.dim("heads"), graph.dim("features")
    w = graph.input("w", heads, encoding="dense")
    x = graph.input("x", (heads, features), encoding="dense")
    source = w if singleton_weights else x
    name = "weights" if singleton_weights else "values"
    with pytest.raises(NotImplementedError, match=f"{name}.*growing position axis"):
        graph.slice(source, source.dims, name, position_index=(1, [0]))


def test_selected_position_spectra_match_numerical_svd(monkeypatch):
    from tensor_engine.validate import measure_spectra

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    y = graph.linear(x, d, "W")
    selected = graph.slice(y, y.dims, "selected", position_index=(1, 0))
    graph.loss(selected)
    recorded = {}
    original = GraphModel.forward

    def capture(self, *args, **kwargs):
        outputs, rec = original(self, *args, **kwargs)
        recorded.update(rec)
        return outputs, rec

    monkeypatch.setattr(GraphModel, "forward", capture)
    probe = measure_spectra(graph, ADAM, {"d": 3}, {}, batch=8, seq=4)
    value = recorded["selected"][0]
    for table, sample in ((probe.forward, value), (probe.backward, value.grad)):
        expected = torch.linalg.svdvals(sample.detach()).square() / 8
        torch.testing.assert_close(torch.as_tensor(table[("selected", 0)]), expected)


@pytest.mark.parametrize("kind", ["cross_entropy", "mse"])
@pytest.mark.parametrize("index", [slice(0, 0), slice(3, 1), slice(-1, -1), [], ()])
def test_empty_position_selection_rejected_at_construction(kind, index):
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="empty_selection.*empty"):
        selected = graph.slice(prediction, prediction.dims, "empty_selection", position_index=(1, index))
        graph.loss(selected, kind=kind)


@pytest.mark.parametrize("kind", ["cross_entropy", "mse"])
@pytest.mark.parametrize("shape", [(2, 0, 3), (0, 4, 3), (2, 4, 0)])
def test_empty_executed_objective_rejected(kind, shape):
    op = _loss(kind, target=kind == "mse")
    prediction = torch.empty(shape)
    target = torch.empty_like(prediction) if kind == "mse" else torch.zeros(shape[:-1], dtype=torch.long)
    with pytest.raises(ValueError, match=f"{op.output.name}.*empty"):
        of(op).objective(op, prediction, target)


@pytest.mark.parametrize("kind", ["cross_entropy", "mse"])
@pytest.mark.parametrize("index", [slice(9, 12), slice(-12, -9)])
def test_length_dependent_empty_selection_rejected_before_reduction(kind, index):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, x.dims, "selected", position_index=(1, index))
    op = graph.loss(selected, kind=kind).producer
    value = torch.zeros(2, 4, 3)[:, index]
    target = torch.zeros_like(value) if kind == "mse" else torch.zeros(value.shape[:-1], dtype=torch.long)
    with pytest.raises(ValueError, match=f"{op.output.name}.*empty"):
        of(op).objective(op, value, target)


@pytest.mark.parametrize("batch,seq", [(0, 4), (2, 0)])
def test_first_step_seed_rejects_empty_objective(batch, seq):
    from tensor_engine.step_constants import Stat, StepContext

    graph = Graph()
    d = graph.dim("d")
    op = graph.loss(graph.input("x", d, encoding="dense")).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    context = StepContext(model.ctx, batch, seq)
    with pytest.raises(ValueError, match=f"{op.output.name}.*empty"):
        of(op).first_step_seeds(op, Stat(0), context)


@pytest.mark.parametrize("kind", ["cross_entropy", "mse"])
@pytest.mark.parametrize("bounds", [(0, 0), (0.75, 0.25), (-0.25, -0.75)])
def test_empty_feature_selection_rejected_at_construction(kind, bounds):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="selected.*empty"):
        prediction = graph.slice(x, x.dims, "selected", select={0: bounds})
        graph.loss(prediction, kind=kind)


def test_zero_step_position_slice_names_selector():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="selected.*step.*zero"):
        graph.slice(x, x.dims, "selected", position_index=(1, slice(0, 4, 0)))


@pytest.mark.parametrize("index", [slice(None, 3, -1), slice(3, None, -1), slice(None, None, -1),
                                 slice(None, -3, -1), slice(3, 0, -1), slice(0, 3, -2)])
def test_negative_step_position_slices_rejected_at_construction(index):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="selected.*position selector.*negative step"):
        graph.slice(x, x.dims, "selected", position_index=(1, index))


@pytest.mark.parametrize("kind", ["cross_entropy", "mse"])
@pytest.mark.parametrize("path", ["forward", "backward"])
def test_empty_limit_objective_rejected_before_reduction(kind, path):
    from tensor_engine.tp.tape import Node
    from tensor_engine.tp.series import Series

    op = _loss(kind, target=kind == "mse")
    node = Node(Series.of(torch.empty(2, 0, 3)), ("B", "P", op.inputs[0].dims[0]), (2, 0, 3))
    nodes = [node] * len(op.inputs)
    with pytest.raises(ValueError, match=f"{op.output.name}.*empty"):
        if path == "forward":
            of(op).limit(op, None, nodes, 0, "objective")
        else:
            of(op).limit_seeds(op, None, nodes, torch.empty(2, 0, dtype=torch.long))


@pytest.mark.parametrize("consumer", ["activation", "prediction", "target", "stop_gradient", "add"])
def test_terminal_loss_cannot_feed_a_primitive(consumer):
    graph = Graph()
    x = graph.input("x", (), encoding="dense")
    terminal = graph.loss(x, kind="mse", name="objective")
    with pytest.raises(ValueError, match="consumer.*terminal.*objective"):
        if consumer == "activation":
            graph.act(terminal, "relu", name="consumer")
        elif consumer == "prediction":
            graph.loss(terminal, kind="mse", name="consumer")
        elif consumer == "target":
            graph.loss(graph.input("other", (), encoding="dense"), kind="mse", target=terminal, name="consumer")
        elif consumer == "stop_gradient":
            graph.stop_gradient(terminal, name="consumer")
        else:
            graph.add(terminal, x, name="consumer")


@pytest.mark.parametrize("actual", [[1., float("-inf")], [2., float("-inf")],
                                    [1., float("inf")], [1., 0.], [1., float("nan")]])
def test_masked_loss_output_check_preserves_finite_and_nonfinite_values(actual):
    from tensor_engine.frontend import FrontendError, _compare_check_outputs

    expected = torch.tensor([1., float("-inf")])
    if actual == [1., float("-inf")]:
        _compare_check_outputs([expected], [torch.tensor(actual)])
    else:
        with pytest.raises(FrontendError, match="graph check output differs"):
            _compare_check_outputs([expected], [torch.tensor(actual)])


@pytest.mark.parametrize("primitive", ["contract", "pool", "attend"])
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("operand", [0, 1])
def test_position_layout_guards_name_op(primitive, pairwise, operand):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, (d,), "selected", position_index=(1, 0))
    scores = graph.contract(x, x, over=d, name="scores")
    bad = scores if pairwise else selected
    if primitive == "attend":
        args = [scores, x]
        args[operand] = x if pairwise and operand == 0 else bad
        call = lambda: graph.attend(*args, name="guarded")
    else:
        args = [x, x]
        args[operand] = bad
        call = (lambda: graph.contract(*args, over=d, name="guarded")) if primitive == "contract" else (
            lambda: graph.pool(*args, block=d, name="guarded"))
    with pytest.raises(ValueError, match=f"{primitive} guarded: operand .* requires"):
        call()


@pytest.mark.parametrize("source", ["selected", "BF"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_primitive_position_free_metadata(kind, source):
    from tensor_engine.frontend import trace
    from tensor_engine.primitives.base import position_lengths

    if source == "BF":
        traced = trace(lambda _: torch.nn.Identity(), lambda _: (torch.ones(2, 4),),
                       (4, 8), {"input_1": "BF"}, check=False)
        graph = traced.graph
        x = next(t for t in graph.tensors.values() if t.producer is None)
        graph.ops.clear()
        graph.losses.clear()
        graph.loss_inputs.clear()
        graph.return_inputs.clear()
        x.loss = None
        base = traced.base_sizes.copy()
    else:
        graph = Graph()
        d = graph.dim("d")
        raw = graph.input("raw", d, encoding="dense")
        x = graph.slice(raw, (d,), "selected", position_index=(1, 0))
        base = {"d": 4}
    d = x.dims[0]
    n = graph.dim("n")
    m = graph.dim("m")
    base.update(n=2, m=2)
    vector = lambda: graph.slice(x, (n,), "vector", select={0: (0, 0.5)})
    matrix = lambda: graph.expand(x, (n, d), "matrix")
    name = "audited"
    calls = {
        "linear": lambda: graph.linear(x, d, name),
        "loss": lambda: graph.loss(x, kind="mse", target=x, name=name),
        "bias": lambda: graph.bias(x, name),
        "act": lambda: graph.act(x, "relu", name),
        "norm": lambda: graph.norm(x, name),
        "add": lambda: graph.add(x, x, name),
        "gain": lambda: graph.gain(x, name, (d,)),
        "lerp": lambda: graph.lerp(x, x, name, "coefficient"),
        "offset": lambda: graph.offset(x, name, value=1),
        "mul": lambda: graph.mul(x, x, name),
        "scale": lambda: graph.scale(x, Mono(), name),
        "rope": lambda: graph.rope(x, name, over=d),
        "stream": lambda: graph.stream(x, name, Mono()),
        "reshape": lambda: graph.reshape(x, (d,), name),
        "expand": lambda: graph.expand(x, (n, d), name),
        "concat": lambda: graph.concat([x, x], (d,), name, along="positions"),
        "contract": lambda: graph.contract(x, x, d, name),
        "softmax": lambda: graph.softmax(x, name, mask="none"),
        "attend": lambda: graph.attend(x, x, name),
        "residual": lambda: graph.residual(graph.stream(x, "stream", Mono()), x, name, scale=Mono()),
        "dropout": lambda: graph.dropout(x, name=name, p=0),
        "delta_rule": lambda: graph.delta_rule(x, x, x, None, None, name),
        "shortconv": lambda: graph.shortconv(x, n, name),
        "mix": lambda: graph.mix(x, graph.expand(x, (d, n), "values"), d, name),
        "sinkhorn": lambda: graph.sinkhorn(graph.reshape(x, (n, m), "square"), n, m, name),
        "hyper_residual": lambda: graph.hyper_residual(
            graph.stream(matrix(), "stream", Mono()),
            graph.sinkhorn(graph.reshape(x, (n, m), "square"), n, m, "mixing"), vector(), x, name, scale=Mono()),
        "grouped": lambda: graph.grouped(x, n, d, name),
        "route": lambda: graph.route(vector(), graph.expand(x, (n, d), "values"), n, n, name),
        "pool": lambda: graph.pool(x, x, n, name),
        "spatial_pool": lambda: graph.spatial_pool(x, name, "relu", (), {}, ()),
        "keymask": lambda: graph.keymask(x, name, "window", count=1),
        "sink_softmax": lambda: graph.sink_softmax(x, name),
        "stop_gradient": lambda: graph.stop_gradient(x, name),
        "depth_stack": lambda: graph.depth_stack(x, name),
        "depth_push": lambda: graph.depth_push(x, x, name),
        "depth_read": lambda: graph.depth_read(x, name),
    }
    assert calls.keys() == KINDS
    rejected = {"attend", "concat", "contract", "delta_rule", "depth_push", "depth_read", "depth_stack",
                "keymask", "pool", "rope", "shortconv", "sink_softmax", "softmax"}
    if kind in rejected:
        with pytest.raises(ValueError, match=rf"{kind} {name}|{name}.*{kind}|{name}"):
            calls[kind]()
        return
    output = calls[kind]()
    from tensor_engine import roles
    graph.freeze(*graph.params)
    model = GraphModel(graph, None, {}, Shape(base, {}, {stream: 1 for stream in roles.blocks(graph)})).double()
    value = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    inputs = {x.name: value} if source == "BF" else {"raw": value.unsqueeze(1)}
    outputs, records = model(None, inputs=inputs, record=True)
    if of(output.producer).terminal:
        assert of(output.producer).objective(output.producer, outputs[0], outputs[0]).shape == torch.Size([])
        assert output.position_axes == 0
        assert output.position_sizes == ()
    else:
        lengths = position_lengths(output, model.ctx, {x: ()})
        assert output.position_axes == len(lengths) == len(output.position_sizes)
        assert records[output.name][0].shape == (2, *lengths, *(model.ctx.size(dim) for dim in output.dims))



@pytest.mark.parametrize("target_shape", [(2, 1, 3), (2, 4, 1)])
@pytest.mark.parametrize("build", ["base", "scaled"])
@pytest.mark.parametrize("form", ["functional", "keywords", "module"])
def test_traced_mse_rejects_broadcast_in_every_build(target_shape, build, form):
    from tensor_engine.frontend import FrontendError, trace

    class Objective(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.objective = torch.nn.MSELoss()

        def forward(self, prediction, target):
            if form == "module":
                return self.objective(prediction, target)
            if form == "keywords":
                return torch.nn.functional.mse_loss(input=prediction, target=target)
            return torch.nn.functional.mse_loss(prediction, target)

    def example(model):
        broadcast = (model.width == 4) == (build == "base")
        return torch.zeros(2, 4, 3), torch.ones(target_shape if broadcast else (2, 4, 3))

    with pytest.raises(FrontendError, match="(mse_loss|objective).*broadcasting is unsupported"):
        trace(Objective, example, (4, 8), {"prediction": "BTF", "target": "BTF"}, check=False)


def test_bf_trace_ce_normalization_and_tp():
    from tensor_engine.frontend import trace
    from tensor_engine.step_constants import Stat, StepContext

    traced = trace(lambda width: torch.nn.Sequential(torch.nn.Linear(4, width, bias=False),
                                                    torch.nn.ReLU(), torch.nn.Linear(width, 3, bias=False)),
                   lambda _: (torch.zeros(2, 4),), (4, 8), {"input_1": "BF"})
    graph = traced.graph
    prediction = graph.loss_inputs[0]
    op = graph.losses[prediction]
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    finite = GraphModel(graph, derivation, rules, Shape(traced.base_sizes, {"width": 1}, {}))
    logits = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    gradient, = torch.autograd.grad(of(op).objective(op, logits, torch.zeros(2, dtype=torch.long)), logits)
    actual = of(op).first_step_seeds(op, Stat(0), StepContext(finite.ctx, 2, 4))[0]
    assert actual.rms == pytest.approx(gradient.square().mean().sqrt().item())
    assert prediction.position_axes == 0
    assert prediction.position_sizes == ()
    limit = LimitModel(graph, derivation, rules, ADAM, traced.base_sizes, virtual=2)
    targets = torch.zeros(2, dtype=torch.long)
    limit.objective_targets = targets
    limit.forward(torch.zeros(2, 4, dtype=torch.long),
                  inputs={next(t for t in graph.tensors.values() if t.producer is None).name: torch.zeros(2, 4)})
    assert limit.values[(prediction.name, 0)].shape == (2, 3)
    limit.backward(targets)


@pytest.mark.parametrize("axes", [1, 2, 3])
def test_position_concat_declared_lengths_match_execution(axes):
    from tensor_engine.primitives.base import position_lengths

    graph = Graph()
    d = graph.dim("d")
    left = graph.input("left", d, encoding="dense")
    right = graph.input("right", d, encoding="dense")
    for tensor in (left, right):
        tensor.position_axes = axes
        tensor.position_sizes = (Mono(),) * axes
    output = graph.concat([left, right], (d,), "joined", along="positions")
    graph.return_inputs.append(output)
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    prefix = (2,) * (axes - 1)
    inputs = {"left": torch.zeros(2, *prefix, 4, 3), "right": torch.ones(2, *prefix, 5, 3)}
    _, records = model(None, record=True, inputs=inputs)
    actual = records[output.name][0]
    lengths = position_lengths(output, model.ctx, {left: (*prefix, 4), right: (*prefix, 5)})
    assert output.position_axes == len(lengths) == len(output.position_sizes)
    assert actual.shape == (2, *lengths, 3)
    torch.testing.assert_close(actual, torch.cat(list(inputs.values()), dim=axes))


def test_position_concat_rejects_different_layouts_by_name():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    scores = graph.contract(x, x, d, "scores")
    with pytest.raises(ValueError, match="concat joined.*matching position layouts"):
        graph.concat([x, scores], (d,), "joined", along="positions")


def test_depth_entry_metadata_matches_execution():
    from tensor_engine.primitives.base import position_lengths

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    stack = graph.depth_stack(x, "stack")
    pushed = graph.depth_push(stack, x, "pushed")
    prediction = graph.depth_read(pushed, "read", partial=x)
    graph.freeze(*graph.params)
    graph.return_inputs.append(prediction)
    model = GraphModel(graph, None, {}, Shape({"d": 4}, {}, {"stack": 1}))
    inputs = {"x": torch.ones(2, 3, 4)}
    _, records = model(None, record=True, inputs=inputs)
    for tensor, shape in ((stack, (2, 3, 1, 4)), (pushed, (2, 3, 2, 4)), (prediction, (2, 3, 4))):
        lengths = position_lengths(tensor, model.ctx, {x: (3,)})
        assert tensor.position_axes == len(lengths) == len(tensor.position_sizes)
        assert records[tensor.name][0].shape == shape == (2, *lengths, 4)


@pytest.mark.parametrize("kind", ["pool", "attend", "keymask", "loss", "mix"])
def test_primitives_reject_incompatible_position_sizes(kind):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    other = graph.input("other", d, encoding="dense")
    other.position_sizes = (Mono.of(seq=1),)
    scores = graph.contract(x, x, d, "scores")
    alternate = graph.contract(other, other, d, "alternate")
    name = "incompatible"
    with pytest.raises(ValueError, match=f"{name}.*(position|layout)"):
        if kind == "pool":
            graph.pool(x, other, d, name)
        elif kind == "attend":
            graph.attend(scores, other, name)
        elif kind == "keymask":
            graph.keymask(scores, name, "topk", selector=alternate, count=1)
        elif kind == "loss":
            graph.loss(x, kind="mse", target=other, name=name)
        else:
            selected = graph.slice(x, (d,), "selected", position_index=(1, 0))
            graph.mix(selected, graph.expand(selected, (d, d), "values"), d, name, keys=Mono())


@pytest.mark.parametrize("form", ["keywords", "module"])
def test_traced_mse_equal_shapes_preserve_scalar_objective(form):
    from tensor_engine.frontend import trace

    class Objective(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.objective = torch.nn.MSELoss()

        def forward(self, prediction, target):
            if form == "module":
                return self.objective(prediction, target)
            return torch.nn.functional.mse_loss(input=prediction, target=target)

    traced = trace(Objective, lambda _: (torch.zeros(2, 4, 3), torch.ones(2, 4, 3)),
                   (4, 8), {"prediction": "BTF", "target": "BTF"})
    output = traced.graph.return_inputs[0]
    assert output.position_axes == 0
    assert output.position_sizes == ()


@pytest.mark.parametrize("axes", [(0, 1), (1, 0), (1, 2)])
def test_mix_rejects_unrecorded_position_broadcast(axes):
    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d")
    weights = graph.input("weights", n, encoding="dense")
    values = graph.input("values", (n, d), encoding="dense")
    for tensor, count in zip((weights, values), axes):
        tensor.position_axes = count
        tensor.position_sizes = (Mono(),) * count
    with pytest.raises(ValueError, match="mix mixed.*position ranks"):
        graph.mix(weights, values, n, "mixed")


@pytest.mark.parametrize("path", ["lengths", "execution"])
def test_route_rejects_different_position_lengths(path):
    from tensor_engine.primitives.base import position_lengths

    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d")
    scores = graph.input("scores", n, encoding="dense")
    values = graph.input("values", (n, d), encoding="dense")
    output = graph.route(scores, values, n, n, "routed")
    model = GraphModel(graph, None, {}, Shape({"n": 2, "d": 3}, {}, {}))
    with pytest.raises(ValueError, match="route routed.*position lengths"):
        if path == "lengths":
            position_lengths(output, model.ctx, {scores: (1,), values: (4,)})
        else:
            model(None, inputs={"scores": torch.ones(2, 1, 2), "values": torch.ones(2, 4, 2, 3)})


def test_hyper_residual_broadcast_position_lengths_match_execution():
    from tensor_engine.primitives.base import position_lengths

    graph = Graph()
    n, m, d = graph.dim("n"), graph.dim("m"), graph.dim("d")
    x = graph.input("x", (n, d), encoding="dense")
    logits = graph.input("logits", (n, m), encoding="dense")
    write = graph.input("write", n, encoding="dense")
    branch = graph.input("branch", d, encoding="dense")
    stream = graph.stream(x, "stream", Mono())
    mixing = graph.sinkhorn(logits, n, m, "mixing")
    output = graph.hyper_residual(stream, mixing, write, branch, "updated", scale=Mono())
    model = GraphModel(graph, None, {}, Shape({"n": 2, "m": 2, "d": 3}, {}, {"stream": 1}))
    inputs = {"x": torch.zeros(2, 1, 2, 3), "logits": torch.zeros(2, 4, 2, 2),
              "write": torch.ones(2, 4, 2), "branch": torch.ones(2, 4, 3)}
    _, records = model(None, inputs=inputs, record=True)
    lengths = position_lengths(output, model.ctx, {x: (1,), logits: (4,), write: (4,), branch: (4,)})
    assert records[output.name][0].shape == (2, *lengths, 2, 3)


@pytest.mark.parametrize("order", [(0, 2, 1, 3), (0, 1, 2, 3)])
def test_graph_position_permutation_metadata_matches_execution(order):
    from tensor_engine.primitives.base import position_lengths

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    x.position_axes = 2
    x.position_sizes = (Mono.of(query=1), Mono.of(key=1))
    output = graph.reshape(x, (d,), "permuted", order=order)
    model = GraphModel(graph, None, {}, Shape({"d": 4}, {}, {}))
    _, records = model(None, inputs={"x": torch.ones(2, 3, 5, 4)}, record=True)
    lengths = position_lengths(output, model.ctx, {x: (3, 5)})
    assert records[output.name][0].shape == (2, *lengths, 4)
    assert output.position_sizes == tuple(x.position_sizes[k - 1] for k in order[1:3])


@pytest.mark.parametrize("order", [(0, 2, 1), (1, 0, 2), (0, 0, 2)])
def test_graph_permutation_rejects_unrecorded_layouts_by_name(order):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="reshape permuted.*layout"):
        graph.reshape(x, (d,), "permuted", order=order)


def test_reshape_size_error_names_output_op():
    graph = Graph()
    d = graph.dim("d", width=1)
    fixed = graph.dim("fixed")
    with pytest.raises(ValueError, match="reshape regrouped.*size"):
        graph.reshape(graph.input("x", d, encoding="dense"), (fixed,), "regrouped")


@pytest.mark.parametrize("along", ["features", "positions"])
def test_empty_concat_rejects_by_name(along):
    graph = Graph()
    d = graph.dim("d")
    with pytest.raises(ValueError, match="concat joined.*requires operands"):
        graph.concat([], (d,), "joined", along=along)


def test_unknown_concat_axis_rejects_by_name():
    graph = Graph()
    x = graph.input("x", graph.dim("d"), encoding="dense")
    with pytest.raises(ValueError, match="concat joined.*unknown axis"):
        graph.concat([x], x.dims, "joined", along="unknown")



def test_traced_mse_integer_target_rejects_instead_of_manufacturing_an_operand():
    from tensor_engine.frontend import FrontendError, trace

    class Objective(torch.nn.Module):
        def forward(self, prediction, target):
            return torch.nn.functional.mse_loss(prediction, target)

    with pytest.raises(FrontendError, match="mse_loss.*floating graph targets"):
        trace(lambda _: Objective(), lambda _: (torch.zeros(2, 3), torch.ones(2, 3, dtype=torch.long)),
              (4, 8), {"prediction": "BF", "target": "BF"}, check=False)


def test_traced_mse_preflight_preserves_named_graph_mismatch_error():
    from tensor_engine.frontend import FrontendError, trace

    class Objective(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

        def forward(self, prediction, target):
            value = prediction + prediction if self.width == 4 else prediction * prediction
            return torch.nn.functional.mse_loss(value, target)

    with pytest.raises(FrontendError, match="builds trace differently at add"):
        trace(Objective, lambda _: (torch.zeros(2, 3), torch.ones(2, 3)),
              (4, 8), {"prediction": "BF", "target": "BF"}, check=False)


@pytest.mark.parametrize("encoding", ["one_hot", "position_index"])
@pytest.mark.parametrize("axes", [0, 1, 2])
def test_encoded_input_generation_matches_position_metadata(encoding, axes):
    graph = Graph()
    vocab = graph.dim("vocab")
    x = graph.input("x", vocab, encoding=encoding)
    x.position_axes = axes
    x.position_sizes = (Mono(),) * axes
    value = _inputs(graph, Shape({"vocab": 9}, {}, {}), 2, 3)["x"]
    assert value.shape == (2, *((3,) * axes), 9)
    from types import SimpleNamespace
    from tensor_engine.validate import _draw_inputs
    for data in (None, SimpleNamespace(tokens=[1.] + [0.] * 8)):
        drawn = _draw_inputs(graph, Shape({"vocab": 9}, {}, {}), 2, 3, data)["x"]
        assert drawn.shape == value.shape
        if encoding == "position_index":
            torch.testing.assert_close(drawn, value.double())
        elif data is not None:
            assert torch.count_nonzero(drawn.argmax(-1)) == 0
    if encoding == "position_index":
        expected = torch.arange(3 ** axes).reshape((3,) * axes).expand(2, *((3,) * axes))
        torch.testing.assert_close(value.argmax(-1), expected)


@pytest.mark.parametrize("encoding", ["one_hot", "position_index"])
def test_position_free_encoded_input_executes_both_models(encoding):
    graph = Graph()
    vocab, classes = graph.dim("vocab"), graph.dim("classes")
    x = graph.input("x", vocab, encoding=encoding)
    x.position_axes = 0
    x.position_sizes = ()
    prediction = graph.linear(x, classes, "weight")
    graph.loss(prediction)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    base = {"vocab": 5, "classes": 3}
    tokens = torch.tensor([0, 1])
    finite = GraphModel(graph, derivation, rules, Shape(base, {}, {}))
    outputs, _ = finite(tokens)
    assert outputs[0].shape == (2, 3)
    with pytest.raises(ValueError, match="input 'x'.*token rank.*position axes"):
        finite(tokens[:, None])
    limit = LimitModel(graph, derivation, rules, ADAM, base, virtual=2)
    limit.objective_targets = torch.tensor([0, 1])
    limit.forward(tokens)
    assert limit.values[(prediction.name, 0)].shape == (2, 3)
    limit.backward(limit.objective_targets)
    from types import SimpleNamespace
    from tensor_engine.validate import _draw_inputs, measure_first_step, measure_spectra
    for data in (None, SimpleNamespace(tokens=[1., 0., 0., 0., 0.], targets=None)):
        drawn = _draw_inputs(graph, Shape(base, {}, {}), 2, 4, data)
        assert drawn["x"].shape == (2, 5)
        if data is not None and encoding == "one_hot":
            assert drawn["x"].argmax(-1).tolist() == [0, 0]
        measure_first_step(graph, ADAM, base, {}, batch=2, seq=4, data=data)
        measure_spectra(graph, ADAM, base, {}, batch=2, seq=4, data=data)


@pytest.mark.parametrize("kind", ["contract", "softmax", "sink_softmax", "attend", "keymask"])
def test_position_defaults_follow_transformed_operands(kind):
    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d")
    block = graph.dim("block", compression=1)
    x = graph.input("x", d, encoding="dense")
    compressed = graph.pool(x, x, block, "compressed", bias=False)
    scores = graph.input("scores", (), encoding="dense")
    scores.position_axes = 2
    scores.position_sizes = compressed.position_sizes * 2
    if kind == "contract":
        output = graph.contract(compressed, compressed, d, "scores_op")
    elif kind == "attend":
        output = graph.attend(scores, compressed, "attended")
    elif kind == "keymask":
        output = graph.keymask(scores, "masked", "blocks", block=block)
    else:
        output = getattr(graph, kind)(scores, "probabilities", mask="none")
    expected = compressed.position_sizes[0] - (block.size if kind == "keymask" else Mono())
    assert output.producer.attrs["keys"] == expected


@pytest.mark.parametrize("kind", ["contract", "attend"])
def test_differing_query_key_growth_records_separate_backward_counts(kind):
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    other = graph.input("other", d, encoding="dense")
    other.position_sizes = (Mono.of(seq=1),)
    if kind == "contract":
        output = graph.contract(x, other, d, "rectangular")
        assert output.position_sizes == (Mono(), Mono.of(seq=1))
    else:
        scores = graph.input("scores", (), encoding="dense")
        scores.position_axes = 2
        scores.position_sizes = (Mono(), Mono.of(seq=1))
        output = graph.attend(scores, other, "rectangular")
        assert output.position_sizes == (Mono(),)
    assert output.producer.attrs["keys"] == Mono.of(seq=1)
    assert output.producer.attrs["queries"] == Mono()


@pytest.mark.parametrize("option,value", [("reduction", "sum"), ("label_smoothing", .5),
                                          ("ignore_index", -1), ("weight", torch.ones(3))])
def test_scaled_module_cross_entropy_options_reject_by_name(option, value):
    from tensor_engine.frontend import FrontendError, trace

    class Objective(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.objective = torch.nn.CrossEntropyLoss(**({option: value} if width == 8 else {}))

        def forward(self, prediction, target):
            return self.objective(prediction, target)

    with pytest.raises((FrontendError, NotImplementedError), match="objective"):
        trace(Objective, lambda _: (torch.zeros(2, 3), torch.zeros(2, dtype=torch.long)),
              (4, 8), {"prediction": "BF", "target": "B"}, check=False)


@pytest.mark.parametrize("positions", [0, 1])
@pytest.mark.parametrize("uniform", [False, True])
def test_distribution_cross_entropy_finite_matches_tp(positions, uniform):
    graph = Graph()
    x = graph.input("logits", graph.dim("classes"), encoding="dense")
    x.position_axes = positions
    x.position_sizes = (Mono(),) * positions
    op = graph.loss(x, name="objective").producer
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    shape = (2, *((4,) * positions), 3)
    logits = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    target = torch.ones(shape, dtype=torch.float64) if uniform else torch.rand(shape, dtype=torch.float64)
    target = target / target.sum(-1, keepdim=True)
    finite = GraphModel(graph, derivation, rules, Shape({"classes": 3}, {}, {}))
    outputs, _ = finite(None, inputs={"logits": logits})
    objective = finite.objective(outputs, target)
    gradient, = torch.autograd.grad(objective, logits)
    limit = LimitModel(graph, derivation, rules, ADAM, {"classes": 3}, virtual=2)
    limit.objective_targets = target
    tokens = torch.zeros(shape[:-1], dtype=torch.long)
    limit.forward(tokens, inputs={"logits": logits.detach()})
    nodes = [limit.values[(x.name, 0)]]
    torch.testing.assert_close(of(op).limit(op, limit, nodes, 0, "objective").value.coef(0), objective)
    limit.backward(target)
    torch.testing.assert_close(nodes[0].grad.coef(0), gradient)


@pytest.mark.parametrize("positions", [0, 1])
def test_tp_distribution_target_layout_error_names_objective(positions):
    from types import SimpleNamespace
    graph = Graph()
    x = graph.input("logits", graph.dim("classes"), encoding="dense")
    x.position_axes = positions
    x.position_sizes = (Mono(),) * positions
    op = graph.loss(x, name="objective").producer
    shape = (2, *((4,) * positions), 3)
    with pytest.raises(ValueError, match="objective: cross-entropy target shape.*prediction layout"):
        Loss.limit_target(op, SimpleNamespace(shape=shape), torch.zeros(shape[:-1]))


@pytest.mark.parametrize("limit, distribution", [(False, False), (True, False), (False, True)])
def test_ce_malformed_target_layout_rejects_by_objective(limit, distribution):
    from types import SimpleNamespace
    op = _loss("cross_entropy", target=False)
    shape = (2, 4, 3) if distribution else (2, 3)
    target = torch.zeros(2, 3, 4) if distribution else torch.tensor([[0, 1], [2, 0]])
    with pytest.raises(ValueError, match=f"{op.output.name}: cross-entropy target shape"):
        if limit:
            of(op).limit_target(op, SimpleNamespace(shape=shape), target)
        else:
            of(op).objective(op, torch.zeros(shape), target)


def test_tp_ce_rejects_excess_position_targets_by_objective():
    from types import SimpleNamespace
    op = _loss("cross_entropy", target=False)
    with pytest.raises(ValueError, match=f"{op.output.name}: cross-entropy target shape"):
        of(op).limit_target(op, SimpleNamespace(shape=(2, 2, 3)), torch.zeros(2, 4, dtype=torch.long))
