import pytest
import torch
from fractions import Fraction
from itertools import product

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.loss import Loss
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


@pytest.mark.parametrize(
    "case",
    product(("mse", "cross_entropy"), ("mean", "sum"), (False, True),
            (False, True), (False, True), (1, 2), ("automatic", "explicit"),
            (False, True), ("none", "some", "all"),
            ("GraphModel", "validate", "LimitModel")),
)
def test_objective_configuration_surface_is_total(case):
    (kind, reduction, pairwise, feature_growth, position_growth, loss_count,
     target_mode, weighted, ignored, consumer) = case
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

    supported = (reduction == "mean" and (not pairwise or kind == "cross_entropy")
                 and not weighted and ignored == "none"
                 and (kind == "mse" or target_mode == "automatic"))
    kwargs = dict(kind=kind, target=target, reduction=reduction, weighted=weighted,
                  ignore_index=None if ignored == "none" else -100,
                  name=f"{consumer}_objective")
    if supported:
        assert graph.loss(prediction, **kwargs).producer.attrs["reduction"] == "mean"
    else:
        with pytest.raises((NotImplementedError, ValueError), match=f"{consumer}_objective"):
            graph.loss(prediction, **kwargs)


def test_pairwise_cross_entropy_preserves_the_supplied_target():
    op = _loss("cross_entropy", target=False)
    logits = torch.tensor([[[[8.0], [-8.0], [-8.0]]]], dtype=torch.float64)
    target = torch.tensor([[0]])

    actual = of(op).objective(op, logits, target)

    expected = torch.nn.functional.cross_entropy(logits.reshape(1, 3), target.reshape(-1))
    assert actual.item() == pytest.approx(expected.item())
    assert actual.item() < 1e-6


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


def test_pairwise_auxiliary_cross_entropy_is_registered():
    assert _loss("cross_entropy", target=False, auxiliary=True).attrs["reduction"] == "mean"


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


def test_limit_mse_growing_computed_target_uses_true_sizes_and_series_shift():
    graph = Graph()
    d_in = graph.dim("in")
    d = graph.dim("d", width=1)
    x = graph.input("x", d_in, encoding="dense")
    prediction = graph.linear(x, d, "prediction")
    target = graph.linear(x, d, "target")
    graph.loss(prediction, kind="mse", target=target)
    derivation = derive_for(graph, ADAM)
    coefficients = []
    for virtual in (4, 16):
        model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                           {"in": 2, "d": 2}, virtual=virtual, sample=16)
        model.forward(torch.zeros(1, 1, dtype=torch.long),
                      inputs={"x": torch.ones(1, 1, 2, dtype=torch.float64)})
        model.backward(torch.empty(()))
        prediction_grad = model.values[(prediction.name, 0)].grad
        target_grad = model.values[(target.name, 0)].grad
        assert prediction_grad.lead == Fraction(-1)
        assert target_grad.lead == Fraction(-1)
        torch.testing.assert_close(target_grad.coef(-1), -prediction_grad.coef(-1))
        coefficients.append(prediction_grad.coef(-1).square().mean().sqrt().item())
    assert all(value > 0 for value in coefficients)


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
        seed = Loss().limit_seeds(op, model, nodes, None, None, False)[0][1]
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
