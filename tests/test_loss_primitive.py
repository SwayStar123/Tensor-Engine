import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.loss import Loss
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _inputs


def _loss(kind="mse", target=True, auxiliary=False):
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target_tensor = graph.input("target", d, encoding="dense") if target else None
    output = graph.loss(prediction, kind=kind, target=target_tensor, auxiliary=auxiliary)
    return output.producer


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


def test_auxiliary_cross_entropy_uses_its_supplied_target_without_sampling(monkeypatch):
    op = _loss("cross_entropy", target=False, auxiliary=True)
    logits = torch.tensor([[[[8.0], [-8.0], [-8.0]]]], dtype=torch.float64)
    target = torch.tensor([[0]])

    monkeypatch.setattr(torch, "multinomial", lambda *args, **kwargs: pytest.fail("resampled target"))

    assert of(op).objective(op, logits, target).item() < 1e-6


@pytest.mark.parametrize("multiple", [False, True], ids=["single_mean", "multiple_sum_per_batch"])
def test_pairwise_seed_matches_the_objective_reduction_with_empty_rows(multiple):
    from types import SimpleNamespace

    op = _loss("cross_entropy", target=False, auxiliary=True)
    scores = torch.tensor([[[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]]], dtype=torch.float64,
                          requires_grad=True)
    mask = torch.tensor([[[[False], [False], [False]], [[True], [True], [True]]]])
    node = SimpleNamespace(shape=scores.shape, mask=mask)
    target = torch.tensor([[1, 0]])
    reduction = "sum" if multiple else "mean"
    objective = Loss()._pairwise_objective(op, node, scores, target, reduction)
    if multiple:
        objective = objective / scores.shape[0]
    objective.backward()

    actual = Loss._pairwise_seed(node, scores.detach(), target, torch.float64, multiple)
    torch.testing.assert_close(actual, scores.grad)
