import pytest
import torch

from tensor_engine import Graph, Mono
from tensor_engine.primitives import of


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

    assert of(op).predict(op, [(1.0, 1.0), (0.5, 1.0)], None)[0] == pytest.approx(0.25)
    assert of(op).forward_zero(op, [False, True], None) is False
    assert of(op).forward_zero(op, [True, True], None) is True
    assert of(op).backward_zero(op, [True, True], None) == ([True, True], None)
