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


def test_multi_loss_mean_uses_each_retained_operand_and_batch_normalisation():
    graph = Graph()
    d = graph.dim("d")
    predictions = [graph.input(f"prediction_{i}", d, encoding="dense") for i in range(2)]
    targets = [graph.input(f"target_{i}", d, encoding="dense") for i in range(2)]
    for i in range(2):
        graph.loss(predictions[i], kind="mse", target=targets[i])
    model = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {}))
    values = [torch.full((2, 1, 2), float(i + 1), requires_grad=True) for i in range(2)]
    target_values = [torch.full_like(values[i], float(2 * i)) for i in range(2)]
    inputs = {t.name: value for t, value in zip(predictions + targets, values + target_values)}

    outputs, _ = model(None, inputs=inputs)
    actual = model.objective(outputs, (torch.empty(()), torch.empty(())))
    expected = sum(torch.nn.functional.mse_loss(value, target, reduction="sum") / value.shape[0]
                   for value, target in zip(values, target_values))

    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, values)
    expected_grads = torch.autograd.grad(expected, values)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_automatic_pairwise_mse_target_matches_the_execution_layout():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.contract(x, x, over=d, name="prediction", scale=Mono())
    graph.loss(prediction, kind="mse")
    model = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {}))
    value = torch.arange(8, dtype=torch.float64).reshape(2, 2, 2).requires_grad_()
    target = torch.ones(2, 2, dtype=torch.float64)

    outputs, _ = model(None, inputs={"x": value, graph.losses[prediction].inputs[1].name: target})
    actual = model.objective(outputs, torch.empty(()))
    expanded = target.unsqueeze(-1).expand_as(outputs[0])
    expected = torch.nn.functional.mse_loss(outputs[0], expanded)

    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, value, retain_graph=True)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, value)[0])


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


@pytest.mark.parametrize("multiple", [False, True])
def test_pairwise_mse_seeds_match_both_finite_operand_gradients(multiple):
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss()
    prediction = torch.arange(24, dtype=torch.float64).reshape(1, 2, 4, 3).requires_grad_()
    target = torch.full_like(prediction, 0.5, requires_grad=True)
    nodes = [SimpleNamespace(shape=value.shape, value=Series.of(value.detach()))
             for value in (prediction, target)]
    model = SimpleNamespace(dtype=torch.float64)
    seeds = Loss().limit_seeds(op, model, nodes, None, None, multiple)
    objective = torch.nn.functional.mse_loss(prediction, target, reduction="sum" if multiple else "mean")
    if multiple:
        objective = objective / prediction.shape[0]
    expected = torch.autograd.grad(objective, (prediction, target))
    for (node, seed), operand_node, gradient in zip(seeds, nodes, expected):
        assert node is operand_node
        torch.testing.assert_close(seed.coef(0), gradient)


@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_cross_entropy_ignored_seeds_match_finite_autograd(pairwise, multiple, all_ignored):
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss("cross_entropy", target=False)
    scores = torch.tensor([[[1., 2., 3.], [3., 2., 1.]]], dtype=torch.float64)
    if pairwise:
        scores = scores.unsqueeze(-1)
    scores.requires_grad_()
    target = torch.tensor([[-100 if all_ignored else 0, -100]])
    node = SimpleNamespace(shape=scores.shape, mask=None, value=Series.of(scores.detach()),
                           zeros=lambda dtype: torch.zeros_like(scores, dtype=dtype))
    model = SimpleNamespace(dtype=torch.float64, objective_samples={op: target})
    objective = Loss().objective(op, scores, target, "sum" if multiple else "mean")
    if multiple:
        objective = objective / scores.shape[0]
    expected = torch.autograd.grad(objective, scores)[0]
    seed = Loss().limit_seeds(op, model, [node], target, None, multiple)[0][1].coef(0)
    torch.testing.assert_close(seed, expected)


def test_weighted_cross_entropy_ignored_seed_matches_finite_autograd():
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss("cross_entropy", target=False)
    scores = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[1, -100]])
    weights = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
    node = SimpleNamespace(shape=scores.shape, value=Series.of(scores.detach()))
    objective = (torch.nn.functional.cross_entropy(scores.reshape(-1, 3), target.flatten(),
                 reduction="none") * weights.flatten()).sum()
    expected = torch.autograd.grad(objective, scores)[0]
    seed = Loss().limit_seeds(op, SimpleNamespace(dtype=torch.float64, objective_samples={op: target}), [node], target, weights, False)[0][1]
    torch.testing.assert_close(seed.coef(0), expected)


@pytest.mark.parametrize("chosen", [1, -100])
def test_pairwise_seed_broadcasts_scalar_target_like_objective(chosen):
    from types import SimpleNamespace

    op = _loss("cross_entropy", target=False)
    scores = torch.arange(6, dtype=torch.float64).reshape(1, 2, 3, 1).requires_grad_()
    node = SimpleNamespace(shape=scores.shape, mask=None)
    target = torch.tensor(chosen)
    expected = torch.autograd.grad(Loss().objective(op, scores, target), scores)[0]
    actual = Loss._pairwise_seed(node, scores.detach(), target, torch.float64, False)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("weighted", [False, True])
def test_probability_target_forward_and_seed_match_autograd(weighted):
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    graph = Graph()
    prediction = graph.input("prediction", graph.dim("d"), encoding="dense")
    op = graph.loss(prediction).producer
    scores = torch.tensor([[[1., 2., 3.], [3., 2., 1.]]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]]], dtype=torch.float64)
    node = Node(Series.of(scores.detach()), ("B", "P", op.inputs[0].dims[0]), scores.shape)
    model = SimpleNamespace(tape=Tape(Layout(graph, {"d": 3}, 1)), dtype=torch.float64,
                            objective_targets=target, objective_samples={})
    actual = Loss().limit(op, model, [node], 0, "loss").value.coef(0)
    retained = target.clone()
    target.zero_()
    torch.testing.assert_close(model.objective_samples[op], retained)
    target = retained
    rows = torch.nn.functional.cross_entropy(scores.reshape(-1, 3), target.reshape(-1, 3), reduction="none")
    torch.testing.assert_close(actual, rows.mean())
    weights = torch.tensor([[0.1, 0.9]], dtype=torch.float64) if weighted else None
    objective = (rows * weights.flatten()).sum() if weighted else rows.mean()
    seed = Loss().limit_seeds(op, model, [node], target, weights, False)[0][1].coef(0)
    torch.testing.assert_close(seed, torch.autograd.grad(objective, scores)[0])


@pytest.mark.parametrize("pairwise", [False, True])
def test_cross_entropy_rejects_conflicting_backward_targets(pairwise):
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss("cross_entropy", target=False)
    scores = torch.zeros((1, 2, 3, 1) if pairwise else (1, 2, 3), dtype=torch.float64)
    node = SimpleNamespace(shape=scores.shape, mask=None, value=Series.of(scores))
    model = SimpleNamespace(dtype=torch.float64, objective_samples={op: torch.zeros(1, 2, dtype=torch.long)})
    with pytest.raises(ValueError, match=f"{op.output.name}: backward targets conflict"):
        Loss().limit_seeds(op, model, [node], torch.full((1, 2), 2), None, False)


def test_weighted_pairwise_cross_entropy_is_explicitly_rejected():
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss("cross_entropy", target=False)
    scores = torch.zeros(1, 2, 3, 1, dtype=torch.float64)
    target = torch.tensor([[0, 1]])
    node = SimpleNamespace(shape=scores.shape, mask=None, value=Series.of(scores))
    model = SimpleNamespace(dtype=torch.float64, objective_samples={op: target})
    with pytest.raises(NotImplementedError, match=f"{op.output.name}: weighted pairwise"):
        Loss().limit_seeds(op, model, [node], target, torch.tensor([[0.1, 0.9]]), False)


def test_weighted_mse_is_explicitly_rejected():
    from types import SimpleNamespace
    from tensor_engine.tp.series import Series

    op = _loss()
    value = torch.ones(1, 2, 3, dtype=torch.float64)
    node = SimpleNamespace(shape=value.shape, value=Series.of(value))
    with pytest.raises(NotImplementedError, match=f"{op.output.name}: weighted mse"):
        Loss().limit_seeds(op, SimpleNamespace(dtype=torch.float64), [node, node], None,
                           torch.tensor([[0.1, 0.9]]), False)
