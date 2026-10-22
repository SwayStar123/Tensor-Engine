"""CPU execution regressions for tensor operations."""
import pytest
import torch
from torch import nn

from tensor_engine import Assumptions, Graph, Mono
from tensor_engine.parameterize import Rule
from tensor_engine.primitives.norm import norm_reduction_size
from tensor_engine.solve import _EvalContext
from tensor_engine.torch_model import GraphModel, Shape


@pytest.mark.parametrize("kind", ["layer", "rms"])
@pytest.mark.parametrize("gain", [False, True])
def test_batch_position_norm_multidimensional_features(kind, gain):
    class BatchPositions(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.gain = nn.Parameter(torch.linspace(0.5, 1.5, 2 * features).reshape(2, features)) if gain else None

        def forward(self, x):
            h = x.square() + x
            if kind == "layer":
                h = h - h.mean((0, 1), keepdim=True)
            statistic = h.square().mean((0, 1), keepdim=True)
            h = h * torch.rsqrt(statistic + 1e-5)
            return h.sin() if self.gain is None else (h * self.gain).sin()

    graph = Graph()
    first = graph.dim("first")
    last = graph.dim("last", width=1)
    x = graph.input("x", (first, last), encoding="dense")
    h = graph.add(graph.mul(x, x, "square"), x, "shift")
    h = graph.norm(h, "norm", gain=gain, kind=kind, stats="batch_positions", eps=1e-5)
    y = graph.act(h, "sin", "output")
    rules = {name: Rule(name, "check", Mono(), Mono(), Mono(), Mono(), plain_step=True)
             for name in graph.params}
    engine = GraphModel(graph, None, rules, Shape({"first": 2, "last": 3}, {"width": 2}, {})).double()
    model = BatchPositions(6).double()
    if gain:
        with torch.no_grad():
            engine.params[engine.key("norm", 0)].copy_(model.gain)
    inputs = torch.linspace(-1.3, 2.1, 2 * 4 * 2 * 6, dtype=torch.float64).reshape(2, 4, 2, 6).requires_grad_()
    _, values = engine(None, inputs={"x": inputs}, record=True, retain_grad=True)
    actual = values[y.name][0]
    expected = model(inputs)
    torch.testing.assert_close(actual, expected)
    projection = torch.linspace(-0.7, 1.1, actual.numel(), dtype=torch.float64).reshape_as(actual)
    engine_targets = (inputs, engine.params[engine.key("norm", 0)]) if gain else (inputs,)
    model_targets = (inputs, model.gain) if gain else (inputs,)
    actual_grads = torch.autograd.grad((actual * projection).sum(), engine_targets)
    expected_grads = torch.autograd.grad((expected * projection).sum(), model_targets)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("gain", [False, True])
def test_batch_position_l2_uses_batch_and_position_reduction_size(gain):
    from tensor_engine import torch_ops

    x = torch.ones(2, 4, 8, dtype=torch.float64)
    actual = torch_ops.norm(x, 1, kind="l2", batch_positions=True)
    torch.testing.assert_close(actual, torch.full_like(x, 8 ** -0.5))
    graph = Graph(seq=Mono.of(tokens=1))
    h = graph.input("x", graph.dim("features", width=1), encoding="dense")
    output = graph.norm(h, "l2", gain=gain, kind="l2", stats="batch_positions")
    assert norm_reduction_size(output.producer) == Mono.of(batch=1, tokens=1)


def test_l2_rejects_an_executed_axis_with_the_wrong_physical_kind():
    graph = Graph(seq=Mono.of(position=1))
    h = graph.input("x", graph.dim("features"), encoding="dense")
    with pytest.raises(ValueError, match="norm wrong_axis.*select logical axes.*executed axes"):
        graph.norm(h, "wrong_axis", gain=False, kind="l2", reduce_axes=(1,), execute_axes=(0,),
                   execute_layout=(0, 1, 2))


def test_graph_l2_reduction_axis_matches_execution_and_count():
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    with pytest.raises(ValueError, match="norm missing_execution.*require executed axes"):
        graph.norm(x, "missing_execution", gain=False, kind="l2", reduce_axes=(0,))
    with pytest.raises(ValueError, match="norm wrong_execution.*reduction axes.*executed axes.*differ"):
        graph.norm(x, "wrong_execution", gain=False, kind="l2", reduce_axes=(0,), execute_axes=(2,))

    y = graph.norm(x, "batch_l2", gain=False, kind="l2", eps=0.0, reduce_axes=(0,), execute_axes=(0,),
                   execute_layout=(0, 1, 2))
    assert norm_reduction_size(y.producer) == Mono.of(batch=1)
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    inputs = torch.arange(1, 31, dtype=torch.float64).reshape(2, 3, 5)
    _, values = engine(None, inputs={"x": inputs}, record=True)
    expected = inputs / torch.linalg.vector_norm(inputs, dim=0, keepdim=True).clamp_min(1e-12)
    torch.testing.assert_close(values[y.name][0], expected)


def test_graph_l2_requires_exact_position_axis_correspondence():
    graph = Graph()
    feature = graph.dim("feature")
    height = Mono.of(height=1)
    width = Mono.of(width=1)
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", height, width, feature)
    with pytest.raises(ValueError, match="norm crossed.*select"):
        graph.norm(x, "crossed", gain=False, kind="l2", reduce_axes=(1,), execute_axes=(2,),
                   execute_layout=(0, 1, 2, 3))

    y = graph.norm(x, "height_l2", gain=False, kind="l2", eps=0.0, reduce_axes=(1,), execute_axes=(1,),
                   execute_layout=(0, 1, 2, 3))
    assert norm_reduction_size(y.producer) == height
    engine = GraphModel(graph, None, {}, Shape({"feature": 3}, {"height": 2, "width": 5}, {})).double()
    inputs = torch.arange(1, 61, dtype=torch.float64).reshape(2, 2, 5, 3)
    _, values = engine(None, inputs={"x": inputs}, record=True)
    expected = inputs / torch.linalg.vector_norm(inputs, dim=1, keepdim=True).clamp_min(1e-12)
    torch.testing.assert_close(values[y.name][0], expected)


@pytest.mark.parametrize("over_count", [1, 2])
def test_feature_l2_coefficients_match_output_and_backward_scaling(over_count):
    from tensor_engine.primitives.norm import Norm

    graph = Graph()
    first = graph.dim("first", width=1)
    last = graph.dim("last", width=1)
    x = graph.input("x", (first, last), encoding="dense")
    over = (first, last) if over_count == 2 else (last,)
    y = graph.norm(x, "l2", gain=False, kind="l2", over=over)
    primitive = Norm()
    (forward,) = primitive.forward(y.producer, [Mono()], None, _EvalContext(graph, Assumptions(), {}))
    (backward,) = primitive.backward(y.producer, [Mono()], Mono(), None, Mono(), None)
    outputs, gradients = [], []
    for width in (8, 16):
        engine = GraphModel(graph, None, {}, Shape({"first": 1, "last": 1}, {"width": width}, {})).double()
        inputs = torch.ones(2, 4, width, width, dtype=torch.float64, requires_grad=True)
        _, values = engine(None, inputs={"x": inputs}, record=True, retain_grad=True)
        output = values[y.name][0]
        projection = torch.ones_like(output)
        projection[..., ::2] = -1
        gradient, = torch.autograd.grad((output * projection).sum(), inputs)
        outputs.append(output.square().mean().sqrt())
        gradients.append(gradient.square().mean().sqrt())
    expected_output = torch.tensor(forward.value({"width": 2}), dtype=torch.float64)
    expected_gradient = torch.tensor(backward.value({"width": 2}), dtype=torch.float64)
    torch.testing.assert_close(outputs[1] / outputs[0], expected_output)
    torch.testing.assert_close(gradients[1] / gradients[0], expected_gradient)
