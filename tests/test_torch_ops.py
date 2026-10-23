"""CPU execution regressions for tensor operations."""
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import Assumptions, Graph, Mono
from tensor_engine.graph import Positions, Reduction
from tensor_engine.parameterize import Rule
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
    assert output.producer.attrs["reduction"].size == Mono.of(batch=1, tokens=1)
    if not gain:         # (a gain needs a rule)
        engine = GraphModel(graph, None, {}, Shape({"features": 8}, {"width": 1.0}, {})).double()
        assert engine.predicted_rms(4, batch=2)[output.name][0] == pytest.approx(8 ** -0.5)     # as executed above


def _reduce(graph, x, name, axes, layout=None, execute_axes=None, **kwargs):
    """The shipped `Reduction.of` over ``axes`` of a layout (default: the input's logical one), executed in place."""
    layout = layout or x.physical_layout or ("batch", graph.seq, *x.dims)
    return Reduction.of(graph, tuple(layout[axis] for axis in axes), f"norm {name}",
                        axes if execute_axes is None else execute_axes, rank=len(layout), **kwargs)


def test_graph_l2_executes_over_the_batch_axis():
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "batch_l2", gain=False, kind="l2", eps=0.0, reduction=_reduce(graph, x, "n", (0,)))
    assert y.producer.attrs["reduction"].size == Mono.of(batch=1)
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    inputs = torch.arange(1, 31, dtype=torch.float64).reshape(2, 3, 5)
    _, values = engine(None, inputs={"x": inputs}, record=True)
    torch.testing.assert_close(values[y.name][0], inputs / torch.linalg.vector_norm(inputs, dim=0, keepdim=True))


def test_graph_norm_rejects_inconsistent_reductions():
    graph = Graph(seq=Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    for name, axes, execute, message in (
            ("outside", (2,), (3,), "of rank 3"),
            ("negative", (2,), (-1,), "of rank 3"),
            ("repeated", (0, 1), (1, 1), "do not match"),
            ("shuffle", (0, 1), (0,), "do not match")):
        with pytest.raises(ValueError, match=f"norm {name}.*{message}"):
            _reduce(graph, x, name, axes, execute_axes=execute)
    with pytest.raises(ValueError, match="norm batch_stats.*explicit reduction"):
        graph.norm(x, "batch_stats", gain=False, kind="l2", stats="batch_positions",
                   reduction=_reduce(graph, x, "n", (0,)))
    with pytest.raises(ValueError, match="norm clamped.*l2 norms only"):
        graph.norm(x, "clamped", gain=False, kind="rms", reduction=_reduce(graph, x, "n", (2,), clamp=True))


def test_a_bare_position_scale_other_than_the_sequence_is_rejected():
    graph = Graph(seq=Mono.of(tokens=1))
    layout = ("batch", Mono.of(tokens=1), Mono.of(width=1), 3, graph.dim("feature"))   # sequence, another, fixed count
    assert _reduce(graph, None, "sequence", (1,), layout=layout).size == Mono.of(tokens=1)
    assert _reduce(graph, None, "fixed", (3,), layout=layout).size == Mono()
    with pytest.raises(ValueError, match="norm other.*a position with a known count"):
        _reduce(graph, None, "other", (2,), layout=layout)


def test_batch_position_l2_validates_its_reduced_extents_and_rms_layer_store_none():
    graph = Graph(seq=Mono.of(tokens=1))
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", Mono.of(width=1), feature)      # a position scale that is not the sequence
    with pytest.raises(ValueError, match="norm bp.*a position with a known count"):
        graph.norm(x, "bp", gain=False, kind="l2", stats="batch_positions")
    for kind in ("rms", "layer"):       # their rules read only the feature dims
        y = graph.norm(x, kind, gain=False, kind=kind, stats="batch_positions")
        assert y.producer.attrs["reduction"].extents == ()


def test_l2_over_batch_positions_rejects_a_channel_axis():
    """Detector test: the frontend sets channel_axis only on BatchNorm (layer), so the attr is set by hand."""
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", stats="batch_positions")
    y.producer.attrs["channel_axis"] = 1
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    with pytest.raises(NotImplementedError, match="around a channel axis"):
        engine(None, inputs={"x": torch.ones(2, 3, 5, dtype=torch.float64)})


def test_position_reduction_counts_of_each_position_axis_are_evaluated():
    """Two position axes with exact counts (3 and 5): prediction reads the reduced axis's count and execution agrees;
    a count taken from the other axis is wrong."""
    graph = Graph(seq=Mono.of(tokens=1))
    graph.position_extents.update({("x", 1): 3, ("x", 2): 5})
    feature = graph.dim("feature")
    first, second = Positions(Mono.of(tokens=1), ("input", "x", 1)), Positions(Mono.of(width=1), ("input", "x", 2))
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", first, second, feature)
    ys = [graph.norm(x, f"axis{axis}", gain=False, kind="l2", eps=0.0,
                     reduction=_reduce(graph, x, f"axis{axis}", (axis,), layout=x.layout))
          for axis in (1, 2)]
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    sample = torch.randn(4000, 3, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    _, values = engine(None, inputs={"x": sample}, record=True)
    predicted = engine.predicted_rms(7)
    for y, count in zip(ys, (3, 5)):
        assert predicted[y.name][0] == pytest.approx(count ** -0.5)
        assert values[y.name][0].pow(2).mean().sqrt().item() == pytest.approx(count ** -0.5, rel=0.03)
    assert ys[0].producer.attrs["reduction"].size == Mono.of(tokens=1)
    assert ys[1].producer.attrs["reduction"].size == Mono.of(width=1)


def test_position_count_without_a_known_input_extent_is_rejected():
    graph = Graph(seq=Mono.of(tokens=1))
    layout = ("batch", Positions(Mono.of(width=1), ("input", "missing", 1)), graph.dim("feature"))
    with pytest.raises(ValueError, match="norm unknown.*concrete extent for input 'missing'"):
        _reduce(graph, None, "unknown", (1,), layout=layout)


def test_reduction_counts_follow_a_scaled_graph():
    graph = Graph(seq=Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature", width=1), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", reduction=_reduce(graph, x, "n", (1,)))
    scaled = graph.along({"tokens": Fraction(2)})
    assert scaled.ops[-1].attrs["reduction"].size == Mono.of(t=2)
    assert y.producer.attrs["reduction"].size == Mono.of(tokens=1)


def test_l2_executed_axes_follow_the_execution_layout():
    """The reduced position axis is stored last; init prediction and execution both read its count."""
    graph = Graph(seq=Mono.of(height=1))
    feature = graph.dim("feature")
    height, width = Mono.of(height=1), Mono.of(width=1)
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", height, width, feature)
    y = graph.norm(x, "height_l2", gain=False, kind="l2", eps=0.0,
                   reduction=_reduce(graph, x, "n", (1,), execute_axes=(3,)))
    assert y.producer.attrs["reduction"].size == height
    assert y.producer.attrs["reduction"].execute_axes == (3,)
    engine = GraphModel(graph, None, {}, Shape({"feature": 3}, {"height": 2, "width": 5}, {})).double()
    logical = torch.arange(1, 61, dtype=torch.float64).reshape(2, 2, 5, 3)
    stored = logical.permute(0, 2, 3, 1)              # the height axis is stored last
    _, values = engine(None, inputs={"x": stored}, record=True)
    expected = logical / torch.linalg.vector_norm(logical, dim=1, keepdim=True)
    torch.testing.assert_close(values[y.name][0], expected.permute(0, 2, 3, 1))
    assert engine.predicted_rms(7)["height_l2"][0] == pytest.approx(7 ** -0.5)       # the count is seq_len


@pytest.mark.parametrize(("axis", "count"), (("batch", 8), ("position", 6)))
def test_l2_init_prediction_uses_the_reduced_count_not_the_feature_dims(axis, count):
    """Feature size 5 differs from the batch (8) and position (6) counts: the predicted RMS is count^-1/2, which is
    what executes (the old prediction read the feature dims)."""
    graph = Graph(seq=Mono.of(tokens=1))
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=0.0,
                   reduction=_reduce(graph, x, "n", (0 if axis == "batch" else 1,)))
    batch, positions = (8, 3) if axis == "batch" else (2, 6)
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    # many independent slices of the other axis make the executed mean square close to its expectation
    shape = (batch, positions * 20000, 5) if axis == "batch" else (batch * 20000, positions, 5)
    sample = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    _, values = engine(None, inputs={"x": sample}, record=True)
    executed = values[y.name][0].pow(2).mean().sqrt().item()
    predicted = engine.predicted_rms(positions, batch=batch)["l2"][0]
    assert predicted == pytest.approx(count ** -0.5)
    assert executed == pytest.approx(predicted, rel=0.03)
    assert y.producer.attrs["reduction"].size == (Mono.of(batch=1) if axis == "batch" else Mono.of(tokens=1))


def test_batch_l2_init_prediction_needs_the_batch_size():
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    graph.norm(x, "l2", gain=False, kind="l2", reduction=_reduce(graph, x, "n", (0,)))
    engine = GraphModel(graph, None, {}, Shape({"feature": 5}, {}, {})).double()
    with pytest.raises(ValueError, match="needs the batch size"):
        engine.predicted_rms(3)


def test_clamped_l2_prediction_is_the_executed_clamp_not_an_added_eps():
    """F.normalize divides by max(||x||, eps): constant unit inputs over 4 features (norm 2) clamped at eps=3 give
    entries 1/3; an eps added to the squared norm would give 4+3 or 4+9 under the root."""
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    y = graph.norm(x, "l2", gain=False, kind="l2", eps=3.0, reduction=_reduce(graph, x, "n", (2,), clamp=True))
    engine = GraphModel(graph, None, {}, Shape({"feature": 4}, {}, {})).double()
    _, values = engine(None, inputs={"x": torch.ones(2, 3, 4, dtype=torch.float64)}, record=True)
    torch.testing.assert_close(values[y.name][0], torch.full((2, 3, 4), 1 / 3, dtype=torch.float64))
    assert engine.predicted_rms(3)["l2"][0] == pytest.approx(1 / 3)
    graph.norm(x, "unclamped", gain=False, kind="l2", eps=0.0, reduction=_reduce(graph, x, "n", (2,), clamp=True))
    assert GraphModel(graph, None, {}, Shape({"feature": 4}, {}, {})).double().predicted_rms(3)["unclamped"][0] \
        == pytest.approx(0.5)


def test_rules_reading_the_feature_dims_reject_other_reductions():
    from tensor_engine.primitives.norm import radial_share

    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    over_batch = graph.norm(x, "batch_l2", gain=False, kind="l2", reduction=_reduce(graph, x, "n", (0,))).producer
    clamped = graph.norm(x, "clamped", gain=False, kind="l2", eps=1e-3,
                         reduction=_reduce(graph, x, "n", (2,), clamp=True)).producer
    sample = torch.ones(2, 3, 4)
    with pytest.raises(NotImplementedError, match="batch_l2 reduces physical axes"):
        radial_share(over_batch, sample, None)
    with pytest.raises(NotImplementedError, match="clamped l2 norm"):
        radial_share(clamped, sample, None)


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_explicit_physical_reduction_is_l2_only(kind):
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    with pytest.raises(ValueError, match="explicit physical-axis reduction is defined for l2 norms only"):
        graph.norm(x, "batch", gain=False, kind=kind, reduction=_reduce(graph, x, "n", (0,)))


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


def test_clamped_l2_has_a_finite_gradient_at_zero_like_f_normalize():
    from tensor_engine import torch_ops

    x = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    (actual,) = torch.autograd.grad(torch_ops.norm(x, 1, eps=1e-3, kind="l2", clamp_eps=True).sum(), x)
    (expected,) = torch.autograd.grad(F.normalize(x, dim=-1, eps=1e-3).sum(), x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)
